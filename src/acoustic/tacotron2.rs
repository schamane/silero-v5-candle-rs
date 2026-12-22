//! Tacotron2-Akustik des `mykyta_v2`-Pakets (Ukrainisch, 48 kHz).
//!
//! Portiert `Tacotron2_jit.forward` aus `mykyta_48k_upd`: Embedding,
//! Conv+BN+ReLU-Encoder mit bidirektionalem LSTM, aufmerksamkeitsgesteuerter
//! LSTMCell-Decoder, Postnet und Mel-Ausgabe `[batch, 128, frames]`.
//!
//! Das TorchScript-Prenet ruft Dropout hart mit `training=True` auf; der Port
//! ersetzt ihn durch eine feste xorshift64*-Maskenfolge (Seed 176) und ist
//! damit deterministisch.

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::ops::{sigmoid, softmax};
use candle_nn::rnn::{Direction, LSTMState};
use candle_nn::{Conv1d, Conv1dConfig, LSTM, LSTMConfig, Linear, Module, RNN, VarBuilder};

use crate::config::MAX_POSITIONS;

const ENCODER_DIM: usize = 512;
const ENCODER_LSTM: usize = 256;
const MEL_CHANNELS: usize = 128;
const PRENET_DIM: usize = 256;
const ATTENTION_DIM: usize = 1024;
const DECODER_DIM: usize = 1024;
pub(crate) const MAX_DECODER_STEPS: usize = 1000;
const GATE_THRESHOLD: f32 = 0.5;
const BATCH_NORM_EPS: f64 = 1e-5;
const PRENET_DROPOUT: f32 = 0.5;
const DEFAULT_DROPOUT_SEED: u64 = 176;

/// Kleiner deterministischer xorshift64*-Generator für die Prenet-Dropout-Masken.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }
}

/// Dropout mit Skalierung `1 / (1 - p)`, wie PyTorch im Trainingsmodus.
fn dropout(x: &Tensor, p: f32, rng: &mut Rng) -> Result<Tensor> {
    let (batch, channels) = x.dims2()?;
    let keep = 1.0 - p;
    let scale = 1.0 / keep;
    let mut values = Vec::with_capacity(batch * channels);
    for _ in 0..batch * channels {
        values.push(if rng.next_f32() < keep { scale } else { 0.0 });
    }
    let mask = Tensor::from_vec(values, (batch, channels), x.device())?;
    x.mul(&mask)
}

/// BatchNorm-Inferenz als affine Abbildung mit den eingefrorenen Statistiken.
struct BatchNorm {
    scale: Tensor,
    shift: Tensor,
}

impl BatchNorm {
    fn load(vb: VarBuilder, channels: usize) -> Result<Self> {
        let weight = vb.get((channels,), "weight")?;
        let bias = vb.get((channels,), "bias")?;
        let mean = vb.get((channels,), "running_mean")?;
        let var = vb.get((channels,), "running_var")?;
        let inv_std = var.affine(1.0, BATCH_NORM_EPS)?.sqrt()?.recip()?;
        let scale = weight.broadcast_mul(&inv_std)?;
        let shift = bias.broadcast_sub(&mean.broadcast_mul(&scale)?)?;
        Ok(Self {
            scale: scale.reshape((1, channels, 1))?,
            shift: shift.reshape((1, channels, 1))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.broadcast_mul(&self.scale)?.broadcast_add(&self.shift)
    }
}

/// `ConvNorm`: Conv1d mit Bias, gefolgt von BatchNorm.
struct ConvNorm {
    conv: Conv1d,
    norm: BatchNorm,
}

impl ConvNorm {
    fn load(
        vb: VarBuilder,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        padding: usize,
    ) -> Result<Self> {
        let conv = candle_nn::conv1d(
            in_channels,
            out_channels,
            kernel,
            Conv1dConfig {
                padding,
                ..Default::default()
            },
            vb.pp("0.conv"),
        )?;
        let norm = BatchNorm::load(vb.pp("1"), out_channels)?;
        Ok(Self { conv, norm })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.norm.forward(&self.conv.forward(x)?)
    }
}

struct Encoder {
    convolutions: [ConvNorm; 3],
    lstm_forward: LSTM,
    lstm_backward: LSTM,
}

impl Encoder {
    fn load(vb: VarBuilder) -> Result<Self> {
        let convolutions = [
            ConvNorm::load(vb.pp("convolutions.0"), ENCODER_DIM, ENCODER_DIM, 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.1"), ENCODER_DIM, ENCODER_DIM, 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.2"), ENCODER_DIM, ENCODER_DIM, 5, 2)?,
        ];
        let lstm_forward = LSTM::new(
            ENCODER_DIM,
            ENCODER_LSTM,
            LSTMConfig {
                direction: Direction::Forward,
                ..Default::default()
            },
            vb.pp("lstm"),
        )?;
        let lstm_backward = LSTM::new(
            ENCODER_DIM,
            ENCODER_LSTM,
            LSTMConfig {
                direction: Direction::Backward,
                ..Default::default()
            },
            vb.pp("lstm"),
        )?;
        Ok(Self {
            convolutions,
            lstm_forward,
            lstm_backward,
        })
    }

    fn lstm_sequence(lstm: &LSTM, input: &Tensor) -> Result<Tensor> {
        let states = lstm.seq(input)?;
        let hidden: Vec<Tensor> = states.into_iter().map(|state| state.h).collect();
        Tensor::stack(&hidden, 1)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for convolution in &self.convolutions {
            x = convolution.forward(&x)?.relu()?;
        }
        let x = x.transpose(1, 2)?.contiguous()?;
        let forward = Self::lstm_sequence(&self.lstm_forward, &x)?;
        let backward_input = x.flip(&[1])?;
        let backward = Self::lstm_sequence(&self.lstm_backward, &backward_input)?.flip(&[1])?;
        Tensor::cat(&[forward, backward], 2)
    }
}

/// Ein `LSTMCell` aus `weight_ih`, `weight_hh`, `bias_ih`, `bias_hh`.
struct LstmCell {
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
    hidden: usize,
}

impl LstmCell {
    fn load(vb: VarBuilder, input: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            w_ih: vb.get((4 * hidden, input), "weight_ih")?,
            w_hh: vb.get((4 * hidden, hidden), "weight_hh")?,
            b_ih: vb.get((4 * hidden,), "bias_ih")?,
            b_hh: vb.get((4 * hidden,), "bias_hh")?,
            hidden,
        })
    }

    fn step(&self, input: &Tensor, state: &LSTMState) -> Result<LSTMState> {
        let gates = input
            .matmul(&self.w_ih.t()?)?
            .broadcast_add(&self.b_ih)?
            .add(&state.h.matmul(&self.w_hh.t()?)?.broadcast_add(&self.b_hh)?)?;
        let chunks = gates.chunk(4, 1)?;
        let input_gate = sigmoid(&chunks[0])?;
        let forget_gate = sigmoid(&chunks[1])?;
        let cell_gate = chunks[2].tanh()?;
        let output_gate = sigmoid(&chunks[3])?;
        let cell = forget_gate
            .broadcast_mul(&state.c)?
            .add(&input_gate.broadcast_mul(&cell_gate)?)?;
        let hidden = output_gate.broadcast_mul(&cell.tanh()?)?;
        Ok(LSTMState::new(hidden, cell))
    }

    fn zero_state(&self, batch: usize, device: &Device) -> Result<LSTMState> {
        let zeros = Tensor::zeros((batch, self.hidden), DType::F32, device)?;
        Ok(LSTMState::new(zeros.clone(), zeros))
    }
}

struct Attention {
    query: Linear,
    memory: Linear,
    v: Linear,
    location_conv: Conv1d,
    location_dense: Linear,
}

impl Attention {
    fn load(vb: VarBuilder) -> Result<Self> {
        let query =
            candle_nn::linear_no_bias(ATTENTION_DIM, 128, vb.pp("query_layer.linear_layer"))?;
        let memory =
            candle_nn::linear_no_bias(ENCODER_DIM, 128, vb.pp("memory_layer.linear_layer"))?;
        let v = candle_nn::linear_no_bias(128, 1, vb.pp("v.linear_layer"))?;
        let location_weight = vb
            .pp("location_layer")
            .pp("location_conv")
            .pp("conv")
            .get((32, 2, 31), "weight")?;
        let location_conv = Conv1d::new(
            location_weight,
            None,
            Conv1dConfig {
                padding: 15,
                ..Default::default()
            },
        );
        let location_dense = candle_nn::linear_no_bias(
            32,
            128,
            vb.pp("location_layer.location_dense.linear_layer"),
        )?;
        Ok(Self {
            query,
            memory,
            v,
            location_conv,
            location_dense,
        })
    }

    fn forward(
        &self,
        attention_hidden: &Tensor,
        memory: &Tensor,
        processed_memory: &Tensor,
        weights_cat: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let processed_query = self.query.forward(&attention_hidden.unsqueeze(1)?)?;
        let location = self.location_conv.forward(weights_cat)?.transpose(1, 2)?;
        let location = self.location_dense.forward(&location)?;
        let energies = processed_query
            .broadcast_add(&location)?
            .broadcast_add(processed_memory)?
            .tanh()?;
        let energies = self.v.forward(&energies)?.squeeze(2)?;
        let weights = softmax(&energies, 1)?;
        let context = weights.unsqueeze(1)?.matmul(memory)?.squeeze(1)?;
        Ok((context, weights))
    }
}

struct Prenet {
    layers: [Linear; 2],
}

impl Prenet {
    fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            layers: [
                candle_nn::linear_no_bias(128, PRENET_DIM, vb.pp("layers.0.linear_layer"))?,
                candle_nn::linear_no_bias(PRENET_DIM, PRENET_DIM, vb.pp("layers.1.linear_layer"))?,
            ],
        })
    }

    fn forward(&self, x: &Tensor, rng: &mut Rng) -> Result<Tensor> {
        let x = dropout(&self.layers[0].forward(x)?.relu()?, PRENET_DROPOUT, rng)?;
        dropout(&self.layers[1].forward(&x)?.relu()?, PRENET_DROPOUT, rng)
    }
}

struct Decoder {
    prenet: Prenet,
    attention_rnn: LstmCell,
    attention: Attention,
    decoder_rnn: LstmCell,
    linear_projection: Linear,
    gate_layer: Linear,
    device: Device,
}

impl Decoder {
    fn load(vb: VarBuilder, device: &Device) -> Result<Self> {
        let prenet = Prenet::load(vb.pp("prenet"))?;
        let attention_rnn = LstmCell::load(vb.pp("attention_rnn"), 768, ATTENTION_DIM)?;
        let attention = Attention::load(vb.pp("attention_layer"))?;
        let decoder_rnn = LstmCell::load(vb.pp("decoder_rnn"), 1536, DECODER_DIM)?;
        let linear_projection =
            candle_nn::linear(1536, MEL_CHANNELS, vb.pp("linear_projection.linear_layer"))?;
        let gate_layer = candle_nn::linear(1536, 1, vb.pp("gate_layer.linear_layer"))?;
        Ok(Self {
            prenet,
            attention_rnn,
            attention,
            decoder_rnn,
            linear_projection,
            gate_layer,
            device: device.clone(),
        })
    }

    fn forward(
        &self,
        memory: &Tensor,
        max_steps: usize,
        rng: &mut Rng,
    ) -> Result<(Tensor, usize, bool)> {
        let batch = memory.dim(0)?;
        let frames = memory.dim(1)?;
        let processed_memory = self.attention.memory.forward(memory)?;
        let mut attention_state = self.attention_rnn.zero_state(batch, &self.device)?;
        let mut decoder_state = self.decoder_rnn.zero_state(batch, &self.device)?;
        let mut attention_weights = Tensor::zeros((batch, frames), DType::F32, &self.device)?;
        let mut attention_weights_cum = Tensor::zeros((batch, frames), DType::F32, &self.device)?;
        let mut attention_context = Tensor::zeros((batch, ENCODER_DIM), DType::F32, &self.device)?;
        let mut decoder_input = Tensor::zeros((batch, MEL_CHANNELS), DType::F32, &self.device)?;
        let mut mel_outputs = Vec::new();
        let mut mel_lengths = 0usize;
        let mut exhausted_budget = true;

        for _ in 0..max_steps {
            let prenet = self.prenet.forward(&decoder_input, rng)?;
            let cell_input = Tensor::cat(&[&prenet, &attention_context], 1)?;
            attention_state = self.attention_rnn.step(&cell_input, &attention_state)?;
            let weights_cat = Tensor::cat(
                &[
                    &attention_weights.unsqueeze(1)?,
                    &attention_weights_cum.unsqueeze(1)?,
                ],
                1,
            )?;
            let (context, weights) = self.attention.forward(
                &attention_state.h,
                memory,
                &processed_memory,
                &weights_cat,
            )?;
            attention_context = context;
            attention_weights = weights;
            attention_weights_cum = attention_weights_cum.add(&attention_weights)?;

            let decoder_input_rnn = Tensor::cat(&[&attention_state.h, &attention_context], 1)?;
            decoder_state = self.decoder_rnn.step(&decoder_input_rnn, &decoder_state)?;
            let projection_input = Tensor::cat(&[&decoder_state.h, &attention_context], 1)?;
            let mel = self.linear_projection.forward(&projection_input)?;
            let gate = sigmoid(&self.gate_layer.forward(&projection_input)?)?;
            let gate_value = gate.flatten_all()?.to_vec1::<f32>()?;
            // Das TorchScript-Paket nennt `not_finished = gate <= threshold` und
            // stoppt bei `sum(not_finished) == 0`, also sobald das Gate über dem
            // Schwellwert liegt. Das ist invertiert zum üblichen Tacotron2-Stopp;
            // wir portieren es bewusst 1:1.
            let finished = gate_value.iter().all(|value| *value > GATE_THRESHOLD);
            if !finished {
                mel_lengths += 1;
            }
            mel_outputs.push(mel.clone());
            decoder_input = mel;
            if finished {
                exhausted_budget = false;
                break;
            }
        }

        let mel = Tensor::stack(&mel_outputs, 1)?.transpose(1, 2)?;
        Ok((mel, mel_lengths, exhausted_budget))
    }
}

struct Postnet {
    convolutions: [ConvNorm; 5],
}

impl Postnet {
    fn load(vb: VarBuilder) -> Result<Self> {
        let channels = [MEL_CHANNELS, 512, 512, 512, 512];
        let out_channels = [512, 512, 512, 512, MEL_CHANNELS];
        let convolutions = [
            ConvNorm::load(vb.pp("convolutions.0"), channels[0], out_channels[0], 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.1"), channels[1], out_channels[1], 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.2"), channels[2], out_channels[2], 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.3"), channels[3], out_channels[3], 5, 2)?,
            ConvNorm::load(vb.pp("convolutions.4"), channels[4], out_channels[4], 5, 2)?,
        ];
        Ok(Self { convolutions })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for (index, convolution) in self.convolutions.iter().enumerate() {
            x = convolution.forward(&x)?;
            if index + 1 < self.convolutions.len() {
                x = x.tanh()?;
            }
        }
        Ok(x)
    }
}

/// Akustik-Ausgabe des `mykyta_v2`-Pfads.
pub(crate) struct Tacotron2Output {
    pub mel: Tensor,
    pub mel_lengths: usize,
    /// `true`, wenn das Gate bis zum `MAX_DECODER_STEPS`-Limit nicht geschlossen hat.
    pub hit_cap: bool,
}

/// Das vollständige Tacotron2-Modell.
pub(crate) struct Tacotron2 {
    embedding: Tensor,
    encoder: Encoder,
    decoder: Decoder,
    postnet: Postnet,
    device: Device,
    dropout_seed: u64,
}

impl Tacotron2 {
    pub(crate) fn load(vb: VarBuilder, device: &Device, symbol_count: usize) -> Result<Self> {
        let embedding = vb
            .get((symbol_count, ENCODER_DIM), "embedding.weight")?
            .contiguous()?;
        let encoder = Encoder::load(vb.pp("encoder"))?;
        let decoder = Decoder::load(vb.pp("decoder"), device)?;
        let postnet = Postnet::load(vb.pp("postnet"))?;
        let dropout_seed = DEFAULT_DROPOUT_SEED;
        Ok(Self {
            embedding,
            encoder,
            decoder,
            postnet,
            device: device.clone(),
            dropout_seed,
        })
    }

    pub(crate) fn forward(&self, ids: &[u32]) -> Result<Tacotron2Output> {
        if ids.len() > MAX_POSITIONS {
            candle_core::bail!("Sequenz zu lang: {} Symbole > {MAX_POSITIONS}", ids.len());
        }
        let input = Tensor::from_slice(ids, ids.len(), &self.device)?;
        let embedded = self
            .embedding
            .embedding(&input)?
            .unsqueeze(0)?
            .transpose(1, 2)?;
        let memory = self.encoder.forward(&embedded)?;
        let max_steps = (ids.len().saturating_mul(25) / 4).clamp(50, MAX_DECODER_STEPS);
        let mut rng = Rng::new(self.dropout_seed);
        let (mel, mel_lengths, exhausted_budget) =
            self.decoder.forward(&memory, max_steps, &mut rng)?;
        // Das kleinere Budget (`ids.len() * 25 / 4`) ist der normale Stopppunkt
        // des Ports; nur das harte 1000-Frame-Limit ist ein Fehler.
        let hit_cap = exhausted_budget && max_steps == MAX_DECODER_STEPS;
        let mel = mel.add(&self.postnet.forward(&mel)?)?;
        Ok(Tacotron2Output {
            mel,
            mel_lengths,
            hit_cap,
        })
    }
}
