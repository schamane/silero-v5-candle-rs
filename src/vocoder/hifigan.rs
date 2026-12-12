//! v4_ua HiFi-GAN/PQMF vocoder (48 kHz path only).
//!
//! Portiert `JitGenerator._forward_u` aus dem ukrainischen `v4_ua`-Paket:
//! `conv_pre.1`, vier Upsample-Stufen mit SnakeBeta, je drei ResBlock2-Kerne,
//! `activation_post`, `conv_post_u` und die 4-bandige PQMF-Synthese. Die
//! 8/24-kHz-Zweige und der `num_kernels`-Fusionscode werden nicht gebraucht.

use candle_core::{Result, Tensor};
use candle_nn::ops::leaky_relu;
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Module, VarBuilder};

const NUM_KERNELS: usize = 3;
const LRELU_SLOPE: f64 = 0.1;
const SNAKE_EPS: f64 = 1e-9;

/// `SnakeBeta` mit `alpha_logscale=True`.
struct SnakeBeta {
    alpha: Tensor,
    /// `1 / (beta + SNAKE_EPS)`, einmal beim Laden berechnet.
    inv_beta: Tensor,
}

impl SnakeBeta {
    fn load(vb: VarBuilder, channels: usize, path: &str) -> Result<Self> {
        let vb = vb.pp(path);
        let alpha = vb
            .get((channels,), "alpha")?
            .exp()?
            .reshape((1, channels, 1))?;
        let inv_beta = vb
            .get((channels,), "beta")?
            .exp()?
            .affine(1.0, SNAKE_EPS)?
            .recip()?
            .reshape((1, channels, 1))?;
        Ok(Self { alpha, inv_beta })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let sin = x.broadcast_mul(&self.alpha)?.sin()?.sqr()?;
        x.broadcast_add(&sin.broadcast_mul(&self.inv_beta)?)
    }
}

/// `ResBlock2`: LeakyReLU, Conv, Rest, LeakyReLU, Conv, Rest.
struct ResBlock {
    convs: [Conv1d; 2],
}

impl ResBlock {
    fn load(vb: VarBuilder, channels: usize, kernel: usize) -> Result<Self> {
        let config0 = Conv1dConfig {
            padding: (kernel - 1) / 2,
            ..Default::default()
        };
        // Die zweite Conv nutzt dilation 3 und das dreifache receptive Padding.
        let config1 = Conv1dConfig {
            padding: 3 * (kernel - 1) / 2,
            dilation: 3,
            ..Default::default()
        };
        let convs = [
            candle_nn::conv1d(channels, channels, kernel, config0, vb.pp("convs.0"))?,
            candle_nn::conv1d(channels, channels, kernel, config1, vb.pp("convs.1"))?,
        ];
        Ok(Self { convs })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x0 = x.add(&self.convs[0].forward(&leaky_relu(x, LRELU_SLOPE)?)?)?;
        let x1 = x0.add(&self.convs[1].forward(&leaky_relu(&x0, LRELU_SLOPE)?)?)?;
        Ok(x1)
    }
}

/// Transponierte Faltung mit auf null gesetztem Padding; der Rand wird danach
/// per `narrow` abgeschnitten. Candles CPU-Backend nimmt den schnellen
/// col2im/GEMM-Pfad nur bei `padding == 0 && output_padding == 0`.
struct Upsample {
    conv: ConvTranspose1d,
    left_trim: usize,
    right_trim: usize,
}

impl Upsample {
    fn load(
        vb: VarBuilder,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
    ) -> Result<Self> {
        debug_assert!(
            padding >= output_padding,
            "padding {padding} < output_padding {output_padding}"
        );
        let conv = candle_nn::conv_transpose1d(
            in_channels,
            out_channels,
            kernel,
            ConvTranspose1dConfig {
                stride,
                ..Default::default()
            },
            vb,
        )?;
        Ok(Self {
            conv,
            left_trim: padding,
            right_trim: padding - output_padding,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let out = self.conv.forward(x)?;
        let raw = out.dims3()?.2;
        let trim = self.left_trim + self.right_trim;
        let Some(len) = raw.checked_sub(trim) else {
            candle_core::bail!("conv_transpose1d: Ausgabe {raw} zu kurz für Schnitt {trim}");
        };
        out.narrow(2, self.left_trim, len)
    }
}

/// Eine Upsample-Stufe: SnakeBeta, ConvTranspose und drei ResBlock2-Kerne.
struct Stage {
    upsample: Upsample,
    activation: SnakeBeta,
    resblocks: [ResBlock; NUM_KERNELS],
}

/// 4-bandige PQMF-Synthese aus `vocoder/hifigan/pqmf.py`.
struct Pqmf {
    g: Conv1d,
    updown: Tensor,
}

impl Pqmf {
    fn load(vb: VarBuilder) -> Result<Self> {
        let config = Conv1dConfig {
            padding: 31,
            ..Default::default()
        };
        let g = Conv1d::new(vb.get((1, 4, 63), "pqmf_layer.G")?, None, config);
        let updown = vb
            .get((4, 4, 4), "pqmf_layer.updown_filter")?
            .affine(4.0, 0.0)?;
        Ok(Self { g, updown })
    }

    fn synthesis(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.conv_transpose1d(&self.updown, 0, 0, 4, 1, 1)?;
        let x = self.g.forward(&x)?;
        gate_peak(x)
    }
}

/// Tanht die PQMF-Ausgabe nur, wenn ihr Peak 1 übersteigt.
///
/// Upstream tanht nur, wenn der Peak des ganzen Chunks 1 übersteigt. Der Peak
/// hängt damit von den Chunk-Grenzen ab; das ist bewusst portiert. `to_scalar`
/// synchronisiert Metal, der Vocoder läuft aber ohnehin unter der Metal-Sperre.
fn gate_peak(x: Tensor) -> Result<Tensor> {
    let peak = x.abs()?.max_all()?.to_scalar::<f32>()?;
    if peak > 1.0 { x.tanh() } else { Ok(x) }
}

/// Der 48-kHz-Pfad des v4-Vocoders. Die Ausgabe ist `[batch, samples]`.
pub(crate) struct HifiGan {
    conv_pre: Conv1d,
    stages: Vec<Stage>,
    conv_post: Conv1d,
    activation_post: SnakeBeta,
    pqmf: Pqmf,
}

impl HifiGan {
    pub(crate) fn load(vb: VarBuilder) -> Result<Self> {
        let conv_pre = candle_nn::conv1d(
            128,
            128,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_pre.1"),
        )?;

        // (in, out, kernel, stride, padding, output_padding)
        let ups_specs = [
            (128, 64, 6, 3, 2, 1),
            (64, 32, 10, 5, 3, 1),
            (32, 16, 10, 5, 3, 1),
            (16, 16, 4, 2, 1, 0),
        ];
        let mut stages = Vec::with_capacity(ups_specs.len());
        for (index, (in_channels, out_channels, kernel, stride, padding, output_padding)) in
            ups_specs.into_iter().enumerate()
        {
            let activation =
                SnakeBeta::load(vb.clone(), in_channels, &format!("activation_ups.{index}"))?;
            let upsample = Upsample::load(
                vb.pp(format!("ups_u.{index}")),
                in_channels,
                out_channels,
                kernel,
                stride,
                padding,
                output_padding,
            )?;
            let base = index * NUM_KERNELS;
            let resblocks = [
                ResBlock::load(vb.pp(format!("resblocks_u.{base}")), out_channels, 3)?,
                ResBlock::load(vb.pp(format!("resblocks_u.{}", base + 1)), out_channels, 7)?,
                ResBlock::load(vb.pp(format!("resblocks_u.{}", base + 2)), out_channels, 11)?,
            ];
            stages.push(Stage {
                upsample,
                activation,
                resblocks,
            });
        }

        let conv_post = candle_nn::conv1d(
            16,
            4,
            7,
            Conv1dConfig {
                padding: 3,
                ..Default::default()
            },
            vb.pp("conv_post_u"),
        )?;
        let activation_post = SnakeBeta::load(vb.clone(), 16, "activation_post")?;
        let pqmf = Pqmf::load(vb)?;

        Ok(Self {
            conv_pre,
            stages,
            conv_post,
            activation_post,
            pqmf,
        })
    }

    pub(crate) fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mut x = self.conv_pre.forward(mel)?;
        for stage in &self.stages {
            x = stage.activation.forward(&x)?;
            x = stage.upsample.forward(&x)?;
            let mut sum = stage.resblocks[0].forward(&x)?;
            for resblock in &stage.resblocks[1..] {
                sum = sum.add(&resblock.forward(&x)?)?;
            }
            x = sum.affine(1.0 / NUM_KERNELS as f64, 0.0)?;
        }
        x = self.activation_post.forward(&x)?;
        x = self.conv_post.forward(&x)?;
        self.pqmf.synthesis(&x)?.squeeze(1)
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device};

    use super::*;

    /// Werte eines 1-D-Tensors für Vergleiche.
    fn values(tensor: &Tensor) -> Vec<f32> {
        tensor.to_vec1::<f32>().expect("1-D-Werte")
    }

    #[test]
    fn gate_peak_tanht_above_one() {
        let input = Tensor::new(&[-2.0f32, 0.5, 1.0], &Device::Cpu).expect("Eingabe");
        let output = values(&gate_peak(input).expect("Gate"));
        assert!(
            output.iter().all(|value| value.abs() <= 1.0),
            "Werte nach tanh: {output:?}"
        );
        assert_ne!(
            output[0], -2.0,
            "tanh muss den ersten Wert ändern: {output:?}"
        );
    }

    #[test]
    fn gate_peak_keeps_values_at_one() {
        let expected = [0.5f32, -0.25, 1.0];
        let input = Tensor::new(&expected, &Device::Cpu).expect("Eingabe");
        let output = values(&gate_peak(input).expect("Gate"));
        assert_eq!(
            output, expected,
            "Peak 1.0 ist nicht größer als 1.0 und darf nicht getanht werden"
        );
    }

    #[test]
    fn upsample_length_matches_torch_formula() {
        let (in_channels, out_channels, kernel, stride, padding, output_padding) =
            (2, 3, 6, 3, 2, 1);
        let weight = Tensor::zeros(
            (in_channels, out_channels, kernel),
            DType::F32,
            &Device::Cpu,
        )
        .expect("Gewicht");
        let conv = ConvTranspose1d::new(
            weight,
            None,
            ConvTranspose1dConfig {
                stride,
                ..Default::default()
            },
        );
        let upsample = Upsample {
            conv,
            left_trim: padding,
            right_trim: padding - output_padding,
        };
        let input = Tensor::zeros((1, in_channels, 7), DType::F32, &Device::Cpu).expect("Eingabe");
        let output = upsample.forward(&input).expect("Upsample");
        let expected = (7 - 1) * stride + kernel - 2 * padding + output_padding;
        assert_eq!(output.dims3().expect("3-D").2, expected);
    }
}
