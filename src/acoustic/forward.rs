//! `JitMultiForward` (Encoder, LengthRegulator, HourGlass, `lin`) und die
//! Dauer-/Pitch-Nachbearbeitung aus `MultiTTSModel.forward`.

use candle_core::{Device, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Linear, Module, VarBuilder};

use super::hourglass::HourGlass;
use super::predictors::Predictors;
use super::transformer::{ForwardTransformer, embedding, speaker_vector};
use crate::config::{Architecture, Config, MAX_POSITIONS};
use crate::text::type_ids::type_ids_for_tokens;

pub(crate) struct Tacotron {
    embedding: Tensor,
    speaker_embedding: Tensor,
    encoder: ForwardTransformer,
    pitch_proj: Conv1d,
    decoder: HourGlass,
    lin: Linear,
    device: Device,
}

impl Tacotron {
    pub(crate) fn load(
        vb: VarBuilder,
        device: &Device,
        symbol_count: usize,
        speaker_count: usize,
        mel_bins: usize,
    ) -> Result<Self> {
        let embedding = super::transformer::embedding_table(vb.pp("embedding"), symbol_count, 128)?;
        let speaker_embedding =
            super::transformer::embedding_table(vb.pp("speaker_embedding"), speaker_count, 128)?;
        let encoder = ForwardTransformer::load(vb.pp("encoder"), 128, 512, 2, 4, 1e-5)?;
        let pitch_proj = candle_nn::conv1d(
            1,
            128,
            3,
            Conv1dConfig {
                padding: 1,
                ..Default::default()
            },
            vb.pp("pitch_proj"),
        )?;
        let decoder = HourGlass::load(vb.pp("decoder"))?;
        let lin = candle_nn::linear(128, mel_bins, vb.pp("lin"))?;
        Ok(Self {
            embedding,
            speaker_embedding,
            encoder,
            pitch_proj,
            decoder,
            lin,
            device: device.clone(),
        })
    }

    pub(crate) fn encoder_output(&self, ids: &[u32]) -> Result<Tensor> {
        let embedded = embedding(&self.embedding, ids, &self.device)?.unsqueeze(0)?;
        self.encoder.forward(&embedded)
    }

    fn speaker(&self, speaker_id: u32) -> Result<Tensor> {
        speaker_vector(&self.speaker_embedding, speaker_id, 128, &self.device)
    }

    pub(crate) fn forward(
        &self,
        ids: &[u32],
        speaker_id: u32,
        pitch: &Tensor,
        dur: &[u32],
    ) -> Result<TacotronOutput> {
        let encoder = self.encoder_output(ids)?;
        let cond = encoder.broadcast_add(&self.speaker(speaker_id)?)?;
        let pitch = self.pitch_proj.forward(pitch)?.transpose(1, 2)?;
        let cond = cond.add(&pitch)?;
        let expanded = length_regulate(&cond, dur)?;
        let decoder = self.decoder.forward(&expanded)?;
        let mel = self.lin.forward(&decoder)?.transpose(1, 2)?;
        Ok(TacotronOutput {
            encoder,
            cond,
            expanded,
            decoder,
            mel,
        })
    }
}

pub(crate) struct TacotronOutput {
    pub encoder: Tensor,
    pub cond: Tensor,
    pub expanded: Tensor,
    pub decoder: Tensor,
    pub mel: Tensor,
}

pub(crate) fn length_regulate(x: &Tensor, dur: &[u32]) -> Result<Tensor> {
    let total = dur
        .iter()
        .try_fold(0usize, |total, count| total.checked_add(*count as usize));
    let Some(total) = total else {
        candle_core::bail!("LengthRegulator: Dauer-Summe läuft über");
    };
    let mut indices = Vec::with_capacity(total);
    for (index, count) in dur.iter().enumerate() {
        for _ in 0..*count {
            indices.push(index as u32);
        }
    }
    let indices = Tensor::from_vec(indices, total, x.device())?;
    x.index_select(&indices, 1)
}

/// `exp(pred) - 1`, negativ auf 0, `round`, `/ durs_rate`, `round`. v5 wendet
/// danach die vier festen Rande-Korrekturen an; v4_ua übernimmt die gerundeten
/// Dauern unverändert. `torch.round` rundet Halbwerte gerade.
pub(crate) fn postprocess_durations(
    raw: &Tensor,
    durs_rate: f32,
    architecture: Architecture,
) -> Result<Vec<u32>> {
    let rows = raw.to_vec2::<f32>()?;
    let values = &rows[0];
    let mut dur: Vec<f32> = values
        .iter()
        .map(|value| ((value.exp() - 1.0).max(0.0)).round_ties_even())
        .map(|value| (value / durs_rate).round_ties_even())
        .collect();
    let len = dur.len();
    if len < 3 {
        candle_core::bail!("Sequenz zu kurz für die Dauer-Korrekturen: {len} < 3 Symbole");
    }
    if architecture == Architecture::V5 {
        if dur[0] > 5.0 {
            dur[0] = 5.0;
        }
        if dur[len - 1] > 7.0 {
            dur[len - 1] = 7.0;
        }
        dur[len - 2] = 13.0;
        if dur[len - 3] > 13.0 {
            dur[len - 3] = 13.0;
        }
    }
    Ok(dur.into_iter().map(|value| value as u32).collect())
}

/// Bei Koeffizient 1.0 bleibt von `update_pitch_coef` nur die Nullung kleiner
/// Werte; die Satzzeichen-Nullung des Originals ist toter Code.
///
/// Werte mit `|x| < 0.001` werden zu `0.0`. Alle anderen bleiben unverändert, auch `NaN`,
/// weil der Vergleich dafür falsch ist.
///
/// # Errors
///
/// Gibt einen Fehler zurück, wenn ein Tensor-Operator fehlschlägt.
pub(crate) fn update_pitch(pitch: &Tensor) -> Result<Tensor> {
    let small = pitch.abs()?.lt(0.001f32)?;
    small.where_cond(&pitch.zeros_like()?, pitch)
}

pub(crate) struct Acoustic {
    tacotron: Tacotron,
    pub predictors: Predictors,
    architecture: Architecture,
    symbol_chars: Vec<char>,
}

#[cfg_attr(
    not(feature = "test-util"),
    expect(
        unreachable_pub,
        dead_code,
        reason = "nur mit `test-util` am Crate-Root sichtbar und gelesen"
    )
)]
pub struct AcousticOutput {
    pub dur: Vec<u32>,
    pub dur_raw: Tensor,
    pub pitch_raw: Tensor,
    pub pitch: Tensor,
    pub encoder: Tensor,
    pub cond: Tensor,
    pub expanded: Tensor,
    pub decoder: Tensor,
    pub mel: Tensor,
}

impl Acoustic {
    pub(crate) fn load(vb: VarBuilder, device: &Device, config: &Config) -> Result<Self> {
        let architecture = config.architecture();
        let tacotron = Tacotron::load(
            vb.pp("tacotron"),
            device,
            config.symbol_count(),
            config.speaker_count(),
            architecture.mel_bins(),
        )?;
        let predictors =
            Predictors::load(vb, device, config.symbol_count(), config.speaker_count())?;
        Ok(Self {
            tacotron,
            predictors,
            architecture,
            symbol_chars: config.symbol_chars(),
        })
    }

    pub(crate) fn forward(&self, ids: &[u32], speaker_id: u32) -> Result<AcousticOutput> {
        if ids.len() > MAX_POSITIONS {
            candle_core::bail!("Sequenz zu lang: {} Symbole > {MAX_POSITIONS}", ids.len());
        }
        let type_ids = if self.predictors.needs_type_ids() {
            let mut tokens = Vec::with_capacity(ids.len());
            for &id in ids {
                let Some(ch) = self.symbol_chars.get(id as usize).copied() else {
                    candle_core::bail!("unbekanntes Symbol {id} in der Sequenz");
                };
                tokens.push(ch);
            }
            Some(type_ids_for_tokens(&tokens))
        } else {
            None
        };
        let dur_raw = self
            .predictors
            .durations(ids, speaker_id, type_ids.as_deref())?;
        let dur = postprocess_durations(&dur_raw, 1.0, self.architecture)?;
        let frames = dur
            .iter()
            .fold(0usize, |total, count| total.saturating_add(*count as usize));
        if frames > MAX_POSITIONS {
            candle_core::bail!("Audio zu lang: {frames} Frames > {MAX_POSITIONS}");
        }
        let pitch_raw = self
            .predictors
            .pitch(ids, speaker_id, type_ids.as_deref())?;
        let pitch = update_pitch(&pitch_raw)?;
        let out = self.tacotron.forward(ids, speaker_id, &pitch, &dur)?;
        Ok(AcousticOutput {
            dur,
            dur_raw,
            pitch_raw,
            pitch,
            encoder: out.encoder,
            cond: out.cond,
            expanded: out.expanded,
            decoder: out.decoder,
            mel: out.mel,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use candle_core::DType;

    use super::*;
    use crate::config::{Architecture, Config};
    use crate::vocoder::hifigan::HifiGan;

    fn max_abs_diff(got: &Tensor, want: &Tensor) -> f32 {
        assert_eq!(got.dims(), want.dims(), "Shape weicht ab");
        got.sub(want)
            .and_then(|diff| diff.abs())
            .and_then(|diff| diff.max_all())
            .and_then(|max| max.to_scalar::<f32>())
            .expect("Differenz berechenbar")
    }

    fn skip_or_fail(reason: &str) {
        if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
            panic!("{reason}");
        }
        eprintln!("SKIP: {reason}");
    }

    #[test]
    fn three_tokens_are_postprocessed() {
        let raw = Tensor::from_vec(vec![7f32.ln(), 2f32.ln(), 30f32.ln()], (1, 3), &Device::Cpu)
            .expect("Tensor aus drei Werten");
        let dur = postprocess_durations(&raw, 1.0, Architecture::V5)
            .expect("Dauern werden nachbearbeitet");
        assert_eq!(
            dur,
            vec![5, 13, 7],
            "exp(raw) - 1 = [6, 1, 29] before the corrections"
        );
    }

    #[test]
    fn v4_durations_have_no_v5_corrections() {
        let raw = Tensor::from_vec(vec![7f32.ln(), 2f32.ln(), 30f32.ln()], (1, 3), &Device::Cpu)
            .expect("Tensor aus drei Werten");
        let dur = postprocess_durations(&raw, 1.0, Architecture::V4Ua)
            .expect("Dauern werden nachbearbeitet");
        assert_eq!(dur, vec![6, 1, 29], "v4 korrigiert die Ränder nicht");
    }

    #[test]
    fn v4_ua_acoustic_matches_python() {
        if cfg!(debug_assertions) {
            skip_or_fail("v4_ua-Golden braucht --release");
            return;
        }
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
        let config_path = dir.join("config.json");
        let weights = dir.join("acoustic.safetensors");
        let golden_path = dir.join("golden/uk-0.safetensors");
        if !config_path.is_file() || !weights.is_file() || !golden_path.is_file() {
            skip_or_fail("models/silero-v4-ua fehlt");
            return;
        }

        let config = Config::load(&config_path).expect("v4_ua config lädt");
        assert_eq!(config.architecture(), Architecture::V4Ua);
        assert_eq!(config.architecture().mel_bins(), 128);

        let vb = VarBuilder::from_buffered_safetensors(
            std::fs::read(&weights).expect("v4_ua-Gewichte lesbar"),
            DType::F32,
            &Device::Cpu,
        )
        .expect("v4_ua-Gewichte mappen");
        let vocoder = HifiGan::load(vb.clone().pp("vocoder")).expect("v4_ua vocoder lädt");
        let acoustic =
            Acoustic::load(vb, &Device::Cpu, &config).expect("v4_ua akustisches Modell lädt");

        let golden =
            candle_core::safetensors::load(&golden_path, &Device::Cpu).expect("Golden lädt");
        let ids = golden
            .get("sequence")
            .expect("sequence im Golden")
            .to_dtype(DType::U32)
            .expect("sequence als u32")
            .to_vec2::<u32>()
            .expect("sequence als 2-D")
            .remove(0);
        let out = acoustic.forward(&ids, 0).expect("v4_ua acoustic forward");

        let expected_dur: Vec<u32> = golden
            .get("dur")
            .expect("dur im Golden")
            .to_vec2::<f32>()
            .expect("dur als 2-D")
            .remove(0)
            .into_iter()
            .map(|value| value as u32)
            .collect();
        assert_eq!(out.dur, expected_dur, "v4_ua Dauern weichen ab");

        let pitch_diff = max_abs_diff(&out.pitch, golden.get("pitch").expect("pitch im Golden"));
        assert!(pitch_diff < 1e-3, "v4_ua pitch diff {pitch_diff} >= 1e-3");
        let mel_diff = max_abs_diff(&out.mel, golden.get("mel").expect("mel im Golden"));
        assert!(mel_diff < 5e-3, "v4_ua mel diff {mel_diff} >= 5e-3");

        let golden_mel = golden.get("mel").expect("mel im Golden");
        let golden_audio = golden.get("audio").expect("audio im Golden");
        let audio_from_golden_mel = vocoder
            .forward(golden_mel)
            .expect("v4_ua vocoder forward mit Golden-Mel")
            .squeeze(0)
            .expect("Audio ohne Batch-Dimension");
        let golden_audio_diff = max_abs_diff(&audio_from_golden_mel, golden_audio);
        eprintln!("v4_ua: mel_diff={mel_diff}, audio(golden mel) diff={golden_audio_diff}");
        assert!(
            golden_audio_diff < 5e-3,
            "v4_ua vocoder audio diff {golden_audio_diff} >= 5e-3"
        );

        let audio = vocoder
            .forward(&out.mel)
            .expect("v4_ua vocoder forward")
            .squeeze(0)
            .expect("Audio ohne Batch-Dimension");
        let audio_diff = max_abs_diff(&audio, golden_audio);
        // Der Acoustic-Mel-Diff (<=5e-3) wird vom HiFi-GAN auf ~7.3e-3 verstärkt.
        // Der Vocoder selbst liegt mit dem Golden-Mel bei 1.4e-5.
        assert!(audio_diff < 1e-2, "v4_ua audio diff {audio_diff} >= 1e-2");
    }
}
