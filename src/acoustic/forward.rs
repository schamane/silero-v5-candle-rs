//! `JitMultiForward` (Encoder, LengthRegulator, HourGlass, `lin`) und die
//! Dauer-/Pitch-Nachbearbeitung aus `MultiTTSModel.forward`.

use candle_core::{Device, Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Linear, Module, VarBuilder};

use super::hourglass::HourGlass;
use super::predictors::Predictors;
use super::transformer::{ForwardTransformer, embedding, speaker_vector};
use crate::config::{Architecture, Config, MAX_POSITIONS};
use crate::text::markup::MarkupConditions;
use crate::text::type_ids::{TYPE_COUNT, type_ids_for_tokens};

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
    device: Device,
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
            device: device.clone(),
        })
    }

    /// `true`, wenn beide Prädiktoren Fokus-Embeddings tragen (`v5_6_ru`).
    pub(crate) fn supports_focus(&self) -> bool {
        self.predictors.supports_focus()
    }

    pub(crate) fn forward(&self, ids: &[u32], speaker_id: u32) -> Result<AcousticOutput> {
        self.forward_inner(ids, speaker_id, None)
    }

    pub(crate) fn forward_marked(
        &self,
        ids: &[u32],
        speaker_id: u32,
        conditions: &MarkupConditions,
    ) -> Result<AcousticOutput> {
        self.forward_inner(ids, speaker_id, Some(conditions))
    }

    fn forward_inner(
        &self,
        ids: &[u32],
        speaker_id: u32,
        conditions: Option<&MarkupConditions>,
    ) -> Result<AcousticOutput> {
        if ids.len() > MAX_POSITIONS {
            candle_core::bail!("Sequenz zu lang: {} Symbole > {MAX_POSITIONS}", ids.len());
        }
        let Some(conditions) = conditions else {
            return self.forward_plain(ids, speaker_id);
        };
        self.forward_marked_inner(ids, speaker_id, conditions)
    }

    fn forward_plain(&self, ids: &[u32], speaker_id: u32) -> Result<AcousticOutput> {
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
            .durations(ids, speaker_id, type_ids.as_deref(), None)?;
        let dur = postprocess_durations(&dur_raw, 1.0, self.architecture)?;
        let frames = dur
            .iter()
            .fold(0usize, |total, count| total.saturating_add(*count as usize));
        if frames > MAX_POSITIONS {
            candle_core::bail!("Audio zu lang: {frames} Frames > {MAX_POSITIONS}");
        }
        let pitch_raw = self
            .predictors
            .pitch(ids, speaker_id, type_ids.as_deref(), None)?;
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

    fn forward_marked_inner(
        &self,
        ids: &[u32],
        speaker_id: u32,
        conditions: &MarkupConditions,
    ) -> Result<AcousticOutput> {
        if conditions.focus_ids.len() != ids.len()
            || conditions.base_type_ids.len() != ids.len()
            || conditions.type_ids.len() != ids.len()
        {
            candle_core::bail!(
                "Markup-Konditionierung passt nicht zur Sequenzlänge {}",
                ids.len()
            );
        }
        if !self.predictors.supports_focus() {
            candle_core::bail!("Fokus-Markup wird von diesem Modell nicht unterstützt");
        }
        let focus_ids = conditions.focus_ids.as_slice();
        let type_ids = conditions.type_ids.as_slice();
        let base_type_ids = conditions.base_type_ids.as_slice();
        let emph = type_ids.first().copied().unwrap_or(0) >= TYPE_COUNT;
        let sos_cap = if emph { 20 } else { 5 };
        let emph_pitch = self.predictors.pitch_supports_emphasis();
        let options = DurationOptions {
            architecture: self.architecture,
            sos_cap,
            emph,
        };

        let (dur_raw, dur, pitch_raw, pitch) = if conditions.spans.len() > 1 {
            let len = ids.len();
            let zero_focus = vec![0u32; len];
            let full_pitch_tensor =
                self.predictors
                    .pitch(ids, speaker_id, Some(base_type_ids), Some(&zero_focus))?;
            let mut full_pitch = tensor_values(&full_pitch_tensor)?;
            let full_durs_logits = self.predictors.durations(
                ids,
                speaker_id,
                Some(base_type_ids),
                Some(&zero_focus),
            )?;
            let mut full_durs: Vec<f32> = tensor_values(&full_durs_logits)?
                .into_iter()
                .map(|value| value.exp() - 1.0)
                .collect();

            for (span_index, &(a, b)) in conditions.spans.iter().enumerate() {
                if a >= b || !focus_ids[a..b].iter().any(|&value| value > 0) {
                    continue;
                }
                let base_tid = conditions
                    .sentence_types
                    .get(span_index)
                    .copied()
                    .unwrap_or(0);
                let emph_span = conditions
                    .emphasis_spans
                    .get(span_index)
                    .copied()
                    .unwrap_or(false);
                let tid = base_tid + if emph_span { TYPE_COUNT } else { 0 };
                let tid_pitch = if emph_span && emph_pitch {
                    tid
                } else {
                    base_tid
                };

                let mut short_seq = Vec::with_capacity(b - a + 2);
                short_seq.push(ids[0]);
                short_seq.extend_from_slice(&ids[a..b]);
                short_seq.push(ids[len - 1]);
                let mut short_focus = Vec::with_capacity(b - a + 2);
                short_focus.push(focus_ids[a]);
                short_focus.extend_from_slice(&focus_ids[a..b]);
                short_focus.push(0);
                let short_type = vec![tid_pitch; short_seq.len()];
                let short_pitch = tensor_values(&self.predictors.pitch(
                    &short_seq,
                    speaker_id,
                    Some(&short_type),
                    Some(&short_focus),
                )?)?;
                if full_pitch.len() < b || short_pitch.len() < b - a + 2 {
                    candle_core::bail!("Pitch-Fenster für Span {span_index} zu kurz");
                }
                for (offset, value) in short_pitch[1..short_pitch.len() - 1].iter().enumerate() {
                    full_pitch[a + offset] = *value;
                }

                let lo = if span_index > 0 {
                    conditions.spans[span_index - 1].0
                } else {
                    a
                };
                let hi = if span_index + 1 < conditions.spans.len() {
                    conditions.spans[span_index + 1].1
                } else {
                    b
                };
                let end_k = if span_index + 1 < conditions.spans.len() {
                    conditions.spans[span_index + 1].0
                } else {
                    b
                };
                let mut focus_k = vec![0u32; len];
                focus_k[a..b].copy_from_slice(&focus_ids[a..b]);
                let mut type_k = base_type_ids.to_vec();
                if a < end_k {
                    type_k[a..end_k].fill(tid);
                }
                let mut win_seq = Vec::with_capacity(hi - lo + 2);
                win_seq.push(ids[0]);
                win_seq.extend_from_slice(&ids[lo..hi]);
                win_seq.push(ids[len - 1]);
                let mut win_focus = Vec::with_capacity(hi - lo + 2);
                win_focus.push(focus_k[lo]);
                win_focus.extend_from_slice(&focus_k[lo..hi]);
                win_focus.push(0);
                let mut win_type = Vec::with_capacity(hi - lo + 2);
                win_type.push(type_k[lo]);
                win_type.extend_from_slice(&type_k[lo..hi]);
                win_type.push(type_k[hi - 1]);
                let win_durs = tensor_values(&self.predictors.durations(
                    &win_seq,
                    speaker_id,
                    Some(&win_type),
                    Some(&win_focus),
                )?)?;
                let a0 = if emph_span { a + 1 } else { a };
                if a0 < b {
                    let start = a0 - lo + 1;
                    let count = b - a0;
                    if start + count > win_durs.len() || a0 + count > full_durs.len() {
                        candle_core::bail!("Dauer-Fenster für Span {span_index} zu kurz");
                    }
                    for offset in 0..count {
                        full_durs[a0 + offset] = win_durs[start + offset].exp() - 1.0;
                    }
                }
            }
            for value in &mut full_durs {
                if *value < 0.0 {
                    *value = 0.0;
                }
            }
            let dur_raw = Tensor::from_vec(full_durs, (1, len), &self.device)?;
            let dur = durations_from_exp(&dur_raw, options)?;
            let pitch = Tensor::from_vec(full_pitch, (1, 1, len), &self.device)?;
            (dur_raw, dur, pitch.clone(), pitch)
        } else {
            let dur_raw =
                self.predictors
                    .durations(ids, speaker_id, Some(type_ids), Some(focus_ids))?;
            let dur = durations_from_logits(&dur_raw, options)?;
            if conditions.has_emphasis && !emph_pitch {
                let pitch_raw =
                    self.predictors
                        .pitch(ids, speaker_id, Some(base_type_ids), Some(focus_ids))?;
                (dur_raw, dur, pitch_raw.clone(), pitch_raw)
            } else {
                let pitch_raw =
                    self.predictors
                        .pitch(ids, speaker_id, Some(type_ids), Some(focus_ids))?;
                let pitch = update_pitch(&pitch_raw)?;
                (dur_raw, dur, pitch_raw, pitch)
            }
        };
        let frames = dur
            .iter()
            .fold(0usize, |total, count| total.saturating_add(*count as usize));
        if frames > MAX_POSITIONS {
            candle_core::bail!("Audio zu lang: {frames} Frames > {MAX_POSITIONS}");
        }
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

struct DurationOptions {
    architecture: Architecture,
    sos_cap: u32,
    emph: bool,
}

fn tensor_values(tensor: &Tensor) -> Result<Vec<f32>> {
    tensor.flatten_all()?.to_vec1::<f32>()
}

fn durations_from_logits(raw: &Tensor, options: DurationOptions) -> Result<Vec<u32>> {
    let dur = tensor_values(raw)?
        .into_iter()
        .map(|value| ((value.exp() - 1.0).max(0.0)).round_ties_even())
        .collect();
    finalize_durations(dur, options)
}

fn durations_from_exp(raw: &Tensor, options: DurationOptions) -> Result<Vec<u32>> {
    let dur = tensor_values(raw)?
        .into_iter()
        .map(|value| value.max(0.0).round_ties_even())
        .collect();
    finalize_durations(dur, options)
}

fn finalize_durations(mut dur: Vec<f32>, options: DurationOptions) -> Result<Vec<u32>> {
    let len = dur.len();
    if len < 3 {
        candle_core::bail!("Sequenz zu kurz für die Dauer-Korrekturen: {len} < 3 Symbole");
    }
    if options.architecture == Architecture::V5 {
        if dur[0] > options.sos_cap as f32 {
            dur[0] = options.sos_cap as f32;
        }
        if options.emph {
            let limit = 5usize.min(len - 1);
            for value in &mut dur[1..limit] {
                if *value < 5.0 {
                    *value = 5.0;
                }
            }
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
