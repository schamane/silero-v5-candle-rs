//! `JitDurPredictor` und `JitOldPitchPredictor` (nur der genutzte Teil).

use candle_core::{Device, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

use super::transformer::{ForwardTransformer, embedding, speaker_vector};

pub(crate) struct SeriesPredictor {
    embedding: Tensor,
    speaker: Tensor,
    type_embedding: Option<Tensor>,
    /// Volle Fokus-Tabelle `[N, 64]`; ohne Markup wird Zeile 0 addiert.
    focus_embedding: Option<Tensor>,
    transformer: ForwardTransformer,
    lin: Linear,
    device: Device,
}

fn optional_embedding(vb: &VarBuilder, name: &str) -> Result<Option<Tensor>> {
    if !vb.contains_tensor(name) {
        return Ok(None);
    }
    let table = vb.get_unchecked(name)?;
    let dims = table.dims();
    if dims.len() != 2 || dims[0] == 0 || dims[1] != 64 {
        candle_core::bail!("{name}: Form {dims:?} statt [N, 64]");
    }
    Ok(Some(table))
}

impl SeriesPredictor {
    pub(crate) fn load(
        vb: VarBuilder,
        device: &Device,
        symbol_count: usize,
        speaker_count: usize,
    ) -> Result<Self> {
        let embedding = super::transformer::embedding_table(vb.pp("embedding"), symbol_count, 64)?;
        let speaker =
            super::transformer::embedding_table(vb.pp("speaker_embedding"), speaker_count, 64)?;
        let transformer = ForwardTransformer::load(vb.pp("transformer"), 64, 64, 2, 4, 1e-5)?;
        let lin = candle_nn::linear(64, 1, vb.pp("lin"))?;
        let type_embedding = optional_embedding(&vb, "type_embedding.weight")?;
        let focus_embedding = optional_embedding(&vb, "focus_embedding.weight")?;
        Ok(Self {
            embedding,
            speaker,
            type_embedding,
            focus_embedding,
            transformer,
            lin,
            device: device.clone(),
        })
    }

    pub(crate) fn has_type_embedding(&self) -> bool {
        self.type_embedding.is_some()
    }

    pub(crate) fn has_focus_embedding(&self) -> bool {
        self.focus_embedding.is_some()
    }

    /// Zeilenzahl der Typ-Tabelle (`None` ohne Typ-Embedding).
    pub(crate) fn type_rows(&self) -> Option<usize> {
        self.type_embedding.as_ref().map(|table| table.dims()[0])
    }

    /// `text` sind die Symbol-IDs; Rückgabe `[1, T, 1]`.
    pub(crate) fn forward(
        &self,
        ids: &[u32],
        speaker_id: u32,
        type_ids: Option<&[u32]>,
        focus_ids: Option<&[u32]>,
    ) -> Result<Tensor> {
        let embedded = embedding(&self.embedding, ids, &self.device)?;
        let embedded = embedded.unsqueeze(0)?;
        let speaker = speaker_vector(&self.speaker, speaker_id, 64, &self.device)?;
        let mut x = embedded.broadcast_add(&speaker)?;
        if let (Some(table), Some(type_ids)) = (&self.type_embedding, type_ids) {
            if type_ids.len() != ids.len() {
                candle_core::bail!("type_ids: Länge {} statt {}", type_ids.len(), ids.len());
            }
            let rows = table.dims()[0];
            if let Some(&value) = type_ids.iter().find(|&&value| value as usize >= rows) {
                candle_core::bail!("type_id {value} außerhalb der Tabelle mit {rows} Zeilen");
            }
            let types = embedding(table, type_ids, &self.device)?.unsqueeze(0)?;
            x = x.broadcast_add(&types)?;
        }
        if let Some(table) = &self.focus_embedding {
            let focus = match focus_ids {
                Some(focus_ids) => {
                    if focus_ids.len() != ids.len() {
                        candle_core::bail!(
                            "focus_ids: Länge {} statt {}",
                            focus_ids.len(),
                            ids.len()
                        );
                    }
                    let rows = table.dims()[0];
                    if let Some(&value) = focus_ids.iter().find(|&&value| value as usize >= rows) {
                        candle_core::bail!(
                            "focus_id {value} außerhalb der Tabelle mit {rows} Zeilen"
                        );
                    }
                    embedding(table, focus_ids, &self.device)?.unsqueeze(0)?
                }
                None => table.narrow(0, 0, 1)?.unsqueeze(0)?,
            };
            x = x.broadcast_add(&focus)?;
        }
        let x = self.transformer.forward(&x)?;
        self.lin.forward(&x)
    }
}

pub(crate) struct Predictors {
    pub duration: SeriesPredictor,
    pub pitch: SeriesPredictor,
}

impl Predictors {
    pub(crate) fn load(
        vb: VarBuilder,
        device: &Device,
        symbol_count: usize,
        speaker_count: usize,
    ) -> Result<Self> {
        let duration = SeriesPredictor::load(
            vb.pp("dur_predictor.dur_pred"),
            device,
            symbol_count,
            speaker_count,
        )?;
        let pitch = SeriesPredictor::load(
            vb.pp("pitch_predictor.pitch_pred"),
            device,
            symbol_count,
            speaker_count,
        )?;
        Ok(Self { duration, pitch })
    }

    /// `true`, wenn ein Prädiktor Typ-Embeddings trägt (`v5_6_ru`).
    pub(crate) fn needs_type_ids(&self) -> bool {
        self.duration.has_type_embedding() || self.pitch.has_type_embedding()
    }

    /// `true`, wenn beide Prädiktoren Fokus-Embeddings tragen (`v5_6_ru`).
    pub(crate) fn supports_focus(&self) -> bool {
        self.duration.has_focus_embedding() && self.pitch.has_focus_embedding()
    }

    /// `true`, wenn der Pitch-Prädiktor die Emphase-Typen (12 Zeilen) kennt.
    pub(crate) fn pitch_supports_emphasis(&self) -> bool {
        self.pitch
            .type_rows()
            .is_some_and(|rows| rows >= (2 * crate::text::type_ids::TYPE_COUNT) as usize)
    }

    /// `[1, T]` rohe Log-Dauern.
    pub(crate) fn durations(
        &self,
        ids: &[u32],
        speaker_id: u32,
        type_ids: Option<&[u32]>,
        focus_ids: Option<&[u32]>,
    ) -> Result<Tensor> {
        self.duration
            .forward(ids, speaker_id, type_ids, focus_ids)?
            .squeeze(2)
    }

    /// `[1, 1, T]` rohe Pitch-Werte (transponiert wie `JitOldPitchPredictor`).
    pub(crate) fn pitch(
        &self,
        ids: &[u32],
        speaker_id: u32,
        type_ids: Option<&[u32]>,
        focus_ids: Option<&[u32]>,
    ) -> Result<Tensor> {
        self.pitch
            .forward(ids, speaker_id, type_ids, focus_ids)?
            .transpose(1, 2)
    }
}
