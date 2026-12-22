//! Browser bridge for the Ukrainian `v5_cis_base_nostress`, `v4_ua` and
//! `mykyta_v2` exports.
//!
//! License: CC BY-NC-SA 4.0; see `../LICENSE` and `../NOTICE`.
//!
//! The model is loaded from byte buffers and synthesizes one chunk per call, so a
//! worker can yield between chunks and stop without tearing down the model.

use silero_v5_candle::{Error, Silero, split_chunks};
use wasm_bindgen::prelude::*;

/// Muss zur `MYKYTA_CHUNK_LIMIT` im Hauptcrate passen (100 Codepoints).
const MYKYTA_CHUNK_LIMIT: usize = 100;

#[wasm_bindgen]
pub struct UkSilero {
    model: Silero,
    chunks: Vec<String>,
    chunk_index: usize,
    voice: String,
    chunk_limit: Option<usize>,
}

#[wasm_bindgen]
impl UkSilero {
    /// Loads a Ukrainian export from the exported files.
    ///
    /// For `v5_cis_base_nostress`, pass config, acoustic, ISTFT window, accentor
    /// and ngrams. For `v4_ua` and `mykyta_v2`, use [`UkSilero::load_v4`] or
    /// [`UkSilero::load_v2`] instead.
    #[wasm_bindgen(constructor)]
    pub fn new(
        config_json: String,
        acoustic: Vec<u8>,
        istft_window: Vec<u8>,
        accentor: Vec<u8>,
        ngrams: String,
    ) -> Result<UkSilero, JsValue> {
        let model =
            Silero::load_uk_from_parts(&config_json, acoustic, &istft_window, &accentor, &ngrams)
                .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model))
    }

    /// Loads a `v5_cis_base_nostress` export and attaches the Ukrainian
    /// `stress_dict.tsv` from a UTF-8 string.
    #[wasm_bindgen(js_name = loadUkWithDictionary)]
    pub fn load_uk_with_dictionary(
        config_json: String,
        acoustic: Vec<u8>,
        istft_window: Vec<u8>,
        accentor: Vec<u8>,
        ngrams: String,
        dictionary: String,
    ) -> Result<UkSilero, JsValue> {
        let model = Silero::load_uk_from_parts(
            &config_json,
            acoustic,
            &istft_window,
            &accentor,
            &ngrams,
        )
        .map_err(|error| JsValue::from_str(&error.to_string()))?
        .with_ukrainian_dictionary(&dictionary)
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model))
    }

    /// Loads a dedicated `v4_ua` export from `config.json` and
    /// `acoustic.safetensors`.
    #[wasm_bindgen(js_name = loadV4)]
    pub fn load_v4(config_json: String, acoustic: Vec<u8>) -> Result<UkSilero, JsValue> {
        let model = Silero::load_v4_ua_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model))
    }

    /// Loads a `v4_ua` export and attaches the optional Ukrainian
    /// `stress_dict.tsv` from a UTF-8 string. Use [`UkSilero::load_v4`] when
    /// the caller supplies explicit `+` marks instead.
    #[wasm_bindgen(js_name = loadV4WithDictionary)]
    pub fn load_v4_with_dictionary(
        config_json: String,
        acoustic: Vec<u8>,
        dictionary: String,
    ) -> Result<UkSilero, JsValue> {
        let model = Silero::load_v4_ua_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_dictionary(&dictionary)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model))
    }

    /// Loads a dedicated `mykyta_v2` export from `config.json` and
    /// `acoustic.safetensors`.
    #[wasm_bindgen(js_name = loadV2)]
    pub fn load_v2(config_json: String, acoustic: Vec<u8>) -> Result<UkSilero, JsValue> {
        let model = Silero::load_mykyta_v2_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model_with_limit(model, Some(MYKYTA_CHUNK_LIMIT)))
    }

    /// Loads a `mykyta_v2` export and attaches the optional Ukrainian
    /// `stress_dict.tsv` from a UTF-8 string. Use [`UkSilero::load_v2`] when
    /// the caller supplies explicit `+` marks instead.
    #[wasm_bindgen(js_name = loadV2WithDictionary)]
    pub fn load_v2_with_dictionary(
        config_json: String,
        acoustic: Vec<u8>,
        dictionary: String,
    ) -> Result<UkSilero, JsValue> {
        let model = Silero::load_mykyta_v2_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_dictionary(&dictionary)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model_with_limit(model, Some(MYKYTA_CHUNK_LIMIT)))
    }

    fn from_model(model: Silero) -> Self {
        Self::from_model_with_limit(model, None)
    }

    fn from_model_with_limit(model: Silero, chunk_limit: Option<usize>) -> Self {
        Self {
            model,
            chunks: Vec::new(),
            chunk_index: 0,
            voice: String::new(),
            chunk_limit,
        }
    }

    /// Output sample rate; the player creates one AudioBuffer per chunk.
    #[wasm_bindgen]
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate()
    }

    /// Whether the model's accentor applies to `voice`.
    #[wasm_bindgen(js_name = hasAccentorFor)]
    #[must_use]
    pub fn has_accentor_for(&self, voice: &str) -> bool {
        self.model.has_accentor_for(voice)
    }

    /// Speaker names from `config.json` as a JSON array string.
    #[wasm_bindgen]
    pub fn voices(&self) -> Result<String, JsValue> {
        serde_json::to_string(self.model.voices())
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Returns Ukrainian input warnings for `text` and `voice` as a JSON array
    /// of strings. Empty for Russian or unknown voices.
    #[wasm_bindgen]
    pub fn warnings(&self, text: &str, voice: &str) -> Result<String, JsValue> {
        serde_json::to_string(&self.model.input_warnings(text, voice))
            .map_err(|error| JsValue::from_str(&error.to_string()))
    }

    /// Splits `text` and resets the chunk cursor. Returns the number of chunks.
    #[wasm_bindgen]
    pub fn prepare(&mut self, text: &str, voice: &str, limit: usize) -> Result<usize, JsValue> {
        if !self.model.has_voice(voice) {
            return Err(JsValue::from_str(&format!("unknown voice {voice:?}")));
        }
        if self.model.has_accentor() && !self.model.has_accentor_for(voice) {
            return Err(JsValue::from_str(&format!(
                "voice {voice:?} has no matching accentor"
            )));
        }
        self.voice = voice.to_string();
        self.chunks = split_chunks(text, effective_limit(limit, self.chunk_limit));
        self.chunk_index = 0;
        Ok(self.chunks.len())
    }

    /// Synthesizes the next chunk with speakable text. `None` means the text is finished.
    #[wasm_bindgen]
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>, JsValue> {
        while self.chunk_index < self.chunks.len() {
            let index = self.chunk_index;
            self.chunk_index += 1;
            match self.model.synthesize(&self.chunks[index], &self.voice) {
                Ok(samples) => return Ok(Some(samples)),
                Err(Error::Input(message)) if message == "text is empty" => continue,
                Err(error) => return Err(JsValue::from_str(&error.to_string())),
            }
        }
        Ok(None)
    }
}

fn effective_limit(limit: usize, cap: Option<usize>) -> usize {
    match cap {
        Some(cap) => limit.min(cap),
        None => limit,
    }
    .max(3)
}

#[cfg(test)]
mod tests {
    use super::{MYKYTA_CHUNK_LIMIT, effective_limit};

    #[test]
    fn mykyta_limit_caps_caller_limits() {
        assert_eq!(effective_limit(400, Some(MYKYTA_CHUNK_LIMIT)), 100);
        assert_eq!(effective_limit(50, Some(MYKYTA_CHUNK_LIMIT)), 50);
        assert_eq!(effective_limit(0, Some(MYKYTA_CHUNK_LIMIT)), 3);
        assert_eq!(effective_limit(400, None), 400);
    }
}
