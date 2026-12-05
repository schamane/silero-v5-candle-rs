//! Browser bridge for the Ukrainian `v5_cis_base_nostress` export.
//!
//! License: CC BY-NC-SA 4.0; see `../LICENSE` and `../NOTICE`.
//!
//! The model is loaded from byte buffers and synthesizes one chunk per call, so a
//! worker can yield between chunks and stop without tearing down the model.

use silero_v5_candle::{Silero, split_chunks};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct UkSilero {
    model: Silero,
    chunks: Vec<String>,
    chunk_index: usize,
    voice: String,
}

#[wasm_bindgen]
impl UkSilero {
    /// Loads the Ukrainian CIS base model from the exported files.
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
        Ok(Self {
            model,
            chunks: Vec::new(),
            chunk_index: 0,
            voice: String::new(),
        })
    }

    /// Output sample rate; the player creates one AudioBuffer per chunk.
    #[wasm_bindgen]
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate()
    }

    /// Splits `text` and resets the chunk cursor. Returns the number of chunks.
    #[wasm_bindgen]
    pub fn prepare(&mut self, text: &str, voice: &str, limit: usize) -> Result<usize, JsValue> {
        if !self.model.has_voice(voice) {
            return Err(JsValue::from_str(&format!("unknown voice {voice:?}")));
        }
        self.voice = voice.to_string();
        self.chunks = split_chunks(text, limit.max(3));
        self.chunk_index = 0;
        Ok(self.chunks.len())
    }

    /// Synthesizes the next chunk. `None` means the text is finished.
    #[wasm_bindgen]
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>, JsValue> {
        let index = self.chunk_index;
        if index >= self.chunks.len() {
            return Ok(None);
        }
        self.chunk_index += 1;
        let samples = self
            .model
            .synthesize(&self.chunks[index], &self.voice)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Some(samples))
    }
}
