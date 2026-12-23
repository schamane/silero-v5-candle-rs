//! Browser bridge for the Ukrainian `v5_cis_base_nostress`, `v4_ua` and
//! `mykyta_v2` exports.
//!
//! License: CC BY-NC-SA 4.0; see `../LICENSE` and `../NOTICE`.
//!
//! The model is loaded from byte buffers and synthesizes one chunk per call, so a
//! worker can yield between chunks and stop without tearing down the model.

use std::collections::HashSet;

use serde_json::Value;
use silero_v5_candle::{Silero, split_chunks};
use wasm_bindgen::prelude::*;

/// Muss zur `MYKYTA_CHUNK_LIMIT` im Hauptcrate passen (100 Codepoints).
const MYKYTA_CHUNK_LIMIT: usize = 100;

/// Modellfamilie für die Sprachbarkeitsprüfung in `prepare`.
enum ModelFamily {
    V5,
    V4,
    Mykyta,
}

/// Ob ukrainische Eingabetextnormalisierung (R-TTS-43) für eine Stimme gilt.
enum UkrainianInput {
    All,
    Prefix(String),
    None,
}

impl UkrainianInput {
    fn matches(&self, voice: &str) -> bool {
        match self {
            Self::All => true,
            Self::Prefix(lang) => voice.split('_').next() == Some(lang.as_str()),
            Self::None => false,
        }
    }
}

/// Zeichen, die nach dem Textfrontend mindestens ein sprechbares Zeichen
/// hinterlassen. Wird aus `config.json` abgeleitet, damit `prepare` dieselben
/// leeren Chunks verwirft wie die native Pipeline.
struct Speakable {
    chars: HashSet<char>,
    ukrainian: UkrainianInput,
}

impl Speakable {
    fn from_config(family: ModelFamily, config_json: &str) -> Result<Self, JsValue> {
        let value: Value = serde_json::from_str(config_json)
            .map_err(|error| JsValue::from_str(&format!("config.json: {error}")))?;
        let mut chars = HashSet::new();
        let ukrainian = match family {
            ModelFamily::V4 | ModelFamily::Mykyta => UkrainianInput::All,
            ModelFamily::V5 => {
                let russian = value.get("bert").is_some_and(|v| !v.is_null())
                    || value.get("tokenizer").is_some_and(|v| !v.is_null());
                if russian {
                    UkrainianInput::None
                } else if let Some(lang) = value
                    .get("accentor")
                    .and_then(|accentor| accentor.get("lang"))
                    .and_then(Value::as_str)
                {
                    UkrainianInput::Prefix(lang.to_owned())
                } else {
                    UkrainianInput::Prefix("ukr".to_owned())
                }
            }
        };
        match family {
            ModelFamily::V5 => {
                let symbols = config_str(&value, "symbols")?;
                for ch in symbols.chars() {
                    if matches!(ch, '_' | '~' | '|') || !ch.is_alphabetic() {
                        continue;
                    }
                    chars.extend(ch.to_lowercase());
                }
            }
            ModelFamily::V4 => {
                let source = config_str(&value, "source_symbols")?;
                let transliteration = value
                    .get("transliteration")
                    .and_then(Value::as_object)
                    .ok_or_else(|| JsValue::from_str("config.json: transliteration fehlt"))?;
                for ch in source.chars().skip(3) {
                    for lower in ch.to_lowercase() {
                        let mapped = transliteration
                            .get(&lower.to_string())
                            .and_then(Value::as_str)
                            .and_then(|target| target.chars().next())
                            .unwrap_or(lower);
                        if matches!(mapped, 'a'..='z' | '1'..='9' | '-') {
                            chars.insert(lower);
                        }
                    }
                }
            }
            ModelFamily::Mykyta => {
                let symbols = config_str(&value, "symbols")?;
                for ch in symbols.chars().skip(2) {
                    if !ch.is_alphabetic() {
                        continue;
                    }
                    chars.extend(ch.to_lowercase());
                }
            }
        }
        Ok(Self { chars, ukrainian })
    }

    /// Prüft, ob der Text nach der ukrainischen Normalisierung von
    /// lateinischem `i`/`I` zu `і`/`І` (R-TTS-43) sprechbar ist.
    fn has_speakable_for(&self, text: &str, ukrainian: bool) -> bool {
        text.chars().any(|ch| {
            let ch = if ukrainian {
                match ch {
                    'i' | 'I' => 'і',
                    other => other,
                }
            } else {
                ch
            };
            ch.to_lowercase().any(|lower| self.chars.contains(&lower))
        })
    }

    fn normalizes_ukrainian(&self, voice: &str) -> bool {
        self.ukrainian.matches(voice)
    }
}

fn config_str<'a>(value: &'a Value, key: &str) -> Result<&'a str, JsValue> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| JsValue::from_str(&format!("config.json: {key} fehlt")))
}

#[wasm_bindgen]
pub struct UkSilero {
    model: Silero,
    chunks: Vec<String>,
    chunk_index: usize,
    voice: String,
    chunk_limit: Option<usize>,
    speakable: Speakable,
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
        let speakable = Speakable::from_config(ModelFamily::V5, &config_json)?;
        let model =
            Silero::load_uk_from_parts(&config_json, acoustic, &istft_window, &accentor, &ngrams)
                .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model, speakable))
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
        let speakable = Speakable::from_config(ModelFamily::V5, &config_json)?;
        let model =
            Silero::load_uk_from_parts(&config_json, acoustic, &istft_window, &accentor, &ngrams)
                .map_err(|error| JsValue::from_str(&error.to_string()))?
                .with_ukrainian_dictionary(&dictionary)
                .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model, speakable))
    }

    /// Loads a dedicated `v4_ua` export from `config.json` and
    /// `acoustic.safetensors`.
    #[wasm_bindgen(js_name = loadV4)]
    pub fn load_v4(config_json: String, acoustic: Vec<u8>) -> Result<UkSilero, JsValue> {
        let speakable = Speakable::from_config(ModelFamily::V4, &config_json)?;
        let model = Silero::load_v4_ua_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model, speakable))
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
        let speakable = Speakable::from_config(ModelFamily::V4, &config_json)?;
        let model = Silero::load_v4_ua_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_dictionary(&dictionary)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model, speakable))
    }

    /// Loads a `v4_ua` export with the Ukrainian `stress_dict.tsv` and the
    /// n-gram accentor (`accentor.safetensors`, `ngrams.txt`), which stresses
    /// words missing from the dictionary. Explicit `+` marks and the dictionary
    /// take precedence.
    #[wasm_bindgen(js_name = loadV4WithDictionaryAndAccentor)]
    pub fn load_v4_with_dictionary_and_accentor(
        config_json: String,
        acoustic: Vec<u8>,
        accentor: Vec<u8>,
        ngrams: String,
        dictionary: String,
    ) -> Result<UkSilero, JsValue> {
        let speakable = Speakable::from_config(ModelFamily::V4, &config_json)?;
        let model = Silero::load_v4_ua_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_dictionary(&dictionary)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_accentor(&accentor, &ngrams)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model(model, speakable))
    }

    /// Loads a dedicated `mykyta_v2` export from `config.json` and
    /// `acoustic.safetensors`.
    #[wasm_bindgen(js_name = loadV2)]
    pub fn load_v2(config_json: String, acoustic: Vec<u8>) -> Result<UkSilero, JsValue> {
        let speakable = Speakable::from_config(ModelFamily::Mykyta, &config_json)?;
        let model = Silero::load_mykyta_v2_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model_with_limit(
            model,
            Some(MYKYTA_CHUNK_LIMIT),
            speakable,
        ))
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
        let speakable = Speakable::from_config(ModelFamily::Mykyta, &config_json)?;
        let model = Silero::load_mykyta_v2_from_parts(&config_json, acoustic)
            .map_err(|error| JsValue::from_str(&error.to_string()))?
            .with_ukrainian_dictionary(&dictionary)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Self::from_model_with_limit(
            model,
            Some(MYKYTA_CHUNK_LIMIT),
            speakable,
        ))
    }

    fn from_model(model: Silero, speakable: Speakable) -> Self {
        Self::from_model_with_limit(model, None, speakable)
    }

    fn from_model_with_limit(
        model: Silero,
        chunk_limit: Option<usize>,
        speakable: Speakable,
    ) -> Self {
        Self {
            model,
            chunks: Vec::new(),
            chunk_index: 0,
            voice: String::new(),
            chunk_limit,
            speakable,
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
        let ukrainian = self.speakable.normalizes_ukrainian(voice);
        let mut chunks = split_chunks(text, effective_limit(limit, self.chunk_limit));
        chunks.retain(|chunk| self.speakable.has_speakable_for(chunk, ukrainian));
        self.chunks = chunks;
        self.chunk_index = 0;
        Ok(self.chunks.len())
    }

    /// Synthesizes the next chunk. `None` means the text is finished.
    #[wasm_bindgen]
    pub fn next_chunk(&mut self) -> Result<Option<Vec<f32>>, JsValue> {
        if self.chunk_index >= self.chunks.len() {
            return Ok(None);
        }
        let index = self.chunk_index;
        self.chunk_index += 1;
        let samples = self
            .model
            .synthesize(&self.chunks[index], &self.voice)
            .map_err(|error| JsValue::from_str(&error.to_string()))?;
        Ok(Some(samples))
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
    use super::{MYKYTA_CHUNK_LIMIT, ModelFamily, Speakable, effective_limit};

    #[test]
    fn mykyta_limit_caps_caller_limits() {
        assert_eq!(effective_limit(400, Some(MYKYTA_CHUNK_LIMIT)), 100);
        assert_eq!(effective_limit(50, Some(MYKYTA_CHUNK_LIMIT)), 50);
        assert_eq!(effective_limit(0, Some(MYKYTA_CHUNK_LIMIT)), 3);
        assert_eq!(effective_limit(400, None), 400);
    }

    #[test]
    fn latin_i_only_chunk_is_kept_for_ukrainian_voices() {
        let v5 = Speakable::from_config(
            ModelFamily::V5,
            r#"{"symbols":"|!,.абві ","accentor":{"lang":"ukr"}}"#,
        )
        .expect("v5 config");
        assert!(!v5.has_speakable_for("I.", false));
        assert!(v5.normalizes_ukrainian("ukr_roman"));
        assert!(!v5.normalizes_ukrainian("ru_igor"));
        assert!(v5.has_speakable_for("I.", v5.normalizes_ukrainian("ukr_roman")));
        assert!(v5.has_speakable_for("i!", v5.normalizes_ukrainian("ukr_roman")));
        assert!(!v5.has_speakable_for("I.", v5.normalizes_ukrainian("ru_igor")));

        let plain = Speakable::from_config(ModelFamily::V5, r#"{"symbols":"|!,.абві "}"#)
            .expect("v5 config ohne Akzentor");
        assert!(plain.normalizes_ukrainian("ukr_test"));
        assert!(!plain.normalizes_ukrainian("aze_test"));

        let russian =
            Speakable::from_config(ModelFamily::V5, r#"{"symbols":"|!,.абві ","bert":{}}"#)
                .expect("v5 ru config");
        assert!(!russian.normalizes_ukrainian("ukr_test"));

        let v4 = Speakable::from_config(
            ModelFamily::V4,
            r#"{"source_symbols":"_~|абі!","symbols":"_~|ab1! ","transliteration":{"а":"a","б":"b","і":"i"}}"#,
        )
        .expect("v4 config");
        assert!(v4.normalizes_ukrainian("mykyta"));
        assert!(v4.has_speakable_for("I.", true));
    }

    #[test]
    fn speakable_uses_the_model_alphabet() {
        let v5 = Speakable::from_config(ModelFamily::V5, r#"{"symbols":"|!'+,.абв — "}"#)
            .expect("v5 config");
        assert!(v5.has_speakable_for("Привіт", false));
        assert!(v5.has_speakable_for("а!", false));
        assert!(!v5.has_speakable_for("... — 123", false));
        assert!(!v5.has_speakable_for("hello", false));

        let v4 = Speakable::from_config(
            ModelFamily::V4,
            r#"{"source_symbols":"_~|абй! ","symbols":"_~|ab2! ","transliteration":{"а":"a","б":"b","й":"2"}}"#,
        )
        .expect("v4 config");
        assert!(v4.has_speakable_for("аб", false));
        assert!(v4.has_speakable_for("й", false));
        assert!(!v4.has_speakable_for("1", false));
        assert!(!v4.has_speakable_for("...", false));
        assert!(!v4.has_speakable_for("hello", false));

        let mykyta = Speakable::from_config(ModelFamily::Mykyta, r#"{"symbols":"_~абв.!?"}"#)
            .expect("mykyta config");
        assert!(mykyta.has_speakable_for("Абв", false));
        assert!(!mykyta.has_speakable_for("...!?", false));
        assert!(!mykyta.has_speakable_for("hello", false));
    }
}
