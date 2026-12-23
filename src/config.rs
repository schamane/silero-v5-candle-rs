//! Konfiguration aus `config.json` plus die daraus abgeleiteten Tabellen.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::Deserialize;

use crate::error::io_at;
use crate::{Error, Result};

/// Obergrenze der Positional-Encoding-Tabellen; gilt für alle v5-Pakete.
pub(crate) const MAX_POSITIONS: usize = 5000;

/// ISTFT-Geometrie aller v5-Pakete (`n_fft`, `hop_length`, `win_length`).
const V5_N_FFT: usize = 2400;
const V5_HOP_LENGTH: usize = 600;
const V5_WIN_LENGTH: usize = 2400;

/// Modellfamilie eines Exports. v5 bleibt der Default für alle bestehenden Pakete.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Architecture {
    #[default]
    V5,
    V4Ua,
    MykytaV2,
}

/// Vokale im Symbolsatz von `mykyta_v2`.
const MYKYTA_VOWELS: &str = "аеёиоуюяєії";

impl Architecture {
    /// Mel-Bänder des akustischen Ausgangs.
    pub(crate) fn mel_bins(self) -> usize {
        match self {
            Self::V5 => 192,
            Self::V4Ua | Self::MykytaV2 => 128,
        }
    }

    /// Vocoder, wenn `config.json` kein Feld `vocoder` hat.
    fn default_vocoder(self) -> VocoderKind {
        match self {
            Self::V5 => VocoderKind::V5ConvNextIstft,
            Self::V4Ua => VocoderKind::HifiganPqmf,
            Self::MykytaV2 => VocoderKind::HifiganV2,
        }
    }

    /// `v4_ua` darf zusätzlich den größeren `mykyta_v2`-Vocoder tragen
    /// (Hybridpaket, R-TTS-46); sonst ist nur der eigene Vocoder gültig.
    fn supports_vocoder(self, vocoder: VocoderKind) -> bool {
        vocoder == self.default_vocoder()
            || (self == Self::V4Ua && vocoder == VocoderKind::HifiganV2)
    }

    /// Name für Fehlermeldungen und Tests.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::V5 => "v5",
            Self::V4Ua => "v4_ua",
            Self::MykytaV2 => "mykyta_v2",
        }
    }
}

/// Vocoder eines Exports, unabhängig vom akustischen Modell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VocoderKind {
    V5ConvNextIstft,
    HifiganPqmf,
    HifiganV2,
}

impl VocoderKind {
    /// Name in `config.json`.
    fn name(self) -> &'static str {
        match self {
            Self::V5ConvNextIstft => "v5_conv_next_istft",
            Self::HifiganPqmf => "hifigan_pqmf",
            Self::HifiganV2 => "hifigan_v2_48k",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [Self::V5ConvNextIstft, Self::HifiganPqmf, Self::HifiganV2]
            .into_iter()
            .find(|kind| kind.name() == name)
    }
}

/// Werte, die `scripts/export_silero.py` aus dem TorchScript-Paket liest.
///
/// Die Lookup-Tabellen entstehen in [`Config::load`]; ein direktes `serde`-Parsen
/// lässt sie leer.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub symbols: String,
    pub symbol_to_id: HashMap<String, u32>,
    pub speakers: HashMap<String, u32>,
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub max_positions: usize,
    /// v4_ua: Quellalphabet (Kyrillisch plus ASCII-Steuerzeichen). Fehlt bei v5.
    #[serde(default)]
    pub source_symbols: Option<String>,
    /// v4_ua: Abbildung Quellzeichen -> ASCII-Symbol. Fehlt bei v5.
    #[serde(default)]
    pub transliteration: HashMap<String, String>,
    /// Modellfamilie; fehlt in allen v5-Paketen und bleibt dort `V5`.
    #[serde(default)]
    pub architecture: Architecture,
    /// Vocoder-Ausgang; nur zur Validierung gegen [`Architecture::supports_vocoder`].
    #[serde(default)]
    vocoder: Option<String>,
    /// Mel-Bänder des akustischen Ausgangs; nur zur Validierung gegen
    /// [`Architecture::mel_bins`]. Fehlt das Feld, gilt die Architektur.
    #[serde(default)]
    mel_bins: Option<usize>,
    /// Anzahl der Zeilen in den Speaker-Embeddings. Fehlt im Feld, wird sie aus
    /// der größten Sprecher-ID abgeleitet; `v5_cis_ext` hat eine Lücke in den IDs.
    #[serde(default)]
    pub speaker_rows: Option<usize>,
    /// `v5_ru` und `v5_6_ru` haben Akzentor und Homograph-Löser; die Prädiktoren
    /// von `v5_6_ru` tragen zusätzlich Typ-/Fokus-Embeddings, die aus den Gewichten
    /// erkannt werden.
    #[serde(default)]
    bert: Option<BertConfig>,
    #[serde(default)]
    tokenizer: Option<TokenizerConfig>,
    /// Ukrainischer Akzentor (`v5_cis_base_nostress`).
    #[serde(default)]
    accentor: Option<AccentorConfig>,
    /// `v5_cis`: Alphabet der Sprachumschreibung (`alphabet`).
    #[serde(default)]
    alphabet: Option<String>,
    /// `v5_cis`: Umschreibungstabelle pro Sprachcode (`ext_alph`), nur Einzelzeichen.
    #[serde(default)]
    ext_alph: HashMap<String, HashMap<String, String>>,
    /// Aus `bert`, `tokenizer` und `accentor` abgeleitet; [`Config::load`] verschiebt
    /// die drei Felder hierher.
    #[serde(skip)]
    stress: StressConfig,
    /// Einzelzeichen-Schlüssel aus `symbol_to_id`, für `symbol_id` ohne Allokation.
    #[serde(skip)]
    char_ids: HashMap<char, u32>,
    /// Quellzeichen, die das v4_ua-Frontend behält (`source_symbols[3:]`).
    #[serde(skip)]
    source_allowed: HashSet<char>,
    /// Quellzeichen -> ASCII-Symbol; fehlende Einträge sind Identität.
    #[serde(skip)]
    source_map: HashMap<char, char>,
    /// Paketsymbole ohne `_`, `~`, `|` plus `^`, falls `symbol_to_id` es enthält.
    #[serde(skip)]
    allowed: HashSet<char>,
    /// Zeichen aus `alphabet`, für die `ext_alph`-Entscheidung.
    #[serde(skip)]
    alphabet_set: HashSet<char>,
    /// Aufbereitete `ext_alph`-Tabellen: Sprache -> Quellzeichen -> Zielstring.
    #[serde(skip)]
    ext_alph_tables: HashMap<String, HashMap<char, String>>,
    /// Zeilen der Symbol-Embeddings (`max(symbol_to_id) + 1`).
    #[serde(skip)]
    symbol_count: usize,
    /// Zeilen der Speaker-Embeddings.
    #[serde(skip)]
    speaker_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub hidden_dropout_prob: f64,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub initializer_range: f64,
    pub layer_norm_eps: f64,
    pub pad_token_id: usize,
    #[expect(
        dead_code,
        reason = "Pflichtfeld des config.json-Schemas, wird aber nicht gelesen"
    )]
    pub position_embedding_type: String,
    pub use_cache: bool,
    pub classifier_dropout: Option<f64>,
    pub model_type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TokenizerConfig {
    pub never_split: Vec<String>,
    #[expect(
        dead_code,
        reason = "Pflichtfeld des config.json-Schemas, wird aber nicht gelesen"
    )]
    pub unk_token_id: u32,
    pub sep_token_id: u32,
    pub pad_token_id: u32,
    pub cls_token_id: u32,
    pub homo_start_id: u32,
    pub homo_end_id: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AccentorConfig {
    /// Sprachcode des Akzentors; derzeit nur `ukr`.
    pub lang: String,
}

/// Betonungskonfiguration eines Pakets; [`Config::load`] lässt nur gültige Kombinationen zu.
#[derive(Debug, Clone, Default)]
#[expect(
    clippy::large_enum_variant,
    reason = "eine Konfiguration je Paket; Boxen spart hier nichts"
)]
pub(crate) enum StressConfig {
    /// `v5_ru`: BERT-Homograph-Löser plus russischer Akzentor.
    Ru {
        bert: BertConfig,
        tokenizer: TokenizerConfig,
    },
    /// `v5_cis_base_nostress`: ukrainischer Akzentor.
    Uk(AccentorConfig),
    /// `v5_cis_ext`: der Aufrufer setzt die Betonung selbst.
    #[default]
    None,
}

impl Config {
    /// Liest `config.json`, prüft es gegen die feste Architektur und baut die Lookup-Tabellen.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn die Datei nicht gelesen oder geparst werden kann,
    /// wenn Symbole oder Sprecher nicht genau einmal auf `0..COUNT` abgebildet sind
    /// oder wenn Abtastrate beziehungsweise `max_positions` nicht passen.
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(io_at(path))?;
        Self::from_json(&text, &path.display().to_string())
    }

    /// Wie [`Config::load`], aber aus einem bereits gelesenen JSON-String. `label`
    /// erscheint in Fehlermeldungen, damit WASM-Aufrufer keinen Dateipfad brauchen.
    ///
    /// # Errors
    ///
    /// Wie [`Config::load`].
    pub(crate) fn from_json(text: &str, label: &str) -> Result<Self> {
        let path = Path::new(label);
        let mut config: Self = serde_json::from_str(text).map_err(|e| Error::model(label, e))?;
        let (char_ids, symbol_count) = config.validate_symbols(path)?;
        config.validate_control_symbols(path, &char_ids)?;
        let speaker_count = config.validate_speakers(path)?;
        config.stress = config.take_stress(path, &char_ids)?;
        config.validate_architecture(path)?;
        config.validate_audio(path)?;
        config.build_source_tables(path, &char_ids)?;
        config.build_ext_tables(path, &char_ids)?;
        let has_caret = char_ids.contains_key(&'^');
        config.char_ids = char_ids;
        // Die v5_cis-Symboltabelle beginnt mit `|!'`; ein blindes `skip(3)` würde
        // `!` und `'` verschlucken. `_`, `~` und `|` bleiben Steuerzeichen.
        // mykyta_v2 nutzt `_~` als erste zwei Symbole und kein `|`; `^` gehört
        // dort nicht zum Alphabet und wird auch bei v5 nur behalten, wenn das
        // Modell ein Symbol dafür hat.
        config.allowed = match config.architecture {
            Architecture::MykytaV2 => config.symbols.chars().skip(2).collect(),
            Architecture::V5 | Architecture::V4Ua => {
                let mut allowed: HashSet<char> = config
                    .symbols
                    .chars()
                    .filter(|ch| !matches!(ch, '_' | '~' | '|'))
                    .collect();
                if has_caret {
                    allowed.insert('^');
                }
                allowed
            }
        };
        config.symbol_count = symbol_count;
        config.speaker_count = speaker_count;
        Ok(config)
    }

    /// Prüft, dass `symbols` und `symbol_to_id` zusammenpassen und die IDs `0..COUNT`
    /// genau einmal belegen. Liefert die Einzelzeichen-Tabelle und `COUNT`.
    fn validate_symbols(&self, path: &Path) -> Result<(HashMap<char, u32>, usize)> {
        if self.symbols.is_empty() {
            return Err(Error::model_msg(format!(
                "{}: keine Symbole",
                path.display()
            )));
        }
        let mut char_ids = HashMap::with_capacity(self.symbol_to_id.len());
        for (key, &id) in &self.symbol_to_id {
            let mut chars = key.chars();
            let (Some(ch), None) = (chars.next(), chars.next()) else {
                return Err(Error::model_msg(format!(
                    "{}: Symbolschlüssel {key:?} ist kein Einzelzeichen",
                    path.display()
                )));
            };
            char_ids.insert(ch, id);
        }
        if self.symbols.chars().any(|ch| !char_ids.contains_key(&ch)) {
            return Err(Error::model_msg(format!(
                "{}: Symbol ohne ID",
                path.display()
            )));
        }
        let symbol_count = id_bound(self.symbol_to_id.values().copied().max(), path, "Symbol")?;
        if symbol_count != self.symbol_to_id.len() {
            return Err(Error::model_msg(format!(
                "{}: {} Symbol-IDs, aber IDs bis {}",
                path.display(),
                self.symbol_to_id.len(),
                symbol_count.saturating_sub(1)
            )));
        }
        check_dense_ids(
            path,
            "Symbol",
            self.symbol_to_id.values().copied().collect(),
            symbol_count,
        )?;
        Ok((char_ids, symbol_count))
    }

    /// Prüft, dass die Steuerzeichen der Pipeline im Symbolalphabet vorhanden sind.
    ///
    /// Fehlen sie, scheitert sonst erst die erste Synthese mit einem
    /// `Error::Input` für `unbekanntes Symbol`, obwohl das Modellpaket defekt ist.
    fn validate_control_symbols(&self, path: &Path, char_ids: &HashMap<char, u32>) -> Result<()> {
        let required: &[char] = match self.architecture {
            Architecture::V5 | Architecture::V4Ua => &['|', '~'],
            Architecture::MykytaV2 => &['.', '~'],
        };
        for &ch in required {
            if !char_ids.contains_key(&ch) {
                return Err(Error::model_msg(format!(
                    "{}: Steuerzeichen {ch:?} fehlt im Symbolalphabet",
                    path.display()
                )));
            }
        }
        Ok(())
    }

    /// Prüft Sprecher-IDs auf Lücken-Deckung und Duplikate. Liefert die Zeilenzahl der
    /// Speaker-Embeddings.
    fn validate_speakers(&self, path: &Path) -> Result<usize> {
        if self.speakers.is_empty() {
            return Err(Error::model_msg(format!(
                "{}: keine Sprecher",
                path.display()
            )));
        }
        let speaker_max = id_bound(self.speakers.values().copied().max(), path, "Sprecher")?;
        let speaker_count = self.speaker_rows.unwrap_or(speaker_max);
        if speaker_count < speaker_max {
            return Err(Error::model_msg(format!(
                "{}: speaker_rows {speaker_count} deckt Sprecher-IDs bis {} nicht ab",
                path.display(),
                speaker_max.saturating_sub(1)
            )));
        }
        if speaker_count == 0 {
            return Err(Error::model_msg(format!(
                "{}: speaker_rows 0",
                path.display()
            )));
        }
        let mut seen = HashSet::with_capacity(self.speakers.len());
        if let Some(duplicate) = self.speakers.values().copied().find(|id| !seen.insert(*id)) {
            return Err(Error::model_msg(format!(
                "{}: doppelte Sprecher-ID {duplicate}",
                path.display()
            )));
        }
        Ok(speaker_count)
    }

    /// Verschiebt `bert`, `tokenizer` und `accentor` in eine gültige [`StressConfig`].
    fn take_stress(&mut self, path: &Path, char_ids: &HashMap<char, u32>) -> Result<StressConfig> {
        // v4_ua und mykyta_v2 haben keinen Akzentor und kein BERT; ein solcher
        // Block würde auf bereits vorbereitetem Text laufen.
        if matches!(
            self.architecture,
            Architecture::V4Ua | Architecture::MykytaV2
        ) && (self.bert.is_some() || self.tokenizer.is_some() || self.accentor.is_some())
        {
            return Err(Error::model_msg(format!(
                "{}: {} unterstützt keinen Akzentor, BERT oder Tokenizer",
                path.display(),
                self.architecture.name()
            )));
        }
        let russian = match (self.bert.take(), self.tokenizer.take()) {
            (Some(bert), Some(tokenizer)) => {
                validate_bert(path, &bert)?;
                Some((bert, tokenizer))
            }
            (None, None) => None,
            _ => {
                return Err(Error::model_msg(format!(
                    "{}: bert und tokenizer müssen gemeinsam vorhanden sein",
                    path.display()
                )));
            }
        };
        let Some(accentor) = self.accentor.take() else {
            if russian.is_some() && !char_ids.contains_key(&'+') {
                return Err(Error::model_msg(format!(
                    "{}: Akzentor braucht '+' im Symbolalphabet",
                    path.display()
                )));
            }
            return Ok(
                russian.map_or(StressConfig::None, |(bert, tokenizer)| StressConfig::Ru {
                    bert,
                    tokenizer,
                }),
            );
        };
        if accentor.lang != "ukr" {
            return Err(Error::model_msg(format!(
                "{}: Akzentor-Sprache {:?} statt \"ukr\"",
                path.display(),
                accentor.lang
            )));
        }
        if russian.is_some() {
            return Err(Error::model_msg(format!(
                "{}: russischer und ukrainischer Akzentor schließen sich aus",
                path.display()
            )));
        }
        if !char_ids.contains_key(&'+') {
            return Err(Error::model_msg(format!(
                "{}: Akzentor braucht '+' im Symbolalphabet",
                path.display()
            )));
        }
        Ok(StressConfig::Uk(accentor))
    }

    /// Vocoder des Pakets; ohne gültiges Feld gilt der Standard der Architektur.
    pub(crate) fn vocoder_kind(&self) -> VocoderKind {
        self.vocoder
            .as_deref()
            .and_then(VocoderKind::from_name)
            .unwrap_or_else(|| self.architecture.default_vocoder())
    }

    /// Prüft, dass die Mel-Breite und der Vocoder zur Modellfamilie passen.
    fn validate_architecture(&self, path: &Path) -> Result<()> {
        let expected_mel = self.architecture.mel_bins();
        if let Some(mel_bins) = self.mel_bins
            && mel_bins != expected_mel
        {
            return Err(Error::model_msg(format!(
                "{}: mel_bins {mel_bins} statt {expected_mel} für {:?}",
                path.display(),
                self.architecture
            )));
        }
        let expected_vocoder = self.architecture.default_vocoder().name();
        if let Some(vocoder) = self.vocoder.as_deref()
            && !VocoderKind::from_name(vocoder)
                .is_some_and(|kind| self.architecture.supports_vocoder(kind))
        {
            return Err(Error::model_msg(format!(
                "{}: Vocoder {vocoder:?} statt {expected_vocoder:?} für {:?}",
                path.display(),
                self.architecture
            )));
        }
        Ok(())
    }

    /// Baut für `v4_ua` das Quellalphabet und die Zeichenabbildung.
    ///
    /// `source_symbols` beginnt wie bei v5 mit den drei Steuerzeichen `_~|`;
    /// `source_symbols[3:]` ist das Alphabet des Textfrontends. Jedes Zeichen
    /// daraus muss auf ein Symbol aus `symbol_to_id` abbilden.
    fn build_source_tables(&mut self, path: &Path, char_ids: &HashMap<char, u32>) -> Result<()> {
        if self.architecture != Architecture::V4Ua {
            return Ok(());
        }
        let source = self.source_symbols.as_deref().ok_or_else(|| {
            Error::model_msg(format!(
                "{}: source_symbols fehlt für v4_ua",
                path.display()
            ))
        })?;
        if !source.starts_with("_~|") {
            return Err(Error::model_msg(format!(
                "{}: source_symbols muss mit \"_~|\" beginnen",
                path.display()
            )));
        }
        // R-TTS-34: ohne Transliteration bliebe reiner Text unmöglich.
        if self.transliteration.is_empty() {
            return Err(Error::model_msg(format!(
                "{}: transliteration fehlt für v4_ua",
                path.display()
            )));
        }
        let allowed: HashSet<char> = source.chars().skip(3).collect();
        let mut map = HashMap::with_capacity(self.transliteration.len());
        for (key, value) in &self.transliteration {
            let key = single_char(key).ok_or_else(|| {
                Error::model_msg(format!(
                    "{}: transliteration-Schlüssel {key:?} ist kein Einzelzeichen",
                    path.display()
                ))
            })?;
            let value = single_char(value).ok_or_else(|| {
                Error::model_msg(format!(
                    "{}: transliteration-Ziel {value:?} ist kein Einzelzeichen",
                    path.display()
                ))
            })?;
            if !allowed.contains(&key) {
                return Err(Error::model_msg(format!(
                    "{}: transliteration-Schlüssel {key:?} fehlt in source_symbols",
                    path.display()
                )));
            }
            if !char_ids.contains_key(&value) {
                return Err(Error::model_msg(format!(
                    "{}: transliteration-Ziel {value:?} fehlt im Symbolalphabet",
                    path.display()
                )));
            }
            map.insert(key, value);
        }
        for &ch in &allowed {
            let mapped = map.get(&ch).copied().unwrap_or(ch);
            if !char_ids.contains_key(&mapped) {
                return Err(Error::model_msg(format!(
                    "{}: Quellzeichen {ch:?} bildet nicht auf ein Symbol ab",
                    path.display()
                )));
            }
        }
        self.source_allowed = allowed;
        self.source_map = map;
        Ok(())
    }

    /// Baut die `ext_alph`-Tabellen für die mehrsprachigen CIS-Pakete.
    ///
    /// Die TorchScript-Pakete enthalten ein `alphabet` und eine Tabelle
    /// `ext_alph[lang]: Zeichen -> Zeichenfolge`. Mehrzeichen-Schlüssel kommen im
    /// Paket vor, werden dort aber nie getroffen (die Umschreibung läuft zeichenweise);
    /// der Exporter entfernt sie deshalb, und die Prüfung akzeptiert nur Einzelzeichen.
    fn build_ext_tables(&mut self, path: &Path, char_ids: &HashMap<char, u32>) -> Result<()> {
        if self.architecture != Architecture::V5
            && (self.alphabet.is_some() || !self.ext_alph.is_empty())
        {
            return Err(Error::model_msg(format!(
                "{}: {} unterstützt kein alphabet/ext_alph",
                path.display(),
                self.architecture.name()
            )));
        }
        if self.ext_alph.is_empty() {
            return Ok(());
        }
        let alphabet = self.alphabet.as_deref().ok_or_else(|| {
            Error::model_msg(format!("{}: ext_alph ohne alphabet", path.display()))
        })?;
        if alphabet.is_empty() {
            return Err(Error::model_msg(format!(
                "{}: alphabet ist leer",
                path.display()
            )));
        }
        self.alphabet_set = alphabet.chars().collect();
        let mut tables = HashMap::with_capacity(self.ext_alph.len());
        for (lang, mapping) in &self.ext_alph {
            if lang.is_empty() {
                return Err(Error::model_msg(format!(
                    "{}: ext_alph enthält eine leere Sprache",
                    path.display()
                )));
            }
            let mut table = HashMap::with_capacity(mapping.len());
            for (key, value) in mapping {
                let source = single_char(key).ok_or_else(|| {
                    Error::model_msg(format!(
                        "{}: ext_alph-Schlüssel {key:?} ist kein Einzelzeichen",
                        path.display()
                    ))
                })?;
                if value.is_empty() {
                    return Err(Error::model_msg(format!(
                        "{}: ext_alph-Ziel für {key:?} ist leer",
                        path.display()
                    )));
                }
                for target in value.chars() {
                    if !char_ids.contains_key(&target) {
                        return Err(Error::model_msg(format!(
                            "{}: ext_alph-Ziel {value:?} enthält unbekanntes Symbol {target:?}",
                            path.display()
                        )));
                    }
                }
                table.insert(source, value.clone());
            }
            tables.insert(lang.clone(), table);
        }
        self.ext_alph_tables = tables;
        Ok(())
    }

    /// Prüft Abtastrate und Positions-Obergrenze gegen die feste Architektur.
    fn validate_audio(&self, path: &Path) -> Result<()> {
        if self.sample_rate != crate::SAMPLE_RATE {
            return Err(Error::model_msg(format!(
                "{}: sample_rate {} statt {}",
                path.display(),
                self.sample_rate,
                crate::SAMPLE_RATE
            )));
        }
        if self.max_positions != MAX_POSITIONS {
            return Err(Error::model_msg(format!(
                "{}: max_positions {} statt {MAX_POSITIONS}",
                path.display(),
                self.max_positions
            )));
        }
        if self.architecture == Architecture::V5 {
            for (label, actual, expected) in [
                ("n_fft", self.n_fft, V5_N_FFT),
                ("hop_length", self.hop_length, V5_HOP_LENGTH),
                ("win_length", self.win_length, V5_WIN_LENGTH),
            ] {
                if actual != expected {
                    return Err(Error::model_msg(format!(
                        "{}: {label} {actual} statt {expected} für v5",
                        path.display()
                    )));
                }
            }
        }
        Ok(())
    }

    /// Betonungsmodell des Pakets, aus `bert`/`tokenizer`/`accentor` abgeleitet.
    pub(crate) fn stress(&self) -> &StressConfig {
        &self.stress
    }

    /// Zeilen der Symbol-Embeddings (`max(symbol_to_id) + 1`).
    pub(crate) fn symbol_count(&self) -> usize {
        self.symbol_count
    }

    /// Zeilen der Speaker-Embeddings.
    pub(crate) fn speaker_count(&self) -> usize {
        self.speaker_count
    }

    /// Symbolzeichen in ID-Reihenfolge (`id -> char`).
    pub(crate) fn symbol_chars(&self) -> Vec<char> {
        let mut chars = vec!['\0'; self.symbol_count];
        for (&ch, &id) in &self.char_ids {
            if let Some(slot) = chars.get_mut(id as usize) {
                *slot = ch;
            }
        }
        chars
    }

    /// Modellfamilie des Exports.
    pub(crate) fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// `true`, wenn Eingabetext für diese Stimme ukrainisch normalisiert wird.
    ///
    /// `v4_ua` und `mykyta_v2` sind immer ukrainisch. Bei v5 gilt es nur für
    /// Stimmen der Akzentorsprache (etwa `ukr_*`); ohne Akzentor im Paket bleibt
    /// `ukr` die Vorgabe. `None` steht für Aufrufer ohne Stimme (Testhilfen) und
    /// gilt nur für v5-Pakete mit ukrainischem Akzentor.
    pub(crate) fn ukrainian_input(&self, voice: Option<&str>) -> bool {
        match self.architecture {
            Architecture::V4Ua | Architecture::MykytaV2 => true,
            Architecture::V5 => match (&self.stress, voice) {
                (StressConfig::Ru { .. }, _) => false,
                (StressConfig::Uk(accentor), Some(voice)) => {
                    voice.split('_').next() == Some(accentor.lang.as_str())
                }
                (StressConfig::Uk(_), None) => true,
                (StressConfig::None, Some(voice)) => voice.split('_').next() == Some("ukr"),
                (StressConfig::None, None) => false,
            },
        }
    }

    /// `true`, wenn der Akzentor auf die Sprache der Stimme passt. Die Sprache
    /// steht vor dem ersten `_` (`ukr_igor` → `ukr`). Der ukrainische Akzentor
    /// darf z. B. keine kaukasischen Stimmen im CIS-Paket verändern.
    pub(crate) fn accentor_matches(&self, voice: &str) -> bool {
        match &self.stress {
            StressConfig::Uk(accentor) => voice.split('_').next() == Some(accentor.lang.as_str()),
            StressConfig::Ru { .. } | StressConfig::None => false,
        }
    }

    /// Symbolzeichen zu einer ID-Folge, mit Fehler bei unbekannter ID.
    pub(crate) fn tokens_for_ids(&self, ids: &[u32]) -> Result<Vec<char>> {
        let chars = self.symbol_chars();
        ids.iter()
            .map(|&id| {
                chars
                    .get(id as usize)
                    .copied()
                    .filter(|ch| *ch != '\0')
                    .ok_or_else(|| Error::Input(format!("unbekanntes Symbol {id} in der Sequenz")))
            })
            .collect()
    }

    /// IDs für `|text~` (v5/v4) oder `text.~` (mykyta_v2; nach einem Konsonanten
    /// `text:.~`, nach mehreren Punkten `text….~`).
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn ein Zeichen kein Symbol aus `config.json` ist.
    pub(crate) fn sequence(&self, text: &[char]) -> Result<Vec<u32>> {
        if self.architecture == Architecture::MykytaV2 {
            // Das Modell spricht beim Lesen des Schlusspunkts oft einen Vokal
            // nach einem Konsonanten (`парк.` klingt wie `парки`) und nach `..`.
            // `:` bzw. `…` vor dem Punkt verhindert das; die Melodie bleibt fallend.
            let body_len = text
                .iter()
                .rposition(|ch| !matches!(ch, '.' | ' '))
                .map_or(0, |last| last + 1);
            let (body, tail) = text.split_at(body_len);
            let dots = tail.iter().filter(|ch| **ch == '.').count();
            let mut ids = Vec::with_capacity(text.len() + 3);
            for ch in body {
                ids.push(self.symbol_id(*ch)?);
            }
            match body.last() {
                Some('!' | '?') if dots == 0 => {}
                last => {
                    if dots > 1 {
                        ids.push(self.symbol_id('…')?);
                    } else if last
                        .is_some_and(|ch| ch.is_alphabetic() && !MYKYTA_VOWELS.contains(*ch))
                    {
                        ids.push(self.symbol_id(':')?);
                    }
                    ids.push(self.symbol_id('.')?);
                }
            }
            ids.push(self.symbol_id('~')?);
            return Ok(ids);
        }
        let mut ids = Vec::with_capacity(text.len() + 2);
        ids.push(self.symbol_id('|')?);
        for ch in text {
            ids.push(self.symbol_id(*ch)?);
        }
        ids.push(self.symbol_id('~')?);
        Ok(ids)
    }

    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn `ch` kein Symbol aus `config.json` ist.
    pub(crate) fn symbol_id(&self, ch: char) -> Result<u32> {
        self.char_ids
            .get(&ch)
            .copied()
            .ok_or_else(|| Error::Input(format!("unbekanntes Symbol {ch:?}")))
    }

    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn `voice` kein Sprecher aus `config.json` ist.
    pub(crate) fn speaker_id(&self, voice: &str) -> Result<u32> {
        self.speakers
            .get(voice)
            .copied()
            .ok_or_else(|| Error::Input(format!("unbekannte Stimme {voice:?}")))
    }

    /// Zeichen, die `prepare_text_input` behält: Paketsymbole ohne `_`, `~`, `|`
    /// plus `^`, falls `symbol_to_id` es enthält.
    pub(crate) fn allowed_chars(&self) -> &HashSet<char> {
        &self.allowed
    }

    /// Quellzeichen des v4_ua-Frontends: `source_symbols[3:]`.
    pub(crate) fn source_allowed_chars(&self) -> &HashSet<char> {
        &self.source_allowed
    }

    /// Bildet ein v4_ua-Quellzeichen auf sein ASCII-Symbol ab; ohne Eintrag bleibt es gleich.
    pub(crate) fn transliterate(&self, ch: char) -> char {
        self.source_map.get(&ch).copied().unwrap_or(ch)
    }

    /// `true`, wenn das Paket eine `ext_alph`-Umschreibung geladen hat.
    pub(crate) fn has_ext_alph(&self) -> bool {
        !self.ext_alph_tables.is_empty()
    }

    /// `true`, wenn `ch` im `alphabet` des Pakets liegt.
    pub(crate) fn is_in_alphabet(&self, ch: char) -> bool {
        self.alphabet_set.contains(&ch)
    }

    /// Zielzeichenfolge eines `ext_alph`-Eintrags für `ch` in Sprache `lang`.
    pub(crate) fn ext_alph_char(&self, ch: char, lang: Option<&str>) -> Option<&str> {
        let lang = lang?;
        self.ext_alph_tables
            .get(lang)
            .and_then(|table| table.get(&ch))
            .map(String::as_str)
    }

    /// Wendet die `ext_alph`-Umschreibung für `lang` an.
    ///
    /// Wie im TorchScript-Paket wird nur umgeschrieben, wenn mindestens ein
    /// Buchstabe außerhalb von `alphabet` liegt; Zeichen ohne Tabelleneintrag
    /// bleiben unverändert. Die Eingabe ist bereits kleingeschrieben.
    pub(crate) fn convert_ext_alph<'a>(&self, text: &'a str, lang: Option<&str>) -> Cow<'a, str> {
        let Some(lang) = lang else {
            return Cow::Borrowed(text);
        };
        let Some(table) = self.ext_alph_tables.get(lang) else {
            return Cow::Borrowed(text);
        };
        if self.alphabet_set.is_empty() {
            return Cow::Borrowed(text);
        }
        let outside = text
            .chars()
            .any(|ch| ch.is_alphabetic() && !self.alphabet_set.contains(&ch));
        if !outside {
            return Cow::Borrowed(text);
        }
        let mut out = String::with_capacity(text.len());
        for ch in text.chars() {
            match table.get(&ch) {
                Some(mapped) => out.push_str(mapped),
                None => out.push(ch),
            }
        }
        Cow::Owned(out)
    }
}

/// Prüft die BERT-Konfiguration, bevor `candle` mit Division durch 0 oder
/// unpassenden Head-Dimensionen panikieren kann.
fn validate_bert(path: &Path, bert: &BertConfig) -> Result<()> {
    if bert.hidden_size == 0 {
        return Err(Error::model_msg(format!(
            "{}: hidden_size 0",
            path.display()
        )));
    }
    if bert.num_attention_heads == 0 {
        return Err(Error::model_msg(format!(
            "{}: num_attention_heads 0",
            path.display()
        )));
    }
    if !bert.hidden_size.is_multiple_of(bert.num_attention_heads) {
        return Err(Error::model_msg(format!(
            "{}: hidden_size {} ist nicht durch num_attention_heads {} teilbar",
            path.display(),
            bert.hidden_size,
            bert.num_attention_heads
        )));
    }
    Ok(())
}

/// Liefert das Zeichen, wenn `text` aus genau einem Codepoint besteht.
fn single_char(text: &str) -> Option<char> {
    let mut chars = text.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => Some(ch),
        _ => None,
    }
}

/// Größte ID plus eins, oder 0 ohne IDs; scheitert, wenn der Zähler nicht in `usize` passt.
fn id_bound(max: Option<u32>, path: &Path, label: &str) -> Result<usize> {
    match max {
        None => Ok(0),
        Some(max) => usize::try_from(max)
            .ok()
            .and_then(|max| max.checked_add(1))
            .ok_or_else(|| {
                Error::model_msg(format!(
                    "{}: {label}-ID {max} ist zu groß für diese Plattform",
                    path.display()
                ))
            }),
    }
}

/// Prüft, dass `ids` jede Zahl aus `0..count` genau einmal enthält.
///
/// Meldet den kleinsten doppelten Wert, sonst die gefundenen IDs, falls sie nicht
/// `0..count` ergeben.
///
/// # Errors
///
/// Gibt einen Fehler zurück, wenn eine ID doppelt vorkommt oder die Menge nicht `0..count` ist.
fn check_dense_ids(path: &Path, label: &str, mut ids: Vec<u32>, count: usize) -> Result<()> {
    ids.sort_unstable();
    let mut seen = HashSet::with_capacity(ids.len());
    for id in ids {
        if !seen.insert(id) {
            return Err(Error::model_msg(format!(
                "{}: doppelte {label}-ID {id}",
                path.display()
            )));
        }
    }
    let expected_count = u32::try_from(count).map_err(|_| {
        Error::model_msg(format!("{}: zu viele {label}-IDs: {count}", path.display()))
    })?;
    let expected: HashSet<u32> = (0..expected_count).collect();
    if seen != expected {
        let mut found: Vec<u32> = seen.into_iter().collect();
        found.sort_unstable();
        return Err(Error::model_msg(format!(
            "{}: {label}-IDs {found:?} statt 0..{count}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_ids_accept_any_order() {
        assert!(check_dense_ids(Path::new("c.json"), "Symbol", vec![2, 0, 1], 3).is_ok());
    }

    #[test]
    fn dense_ids_report_duplicate_value() {
        let err = check_dense_ids(Path::new("c.json"), "Symbol", vec![0, 2, 1, 1], 3)
            .expect_err("doppelte ID muss abgelehnt werden")
            .to_string();
        assert!(err.contains("doppelte Symbol-ID 1"), "Fehler: {err}");
    }

    fn russian_config() -> Config {
        serde_json::from_value(serde_json::json!({
            "symbols": "аб+",
            "symbol_to_id": {"а": 0, "б": 1, "+": 2},
            "speakers": {"baya": 0},
            "sample_rate": 48_000,
            "n_fft": 2400,
            "hop_length": 600,
            "win_length": 2400,
            "max_positions": 5000,
            "bert": {
                "vocab_size": 10,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 1,
                "intermediate_size": 8,
                "hidden_act": "gelu",
                "hidden_dropout_prob": 0.1,
                "max_position_embeddings": 16,
                "type_vocab_size": 2,
                "initializer_range": 0.02,
                "layer_norm_eps": 1e-12,
                "pad_token_id": 0,
                "position_embedding_type": "absolute",
                "use_cache": true,
                "classifier_dropout": null,
                "model_type": "bert"
            },
            "tokenizer": {
                "never_split": [],
                "unk_token_id": 0,
                "sep_token_id": 1,
                "pad_token_id": 0,
                "cls_token_id": 2,
                "homo_start_id": 3,
                "homo_end_id": 4
            }
        }))
        .expect("Minimalkonfiguration")
    }

    /// Vollständige v4_ua-Konfiguration als JSON, inklusive Transliteration.
    fn v4_json() -> serde_json::Value {
        serde_json::json!({
            "symbols": "_~|аб+",
            "symbol_to_id": {"а": 0, "б": 1, "+": 2, "|": 3, "~": 4, "_": 5},
            "speakers": {"mykyta": 0},
            "sample_rate": 48_000,
            "n_fft": 16,
            "hop_length": 4,
            "win_length": 16,
            "max_positions": 5000,
            "architecture": "v4_ua",
            "vocoder": "hifigan_pqmf",
            "mel_bins": 128,
            "source_symbols": "_~|аб",
            "transliteration": {"а": "а", "б": "б"}
        })
    }

    /// Wie [`v4_json`], aber ohne Transliteration für die Direkttests von
    /// [`Config::build_source_tables`].
    fn v4_config() -> Config {
        let mut value = v4_json();
        value
            .as_object_mut()
            .expect("v4_json liefert ein Objekt")
            .remove("transliteration");
        serde_json::from_value(value).expect("Minimal-v4-Konfiguration")
    }

    fn v4_from_json(value: &serde_json::Value) -> Result<Config> {
        Config::from_json(&value.to_string(), "config.json")
    }

    #[test]
    fn v4_ua_rejects_empty_transliteration() {
        let mut config = v4_config();
        let mut char_ids = HashMap::new();
        char_ids.insert('а', 0);
        char_ids.insert('б', 1);
        char_ids.insert('+', 2);
        let error = config
            .build_source_tables(Path::new("config.json"), &char_ids)
            .expect_err("v4_ua ohne Transliteration muss scheitern")
            .to_string();
        assert!(
            error.contains("transliteration fehlt für v4_ua"),
            "Fehler: {error}"
        );
    }

    #[test]
    fn v4_ua_from_json_rejects_missing_transliteration() {
        let mut value = v4_json();
        value
            .as_object_mut()
            .expect("v4_json liefert ein Objekt")
            .remove("transliteration");
        let error = v4_from_json(&value)
            .expect_err("v4_ua ohne Transliteration muss scheitern")
            .to_string();
        assert!(
            error.contains("transliteration fehlt für v4_ua"),
            "Fehler: {error}"
        );
    }

    #[test]
    fn v4_ua_from_json_rejects_empty_transliteration() {
        let mut value = v4_json();
        value["transliteration"] = serde_json::json!({});
        let error = v4_from_json(&value)
            .expect_err("v4_ua mit leerer Transliteration muss scheitern")
            .to_string();
        assert!(
            error.contains("transliteration fehlt für v4_ua"),
            "Fehler: {error}"
        );
    }

    #[test]
    fn v4_ua_from_json_rejects_source_symbols_without_prefix() {
        let mut value = v4_json();
        value["source_symbols"] = serde_json::json!("аб");
        let error = v4_from_json(&value)
            .expect_err("source_symbols ohne \"_~|\"-Präfix muss scheitern")
            .to_string();
        assert!(error.contains("source_symbols"), "Fehler: {error}");
        assert!(error.contains("_~|"), "Fehler: {error}");
    }

    #[test]
    fn v4_ua_from_json_rejects_wrong_mel_bins() {
        let mut value = v4_json();
        value["mel_bins"] = serde_json::json!(192);
        let error = v4_from_json(&value)
            .expect_err("mel_bins außerhalb der Architektur muss scheitern")
            .to_string();
        assert!(error.contains("mel_bins 192 statt 128"), "Fehler: {error}");
    }

    #[test]
    fn v4_ua_from_json_rejects_wrong_vocoder() {
        let mut value = v4_json();
        for vocoder in ["v5_conv_next_istft", "unbekannt"] {
            value["vocoder"] = serde_json::json!(vocoder);
            let error = v4_from_json(&value)
                .expect_err("Vocoder außerhalb der Architektur muss scheitern")
                .to_string();
            assert!(error.contains("statt \"hifigan_pqmf\""), "Fehler: {error}");
        }
    }

    #[test]
    fn v4_ua_accepts_hybrid_vocoder() {
        let mut value = v4_json();
        let config = v4_from_json(&value).expect("v4_ua-Standardvocoder");
        assert_eq!(config.vocoder_kind(), VocoderKind::HifiganPqmf);
        value["vocoder"] = serde_json::json!("hifigan_v2_48k");
        let config = v4_from_json(&value).expect("v4_ua-Hybrid");
        assert_eq!(config.architecture(), Architecture::V4Ua);
        assert_eq!(config.vocoder_kind(), VocoderKind::HifiganV2);
        assert!(
            !Architecture::MykytaV2.supports_vocoder(VocoderKind::HifiganPqmf),
            "der Tausch gilt nur in eine Richtung"
        );
    }

    #[test]
    fn v4_ua_rejects_accentor_blocks() {
        let mut config = v4_config();
        config.accentor = Some(AccentorConfig { lang: "ukr".into() });
        let error = config
            .take_stress(Path::new("config.json"), &HashMap::new())
            .expect_err("v4_ua mit Akzentor muss scheitern")
            .to_string();
        assert!(error.contains("v4_ua"), "Fehler: {error}");
    }

    #[test]
    fn rejects_zero_or_indivisible_attention_heads() {
        let mut config = russian_config();
        if let Some(bert) = &mut config.bert {
            bert.num_attention_heads = 0;
        }
        let error = config
            .take_stress(Path::new("config.json"), &HashMap::new())
            .expect_err("num_attention_heads 0 muss scheitern")
            .to_string();
        assert!(error.contains("num_attention_heads 0"), "Fehler: {error}");

        let mut config = russian_config();
        if let Some(bert) = &mut config.bert {
            bert.hidden_size = 5;
            bert.num_attention_heads = 2;
        }
        let error = config
            .take_stress(Path::new("config.json"), &HashMap::new())
            .expect_err("nicht teilbare Heads müssen scheitern")
            .to_string();
        assert!(error.contains("nicht durch"), "Fehler: {error}");
    }

    #[test]
    fn rejects_missing_control_symbols() {
        let value = serde_json::json!({
            "symbols": "аб+",
            "symbol_to_id": {"а": 0, "б": 1, "+": 2},
            "speakers": {"baya": 0},
            "sample_rate": 48000,
            "n_fft": 2400,
            "hop_length": 600,
            "win_length": 2400,
            "max_positions": 5000
        });
        let error = v4_from_json(&value)
            .expect_err("fehlendes Steuerzeichen muss scheitern")
            .to_string();
        assert!(error.contains("Steuerzeichen"), "Fehler: {error}");
        assert!(error.contains('|'), "Fehler: {error}");
    }

    #[test]
    fn russian_stress_requires_plus_symbol() {
        let mut config = russian_config();
        let error = config
            .take_stress(Path::new("config.json"), &HashMap::new())
            .expect_err("russischer Akzentor ohne '+' muss scheitern")
            .to_string();
        assert!(error.contains("'+'"), "Fehler: {error}");

        let mut config = russian_config();
        let mut symbols = HashMap::new();
        symbols.insert('+', 2);
        assert!(
            config
                .take_stress(Path::new("config.json"), &symbols)
                .is_ok()
        );
    }

    #[test]
    fn dense_ids_report_gap() {
        let err = check_dense_ids(Path::new("c.json"), "Sprecher", vec![0, 1, 5], 3)
            .expect_err("ID außerhalb 0..3 muss abgelehnt werden")
            .to_string();
        assert!(err.contains("[0, 1, 5]"), "Fehler: {err}");
    }

    #[test]
    fn config_rejects_multi_char_symbol_key() {
        let mut value = v4_json();
        value["symbol_to_id"]["аб"] = serde_json::json!(3);
        let error = v4_from_json(&value)
            .expect_err("mehrzeichiger Schlüssel muss scheitern")
            .to_string();
        assert!(error.contains("Einzelzeichen"), "Fehler: {error}");
    }

    #[test]
    fn config_rejects_empty_speakers() {
        let mut value = v4_json();
        value["speakers"] = serde_json::json!({});
        value["speaker_rows"] = serde_json::json!(3);
        let error = v4_from_json(&value)
            .expect_err("leere Sprecherliste muss scheitern")
            .to_string();
        assert!(error.contains("keine Sprecher"), "Fehler: {error}");
    }

    fn ext_alph_json() -> serde_json::Value {
        serde_json::json!({
            "symbols": "|!+аб~",
            "symbol_to_id": {"|": 0, "!": 1, "+": 2, "а": 3, "б": 4, "~": 5},
            "speakers": {"baya": 0},
            "sample_rate": 48_000,
            "n_fft": 2400,
            "hop_length": 600,
            "win_length": 2400,
            "max_positions": 5000,
            "alphabet": "аб+",
            "ext_alph": {"aze": {"a": "а", "b": "б"}}
        })
    }

    fn ext_alph_from_json(value: &serde_json::Value) -> Result<Config> {
        Config::from_json(&value.to_string(), "config.json")
    }

    #[test]
    fn ext_alph_converts_only_when_needed() {
        let config = ext_alph_from_json(&ext_alph_json()).expect("ext_alph-Konfiguration lädt");
        assert!(config.has_ext_alph());
        assert_eq!(
            config.convert_ext_alph("ab", Some("aze")).as_ref(),
            "аб",
            "lateinische Buchstaben werden umgeschrieben"
        );
        assert_eq!(
            config.convert_ext_alph("аб", Some("aze")).as_ref(),
            "аб",
            "Buchstaben im Alphabet bleiben unverändert"
        );
        assert_eq!(
            config.convert_ext_alph("ab", Some("ukr")).as_ref(),
            "ab",
            "andere Sprachen bleiben unverändert"
        );
        assert_eq!(
            config.convert_ext_alph("ab", None).as_ref(),
            "ab",
            "ohne Sprachcode bleibt der Text unverändert"
        );
    }

    #[test]
    fn ext_alph_rejects_missing_alphabet() {
        let mut value = ext_alph_json();
        value
            .as_object_mut()
            .expect("ext_alph_json liefert ein Objekt")
            .remove("alphabet");
        let error = ext_alph_from_json(&value)
            .expect_err("ext_alph ohne alphabet muss scheitern")
            .to_string();
        assert!(error.contains("ext_alph ohne alphabet"), "Fehler: {error}");
    }

    #[test]
    fn ext_alph_rejects_multi_char_key() {
        let mut value = ext_alph_json();
        value["ext_alph"]["aze"] = serde_json::json!({"ab": "аб"});
        let error = ext_alph_from_json(&value)
            .expect_err("mehrzeichiger ext_alph-Schlüssel muss scheitern")
            .to_string();
        assert!(error.contains("kein Einzelzeichen"), "Fehler: {error}");
    }

    #[test]
    fn ext_alph_rejects_unknown_target() {
        let mut value = ext_alph_json();
        value["ext_alph"]["aze"] = serde_json::json!({"a": "в"});
        let error = ext_alph_from_json(&value)
            .expect_err("unbekanntes ext_alph-Ziel muss scheitern")
            .to_string();
        assert!(error.contains("unbekanntes Symbol"), "Fehler: {error}");
    }

    #[test]
    fn v5_rejects_wrong_istft_geometry() {
        for (field, expected) in [("n_fft", 2400), ("hop_length", 600), ("win_length", 2400)] {
            let mut value = ext_alph_json();
            let wrong = expected + 2;
            value[field] = serde_json::json!(wrong);
            let error =
                ext_alph_from_json(&value).expect_err("falsche v5-ISTFT-Geometrie muss scheitern");
            assert!(matches!(&error, Error::Model { .. }), "{field}: {error}");
            let message = error.to_string();
            assert!(
                message.contains(&format!("{field} {wrong} statt {expected}")),
                "Fehler: {message}"
            );
        }
    }

    #[test]
    fn v4_ua_rejects_ext_alph() {
        let mut value = v4_json();
        value["alphabet"] = serde_json::json!("аб");
        value["ext_alph"] = serde_json::json!({"aze": {"a": "а"}});
        let error = v4_from_json(&value)
            .expect_err("v4_ua mit ext_alph muss scheitern")
            .to_string();
        assert!(error.contains("alphabet/ext_alph"), "Fehler: {error}");
    }
}
