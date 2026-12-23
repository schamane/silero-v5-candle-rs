//! Ukrainischer Akzentor aus `silero-stress` (`AccentorNgramSimple`).
//!
//! Der Port stammt aus `silero-stress` (MIT); Lizenztext und Attribution
//! stehen in `NOTICE` und `legal/MIT-silero-stress.txt`.
//!
//! Anders als der russische Akzentor hat er keinen Homograph-Löser, keinen
//! `ё`-Kopf und keine Ausnahmeliste: ein n-Gramm-Embedding, ein MLP mit zehn
//! Stress-Klassen und die Regelkette aus `AccentorNgramSimple.__call__`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::Tensor;

use crate::text::ngram::{Linear, NgramEmbedding, run_mlp, softmax_argmax};
use crate::text::stress_dict::{StressDictionary, lookup_key, tokenize_for_dictionary};
use crate::text::tokens::{Token, hyphen_parts, lower_chars, ordinal_positions};
use crate::{Error, Result};

/// Ukrainische Vokale in der Reihenfolge, in der das Modell sie zählt.
pub(crate) const VOWELS: &str = "аеєиіїоуюя";
/// Zeichen vor dem betonten Vokal, wie in `silero-stress`.
pub(crate) const STRESS_TOKEN: char = '+';

/// Anzahl der Zeilen in `ngrams.txt`; das Akzentor-Paket legt sie fest.
const NGRAM_COUNT: usize = 130_694;
/// Embedding-Dimension des Akzentors (`embedding.weight` = `[NGRAM_COUNT, 16]`).
const EMBEDDING_DIM: usize = 16;
/// Anzahl der Stress-Klassen; das Modell kann höchstens den zehnten Vokal betonen.
const MAX_VOWELS: usize = 10;
/// Schwellwert aus `AccentorNgramSimple.__call__`.
const STRESS_THRESHOLD: f32 = 0.5;

/// Schalter für [`UkrainianAccentor::accent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct StressOptions {
    /// Auch Wörter mit genau einem Vokal betonen. `Default` ist `true`, wie im
    /// Python-Akzentor.
    pub stress_single_vowel: bool,
    /// Ukrainische Funktionswörter und Klitika unbetont lassen. `Default` ist
    /// `false`, damit die Python-Goldens unverändert bleiben.
    pub skip_clitics: bool,
}

impl Default for StressOptions {
    fn default() -> Self {
        Self {
            stress_single_vowel: true,
            skip_clitics: false,
        }
    }
}

/// Akzentor für ukrainischen Text.
#[derive(Debug)]
pub struct UkrainianAccentor {
    embedding: NgramEmbedding,
    stress: Vec<Linear>,
    /// Optionales Wörterbuch, das `Silero` vor den n-Gramm-Köpfen anwendet.
    dictionary: Option<StressDictionary>,
}

impl UkrainianAccentor {
    /// Lädt `accentor.safetensors` und `ngrams.txt` aus `dir`.
    ///
    /// Die Gewichte bleiben auf der CPU: der Akzentor rechnet in reinem Rust mit
    /// `Vec<f32>`; ein Laden auf die GPU wäre nur ein zusätzlicher Kopierweg.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Io`] zurück, wenn eine Datei nicht gelesen werden kann, und
    /// [`Error::Model`], wenn Formen, Anzahl oder Schichtkette nicht passen.
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("accentor.safetensors");
        let tensors = candle_core::safetensors::load(&path, &candle_core::Device::Cpu)
            .map_err(|error| Error::model(path.display().to_string(), error))?;
        let ngrams_path = dir.join("ngrams.txt");
        let embedding = NgramEmbedding::load(
            &ngrams_path,
            &tensors,
            "embedding",
            NGRAM_COUNT,
            EMBEDDING_DIM,
        )?;
        Self::from_embedding(embedding, &tensors)
    }

    /// Wie [`UkrainianAccentor::load`]; `None`, wenn beide Dateien fehlen. Fehlt nur
    /// eine, ist das Paket unvollständig und das Laden schlägt fehl.
    pub(crate) fn load_optional(dir: &Path) -> Result<Option<Self>> {
        if dir.join("accentor.safetensors").exists() || dir.join("ngrams.txt").exists() {
            Self::load(dir).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Lädt den Akzentor aus einem safetensors-Puffer und dem `ngrams.txt`-Text.
    /// Für WASM, wo es kein Dateisystem gibt.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn Formen, Anzahl oder Schichtkette nicht passen.
    pub fn from_parts(accentor: &[u8], ngrams: &str) -> Result<Self> {
        let tensors = candle_core::safetensors::load_buffer(accentor, &candle_core::Device::Cpu)
            .map_err(|error| Error::model("accentor.safetensors", error))?;
        let embedding =
            NgramEmbedding::from_text(ngrams, &tensors, "embedding", NGRAM_COUNT, EMBEDDING_DIM)?;
        Self::from_embedding(embedding, &tensors)
    }

    fn from_embedding(
        embedding: NgramEmbedding,
        tensors: &HashMap<String, Tensor>,
    ) -> Result<Self> {
        let stress = vec![
            Linear::load_auto(tensors, "stress_clf.0")?,
            Linear::load_auto(tensors, "stress_clf.2")?,
            Linear::load_auto(tensors, "stress_clf.4")?,
            Linear::load_auto(tensors, "stress_clf.6")?,
        ];
        if stress[0].in_dim() != EMBEDDING_DIM {
            return Err(Error::model_msg(format!(
                "stress_clf.0: Eingabe {} statt {EMBEDDING_DIM}",
                stress[0].in_dim()
            )));
        }
        for (index, pair) in stress.windows(2).enumerate() {
            if pair[0].out() != pair[1].in_dim() {
                return Err(Error::model_msg(format!(
                    "stress_clf.{}: Ausgabe {} passt nicht zu stress_clf.{} Eingabe {}",
                    index * 2,
                    pair[0].out(),
                    index * 2 + 2,
                    pair[1].in_dim()
                )));
            }
        }
        if stress[3].out() != MAX_VOWELS {
            return Err(Error::model_msg(format!(
                "stress_clf.6: Ausgabe {} statt {MAX_VOWELS}",
                stress[3].out()
            )));
        }
        Ok(Self {
            embedding,
            stress,
            dictionary: None,
        })
    }

    /// Hängt ein optionales ukrainisches Stresswörterbuch an den Akzentor.
    pub(crate) fn set_dictionary(&mut self, dictionary: StressDictionary) {
        self.dictionary = Some(dictionary);
    }

    /// Das angehängte Stresswörterbuch, falls vorhanden.
    #[must_use]
    pub(crate) fn dictionary(&self) -> Option<&StressDictionary> {
        self.dictionary.as_ref()
    }

    /// Logits der Stress-Klassen für jedes Wort. Nur für die Golden-Tests.
    #[doc(hidden)]
    #[must_use]
    pub fn logits(&self, words: &[Vec<char>]) -> Vec<Vec<f32>> {
        words
            .iter()
            .map(|word| {
                let vector = self.embedding.word_vector(word);
                run_mlp(&self.stress, &vector)
            })
            .collect()
    }

    /// Setzt `+` vor den betonten Vokal; vorhandene `+` bleiben unangetastet.
    #[must_use]
    pub fn accent(&self, sentence: &[char], options: StressOptions) -> Vec<char> {
        let tokens = tokenize(sentence);
        let mut output = Vec::with_capacity(tokens.len());
        for token in &tokens {
            if !token.process {
                output.push(token.raw.clone());
                continue;
            }
            let lower = &token.clean;
            if leaves_token_unchanged(lower, options) {
                output.push(token.raw.clone());
                continue;
            }
            let vector = self.embedding.word_vector(lower);
            let logits = run_mlp(&self.stress, &vector);
            output.push(apply_prediction_with_lower(
                &token.raw, lower, &logits, options,
            ));
        }
        output.concat()
    }

    /// Betont mehrsilbige Wörter, die nach dem Wörterbuch noch keine Marke tragen.
    ///
    /// Satzzeichen wie `«»` gehören hier nicht zum Modellwort. Einsilbige Wörter
    /// bleiben wie im reinen Wörterbuchpfad unmarkiert, damit Präpositionen und
    /// Pronomen keine zusätzliche Betonung bekommen.
    pub(crate) fn accent_unknown_words(&self, sentence: &[char], skip_clitics: bool) -> Vec<char> {
        let options = StressOptions {
            stress_single_vowel: false,
            skip_clitics,
        };
        let mut output = Vec::with_capacity(sentence.len());
        for token in tokenize_for_dictionary(sentence) {
            let word = if token.process && !token.clean.contains(&STRESS_TOKEN) {
                lookup_key(&token.clean)
            } else {
                None
            };
            let Some((word, start)) = word else {
                output.extend(token.raw);
                continue;
            };
            let word: Vec<char> = word.chars().collect();
            let end = start + word.len();
            let logits = run_mlp(&self.stress, &self.embedding.word_vector(&word));
            output.extend_from_slice(&token.raw[..start]);
            output.extend(apply_prediction_with_lower(
                &token.raw[start..end],
                &word,
                &logits,
                options,
            ));
            output.extend_from_slice(&token.raw[end..]);
        }
        output
    }
}

/// Portierung von `re.split(r'([\s.,!?;:<>=()/\\]+)', sentence)` und der
/// Bindestrich-Aufteilung. Leere Trenner werden nicht erzeugt; sie ändern die
/// Ausgabe nicht.
pub(crate) fn tokenize(sentence: &[char]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < sentence.len() {
        if is_delimiter(sentence[index]) {
            if start < index {
                push_word(&sentence[start..index], &mut tokens);
            }
            let delimiter_start = index;
            while index < sentence.len() && is_delimiter(sentence[index]) {
                index += 1;
            }
            tokens.push(Token {
                raw: sentence[delimiter_start..index].to_vec(),
                clean: Vec::new(),
                process: false,
            });
            start = index;
        } else {
            index += 1;
        }
    }
    if start < sentence.len() {
        push_word(&sentence[start..], &mut tokens);
    }
    tokens
}

/// Zerlegt `word` an Bindestrichen; alle Teile außer dem letzten behalten ihren Bindestrich.
fn push_word(word: &[char], tokens: &mut Vec<Token>) {
    for (raw, _) in hyphen_parts(word) {
        // `silero-stress` baut `re_cond` aus einer Liste, nicht aus einem String;
        // das resultierende Muster matcht keine normalen Zeichen. Der Modellinput
        // ist deshalb nur die Kleinschreibung: Apostrophe und Bindestriche bleiben.
        let clean = lower_chars(&raw);
        let process = !clean.is_empty();
        tokens.push(Token {
            raw,
            clean,
            process,
        });
    }
}

/// Pythons `re` behandelt zusätzlich die Steuerzeichen U+001C..U+001F als `\s`.
fn is_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '.' | ',' | '!' | '?' | ';' | ':' | '<' | '>' | '=' | '(' | ')' | '/' | '\\' | '\u{1c}'
                ..='\u{1f}'
        )
}

/// Ukrainische Klitika und Funktionswörter, die bei `skip_clitics` unbetont bleiben.
const CLITICS: &[&str] = &[
    "я",
    "у",
    "і",
    "й",
    "а",
    "з",
    "за",
    "до",
    "на",
    "ми",
    "ти",
    "ви",
    "він",
    "вона",
    "воно",
    "вони",
    "це",
    "не",
    "та",
    "чи",
    "що",
    "як",
    "де",
    "коли",
    "в",
    "о",
    "об",
    "при",
    "по",
    "від",
    "під",
    "над",
    "для",
    "без",
    "через",
    "між",
    "перед",
    "після",
    "ще",
    "вже",
    "ж",
    "б",
    "би",
    "то",
    "але",
    "або",
];

/// `true`, wenn `word` (bereits klein geschrieben) in der Klitikliste steht.
pub(crate) fn is_clitic(word: &[char]) -> bool {
    CLITICS
        .iter()
        .any(|clitic| clitic.chars().eq(word.iter().copied()))
}

/// `true`, wenn ein Token unverändert bleiben muss: explizite Marke oder Klitik.
fn leaves_token_unchanged(lower: &[char], options: StressOptions) -> bool {
    lower.contains(&STRESS_TOKEN) || (options.skip_clitics && is_clitic(lower))
}

/// Setzt die Betonung für ein bereits vorbereitetes Wort.
#[cfg(test)]
fn apply_prediction(raw: &[char], logits: &[f32], options: StressOptions) -> Vec<char> {
    let raw_lower = lower_chars(raw);
    apply_prediction_with_lower(raw, &raw_lower, logits, options)
}

/// Wie [`apply_prediction`], aber mit bereits bestimmter Kleinschreibung.
fn apply_prediction_with_lower(
    raw: &[char],
    raw_lower: &[char],
    logits: &[f32],
    options: StressOptions,
) -> Vec<char> {
    if leaves_token_unchanged(raw_lower, options) {
        return raw.to_vec();
    }
    let (probs, prediction) = softmax_argmax(logits);
    let passed_threshold = probs[prediction] > STRESS_THRESHOLD;
    let (mut positions, num_vowels, first_vowel) = get_positions(raw_lower, &[prediction as i32]);
    if num_vowels == 0 {
        return raw.to_vec();
    }
    let mut set_stress = passed_threshold;
    if num_vowels == 1 {
        positions = vec![first_vowel];
        set_stress = options.stress_single_vowel;
    }
    let mut output = raw.to_vec();
    if set_stress {
        for (offset, position) in positions.into_iter().enumerate() {
            let at = (position + offset).min(output.len());
            output.insert(at, STRESS_TOKEN);
        }
    }
    output
}

/// Char-Positionen der betonten Vokale, Anzahl der Vokale und erster Vokal.
fn get_positions(word: &[char], stressed_vowel_ids: &[i32]) -> (Vec<usize>, usize, usize) {
    let vowel_positions: Vec<usize> = word
        .iter()
        .enumerate()
        .filter(|(_, ch)| VOWELS.contains(**ch))
        .map(|(index, _)| index)
        .collect();
    let positions = ordinal_positions(&vowel_positions, stressed_vowel_ids);
    let first = vowel_positions.first().copied().unwrap_or(0);
    (positions, vowel_positions.len(), first)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    fn logits_for(vowel: usize) -> Vec<f32> {
        let mut logits = vec![-100.0; MAX_VOWELS];
        logits[vowel] = 100.0;
        logits
    }

    #[test]
    fn tokenizer_keeps_raw_text_and_marks_words() {
        let text = "Привіт,  як справи?";
        let tokens = tokenize(&chars(text));
        assert_eq!(
            tokens.iter().map(|t| t.raw.len()).sum::<usize>(),
            text.chars().count()
        );
        let words: Vec<String> = tokens
            .iter()
            .filter(|token| token.process)
            .map(|token| token.clean.iter().collect())
            .collect();
        assert_eq!(words, ["привіт", "як", "справи"]);
        let raw: String = tokens.iter().flat_map(|token| token.raw.clone()).collect();
        assert_eq!(raw, text);
    }

    #[test]
    fn tokenizer_splits_hyphens_and_keeps_apostrophes() {
        let tokens = tokenize(&chars("пуху-пір'я"));
        let processed: Vec<(String, String)> = tokens
            .iter()
            .filter(|token| token.process)
            .map(|token| {
                (
                    token.raw.iter().collect(),
                    token.clean.iter().collect::<String>(),
                )
            })
            .collect();
        assert_eq!(
            processed,
            [
                ("пуху-".to_string(), "пуху-".to_string()),
                ("пір'я".to_string(), "пір'я".to_string()),
            ]
        );
    }

    #[test]
    fn tokenizer_keeps_letters_outside_the_ukrainian_alphabet() {
        // `silero-stress` filtert faktisch nichts; das Modell sieht `ъыэ` unverändert.
        let tokens = tokenize(&chars("ъыэ"));
        assert_eq!(tokens.len(), 1);
        assert!(tokens[0].process);
        assert_eq!(tokens[0].clean, chars("ъыэ"));
        let stressed = apply_prediction(&tokens[0].raw, &logits_for(0), StressOptions::default());
        assert_eq!(stressed, tokens[0].raw);
    }

    #[test]
    fn prediction_picks_vowel_ordinal() {
        let word = chars("молоко");
        let stressed = apply_prediction(&word, &logits_for(1), StressOptions::default());
        assert_eq!(stressed.iter().collect::<String>(), "мол+око");
    }

    #[test]
    fn one_vowel_word_is_stressed_only_with_option() {
        let word = chars("дім");
        let flat = vec![0.0; MAX_VOWELS];
        let with = apply_prediction(&word, &flat, StressOptions::default());
        assert_eq!(with.iter().collect::<String>(), "д+ім");
        let without = apply_prediction(
            &word,
            &flat,
            StressOptions {
                stress_single_vowel: false,
                skip_clitics: false,
            },
        );
        assert_eq!(without.iter().collect::<String>(), "дім");
    }

    #[test]
    fn word_without_vowel_is_untouched() {
        let word = chars("рт");
        let stressed = apply_prediction(&word, &logits_for(0), StressOptions::default());
        assert_eq!(stressed, word);
    }

    #[test]
    fn prediction_beyond_word_vowels_does_not_insert() {
        let word = chars("молоко");
        let stressed = apply_prediction(&word, &logits_for(9), StressOptions::default());
        assert_eq!(stressed, word);
    }

    #[test]
    fn uppercase_is_preserved() {
        let word = chars("Молоко");
        let stressed = apply_prediction(&word, &logits_for(1), StressOptions::default());
        assert_eq!(stressed.iter().collect::<String>(), "Мол+око");
    }

    #[test]
    fn clitics_are_skipped_only_with_option() {
        let skip = StressOptions {
            skip_clitics: true,
            ..Default::default()
        };
        for clitic in CLITICS {
            let word = chars(clitic);
            let skipped = apply_prediction(&word, &logits_for(0), skip);
            assert_eq!(skipped, word, "Klitik {clitic:?} darf nicht betont werden");
        }
        for clitic in ["на", "я", "він"] {
            let word = chars(clitic);
            let default = apply_prediction(&word, &logits_for(0), StressOptions::default());
            assert_ne!(
                default, word,
                "Klitik {clitic:?} muss ohne Option betont bleiben"
            );
        }
        let word = chars("молоко");
        let stressed = apply_prediction(&word, &logits_for(1), skip);
        assert_eq!(stressed.iter().collect::<String>(), "мол+око");
    }

    #[test]
    fn explicit_mark_survives_clitic_policy() {
        let skip = StressOptions {
            skip_clitics: true,
            ..Default::default()
        };
        for raw in ["н+а", "мол+око"] {
            let word = chars(raw);
            let stressed = apply_prediction(&word, &logits_for(0), skip);
            assert_eq!(stressed.iter().collect::<String>(), raw);
        }
    }

    #[test]
    fn skip_clitics_without_single_vowel_still_respects_non_clitics() {
        let options = StressOptions {
            stress_single_vowel: false,
            skip_clitics: true,
        };
        let flat = vec![0.0; MAX_VOWELS];
        assert_eq!(
            apply_prediction(&chars("дім"), &flat, options)
                .iter()
                .collect::<String>(),
            "дім"
        );
        assert_eq!(
            apply_prediction(&chars("на"), &flat, options)
                .iter()
                .collect::<String>(),
            "на"
        );
        let word = chars("молоко");
        let stressed = apply_prediction(&word, &logits_for(1), options);
        assert_eq!(stressed.iter().collect::<String>(), "мол+око");
    }
}
