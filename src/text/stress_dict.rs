//! Optionales Betonungswörterbuch aus `stress_dict.tsv`.
//!
//! Die Datei ist eine sortierte, UTF-8-kodierte Liste `wort<TAB>position`, wobei
//! `position` die 1-basierte Zeichenposition des betonten Vokals ist. Sie wird nicht
//! mitgeliefert: `scripts/export_stress_dict.py` erzeugt sie aus dem öffentlichen
//! Wiktionary-Stressdatensatz. Fehlt die Datei, bleibt das Modell unverändert.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::Result;
use crate::error::{Error, io_at};
use crate::text::accentor::is_vowel;
use crate::text::accentor_uk::{VOWELS as UK_VOWELS, is_clitic, tokenize as tokenize_uk};
use crate::text::tokens::{Token, word_bounds};

/// Sortierte Wörterbuchzeilen als Byte-Offsets in `data`; kein `String` je Eintrag.
#[derive(Debug)]
pub(crate) struct StressDictionary {
    data: String,
    lines: Vec<u32>,
    /// Längster Wörterbucheintrag in Zeichen; längere Ketten können nicht treffen.
    max_word_chars: usize,
}

impl StressDictionary {
    /// Lädt `stress_dict.tsv` aus `dir`; `None`, wenn die Datei fehlt.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Io`] zurück, wenn die Datei nicht gelesen werden kann, und
    /// [`Error::Model`], wenn sie leer, unsortiert, doppelt oder syntaktisch ungültig ist.
    pub(crate) fn load(dir: &Path) -> Result<Option<Self>> {
        Self::load_with(dir, is_vowel)
    }

    /// Lädt ein ukrainisches `stress_dict.tsv` aus `dir`; `None`, wenn die Datei fehlt.
    ///
    /// Die Ukraine-Vokale sind `аеєиіїоуюя`; der Parser prüft die Position wie beim
    /// russischen Wörterbuch.
    ///
    /// # Errors
    ///
    /// Wie [`StressDictionary::load`].
    pub(crate) fn load_uk(dir: &Path) -> Result<Option<Self>> {
        Self::load_with(dir, |ch| UK_VOWELS.contains(ch))
    }

    /// Parst ein ukrainisches Wörterbuch aus einem bereits gelesenen TSV-String.
    ///
    /// # Errors
    ///
    /// Wie [`StressDictionary::parse_with`]; die Fehlermeldungen nennen
    /// `stress_dict.tsv` und die Zeile.
    pub(crate) fn from_uk_tsv(data: String) -> Result<Self> {
        Self::parse_with(data, |ch| UK_VOWELS.contains(ch))
    }

    fn load_with(dir: &Path, vowel: impl Fn(char) -> bool) -> Result<Option<Self>> {
        let path = dir.join("stress_dict.tsv");
        let data = match fs::read_to_string(&path) {
            Ok(data) => data,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(io_at(path)(error)),
        };
        Self::parse_with(data, vowel)
            .map(Some)
            .map_err(|error| Error::model_msg(format!("{}: {error}", path.display())))
    }

    /// Parst die Datei und validiert Sortierung, Eindeutigkeit und Vokalposition.
    fn parse_with(data: String, vowel: impl Fn(char) -> bool) -> Result<Self> {
        let data = if let Some(rest) = data.strip_prefix('\u{feff}') {
            rest.to_owned()
        } else {
            data
        };
        if data.is_empty() {
            return Err(Error::model_msg("stress_dict.tsv: Datei ist leer"));
        }
        let mut lines = Vec::new();
        let mut offset = 0usize;
        let mut previous: Option<&str> = None;
        let mut max_word_chars = 0usize;
        for (line_no, chunk) in data.split_inclusive('\n').enumerate() {
            let line = chunk.strip_suffix('\n').unwrap_or(chunk);
            let line = line.strip_suffix('\r').unwrap_or(line);
            let Some((word, position)) = line.split_once('\t') else {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: Zeile {} hat kein Tab",
                    line_no + 1
                )));
            };
            if word.is_empty() {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: leeres Wort in Zeile {}",
                    line_no + 1
                )));
            }
            if word.chars().any(char::is_uppercase) {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: {word:?} ist nicht klein geschrieben (Zeile {})",
                    line_no + 1
                )));
            }
            let position: usize = position.parse().map_err(|_| {
                Error::model_msg(format!(
                    "stress_dict.tsv: ungültige Position {position:?} in Zeile {}",
                    line_no + 1
                ))
            })?;
            if position == 0 {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: Position 0 in Zeile {}",
                    line_no + 1
                )));
            }
            let Some(stressed) = word.chars().nth(position - 1) else {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: Position {position} außerhalb von {word:?} in Zeile {}",
                    line_no + 1
                )));
            };
            if !vowel(stressed) {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: Position {position} zeigt in {word:?} auf {stressed:?}, keinen Vokal (Zeile {})",
                    line_no + 1
                )));
            }
            if previous.is_some_and(|prev| prev >= word) {
                return Err(Error::model_msg(format!(
                    "stress_dict.tsv: {word:?} ist doppelt oder unsortiert (Zeile {})",
                    line_no + 1
                )));
            }
            previous = Some(word);
            max_word_chars = max_word_chars.max(word.chars().count());
            lines
                .push(u32::try_from(offset).map_err(|_| {
                    Error::model_msg("stress_dict.tsv: Datei ist größer als 4 GiB")
                })?);
            offset += chunk.len();
        }
        Ok(Self {
            data,
            lines,
            max_word_chars,
        })
    }

    /// 0-basierte Zeichenposition des betonten Vokals, falls `word` enthalten ist.
    pub(crate) fn stress(&self, word: &str) -> Option<usize> {
        let index = self
            .lines
            .binary_search_by(|offset| {
                let (candidate, _) = self.entry(*offset as usize);
                candidate.cmp(word)
            })
            .ok()?;
        let (_, position) = self.entry(self.lines[index] as usize);
        position.parse::<usize>().ok()?.checked_sub(1)
    }

    /// Wie [`StressDictionary::stress`], korrigiert aber eine Fehlerklasse des
    /// ukrainischen Datensatzes: `говорить` steht dort mit Endbetonung wie der
    /// Infinitiv. Die 3. Person Singular trägt dieselbe Betonung wie die 2.
    /// Person (`гов+ориш`), und die steht richtig im Wörterbuch.
    fn stress_uk(&self, word: &str) -> Option<usize> {
        let position = self.stress(word)?;
        let second_person = if let Some(stem) = word.strip_suffix("иться") {
            format!("{stem}ишся")
        } else if let Some(stem) = word.strip_suffix("ить") {
            format!("{stem}иш")
        } else {
            return Some(position);
        };
        Some(
            self.stress(&second_person)
                .map_or(position, |sibling| sibling.min(position)),
        )
    }

    /// Setzt für bekannte ukrainische Wörter `+` vor den betonten Vokal.
    ///
    /// Die Satzzeichen und Bindestriche bleiben unverändert; Wörter mit einer
    /// vorhandenen `+`-Marke werden nicht angefasst. Der Aufrufer führt den Text
    /// danach durch das Textfrontend oder den n-Gramm-Akzentor.
    #[cfg(test)]
    pub(crate) fn accent_uk(&self, sentence: &[char]) -> Vec<char> {
        self.accent_uk_with_clitics(sentence, false)
    }

    /// Wie [`StressDictionary::accent_uk`], aber lässt Klitika unmarkiert, wenn
    /// `skip_clitics` gesetzt ist. Explizite Marken im Eingabetext bleiben auch
    /// bei Klitika erhalten, weil sie vor dem Wörterbuch erkannt werden.
    ///
    /// `hyphen_parts` teilt Wortformen wie `абу-дабі` vor dem Wörterbuch in
    /// Einzelteile. Zunächst wird deshalb die zusammengesetzte Form gesucht;
    /// erst wenn sie fehlt, werden die Teile einzeln betont.
    pub(crate) fn accent_uk_with_clitics(
        &self,
        sentence: &[char],
        skip_clitics: bool,
    ) -> Vec<char> {
        let tokens = tokenize_for_dictionary(sentence);
        let mut output = Vec::with_capacity(sentence.len());
        let mut index = 0;
        while index < tokens.len() {
            let token = &tokens[index];
            if !token.process {
                output.extend(&token.raw);
                index += 1;
                continue;
            }

            if token.clean.last() == Some(&'-') {
                let mut end = index;
                while end + 1 < tokens.len()
                    && tokens[end].process
                    && tokens[end].clean.last() == Some(&'-')
                    && tokens[end + 1].process
                {
                    end += 1;
                }
                if end > index && tokens[end].clean.last() != Some(&'-') {
                    // Die ganze Kette einmal bauen und je Glied nur noch einen
                    // Ausschnitt prüfen, statt die Sufixe quadratisch zu kopieren.
                    let mut raw = Vec::new();
                    let mut clean = Vec::new();
                    let mut raw_offsets = Vec::with_capacity(end - index + 2);
                    let mut clean_offsets = Vec::with_capacity(end - index + 2);
                    raw_offsets.push(0);
                    clean_offsets.push(0);
                    for part in &tokens[index..=end] {
                        raw.extend_from_slice(&part.raw);
                        clean.extend_from_slice(&part.clean);
                        raw_offsets.push(raw.len());
                        clean_offsets.push(clean.len());
                    }
                    let last_plus = clean.iter().rposition(|ch| *ch == '+');
                    let last_alpha = clean.iter().rposition(|ch| ch.is_alphabetic());
                    // Erster Buchstabe ab jedem Index; `word_bounds` auf einem
                    // Suffix muss nicht für jedes Glied die führenden
                    // Bindestriche erneut absuchen.
                    let mut next_alpha = vec![None; clean.len() + 1];
                    let mut next = None;
                    for position in (0..clean.len()).rev() {
                        if clean[position].is_alphabetic() {
                            next = Some(position);
                        }
                        next_alpha[position] = next;
                    }
                    let mut cursor = index;
                    let mut matched = false;
                    while cursor < end {
                        let local = cursor - index;
                        let clean_start = clean_offsets[local];
                        let lookup_allowed = last_plus.is_none_or(|plus| plus < clean_start);
                        let bounds = next_alpha[clean_start]
                            .zip(last_alpha)
                            .map(|(start, last)| (start, last + 1));
                        if lookup_allowed
                            && let Some((word_start, word_end)) = bounds
                            && word_end - word_start <= self.max_word_chars
                            && let Some((lookup, offset)) =
                                lookup_key_at(&clean, word_start, word_end)
                            && let Some(position) = self.stress(&lookup)
                        {
                            let raw_start = raw_offsets[local];
                            let raw_slice = &raw[raw_start..];
                            let relative = offset - clean_start;
                            let at = (relative + position).min(raw_slice.len());
                            output.extend_from_slice(&raw_slice[..at]);
                            output.push('+');
                            output.extend_from_slice(&raw_slice[at..]);
                            index = end + 1;
                            matched = true;
                            break;
                        }
                        self.write_single_token(&tokens, cursor, skip_clitics, &mut output);
                        cursor += 1;
                    }
                    if matched {
                        continue;
                    }
                    // Das letzte Glied der Kette endet nicht auf `-` und wird
                    // regulär im nächsten Schleifendurchlauf verarbeitet.
                    index = end;
                    continue;
                }
                // Keine auflösbare Kette (letztes Glied endet auf `-` oder es
                // folgt kein Wort): alle Glieder einzeln, aber ohne erneutes
                // Scannen des Laufs je Glied.
                for position in index..=end {
                    if tokens[position].process {
                        self.write_single_token(&tokens, position, skip_clitics, &mut output);
                    } else {
                        output.extend(&tokens[position].raw);
                    }
                }
                index = end + 1;
                continue;
            }
            self.write_single_token(&tokens, index, skip_clitics, &mut output);
            index += 1;
        }
        output
    }

    fn write_single_token(
        &self,
        tokens: &[Token],
        index: usize,
        skip_clitics: bool,
        output: &mut Vec<char>,
    ) {
        let token = &tokens[index];
        let clitic = word_bounds(&token.clean)
            .is_some_and(|(start, end)| is_clitic(&token.clean[start..end]));
        if token.clean.contains(&'+') || (skip_clitics && clitic) {
            output.extend(&token.raw);
            return;
        }
        let position = if let Some(position) =
            crate::text::homographs_uk::override_position(tokens, index, &|word| {
                self.stress(word).is_some()
            }) {
            // Die Homograph-Positionen zählen ab dem Wortanfang; führende
            // Anführungszeichen im Token verschieben die Einfügemarke.
            let offset = word_bounds(&token.clean).map_or(0, |(start, _)| start);
            offset + position
        } else {
            let Some((lookup, offset)) = lookup_key(&token.clean) else {
                output.extend(&token.raw);
                return;
            };
            let Some(position) = self.stress_uk(&lookup) else {
                output.extend(&token.raw);
                return;
            };
            offset + position
        };
        let at = position.min(token.raw.len());
        output.extend_from_slice(&token.raw[..at]);
        output.push('+');
        output.extend_from_slice(&token.raw[at..]);
    }

    fn entry(&self, offset: usize) -> (&str, &str) {
        let end = self.data[offset..]
            .find('\n')
            .map_or(self.data.len(), |newline| offset + newline);
        let line = self.data[offset..end]
            .strip_suffix('\r')
            .unwrap_or(&self.data[offset..end]);
        line.split_once('\t')
            .expect("StressDictionary validiert beim Laden jedes Tab")
    }
}

/// Teilt die Tokens des Akzentors zusätzlich an Satzzeichen wie `«»`, `…` und
/// Gedankenstrichen, die der Upstream-Tokenizer im Wort lässt. So werden
/// `«замок»` und `вода—і` als Wörter erkannt; `-`, Apostrophe, `+`, weiche
/// Trennstriche und Zero-Width-Spaces bleiben Wortzeichen, damit Komposita,
/// Marken und unsichtbare Trennzeichen das Wort nicht zerteilen.
pub(crate) fn tokenize_for_dictionary(sentence: &[char]) -> Vec<Token> {
    let mut tokens = Vec::new();
    for token in tokenize_uk(sentence) {
        if !token.process {
            tokens.push(token);
            continue;
        }
        let raw = token.raw;
        let clean = token.clean;
        let mut start = 0;
        let mut index = 0;
        while index < clean.len() {
            if is_dictionary_word_char(clean[index]) {
                index += 1;
                continue;
            }
            if start < index {
                tokens.push(Token {
                    raw: raw[start..index].to_vec(),
                    clean: clean[start..index].to_vec(),
                    process: true,
                });
            }
            let separator_start = index;
            while index < clean.len() && !is_dictionary_word_char(clean[index]) {
                index += 1;
            }
            tokens.push(Token {
                raw: raw[separator_start..index].to_vec(),
                clean: clean[separator_start..index].to_vec(),
                process: false,
            });
            start = index;
        }
        if start < clean.len() {
            tokens.push(Token {
                raw: raw[start..].to_vec(),
                clean: clean[start..].to_vec(),
                process: true,
            });
        }
    }
    tokens
}

fn is_dictionary_word_char(ch: char) -> bool {
    ch.is_alphabetic()
        || matches!(
            ch,
            '-' | '+' | '\'' | '\u{2018}' | '\u{2019}' | '\u{02BC}' | '\u{00AD}' | '\u{200B}'
        )
}

/// Wörterbuchschlüssel eines Tokens und sein Zeichenoffset in `token.clean`.
///
/// Typografische Apostrophe werden auf ASCII abgebildet; die Länge bleibt gleich,
/// damit die Trefferposition auf den Rohtext übertragen werden kann.
pub(crate) fn lookup_key(clean: &[char]) -> Option<(String, usize)> {
    let (start, end) = word_bounds(clean)?;
    lookup_key_at(clean, start, end)
}

/// Wörterbuchschlüssel für den bereits bestimmten Bereich `start..end`.
fn lookup_key_at(clean: &[char], start: usize, end: usize) -> Option<(String, usize)> {
    let key = clean
        .get(start..end)?
        .iter()
        .map(|ch| match ch {
            '\u{2018}' | '\u{2019}' | '\u{02bc}' => '\'',
            other => *other,
        })
        .collect();
    Some((key, start))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(data: &str) -> StressDictionary {
        StressDictionary::parse_with(data.to_owned(), is_vowel).expect("gültiges Wörterbuch")
    }

    fn parsed_uk(data: &str) -> StressDictionary {
        StressDictionary::parse_with(data.to_owned(), |ch| UK_VOWELS.contains(ch))
            .expect("gültiges ukrainisches Wörterbuch")
    }

    #[test]
    fn punctuation_around_words_does_not_hide_dictionary_entries() {
        let dictionary = parsed_uk("вода\t4\n");
        let text: Vec<char> = "«вода» і вода…".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "«вод+а» і вод+а…");
    }

    #[test]
    fn punctuation_between_words_keeps_dictionary_stress() {
        let dictionary = parsed_uk("вода\t4\nзамок\t4\n");
        let text: Vec<char> = "Старовинний «замок», навісний «замок», вода—і"
            .chars()
            .collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "Старовинний «з+амок», навісний «зам+ок», вод+а—і");
    }

    #[test]
    fn third_person_verbs_follow_the_second_person() {
        let dictionary = parsed_uk("говорить\t6\nговориш\t4\nмовчить\t5\nмовчиш\t5\n");
        let text: Vec<char> = "говорить мовчить".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "гов+орить мовч+ить");
    }

    #[test]
    fn bom_is_ignored_before_the_first_entry() {
        let dictionary = parsed_uk("\u{feff}вода\t4\n");
        let text: Vec<char> = "вода".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "вод+а");
    }

    #[test]
    fn ukrainian_dictionary_inserts_stress_and_keeps_marks() {
        let dictionary = parsed_uk("руку\t2\nсидіти\t4\n");
        let text: Vec<char> = "Вона за руку, нос+ити.".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "Вона за р+уку, нос+ити.");
        assert_eq!(dictionary.stress("сидіти"), Some(3));
        assert!(
            StressDictionary::parse_with("рука\t3\n".to_owned(), |ch| UK_VOWELS.contains(ch))
                .is_err(),
            "Position auf к muss abgelehnt werden"
        );
    }

    #[test]
    fn ukrainian_dictionary_skips_clitics_only_when_requested() {
        let dictionary = parsed_uk("або\t3\nвона\t4\n");
        let text: Vec<char> = "вона або".chars().collect();
        let default: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(default, "вон+а аб+о");
        let skipped: String = dictionary
            .accent_uk_with_clitics(&text, true)
            .into_iter()
            .collect();
        assert_eq!(skipped, "вона або");
        let explicit: Vec<char> = "вон+а або".chars().collect();
        let kept: String = dictionary
            .accent_uk_with_clitics(&explicit, true)
            .into_iter()
            .collect();
        assert_eq!(kept, "вон+а або");
    }

    #[test]
    fn ukrainian_dictionary_handles_hyphen_parts_and_apostrophes() {
        let dictionary = parsed_uk("пуху\t2\nпір'я\t2\n");
        let text: Vec<char> = "пуху-пір’я та пірʼя".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "п+уху-п+ір’я та п+ірʼя");
    }

    #[test]
    fn ukrainian_dictionary_prefers_full_hyphenated_entry() {
        let dictionary = parsed_uk("абу\t3\nабу-дабі\t1\nдабі\t2\n");
        let text: Vec<char> = "абу-дабі, аб+у-д+абі".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "+абу-дабі, аб+у-д+абі");
        let fallback: Vec<char> = "абу-дабі".chars().collect();
        let parts_only = parsed_uk("абу\t3\nдабі\t2\n");
        let got: String = parts_only.accent_uk(&fallback).into_iter().collect();
        assert_eq!(got, "аб+у-д+абі");
    }

    #[test]
    fn ukrainian_homographs_use_context_and_keep_dictionary_defaults() {
        let dictionary = parsed_uk("замок\t4\nкнижки\t3\nмука\t2\nслова\t3\n");
        let text: Vec<char> = concat!(
            "Старовинний замок, навісний замок, ",
            "пшенична мука, гірка мука, ",
            "його слова звучали, немає слова, немає його слова, ",
            "ці книжки, обкладинка книжки."
        )
        .chars()
        .collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(
            got,
            concat!(
                "Старовинний з+амок, навісний зам+ок, ",
                "пшенична мук+а, гірка м+ука, ",
                "його слов+а звучали, немає сл+ова, немає його сл+ова, ",
                "ці книжк+и, обкладинка кн+ижки."
            )
        );
    }

    #[test]
    fn ukrainian_homographs_work_without_a_dictionary_entry_and_respect_explicit_marks() {
        let dictionary = parsed_uk("замок\t4\n");
        let text: Vec<char> = "ці книжки, старовинний з+амок".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "ці книжк+и, старовинний з+амок");
    }

    #[test]
    fn homograph_position_includes_leading_quote_offset() {
        let dictionary = parsed_uk("замок\t4\n");
        let text: Vec<char> = "старовинний 'замок'".chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, "старовинний 'з+амок'");
    }

    #[test]
    fn long_hyphen_chain_matches_suffix_without_quadratic_rescans() {
        let dictionary = parsed_uk("а-бо\t1\n");
        let parts = 10_000;
        let text: Vec<char> = format!("{}а-бо", "а-".repeat(parts)).chars().collect();
        let got: String = dictionary.accent_uk(&text).into_iter().collect();
        assert_eq!(got, format!("{}+а-бо", "а-".repeat(parts)));
    }

    #[test]
    fn long_hyphen_run_before_word_does_not_rescan_word_bounds() {
        let dictionary = parsed_uk("вода\t4\n");
        let hyphens = 20_000;
        let prefix = "-".repeat(hyphens);
        let missing: Vec<char> = format!("{prefix}немає").chars().collect();
        let got: String = dictionary.accent_uk(&missing).into_iter().collect();
        assert_eq!(got, format!("{prefix}немає"));

        let present: Vec<char> = format!("{prefix}вода").chars().collect();
        let got: String = dictionary.accent_uk(&present).into_iter().collect();
        assert_eq!(got, format!("{prefix}вод+а"));
    }

    #[test]
    fn soft_hyphen_and_zero_width_space_stay_inside_words() {
        let text: Vec<char> = "во\u{00AD}да та спра\u{200B}ви".chars().collect();
        let tokens = tokenize_for_dictionary(&text);
        let words: Vec<String> = tokens
            .iter()
            .filter(|token| token.process)
            .map(|token| token.clean.iter().collect())
            .collect();
        assert_eq!(words, ["во\u{00AD}да", "та", "спра\u{200B}ви"]);
    }

    #[test]
    fn finds_stress_and_converts_to_zero_based() {
        let dictionary = parsed("столе\t5\nтикали\t2\n");
        assert_eq!(dictionary.stress("столе"), Some(4));
        assert_eq!(dictionary.stress("тикали"), Some(1));
        assert_eq!(dictionary.stress("нет"), None);
    }

    #[test]
    fn rejects_unsorted_or_duplicate_words() {
        for data in ["тикали\t2\nстоле\t5\n", "столе\t5\nстоле\t5\n"] {
            assert!(
                StressDictionary::parse_with(data.to_owned(), is_vowel).is_err(),
                "{data:?}"
            );
        }
    }

    #[test]
    fn rejects_malformed_positions() {
        for data in ["столе\n", "столе\t0\n", "столе\t6\n", "столе\t2\n"] {
            assert!(
                StressDictionary::parse_with(data.to_owned(), is_vowel).is_err(),
                "{data:?}"
            );
        }
    }

    #[test]
    fn rejects_empty_and_uppercase_dictionaries() {
        for data in ["", "Столе\t5\n", "рука\t3\n"] {
            assert!(
                StressDictionary::parse_with(data.to_owned(), |ch| UK_VOWELS.contains(ch)).is_err(),
                "{data:?}"
            );
        }
    }

    #[test]
    fn missing_file_is_not_an_error() {
        let directory = std::env::temp_dir().join("silero-stress-dict-missing");
        let _ = std::fs::create_dir_all(&directory);
        assert!(
            StressDictionary::load(&directory)
                .expect("optional")
                .is_none()
        );
    }
}
