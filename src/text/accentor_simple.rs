//! Optional einfache Akzentoren aus `silero-stress`-Vokabularen.
//!
//! Die Dateien `vocab-<lang>.tsv` enthalten `wort<TAB>position` (0-basierte
//! Zeichenposition des betonten Vokals) und werden von
//! `scripts/export_simple_accentor.py` aus dem MIT-lizenzierten Paket
//! `silero-stress` erzeugt. Fehlen die Dateien, bleibt das Modell unverändert.
//!
//! Portiert `silero_stress.simple_accentor.SimpleAccentor`: Tokenisierung an
//! Leerzeichen/Satzzeichen, Bindestrich-Zerlegung, Wortvokabular und die
//! OOV-Regeln je Sprache. Die Dateien werden vor `ext_alph`/Normalisierung
//! angewendet, weil die Vokabulare die Quellschrift verwenden.

use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use crate::Result;
use crate::error::{Error, io_at};

#[derive(Debug)]
struct Language {
    code: &'static str,
    alpha: &'static str,
    vowels: &'static str,
}

const LANGUAGES: [Language; 20] = [
    Language {
        code: "aze_cyr",
        alpha: "абвгғдеәжзиыјкҝлмноөпрстуүфхһчҹш'",
        vowels: "аеәиыоөуү",
    },
    Language {
        code: "aze_lat",
        alpha: "abcçdeəfgğhxıijkqlmnoöprsştuüvyzw'",
        vowels: "aeəıioöuü",
    },
    Language {
        code: "uzb_cyr",
        alpha: "абдеэфгҳижклмнопқрстувхйзўғшчнгъ",
        vowels: "аеиоуў",
    },
    Language {
        code: "uzb_lat",
        alpha: "abcdefghijklmnopqrstuvxyzw'",
        vowels: "aeiou",
    },
    Language {
        code: "bak",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёғҙҡңҫүһәө",
        vowels: "аеиоуыэюяёүәө",
    },
    Language {
        code: "bel",
        alpha: "абвгдежзйклмнопрстуфхцчшыьэюяёіў’",
        vowels: "аоуіэыяеёю",
    },
    Language {
        code: "chv",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёҫӑӗӳ",
        vowels: "аеиоуыэюяёӑӗӳ",
    },
    Language {
        code: "erz",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяё",
        vowels: "аеиоуыэюяё",
    },
    Language {
        code: "hye",
        alpha: "աբգդեզէըթժիլխծկհձղճմյնշոչպջռսվտրցւփքօֆև",
        vowels: "աեէըիուօ",
    },
    Language {
        code: "kat",
        alpha: "აბგდევზთიკლმნოპჟრსტუფქღყშჩცძწჭხჯჰ",
        vowels: "აეიოუ",
    },
    Language {
        code: "kaz",
        alpha: "абвгдежзийклмнопрстуфхцчшщыьэюяіғқңүұһәө",
        vowels: "аеиоуыэюяіүұәө",
    },
    Language {
        code: "kbd",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёӏ",
        vowels: "аеиоуыэюяё",
    },
    Language {
        code: "kir",
        alpha: "абвгдежзийклмнопрстуфхцчшыьэюяёңүө",
        vowels: "аеиоуыэюяёүө",
    },
    Language {
        code: "kjh",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёіғңҷӧӱ",
        vowels: "аеиоуыэюяёіӧӱ",
    },
    Language {
        code: "mdf",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяё",
        vowels: "аеиоуыэюяё",
    },
    Language {
        code: "sah",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёҕҥүһө",
        vowels: "аеиоуыэюяёүө",
    },
    Language {
        code: "tat",
        alpha: "абвгдежзийклмнопрстуфхцчшъыьэюяҗңүһәө",
        vowels: "аеиоуыэюяүәө",
    },
    Language {
        code: "tgk",
        alpha: "абвгдежзийклмнопрстуфхчшъэюяёғқҳҷӣӯ",
        vowels: "аеиоуэюяёӣӯ",
    },
    Language {
        code: "udm",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяёӝӟӥӧӵ",
        vowels: "аеиоуыэюяёӥӧ",
    },
    Language {
        code: "xal",
        alpha: "абвгдежзийклмнопрстуфхцчшщъыьэюяҗңүһәө",
        vowels: "аеиоуыэюяүәө",
    },
];

/// Wörter, die `SimpleAccentor` für lateinische Varianten unverändert lässt
/// (SSML-Tags und englische Wörter in gemischtem Text).
const LATIN_IGNORE: &[&str] = &[
    "speak", "prosody", "break", "pitch", "rate", "slow", "fast", "medium", "high", "low",
];

/// Ein einfacher Vokabular-Akzentor für eine Sprache.
#[derive(Debug)]
struct Vocab {
    language: &'static Language,
    positions: HashMap<String, usize>,
}

impl Vocab {
    fn parse(data: &str, language: &'static Language, label: &str) -> Result<Self> {
        if data.is_empty() {
            return Err(Error::model_msg(format!("{label}: Datei ist leer")));
        }
        let mut positions = HashMap::new();
        for (line_no, chunk) in data.split_inclusive('\n').enumerate() {
            let line = chunk.strip_suffix('\n').unwrap_or(chunk);
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.is_empty() {
                continue;
            }
            let Some((word, position)) = line.split_once('\t') else {
                return Err(Error::model_msg(format!(
                    "{label}: Zeile {} hat kein Tab",
                    line_no + 1
                )));
            };
            if word.is_empty() || word.chars().any(char::is_uppercase) {
                return Err(Error::model_msg(format!(
                    "{label}: Wort {word:?} ist leer oder nicht klein geschrieben (Zeile {})",
                    line_no + 1
                )));
            }
            let position: usize = position.parse().map_err(|_| {
                Error::model_msg(format!(
                    "{label}: ungültige Position {position:?} in Zeile {}",
                    line_no + 1
                ))
            })?;
            if word.chars().nth(position).is_none() {
                return Err(Error::model_msg(format!(
                    "{label}: Position {position} außerhalb von {word:?} in Zeile {}",
                    line_no + 1
                )));
            }
            if positions.insert(word.to_owned(), position).is_some() {
                return Err(Error::model_msg(format!(
                    "{label}: {word:?} ist doppelt (Zeile {})",
                    line_no + 1
                )));
            }
        }
        Ok(Self {
            language,
            positions,
        })
    }
}

/// Sammlung optionaler einfacher Akzentoren aus `vocab-<lang>.tsv`-Dateien.
#[derive(Debug)]
pub(crate) struct SimpleAccentor {
    vocabs: HashMap<&'static str, Vocab>,
}

impl SimpleAccentor {
    /// Lädt vorhandene `vocab-<lang>.tsv`-Dateien aus `dir`; `None`, wenn keine
    /// vorhanden ist.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Io`] zurück, wenn eine vorhandene Datei nicht gelesen werden
    /// kann, und [`Error::Model`], wenn sie leer oder syntaktisch ungültig ist.
    pub(crate) fn load_optional(dir: &Path) -> Result<Option<Self>> {
        let mut vocabs = HashMap::new();
        for language in &LANGUAGES {
            let path = dir.join(format!("vocab-{}.tsv", language.code));
            let data = match fs::read_to_string(&path) {
                Ok(data) => data,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => return Err(io_at(path)(error)),
            };
            let label = path.display().to_string();
            let vocab = Vocab::parse(&data, language, &label)?;
            vocabs.insert(language.code, vocab);
        }
        if vocabs.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Self { vocabs }))
        }
    }

    #[cfg(test)]
    fn from_vocab(lang: &str, data: &str) -> Self {
        let language = LANGUAGES
            .iter()
            .find(|language| language.code == lang)
            .expect("Sprache in LANGUAGES");
        let vocab = Vocab::parse(data, language, lang).expect("gültiges Testvokabular");
        let mut vocabs = HashMap::new();
        vocabs.insert(language.code, vocab);
        Self { vocabs }
    }

    /// `true`, wenn für die Stimme ein geladenes Vokabular passt.
    pub(crate) fn supports_voice(&self, voice: &str) -> bool {
        let Some(prefix) = voice.split('_').next() else {
            return false;
        };
        match prefix {
            "aze" => self.vocabs.contains_key("aze_lat") || self.vocabs.contains_key("aze_cyr"),
            "uzb" => self.vocabs.contains_key("uzb_lat") || self.vocabs.contains_key("uzb_cyr"),
            other => self.vocabs.contains_key(other),
        }
    }

    /// Betont `text` für `voice`; `None`, wenn kein passendes Vokabular geladen ist.
    pub(crate) fn accent(&self, text: &str, voice: &str) -> Option<String> {
        let vocab = self.select(voice, text)?;
        let ignored = if vocab.language.code.ends_with("_lat") {
            LATIN_IGNORE
        } else {
            &[]
        };
        let mut out = String::with_capacity(text.len() + text.len() / 8);
        let mut word = String::new();
        for ch in text.chars() {
            if is_delimiter(ch) {
                if !word.is_empty() {
                    push_word(&mut out, &word, vocab, ignored);
                    word.clear();
                }
                out.push(ch);
            } else {
                word.push(ch);
            }
        }
        if !word.is_empty() {
            push_word(&mut out, &word, vocab, ignored);
        }
        Some(out)
    }

    fn select<'a>(&'a self, voice: &str, text: &str) -> Option<&'a Vocab> {
        let prefix = voice.split('_').next()?;
        let (latin, cyrillic) = match prefix {
            "aze" => ("aze_lat", "aze_cyr"),
            "uzb" => ("uzb_lat", "uzb_cyr"),
            _ => return self.vocabs.get(prefix),
        };
        let has_latin = self
            .vocabs
            .get(latin)
            .is_some_and(|vocab| contains_alpha(text, vocab.language));
        if has_latin {
            return self.vocabs.get(latin);
        }
        let has_cyrillic = self
            .vocabs
            .get(cyrillic)
            .is_some_and(|vocab| contains_alpha(text, vocab.language));
        if has_cyrillic {
            self.vocabs.get(cyrillic)
        } else {
            None
        }
    }
}

fn contains_alpha(text: &str, language: &Language) -> bool {
    text.chars().any(|ch| {
        ch.to_lowercase()
            .any(|lower| language.alpha.contains(lower))
    })
}

fn is_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '.' | ',' | '!' | '?' | ';' | ':' | '<' | '>' | '=' | '(' | ')' | '/' | '\\'
        )
}

fn push_word(out: &mut String, word: &str, vocab: &Vocab, ignored: &[&str]) {
    let parts: Vec<&str> = word.split('-').collect();
    if parts.len() == 1 {
        push_token(out, word, vocab, ignored);
    } else {
        for (index, part) in parts.iter().enumerate() {
            let token = if index + 1 < parts.len() {
                format!("{part}-")
            } else {
                (*part).to_owned()
            };
            push_token(out, &token, vocab, ignored);
        }
    }
}

fn push_token(out: &mut String, token: &str, vocab: &Vocab, ignored: &[&str]) {
    let lower: String = token.chars().flat_map(char::to_lowercase).collect();
    let clean: String = lower
        .chars()
        .filter(|ch| vocab.language.alpha.contains(*ch))
        .collect();
    let need = !clean.is_empty() && !ignored.iter().any(|word| *word == clean);
    if !need || lower.contains('+') {
        out.push_str(token);
        return;
    }
    if let Some(&position) = vocab.positions.get(&clean) {
        push_stressed(out, token, position);
        return;
    }
    match oov_stress(token, vocab.language) {
        Some(position) => push_stressed(out, token, position),
        None => out.push_str(token),
    }
}

fn oov_stress(raw: &str, language: &Language) -> Option<usize> {
    let lower: Vec<char> = raw.chars().flat_map(char::to_lowercase).collect();
    let vowel_ids: Vec<usize> = lower
        .iter()
        .enumerate()
        .filter_map(|(index, ch)| language.vowels.contains(*ch).then_some(index))
        .collect();
    if vowel_ids.is_empty() {
        return None;
    }
    if vowel_ids.len() == 1 {
        return vowel_ids.first().copied();
    }
    match language.code {
        "kat" => {
            if vowel_ids.len() <= 3 {
                vowel_ids.first().copied()
            } else {
                vowel_ids.get(vowel_ids.len() - 2).copied()
            }
        }
        "mdf" | "erz" => vowel_ids.first().copied(),
        "bel" => None,
        _ => vowel_ids.last().copied(),
    }
}

fn push_stressed(out: &mut String, raw: &str, position: usize) {
    let len = raw.chars().count();
    for (index, ch) in raw.chars().enumerate() {
        if index == position {
            out.push('+');
        }
        out.push(ch);
    }
    if position >= len {
        out.push('+');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_and_oov_rules_match_python_examples() {
        let bel = SimpleAccentor::from_vocab("bel", "прывітанне\t6\nсправы\t3\n");
        assert_eq!(
            bel.accent("Прывітанне, як справы?", "bel_anatoliy"),
            Some("Прывіт+анне, +як спр+авы?".to_owned())
        );

        let kaz = SimpleAccentor::from_vocab("kaz", "керек\t3\n");
        assert_eq!(
            kaz.accent("керек, бұл", "kaz_zhadyra"),
            Some("кер+ек, б+ұл".to_owned())
        );

        let kat = SimpleAccentor::from_vocab("kat", "და\t1\n");
        assert_eq!(
            kat.accent("გამარჯობა", "kat_vika"),
            Some("გამარჯ+ობა".to_owned())
        );
    }

    #[test]
    fn hyphen_existing_stress_and_ignored_words_are_preserved() {
        let aze = SimpleAccentor::from_vocab("aze_lat", "salam\t3\n");
        assert_eq!(
            aze.accent("Salam, slow-abi", "aze_gamat"),
            Some("Sal+am, slow-ab+i".to_owned())
        );
        assert_eq!(
            aze.accent("Са+лам", "aze_gamat"),
            None,
            "kyrillischer Text braucht die cyr-Variante"
        );
        let aze_cyr = SimpleAccentor::from_vocab("aze_cyr", "салам\t3\n");
        assert_eq!(
            aze_cyr.accent("Са+лам", "aze_gamat"),
            Some("Са+лам".to_owned())
        );
        let uzb = SimpleAccentor::from_vocab("uzb_lat", "salom\t3\n");
        assert_eq!(
            uzb.accent("Salom, dunyo", "uzb_anora"),
            Some("Sal+om, duny+o".to_owned())
        );
    }

    #[test]
    fn kat_rule_and_bel_oov() {
        let kat = SimpleAccentor::from_vocab("kat", "და\t1\n");
        assert_eq!(
            kat.accent("გამარჯობა, როგორ ხარ?", "kat_vika"),
            Some("გამარჯ+ობა, რ+ოგორ ხ+არ?".to_owned())
        );
        let bel = SimpleAccentor::from_vocab("bel", "справы\t3\n");
        assert_eq!(
            bel.accent("як справы", "bel_anatoliy"),
            Some("+як спр+авы".to_owned())
        );
        assert_eq!(
            bel.accent("справы", "bel_anatoliy"),
            Some("спр+авы".to_owned())
        );
    }
}
