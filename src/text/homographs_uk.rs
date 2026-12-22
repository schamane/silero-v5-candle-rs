//! Kontextregeln für ukrainische Homographen, deren Wörterbucheintrag nur eine
//! Lesart kennt.
//!
//! Das Wörterbuch enthält pro Oberfläche genau eine Betonung. Bei `замок`
//! (Schloss/Türschloss), `мука` (Qual/Mehl), `слова` (Genitiv Singular /
//! Nominativ Plural) und `книжки` (Genitiv Singular / Nominativ Plural) reicht
//! das nicht. Die Regeln hier greifen nur bei eindeutigen Kontextwörtern; ohne
//! Treffer bleibt die Wörterbuchbetonung stehen.
//!
//! Die Positionen sind 0-basierte Zeichenindizes in `Token::raw`, an denen der
//! `+`-Marker eingefügt wird.

use crate::text::tokens::{Token, word_bounds};

/// `true`, wenn `word` (klein geschrieben) ein Apostrophzeichen ist.
fn is_apostrophe(ch: char) -> bool {
    matches!(ch, '\'' | '\u{2018}' | '\u{2019}' | '\u{02bc}')
}

/// Vergleich eines Tokens mit einem Wort; typografische Apostrophe sind gleichwertig.
fn word_is(token: &Token, word: &str) -> bool {
    let Some((start, end)) = word_bounds(&token.clean) else {
        return false;
    };
    let clean = &token.clean[start..end];
    clean.len() == word.chars().count()
        && clean.iter().zip(word.chars()).all(|(actual, expected)| {
            *actual == expected || (is_apostrophe(*actual) && is_apostrophe(expected))
        })
}

/// Ein Nachbarwort in Richtung `direction` (+1 vorwärts, -1 rückwärts); Trenner
/// werden übersprungen.
fn neighbor(tokens: &[Token], index: usize, direction: isize, skip: usize) -> Option<&Token> {
    let mut remaining = skip;
    let mut cursor = index as isize;
    loop {
        cursor = cursor.checked_add(direction)?;
        let token = tokens.get(usize::try_from(cursor).ok()?)?;
        if !token.process {
            continue;
        }
        if remaining == 1 {
            return Some(token);
        }
        remaining -= 1;
    }
}

fn previous(tokens: &[Token], index: usize, skip: usize) -> Option<&Token> {
    neighbor(tokens, index, -1, skip)
}

fn next_word(tokens: &[Token], index: usize, skip: usize) -> Option<&Token> {
    neighbor(tokens, index, 1, skip)
}

fn any(token: Option<&Token>, words: &[&str]) -> bool {
    token.is_some_and(|token| words.iter().any(|word| word_is(token, word)))
}

const CASTLE_CUES: &[&str] = &[
    "старовинний",
    "давній",
    "середньовічний",
    "кам'яний",
    "лицарський",
    "королівський",
    "феодальний",
];

const FLOUR_CUES: &[&str] = &[
    "пшенична",
    "житня",
    "кукурудзяна",
    "вівсяна",
    "гречана",
    "борошняна",
    "мелена",
];

const PLURAL_CUES: &[&str] = &[
    "ці",
    "такі",
    "нові",
    "старі",
    "цікаві",
    "теплі",
    "щирі",
    "останні",
    "перші",
    "їхні",
    "наші",
    "ваші",
    "мої",
    "твої",
];

// `його`/`її` vor `слова` sind nicht eindeutig: `його слова звучали` ist
// Nominativ Plural, `немає його слова` dagegen Genitiv Singular. Die
// Plurallesart braucht deshalb ein zusätzliches Signal wie ein Pluralverb.
const WORD_PLURAL_VERBS: &[&str] = &[
    "звучали",
    "звучать",
    "лунали",
    "линуть",
    "прозвучали",
    "замовкли",
    "зворушили",
    "запам'яталися",
];

const BOOK_PLURAL_VERBS: &[&str] = &[
    "лежать",
    "стоять",
    "лежали",
    "стояли",
    "продаються",
    "вийшли",
    "допомагають",
    "зібрані",
];

/// Liefert die kontextabhängige Betonung für ein Homograph-Token.
///
/// Gibt `None` zurück, wenn das Token kein bekanntes Homograph ist oder der
/// Kontext keine eindeutige Lesart erzwingt.
pub(crate) fn override_position(tokens: &[Token], index: usize) -> Option<usize> {
    let token = tokens.get(index)?;
    if !token.process {
        return None;
    }

    let prev = previous(tokens, index, 1);
    let next = next_word(tokens, index, 1);
    let next2 = next_word(tokens, index, 2);

    if word_is(token, "замок") && any(prev, CASTLE_CUES) {
        return Some(1); // з+амок
    }

    if word_is(token, "мука")
        && (any(prev, FLOUR_CUES)
            || any(next, &["для"])
            || (any(next, &["годиться"]) && any(next2, &["для"])))
    {
        return Some(3); // мук+а
    }

    if word_is(token, "слова") && (any(prev, PLURAL_CUES) || any(next, WORD_PLURAL_VERBS)) {
        return Some(4); // слов+а
    }

    if word_is(token, "книжки") && (any(prev, PLURAL_CUES) || any(next, BOOK_PLURAL_VERBS)) {
        return Some(5); // книжк+и
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::accentor_uk::tokenize;

    fn chars(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    fn position(text: &str, word: &str) -> Option<usize> {
        let tokens = tokenize(&chars(text));
        let index = tokens
            .iter()
            .position(|token| token.process && word_is(token, word))
            .expect("Zielwort im Satz");
        override_position(&tokens, index)
    }

    #[test]
    fn castle_context_selects_castle_stress() {
        assert_eq!(position("старовинний замок", "замок"), Some(1));
        assert_eq!(position("кам’яний замок", "замок"), Some(1));
        assert_eq!(position("навісний замок", "замок"), None);
    }

    #[test]
    fn flour_context_selects_flour_stress() {
        assert_eq!(position("пшенична мука", "мука"), Some(3));
        assert_eq!(position("мука для випікання", "мука"), Some(3));
        assert_eq!(position("мука годиться для випікання", "мука"), Some(3));
        assert_eq!(position("гірка мука", "мука"), None);
    }

    #[test]
    fn word_plural_context_selects_plural_stress() {
        assert_eq!(position("його слова звучали", "слова"), Some(4));
        assert_eq!(position("ці слова", "слова"), Some(4));
        assert_eq!(position("немає слова", "слова"), None);
    }

    #[test]
    fn possessive_alone_does_not_force_plural() {
        assert_eq!(position("немає його слова", "слова"), None);
        assert_eq!(position("не чути її слова", "слова"), None);
        assert_eq!(position("я пам'ятаю його слова", "слова"), None);
    }

    #[test]
    fn book_plural_context_selects_plural_stress() {
        assert_eq!(position("ці книжки", "книжки"), Some(5));
        assert_eq!(position("нові книжки лежать", "книжки"), Some(5));
        assert_eq!(position("обкладинка книжки", "книжки"), None);
        assert_eq!(position("немає його книжки", "книжки"), None);
    }

    #[test]
    fn punctuation_and_case_do_not_break_context() {
        assert_eq!(position("Старовинний, замок!", "замок"), Some(1));
        assert_eq!(position("Старовинний «замок»", "замок"), Some(1));
        assert_eq!(position("Ці, книжки.", "книжки"), Some(5));
    }
}
