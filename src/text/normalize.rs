//! Textvorbereitung, Satzaufteilung und Symbol-IDs.
//!
//! Portiert `PartTTSModelMultiAcc_v3.prepare_text_input` und
//! `clean_star_text`; gearbeitet wird ausschließlich auf `Vec<char>`, damit
//! Indizes wie in Pythons Codepoint-Strings bleiben.

use std::borrow::Cow;
use std::collections::HashSet;

use crate::config::{Architecture, Config};

/// Ergebnis von `prepare_text_input`.
#[cfg_attr(
    not(feature = "test-util"),
    expect(unreachable_pub, reason = "nur mit `test-util` am Crate-Root sichtbar")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedText {
    /// Gefilterter Text mit `^`-Sternsyntax (v5) oder ASCII-Transliteration (v4_ua).
    pub sentence: Vec<char>,
    /// Nur für Tests (`tests/golden.rs`); die Pipeline liest dieses Feld nicht.
    /// Enthält bei v5 nur `[а-я\- ]`, bei v4_ua nur `[a-z1-9\- ]`.
    pub clean: Vec<char>,
    pub has_text: bool,
}

/// `prepare_text_input` für Klartext (kein Phonem-Modus).
pub(crate) fn prepare_text_input(config: &Config, text: &str) -> PreparedText {
    prepare_text_input_lang(config, text, None)
}

/// Wie [`prepare_text_input`], mit Sprachcode für die CIS-Umschreibung `ext_alph`.
pub(crate) fn prepare_text_input_lang(
    config: &Config,
    text: &str,
    lang: Option<&str>,
) -> PreparedText {
    if config.architecture() == Architecture::V4Ua {
        return prepare_v4_text_input(config, text);
    }
    if config.architecture() == Architecture::MykytaV2 {
        return prepare_mykyta_v2_text_input(config, text);
    }
    let allowed = config.allowed_chars();
    // Kleinschreibung und Zeichenersetzung wirken zeichenweise. Bei Paketen mit
    // `ext_alph` muss die Umschreibung sehen, ob ein Buchstabe außerhalb des
    // Sprachalphabets liegt; deshalb erst normalisieren, dann umschreiben, dann filtern.
    let filtered: String = if config.has_ext_alph() {
        let mut lowered = String::with_capacity(text.len());
        for ch in text.chars() {
            for lower in ch.to_lowercase() {
                lowered.push(map_v5_lower(lower, allowed));
            }
        }
        let converted = config.convert_ext_alph(&lowered, lang);
        converted
            .chars()
            .filter(|ch| allowed.contains(ch))
            .collect()
    } else {
        let mut filtered = String::with_capacity(text.len());
        for ch in text.chars() {
            for lower in ch.to_lowercase() {
                let lower = map_v5_lower(lower, allowed);
                if allowed.contains(&lower) {
                    filtered.push(lower);
                }
            }
        }
        filtered
    };
    let sentence = clean_star_text(&filtered);
    let clean: Vec<char> = sentence
        .iter()
        .copied()
        .filter(|ch| matches!(ch, 'а'..='я' | '-' | ' '))
        .collect();
    // `sentence` ist bereits auf `symbols[3:]` gefiltert. Jeder Buchstabe daraus
    // ist Text; für `v5_cis_ext` zählen so auch `і/ї/є/ґ`.
    let has_text = sentence.iter().any(|ch| ch.is_alphabetic());
    PreparedText {
        sentence,
        clean,
        has_text,
    }
}

/// Wie [`prepare_text_input_lang`] für v5, aber `*` toggelt den Fokus und bleibt
/// nicht im Text. Liefert je Zeichen von `prepared.sentence` ein Fokus-Flag.
///
/// Die Normalisierung läuft in derselben Reihenfolge wie ohne Markup, sodass
/// die Flags auch nach `—`-Abbildung, `^`-Syntax und Zeichenfilter auf die
/// richtigen Sequenztoken zeigen.
pub(crate) fn prepare_marked_text_input(
    config: &Config,
    marked: &str,
    lang: Option<&str>,
) -> (PreparedText, Vec<bool>) {
    debug_assert_eq!(
        config.architecture(),
        Architecture::V5,
        "Fokus-Markup wird nur für v5-Pakete vorbereitet"
    );
    let allowed = config.allowed_chars();
    let marked_chars: Vec<char> = marked.chars().collect();
    let word_focus = star_focus_flags(&marked_chars);
    let mut pairs: Vec<(char, bool)> = Vec::with_capacity(marked_chars.len());
    for (index, &ch) in marked_chars.iter().enumerate() {
        if ch == '*' {
            continue;
        }
        let focus = word_focus.get(index).copied().unwrap_or(false);
        for lower in ch.to_lowercase() {
            pairs.push((map_v5_lower(lower, allowed), focus));
        }
    }
    if config.has_ext_alph() {
        let outside = pairs
            .iter()
            .any(|(ch, _)| ch.is_alphabetic() && !config.is_in_alphabet(*ch));
        if outside {
            let mut converted = Vec::with_capacity(pairs.len());
            for (ch, flag) in pairs {
                match config.ext_alph_char(ch, lang) {
                    Some(target) => converted.extend(target.chars().map(|ch| (ch, flag))),
                    None => converted.push((ch, flag)),
                }
            }
            pairs = converted;
        }
    }
    pairs.retain(|(ch, _)| allowed.contains(ch));
    let cleaned = clean_star_text_pairs(pairs);
    let sentence: Vec<char> = cleaned.iter().map(|(ch, _)| *ch).collect();
    let flags: Vec<bool> = cleaned.iter().map(|(_, flag)| *flag).collect();
    let clean: Vec<char> = sentence
        .iter()
        .copied()
        .filter(|ch| matches!(ch, 'а'..='я' | '-' | ' '))
        .collect();
    let has_text = sentence.iter().any(|ch| ch.is_alphabetic());
    (
        PreparedText {
            sentence,
            clean,
            has_text,
        },
        flags,
    )
}

/// Fokus-Flags je Zeichen: Ein Stern wirkt nur auf sein eigenes
/// Leerzeichen-getrenntes Wort (Python: `focus_words`), nicht auf den Rest.
fn star_focus_flags(chars: &[char]) -> Vec<bool> {
    let mut flags = vec![false; chars.len()];
    let mut start = 0;
    while start < chars.len() {
        while start < chars.len() && chars[start].is_whitespace() {
            start += 1;
        }
        let mut end = start;
        while end < chars.len() && !chars[end].is_whitespace() {
            end += 1;
        }
        if chars[start..end].contains(&'*') {
            for (index, &ch) in chars.iter().enumerate().take(end).skip(start) {
                if ch != '*' {
                    flags[index] = true;
                }
            }
        }
        start = end;
    }
    flags
}

/// Kleinschreibung und Zeichenersetzung des v5-Frontends.
fn map_v5_lower(lower: char, allowed: &HashSet<char>) -> char {
    match lower {
        // RU kennt `–`; CIS nur `—`. Beide Pakete haben keinen Platz für
        // das jeweils andere Zeichen, also auf das vorhandene abbilden.
        '\u{2014}' if allowed.contains(&'\u{2013}') => '\u{2013}', // — -> –
        '\u{2013}' if allowed.contains(&'\u{2014}') => '\u{2014}', // – -> —
        '\u{2011}' => '-',                                         // ‑ -> -
        // Typografische Apostrophe; CIS hat `'` im Alphabet.
        '\u{2018}' | '\u{2019}' | '\u{02BC}' if allowed.contains(&'\'') => '\'',
        other => other,
    }
}

/// Textfrontend des dedizierten `v4_ua`-Pakets.
///
/// Entspricht `prepare_text_input` aus dem TorchScript-Paket: Kleinschreibung,
/// `—` -> `–` (das anschließend aus dem Alphabet fällt), `‑` -> `-`, Filter auf
/// `source_symbols[3:]`, Whitespace kollabieren, transliterieren und die
/// `clean`-Fassung aus `[a-z1-9- ]` bilden. `^` und typografische Apostrophe
/// gehören nicht zum v4-Alphabet und werden entfernt.
fn prepare_v4_text_input(config: &Config, text: &str) -> PreparedText {
    let allowed = config.source_allowed_chars();
    let mut filtered = String::with_capacity(text.len());
    for ch in text.chars() {
        for lower in ch.to_lowercase() {
            let mapped = match lower {
                '\u{2014}' => '\u{2013}', // — -> –; v4 entfernt danach beide
                '\u{2011}' => '-',        // ‑ -> -
                // Python filtert `\n` und `\t` als unbekannte Zeichen; für Wörter
                // ist ein Leerzeichen die brauchbare Abbildung (bewusste Abweichung).
                ch if ch.is_whitespace() => ' ',
                other => other,
            };
            if allowed.contains(&mapped) {
                filtered.push(mapped);
            }
        }
    }
    let filtered = collapse_whitespace(&filtered);
    let sentence: String = filtered
        .chars()
        .map(|ch| config.transliterate(ch))
        .collect();
    let clean: Vec<char> = sentence
        .chars()
        .filter(|ch| matches!(ch, 'a'..='z' | '1'..='9' | '-' | ' '))
        .collect();
    let has_text = clean.iter().any(|ch| *ch != ' ');
    PreparedText {
        sentence: sentence.chars().collect(),
        clean,
        has_text,
    }
}

/// Textfrontend des `mykyta_v2`-Pakets.
///
/// Entspricht `prepare_text_input` aus dem Paket: Kleinschreibung, Filter auf
/// `symbols[2:]`, Whitespace kollabieren. Das Paket ergänzt vor dem `~` einen
/// Punkt, wenn der Text nicht mit `.`, `!` oder `?` endet; das macht
/// [`crate::config::Config::sequence`], das auch den Schlusspunkt nach
/// Konsonanten anpasst.
fn prepare_mykyta_v2_text_input(config: &Config, text: &str) -> PreparedText {
    let allowed = config.allowed_chars();
    let mut filtered = String::with_capacity(text.len());
    for ch in text.chars() {
        for lower in ch.to_lowercase() {
            if allowed.contains(&lower) {
                filtered.push(lower);
            }
        }
    }
    let sentence = collapse_whitespace(&filtered);
    let sentence: Vec<char> = sentence.chars().collect();
    let clean: Vec<char> = sentence
        .iter()
        .copied()
        .filter(|ch| ch.is_alphabetic())
        .collect();
    let has_text = !clean.is_empty();
    PreparedText {
        sentence,
        clean,
        has_text,
    }
}

/// Normalisiert ukrainische Eingabetext vor der Betonung und dem Textfrontend.
///
/// `U+0301` nach einem ukrainischen Vokal wird zu `+` vor diesem Vokal; `i`/`I`
/// (lateinisch) werden zu `і`/`І`. Andere Zeichen bleiben unverändert. Der
/// russische Pfad ruft die Funktion nicht auf.
pub(crate) fn normalize_ukrainian_input(text: &str) -> Cow<'_, str> {
    if !text.chars().any(|ch| matches!(ch, '\u{0301}' | 'i' | 'I')) {
        return Cow::Borrowed(text);
    }
    let mut out: Vec<char> = Vec::with_capacity(text.chars().count());
    for ch in text.chars() {
        match ch {
            '\u{0301}' => {
                if let Some(&previous) = out.last()
                    && is_ukrainian_vowel(previous)
                    && !(out.len() >= 2 && out[out.len() - 2] == '+')
                {
                    let at = out.len() - 1;
                    out.insert(at, '+');
                }
            }
            'i' => out.push('і'),
            'I' => out.push('І'),
            other => out.push(other),
        }
    }
    Cow::Owned(out.into_iter().collect())
}

fn is_ukrainian_vowel(ch: char) -> bool {
    matches!(
        ch,
        'а' | 'е'
            | 'є'
            | 'и'
            | 'і'
            | 'ї'
            | 'о'
            | 'у'
            | 'ю'
            | 'я'
            | 'А'
            | 'Е'
            | 'Є'
            | 'И'
            | 'І'
            | 'Ї'
            | 'О'
            | 'У'
            | 'Ю'
            | 'Я'
    )
}

/// Liefert sichtbare Hinweise zu ukrainischem Eingabetext.
///
/// Russische Buchstaben (`ы`, `э`, `ъ`, `ё`) werden gemeldet, weil die
/// ukrainischen Modelle sie anders aussprechen oder verwerfen. Lateinische
/// Buchstaben außer `i`/`I` und Ziffern fallen im Textfrontend weg; `U+0301`
/// und lateinisches `i` werden normalisiert. Der Aufrufer entscheidet, ob und
/// wie er die Hinweise anzeigt.
#[must_use]
pub fn ukrainian_input_warnings(text: &str) -> Vec<String> {
    let mut russian: Vec<char> = Vec::new();
    let mut latin: Vec<char> = Vec::new();
    let mut digits = false;
    let mut combining_acute = false;
    let mut latin_i = false;
    for ch in text.chars() {
        let lower = ch.to_lowercase().next().unwrap_or(ch);
        if matches!(lower, 'ы' | 'э' | 'ъ' | 'ё') {
            if !russian.contains(&lower) {
                russian.push(lower);
            }
        } else if ch.is_ascii_digit() {
            digits = true;
        } else if matches!(ch, 'i' | 'I') {
            latin_i = true;
        } else if ch.is_ascii_alphabetic() {
            let lower = ch.to_ascii_lowercase();
            if !latin.contains(&lower) {
                latin.push(lower);
            }
        } else if ch == '\u{0301}' {
            combining_acute = true;
        }
    }
    let mut warnings = Vec::new();
    if combining_acute {
        warnings.push(
            "Combining acute U+0301 is normalized to '+' before the stressed vowel".to_owned(),
        );
    }
    if latin_i {
        warnings.push("Latin 'i' is normalized to Ukrainian 'і'".to_owned());
    }
    if !russian.is_empty() {
        let list = russian
            .iter()
            .map(char::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "Russian-only letters in Ukrainian text: {list} (use Ukrainian letters)"
        ));
    }
    if !latin.is_empty() {
        let list = latin
            .iter()
            .map(char::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        warnings.push(format!(
            "Latin letters are ignored by the Ukrainian text frontend: {list}"
        ));
    }
    if digits {
        warnings.push("Digits are ignored by the Ukrainian text frontend".to_owned());
    }
    warnings
}

/// `clean_star_text`: kollabiert Whitespace, entfernt Leerzeichen um `^` und
/// fasst `^^` zusammen.
pub(crate) fn clean_star_text(text: &str) -> Vec<char> {
    let mut work = String::with_capacity(text.len() + 1);
    for ch in text.chars() {
        if ch == '^' {
            work.push_str(" ^");
        } else {
            work.push(ch);
        }
    }
    let collapsed = collapse_whitespace(&work);
    let without_space = collapse_carets(&collapsed.replace("^ ", "^"));
    let mut trimmed = without_space.trim();
    if let Some(rest) = trimmed.strip_suffix('^') {
        trimmed = rest;
    }
    trimmed.trim().chars().collect()
}

/// Wie [`clean_star_text`], trägt aber ein Fokus-Flag je Zeichen mit.
fn clean_star_text_pairs(chars: Vec<(char, bool)>) -> Vec<(char, bool)> {
    let mut work = Vec::with_capacity(chars.len() + 1);
    for (ch, flag) in chars {
        if ch == '^' {
            work.push((' ', flag));
            work.push(('^', flag));
        } else {
            work.push((ch, flag));
        }
    }
    let mut collapsed = Vec::with_capacity(work.len());
    let mut space = false;
    for (ch, flag) in work {
        if ch.is_whitespace() {
            if !space {
                collapsed.push((' ', flag));
                space = true;
            }
        } else {
            collapsed.push((ch, flag));
            space = false;
        }
    }
    let mut without_space = Vec::with_capacity(collapsed.len());
    let mut index = 0;
    while index < collapsed.len() {
        if collapsed[index].0 == '^' && collapsed.get(index + 1).is_some_and(|(ch, _)| *ch == ' ') {
            without_space.push(collapsed[index]);
            index += 2;
        } else {
            without_space.push(collapsed[index]);
            index += 1;
        }
    }
    let mut carets = Vec::with_capacity(without_space.len());
    let mut caret = false;
    for (ch, flag) in without_space {
        if ch == '^' {
            if !caret {
                carets.push((ch, flag));
                caret = true;
            }
        } else {
            carets.push((ch, flag));
            caret = false;
        }
    }
    let mut trimmed = trim_pairs(&carets);
    if trimmed.last().is_some_and(|(ch, _)| *ch == '^') {
        trimmed = &trimmed[..trimmed.len() - 1];
    }
    trim_pairs(trimmed).to_vec()
}

fn trim_pairs(chars: &[(char, bool)]) -> &[(char, bool)] {
    let start = chars
        .iter()
        .position(|(ch, _)| !ch.is_whitespace())
        .unwrap_or(chars.len());
    let end = chars
        .iter()
        .rposition(|(ch, _)| !ch.is_whitespace())
        .map_or(start, |index| index + 1);
    &chars[start..end]
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !space {
                out.push(' ');
                space = true;
            }
        } else {
            out.push(ch);
            space = false;
        }
    }
    out.trim().to_string()
}

fn collapse_carets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut caret = false;
    for ch in text.chars() {
        if ch == '^' {
            if !caret {
                out.push('^');
                caret = true;
            }
        } else {
            out.push(ch);
            caret = false;
        }
    }
    out
}

/// Satzaufteilung in Chunks (400 Zeichen, Codepoints); `scripts/export_silero.py`
/// spiegelt sie für die Goldens.
#[must_use]
pub fn split_chunks(text: &str, limit: usize) -> Vec<String> {
    split_chunks_with_cut(text, limit, |_| |_, cut| cut)
}

/// Wie [`split_chunks`], aber `make_adjust` baut je Satz einen Schnitt-Anpasser,
/// der einen absoluten Schnitt verschieben darf, etwa um eine `v5_6`-Fokusgruppe
/// nicht zu zerteilen. Der Anpasser erhält `(chunk_start, cut)` in Zeichenindizes
/// des getrimmten Satzes und liefert den neuen absoluten Schnitt.
pub(crate) fn split_chunks_with_cut<M, A>(
    text: &str,
    limit: usize,
    mut make_adjust: M,
) -> Vec<String>
where
    M: FnMut(&[char]) -> A,
    A: FnMut(usize, usize) -> usize,
{
    let limit = limit.max(3);
    let mut chunks = Vec::new();
    for sentence in split_sentences(text) {
        let chars: Vec<char> = sentence.trim().chars().collect();
        let mut adjust = make_adjust(&chars);
        let mut start = 0;
        while chars.len() - start > limit {
            let rest = &chars[start..];
            let mut cut = last_substring(rest, &[',', ' '], limit)
                .max(last_substring(rest, &[';', ' '], limit))
                .max(last_substring(rest, &[' ', '—', ' '], limit));
            if cut < limit / 3 {
                cut = last_substring(rest, &[' '], limit);
            }
            if cut < limit / 3 {
                cut = limit;
            }
            let cut = adjust(start, start + cut).clamp(start + 1, chars.len()) - start;
            let head: String = rest[..cut].iter().collect();
            let head = head.trim();
            if !head.is_empty() {
                chunks.push(head.to_string());
            }
            // Trennzeichen am Chunk-Anfang gehören zum Schnitt, nicht zum Rest.
            let skip = rest[cut..]
                .iter()
                .position(|ch| !matches!(ch, ' ' | ',' | ';'))
                .unwrap_or(rest.len() - cut);
            start += cut + skip;
        }
        let tail: String = chars[start..].iter().collect();
        let tail = tail.trim();
        if !tail.is_empty() {
            chunks.push(tail.to_string());
        }
    }
    chunks
}

/// `SENTENCE_SPLIT = (?<=[.!?…])\s+|\n+`.
fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        let boundary = if matches!(chars[i], '.' | '!' | '?' | '…') {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            (j > i + 1).then_some((i + 1, j))
        } else if chars[i] == '\n' {
            let mut j = i;
            while j < chars.len() && chars[j] == '\n' {
                j += 1;
            }
            Some((i, j))
        } else {
            None
        };
        if let Some((end, next)) = boundary {
            pieces.push(chars[start..end].iter().collect());
            start = next;
            i = next;
        } else {
            i += 1;
        }
    }
    if start < chars.len() {
        pieces.push(chars[start..].iter().collect());
    }
    pieces
}

/// Letzter Startindex von `needle` mit `start + needle.len() <= limit`.
fn last_substring(chars: &[char], needle: &[char], limit: usize) -> usize {
    let mut found = 0;
    if needle.is_empty() || chars.len() < needle.len() || limit < needle.len() {
        return found;
    }
    let max_start = (chars.len() - needle.len()).min(limit - needle.len());
    for start in 0..=max_start {
        if chars[start..start + needle.len()] == needle[..] {
            found = start;
        }
    }
    found
}

/// Enthält `text` ein Zeichen, das `has_text` zählt (`а-я` oder `ё` nach `lower()`)?
#[must_use]
pub fn has_cyrillic(text: &str) -> bool {
    text.chars().any(|ch| ch.to_lowercase().any(is_text_char))
}

/// Buchstaben, die als Sprache zählen: `а-я` und `ё` (nach `lower()`).
fn is_text_char(ch: char) -> bool {
    matches!(ch, 'а'..='я' | 'ё')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_at_sentence_boundaries() {
        assert_eq!(
            split_chunks("Привет! Как дела? Хорошо.", 400),
            vec!["Привет!", "Как дела?", "Хорошо."]
        );
        assert_eq!(
            split_chunks("Первая строка\nВторая", 400),
            vec!["Первая строка", "Вторая"]
        );
        assert_eq!(split_chunks("Привет… и что", 400), vec!["Привет…", "и что"]);
    }

    #[test]
    fn breaks_overlong_chunks_at_commas() {
        let text = format!("{}, и ещё немного текста.", "а".repeat(300));
        let chunks = split_chunks(&text, 400);
        assert_eq!(chunks.len(), 1);
        let text = format!(
            "{}, {}, и ещё немного текста.",
            "а".repeat(250),
            "б".repeat(250)
        );
        let chunks = split_chunks(&text, 400);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 400));
    }

    #[test]
    fn tiny_limits_still_make_progress() {
        assert_eq!(
            split_chunks("abcdef", 0),
            vec!["abc".to_string(), "def".to_string()]
        );
    }

    #[test]
    fn long_unbroken_sentence_splits_at_the_limit() {
        let text = "а".repeat(1000);
        let chunks = split_chunks(&text, 400);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 400));
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn cyrillic_filter_counts_yo() {
        assert!(has_cyrillic("Привет"));
        assert!(has_cyrillic("Ёж"));
        assert!(has_cyrillic("ё"));
        assert!(has_cyrillic("Ё!"));
        assert!(!has_cyrillic("hello 123"));
        assert!(!has_cyrillic("!?."));
        assert!(!has_cyrillic(""));
    }

    /// Liest `models/silero-v5-ru/config.json` über `Config::load`, weil nur dort die
    /// Lookup-Tabellen entstehen. Fehlt die Datei, wird übersprungen, mit
    /// `SILERO_REQUIRE_GOLDEN` panikt der Test stattdessen.
    fn model_config() -> Option<Config> {
        use std::io::Write;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/silero-v5-ru/config.json");
        if !path.is_file() {
            if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
                panic!(
                    "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
                    path.display()
                );
            }
            let _ = writeln!(std::io::stderr(), "SKIP: {} fehlt", path.display());
            return None;
        }
        Some(Config::load(&path).unwrap_or_else(|err| panic!("config.json lädt nicht: {err}")))
    }

    fn cis_config() -> Option<Config> {
        use std::io::Write;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/silero-v5-cis-ext/config.json");
        if !path.is_file() {
            let _ = writeln!(std::io::stderr(), "SKIP: {} fehlt", path.display());
            return None;
        }
        Some(Config::load(&path).unwrap_or_else(|err| panic!("config.json lädt nicht: {err}")))
    }

    fn v4_config() -> Option<Config> {
        use std::io::Write;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models/silero-v4-ua/config.json");
        if !path.is_file() {
            if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
                panic!(
                    "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
                    path.display()
                );
            }
            let _ = writeln!(std::io::stderr(), "SKIP: {} fehlt", path.display());
            return None;
        }
        Some(Config::load(&path).unwrap_or_else(|err| panic!("config.json lädt nicht: {err}")))
    }

    fn mykyta_v2_config() -> Option<Config> {
        use std::io::Write;
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2/config.json");
        if !path.is_file() {
            if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
                panic!(
                    "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
                    path.display()
                );
            }
            let _ = writeln!(std::io::stderr(), "SKIP: {} fehlt", path.display());
            return None;
        }
        Some(Config::load(&path).unwrap_or_else(|err| panic!("config.json lädt nicht: {err}")))
    }

    fn as_string(chars: &[char]) -> String {
        chars.iter().collect()
    }

    #[test]
    fn empty_input_stays_empty() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "");
        assert_eq!(as_string(&prepared.sentence), "");
        assert_eq!(as_string(&prepared.clean), "");
        assert!(!prepared.has_text);
        assert!(clean_star_text("").is_empty());
        assert!(split_chunks("", 400).is_empty());
        // Nur Whitespace ergibt keinen Chunk.
        assert!(split_chunks("  \n  ", 400).is_empty());
        assert!(!has_cyrillic(""));
    }

    #[test]
    fn tabs_and_newlines_collapse_in_clean_star_text() {
        assert_eq!(as_string(&clean_star_text("a\t\tb\n\nc")), "a b c");
        assert_eq!(as_string(&clean_star_text("\n\tx\t")), "x");
    }

    /// Pinnt Ist-Verhalten: `prepare_text_input` filtert Tab und Zeilenumbruch
    /// (sie stehen nicht in `symbols`), bevor `clean_star_text` sie zu Leerzeichen
    /// machen könnte. Ein Tab mitten im Satz verschwindet also ersatzlos.
    #[test]
    fn tab_inside_sentence_is_dropped_by_prepare() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "привет\tмир");
        assert_eq!(as_string(&prepared.sentence), "приветмир");
    }

    /// Pinnt Ist-Verhalten der `^`-Syntax: Vor jedem `^` steht genau ein Leerzeichen,
    /// das Leerzeichen danach fällt weg, `^^` wird zu `^`, und ein nachgestelltes
    /// `^` entfällt.
    #[test]
    fn caret_syntax_through_clean_star_text() {
        assert_eq!(as_string(&clean_star_text("a^b")), "a ^b");
        assert_eq!(as_string(&clean_star_text("a ^ b")), "a ^b");
        assert_eq!(as_string(&clean_star_text("a^^b")), "a ^b");
        assert_eq!(as_string(&clean_star_text("abc^")), "abc");
        assert_eq!(as_string(&clean_star_text("^")), "");
        assert_eq!(as_string(&clean_star_text("^abc")), "^abc");
    }

    fn v5_config_with_symbols(with_caret: bool) -> Config {
        let mut symbols = String::from("_~|абвгдежзийклмнопрстуфхцчшщъыьэюяё ");
        if with_caret {
            symbols.push('^');
        }
        let symbol_to_id: std::collections::HashMap<String, u32> = symbols
            .chars()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        Config::from_json(
            &serde_json::json!({
                "symbols": symbols,
                "symbol_to_id": symbol_to_id,
                "speakers": {"baya": 0},
                "sample_rate": 48000,
                "n_fft": 2400,
                "hop_length": 600,
                "win_length": 2400,
                "max_positions": 5000
            })
            .to_string(),
            "caret-test.json",
        )
        .expect("Testconfig")
    }

    #[test]
    fn caret_is_kept_only_when_the_model_has_the_symbol() {
        let config = v5_config_with_symbols(false);
        assert!(!config.allowed_chars().contains(&'^'));
        for text in ["^abc", "2^10 это много"] {
            let prepared = prepare_text_input(&config, text);
            config
                .sequence(&prepared.sentence)
                .unwrap_or_else(|error| panic!("{text:?}: {error}"));
        }
        let prepared = prepare_text_input(&config, "2^10 это много");
        assert_eq!(as_string(&prepared.sentence), "это много");

        let with_caret = v5_config_with_symbols(true);
        assert!(with_caret.allowed_chars().contains(&'^'));
        let prepared = prepare_text_input(&with_caret, "^это");
        assert_eq!(as_string(&prepared.sentence), "^это");
        with_caret
            .sequence(&prepared.sentence)
            .expect("^ hat eine ID");
    }

    #[test]
    fn marked_input_keeps_focus_aligned_with_normalized_text() {
        let config = Config::from_json(
            r#"{
                "symbols": "_~|данет–… ",
                "symbol_to_id": {
                    "_": 0, "~": 1, "|": 2, "д": 3, "а": 4, "н": 5,
                    "е": 6, "т": 7, "–": 8, "…": 9, " ": 10
                },
                "speakers": {"baya": 0},
                "sample_rate": 48000,
                "n_fft": 2400,
                "hop_length": 600,
                "win_length": 2400,
                "max_positions": 5000
            }"#,
            "focus-test.json",
        )
        .expect("Testconfig");
        let (prepared, flags) = prepare_marked_text_input(&config, "Да — *нет*", None);
        let plain = prepare_text_input_lang(&config, "Да — нет", None);
        assert_eq!(prepared, plain, "Markup-Normalisierung wie Klartext");
        assert_eq!(
            prepared.sentence.iter().collect::<String>(),
            "да – нет",
            "Gedankenstrich auf das vorhandene Symbol abgebildet"
        );
        assert_eq!(
            flags,
            vec![false, false, false, false, false, true, true, true],
            "Fokus liegt auf нет"
        );

        let (_, flags) = prepare_marked_text_input(&config, "*нет* нет", None);
        assert_eq!(
            flags,
            vec![true, true, true, false, false, false, false],
            "nur das erste нет ist fokussiert"
        );

        // Ein einzelner Stern zwischen Wörtern fokussiert nicht den Rest.
        let (prepared, flags) = prepare_marked_text_input(&config, "да * нет", None);
        assert_eq!(prepared.sentence.iter().collect::<String>(), "да нет");
        assert!(
            flags.iter().all(|flag| !*flag),
            "losgelöster Stern darf keinen Fokus setzen: {flags:?}"
        );

        // Ein Stern am Wort fokussiert nur dieses Wort, wie in Python.
        let (_, flags) = prepare_marked_text_input(&config, "да *нет", None);
        assert_eq!(
            flags,
            vec![false, false, false, true, true, true],
            "Stern fokussiert nur нет"
        );
    }

    #[test]
    fn uppercase_yo_is_lowercased_and_counts_as_text() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "Ёж");
        assert_eq!(as_string(&prepared.sentence), "ёж");
        // `clean` führt nur `а-я`, `-` und Leerzeichen; `ё` fällt dort heraus.
        assert_eq!(as_string(&prepared.clean), "ж");
        assert!(prepared.has_text);
        assert_eq!(as_string(&prepare_text_input(&config, "ЁЖ").sentence), "ёж");
    }

    #[test]
    fn ukrainian_normalization_handles_acute_and_latin_i() {
        assert_eq!(
            normalize_ukrainian_input("молоко\u{0301}").as_ref(),
            "молок+о"
        );
        assert_eq!(
            normalize_ukrainian_input("Привiт, Iрина").as_ref(),
            "Привіт, Ірина"
        );
        assert_eq!(normalize_ukrainian_input("мо+локо").as_ref(), "мо+локо");
        assert_eq!(normalize_ukrainian_input("\u{0301}").as_ref(), "");
        assert!(matches!(
            normalize_ukrainian_input("Привіт"),
            Cow::Borrowed("Привіт")
        ));
    }

    #[test]
    fn ukrainian_frontends_receive_normalized_input() {
        let text = normalize_ukrainian_input("Привiт, молоко\u{0301}!");
        if let Some(config) = cis_config() {
            assert_eq!(
                as_string(&prepare_text_input(&config, &text).sentence),
                "привіт, молок+о!"
            );
        }
        if let Some(config) = v4_config() {
            let sentence = as_string(&prepare_text_input(&config, &text).sentence);
            assert!(
                sentence.contains("priv8t") && sentence.contains("molok+o"),
                "v4: {sentence:?}"
            );
        }
    }

    #[test]
    fn ukrainian_input_warnings_report_russian_latin_digits_and_acute() {
        let warnings = ukrainian_input_warnings("Привiт, ыэъё, abc 123, молоко\u{0301}");
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("Russian-only letters") && warning.contains('ы')),
            "warnings: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|warning| warning.contains("Latin 'i'")),
            "warnings: {warnings:?}"
        );
        assert!(
            warnings
                .iter()
                .any(|warning| warning.contains("Latin letters") && warning.contains('a')),
            "warnings: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|warning| warning.contains("Digits")),
            "warnings: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|warning| warning.contains("U+0301")),
            "warnings: {warnings:?}"
        );
        assert!(ukrainian_input_warnings("Привіт, світе").is_empty());
    }

    /// Pinnt Ist-Verhalten: Kombinierende Zeichen fehlen in `symbols` und fallen
    /// ersatzlos weg, ohne vorherige Unicode-Normalisierung. Das zerlegte `ё`
    /// (`е` + U+0308) wird damit zu `е`.
    #[test]
    fn combining_marks_are_dropped() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "е\u{0308}ж");
        assert_eq!(as_string(&prepared.sentence), "еж");
        assert_eq!(as_string(&prepared.clean), "еж");
        assert!(prepared.has_text);
        let only_mark = prepare_text_input(&config, "\u{0301}");
        assert!(only_mark.sentence.is_empty());
        assert!(!only_mark.has_text);
    }

    #[test]
    fn punctuation_only_sentence_has_no_text() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "!?.,;:");
        assert_eq!(as_string(&prepared.sentence), "!?.,;:");
        assert!(prepared.clean.is_empty());
        assert!(!prepared.has_text);
        assert!(!has_cyrillic("!?.,;:"));
        assert_eq!(split_chunks("!?.", 400), vec!["!?."]);
    }

    /// Ein Chunk aus nur `Ё!` passt zum Chunk-Filter und zu `has_text`.
    #[test]
    fn yo_only_chunk_passes_chunk_filter() {
        let Some(config) = model_config() else { return };
        let chunks = split_chunks("Ё!", 400);
        assert_eq!(chunks, vec!["Ё!"]);
        for chunk in &chunks {
            assert!(has_cyrillic(chunk), "Chunk {chunk:?} fehlt im Filter");
            assert!(prepare_text_input(&config, chunk).has_text);
        }
    }

    /// Chunk-Filter und `has_text` stimmen für alle Texte überein.
    #[test]
    fn chunk_filter_agrees_with_has_text() {
        let Some(config) = model_config() else { return };
        for text in ["Ё!", "ё", "Привет", "hello", "-", "- — !", "!?.", "1, 2"] {
            assert_eq!(
                has_cyrillic(text),
                prepare_text_input(&config, text).has_text,
                "Text {text:?}"
            );
        }
    }

    #[test]
    fn prepare_filters_latin_and_digits() {
        let Some(config) = model_config() else { return };
        let prepared = prepare_text_input(&config, "Привет, world 2026 — да!");
        assert_eq!(
            prepared.sentence.iter().collect::<String>(),
            "привет, – да!"
        );
        assert_eq!(prepared.clean.iter().collect::<String>(), "привет  да");
        assert!(prepared.has_text);
    }

    /// `v5_cis` hat `!` und `'` im Alphabet, aber nicht in `symbols[3:]`;
    /// `–` fehlt dort ganz. Beides wird auf ein vorhandenes Symbol abgebildet.
    #[test]
    fn cis_keeps_apostrophes_exclamations_and_dashes() {
        let Some(config) = cis_config() else { return };
        let prepared = prepare_text_input(&config, "Пір’я! У кого – з вірності.");
        assert_eq!(as_string(&prepared.sentence), "пір'я! у кого — з вірності.");
        assert!(prepared.has_text);
        assert!(prepare_text_input(&config, "Їжак").has_text);
    }

    #[test]
    fn cis_ext_alph_converts_languages_before_filtering() {
        let Some(config) = cis_config() else { return };
        if !config.has_ext_alph() {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "SKIP: CIS config has no ext_alph");
            return;
        }
        let aze = prepare_text_input_lang(&config, "Salam, necəsən?", Some("aze"));
        assert_eq!(as_string(&aze.sentence), "салам, неҹәсән?");
        assert!(aze.has_text);
        let kat = prepare_text_input_lang(&config, "გამარჯობა, როგორ ხარ?", Some("kat"));
        assert_eq!(as_string(&kat.sentence), "гамарджоба, рогор хар?");
        let hye = prepare_text_input_lang(&config, "Բարեւ, ինչպես ես։", Some("hye"));
        assert_eq!(as_string(&hye.sentence), "бареву, инчпевс евс");
        let uz = prepare_text_input_lang(&config, "Salom, qalaysiz?", Some("uzb"));
        assert_eq!(as_string(&uz.sentence), "салом, қалайсиз?");
        let ukr = prepare_text_input_lang(&config, "Salam", Some("ukr"));
        assert!(!ukr.has_text);
        let cyr = prepare_text_input_lang(&config, "салам", Some("aze"));
        assert_eq!(as_string(&cyr.sentence), "салам");
        assert_eq!(
            as_string(&prepare_text_input(&config, "салам").sentence),
            "салам"
        );
    }

    #[test]
    fn hyphen_only_is_empty_text() {
        let Some(config) = model_config() else { return };
        assert!(!prepare_text_input(&config, "-").has_text);
        assert!(!prepare_text_input(&config, "- — !").has_text);
        assert!(prepare_text_input(&config, "Привет").has_text);
    }

    #[test]
    fn v4_text_matches_python_frontend() {
        let Some(config) = v4_config() else { return };
        let cases = [
            (
                "Я любл+ю нос+ити в+оду.",
                "6 lybl+y nos+iti v+odu.",
                "6 lybly nositi vodu",
            ),
            (
                "К+отики - пухн+асті жив+отики.",
                "k+otiki - puhn+ast8 jiv+otiki.",
                "kotiki - puhnast8 jivotiki",
            ),
            (
                "ПРИВІТ! Як справи?",
                "priv8t! 6k spravi?",
                "priv8t 6k spravi",
            ),
            ("п'ять п’ять пять", "p'6t5 p6t5 p6t5", "p6t5 p6t5 p6t5"),
            (
                "Пір’я! У кого – з вірності…",
                "p8r6! u kogo z v8rnost8#",
                "p8r6 u kogo z v8rnost8",
            ),
            (
                "Їжак ґава єнот іграшка",
                "9jak 0ava 7not 8grawka",
                "9jak ava 7not 8grawka",
            ),
            ("а^б a+b — – …", "ab + #", "ab  "),
            ("Привіт\nсвіт\tтест", "priv8t sv8t test", "priv8t sv8t test"),
            ("- — !", "- !", "- "),
        ];
        for (text, sentence, clean) in cases {
            let prepared = prepare_text_input(&config, text);
            assert_eq!(as_string(&prepared.sentence), sentence, "Satz für {text:?}");
            assert_eq!(as_string(&prepared.clean), clean, "clean für {text:?}");
            assert!(prepared.has_text, "has_text für {text:?}");
        }
        let empty = prepare_text_input(&config, "hello 123");
        assert!(empty.sentence.is_empty());
        assert!(empty.clean.is_empty());
        assert!(!empty.has_text);
    }

    #[test]
    fn mykyta_v2_frontend_filters_and_frames() {
        let Some(config) = mykyta_v2_config() else {
            return;
        };
        let prepared = prepare_text_input(&config, "Я любл+ю нос+ити в+оду.");
        assert_eq!(as_string(&prepared.sentence), "я любл+ю нос+ити в+оду.");
        assert!(prepared.has_text);
        let ids = config.sequence(&prepared.sentence).expect("Sequenz");
        assert_eq!(ids.len(), prepared.sentence.len() + 1, "nur `~` kommt dazu");
        assert_eq!(
            *ids.last().expect("nicht leer"),
            config.symbol_id('~').expect("Tilde")
        );

        let plain = prepare_text_input(&config, "Привіт");
        assert_eq!(as_string(&plain.sentence), "привіт");
        let ids = config.sequence(&plain.sentence).expect("Sequenz");
        assert_eq!(
            ids.len(),
            plain.sentence.len() + 3,
            "Doppelpunkt, Punkt und `~` kommen dazu"
        );
        assert_eq!(config.symbol_id('.').expect("Punkt"), ids[ids.len() - 2]);
        assert_eq!(config.symbol_id('~').expect("Tilde"), ids[ids.len() - 1]);

        let framed = |text: &str| -> String {
            let prepared = prepare_text_input(&config, text);
            let ids = config.sequence(&prepared.sentence).expect("Sequenz");
            ids.iter()
                .map(|id| {
                    let symbol = |ch: &char| config.symbol_id(*ch).ok() == Some(*id);
                    config.symbols.chars().find(symbol).expect("Symbol")
                })
                .collect()
        };
        assert_eq!(framed("парк."), "парк:.~");
        assert_eq!(framed("парк"), "парк:.~");
        assert_eq!(framed("парк!"), "парк!~");
        assert_eq!(framed("парк?"), "парк?~");
        assert_eq!(framed("парк..."), "парк….~");
        assert_eq!(framed("вода."), "вода.~");

        let filtered = prepare_text_input(&config, "а — б – в");
        assert_eq!(as_string(&filtered.sentence), "а б – в");
        let apostrophe = prepare_text_input(&config, "пір’я");
        assert_eq!(as_string(&apostrophe.sentence), "піря");
        assert!(!prepare_text_input(&config, "!?.").has_text);
        assert!(!prepare_text_input(&config, "123").has_text);
    }
}
