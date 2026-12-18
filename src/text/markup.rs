//! Fokus- und Emphase-Markup für `v5_6_ru`.
//!
//! Portiert die Markup-Behandlung aus `PartTTSModelMultiAcc_v3.apply_tts`:
//! `*wort*` setzt eine Fokusmaske (Stärke 3), `**wort**` zusätzlich die
//! Emphase-Verschiebung der Satz-Typ-IDs um `TYPE_COUNT`. Die Sterne werden
//! vor der Textnormalisierung entfernt; der Fokus wird über die betonten Wörter
//! der Akzentor-Ausgabe rekonstruiert.

use crate::config::Config;
use crate::error::{Error, Result};
use crate::text::normalize::split_chunks_with_cut;
use crate::text::type_ids::{build_type_ids, place_tokens, sentence_spans_and_types};

/// Zeichen, die trotz Fokusmaske keinen Fokuswert bekommen.
const FOCUS_SKIP_CHARS: [char; 8] = ['.', ',', '!', '?', ';', ':', '…', '–'];
/// Fokus-Stärke, die `apply_tts` ohne SSML-`intensity` verwendet.
const DEFAULT_FOCUS: u32 = 3;

/// Ergebnis des Markup-Parsers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Markup {
    /// Text mit `**wort**` zu `*wort*` normalisiert, Sterne noch enthalten.
    pub(crate) original: String,
    /// Text ohne Sterne, der in die Textvorbereitung und den Akzentor geht.
    pub(crate) clear: String,
    /// `true`, wenn der Text Fokus-Sterne enthält.
    pub(crate) has_focus: bool,
    /// Indizes unter allen `STAR_RE`-Gruppen, die mit doppelten Sternen
    /// geschrieben waren.
    pub(crate) emphasis_groups: Vec<usize>,
}

/// Parst `*wort*` und `**wort**`; ungültiges `**`-Markup ist ein Eingabefehler.
///
/// # Errors
///
/// Gibt [`Error::Input`] zurück, wenn `**` nicht paarweise als `**wort**`
/// vorkommt, wie im TorchScript-Paket.
pub(crate) fn parse_markup(text: &str) -> Result<Markup> {
    let chars: Vec<char> = text.chars().collect();
    let double_groups = find_double_star_groups(&chars);
    let mut emphasis_groups = Vec::new();
    if text.contains("**") {
        let raw_count = text.matches("**").count();
        if raw_count != 2 * double_groups.len() {
            return Err(Error::Input(
                "invalid emphasis markup: expected format **word**".into(),
            ));
        }
        if !double_groups.is_empty() {
            emphasis_groups = star_groups(&chars)
                .into_iter()
                .enumerate()
                .filter_map(|(index, (_, _, star_len))| (star_len == 2).then_some(index))
                .collect();
        }
    }
    let with_stars = replace_double_groups(&chars, &double_groups);
    let has_focus = with_stars.contains(&'*');
    let clear: String = if has_focus {
        with_stars.iter().filter(|ch| **ch != '*').collect()
    } else {
        with_stars.iter().collect()
    };
    let original = if has_focus {
        with_stars.iter().collect()
    } else {
        clear.clone()
    };
    Ok(Markup {
        original,
        clear,
        has_focus,
        emphasis_groups,
    })
}

/// Zerlegt Text in Chunks, ohne eine `*wort*`- oder `**wort**`-Gruppe zu
/// zerteilen. Die `v5_6`-Markup-Gruppen enthalten keine Leerzeichen; nur der
/// Notfall-Schnitt bei `limit` kann daher mitten in einer Gruppe liegen.
pub(crate) fn split_chunks_markup(text: &str, limit: usize) -> Vec<String> {
    split_chunks_with_cut(text, limit, avoid_star_cut)
}

/// Verschiebt einen Schnitt aus einer Stern-Gruppe heraus: an den Gruppenanfang,
/// oder bei einer Gruppe am Textanfang hinter ihr Ende.
fn avoid_star_cut(chars: &[char], cut: usize) -> usize {
    if cut == 0 || cut >= chars.len() {
        return cut;
    }
    for (start, end, _) in star_groups(chars) {
        if start < cut && cut < end {
            return if start > 0 { start } else { end };
        }
    }
    cut
}

/// Findet nicht überlappende `\*\*([^*\s]+)\*\*`-Gruppen als Zeichenbereiche
/// (inklusive der Begrenzungssterne).
fn find_double_star_groups(chars: &[char]) -> Vec<(usize, usize)> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index + 3 < chars.len() {
        if chars[index] == '*' && chars[index + 1] == '*' {
            let start = index + 2;
            let mut end = start;
            while end < chars.len() && chars[end] != '*' && !chars[end].is_whitespace() {
                end += 1;
            }
            if end > start && end + 1 < chars.len() && chars[end] == '*' && chars[end + 1] == '*' {
                groups.push((index, end + 2));
                index = end + 2;
                continue;
            }
        }
        index += 1;
    }
    groups
}

/// Findet `(\*{1,2})([^*\s]+)\1`-Treffer in Reihenfolge; Rückgabe
/// `(Start, Ende, Sternanzahl)`.
fn star_groups(chars: &[char]) -> Vec<(usize, usize, usize)> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index < chars.len() {
        let mut matched = false;
        for star_len in [2usize, 1] {
            if index + star_len > chars.len() {
                continue;
            }
            if chars[index..index + star_len].iter().any(|ch| *ch != '*') {
                continue;
            }
            let body_start = index + star_len;
            if body_start >= chars.len()
                || chars[body_start] == '*'
                || chars[body_start].is_whitespace()
            {
                continue;
            }
            let mut body_end = body_start;
            while body_end < chars.len()
                && chars[body_end] != '*'
                && !chars[body_end].is_whitespace()
            {
                body_end += 1;
            }
            let end = body_end + star_len;
            if end <= chars.len() && chars[body_end..end].iter().all(|ch| *ch == '*') {
                groups.push((index, end, star_len));
                index = end;
                matched = true;
                break;
            }
        }
        if !matched {
            index += 1;
        }
    }
    groups
}

/// Ersetzt alle `**wort**`-Bereiche durch `*wort*`.
fn replace_double_groups(chars: &[char], groups: &[(usize, usize)]) -> Vec<char> {
    if groups.is_empty() {
        return chars.to_vec();
    }
    let mut out = Vec::with_capacity(chars.len());
    let mut cursor = 0;
    for &(start, end) in groups {
        out.extend_from_slice(&chars[cursor..start]);
        out.push('*');
        out.extend_from_slice(&chars[start + 2..end - 2]);
        out.push('*');
        cursor = end;
    }
    out.extend_from_slice(&chars[cursor..]);
    out
}

/// Baut `accented_focus_text`: markiert in der Akzentor-Ausgabe genau die
/// Wörter, die im Eingabetext mit `*` umschlossen waren, erneut mit Sternen.
pub(crate) fn reconstruct_focus_text(original: &str, accented_clear: &str) -> String {
    let mut focus_words: Vec<String> = original
        .split_whitespace()
        .filter(|word| word.contains('*'))
        .map(|word| {
            word.chars()
                .filter(|ch| !matches!(ch, '*' | '+'))
                .collect::<String>()
                .to_lowercase()
        })
        .collect();
    accented_clear
        .split_whitespace()
        .map(|word| {
            let clean_word = word
                .chars()
                .filter(|ch| *ch != '+')
                .collect::<String>()
                .to_lowercase();
            if let Some(index) = focus_words.iter().position(|focus| *focus == clean_word) {
                focus_words.remove(index);
                format!("*{word}*")
            } else {
                word.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `parse_focus_from_text`: Fokusmaske über die Zeichen der Sequenz `|…~`.
///
/// Die Werte werden wie `place_tokens` mit Offset 1 und Endwert 0 gesetzt.
pub(crate) fn focus_mask(
    config: &Config,
    original: &str,
    accented_clear: &str,
    seq_len: usize,
) -> Vec<u32> {
    let text = reconstruct_focus_text(original, accented_clear);
    let mut flags = Vec::new();
    let mut in_focus = false;
    for ch in text.chars() {
        if ch == '*' {
            in_focus = !in_focus;
        } else {
            flags.push(in_focus);
        }
    }
    let clean: String = text.chars().filter(|ch| *ch != '*').collect();
    let processed: Vec<char> = clean
        .chars()
        .flat_map(char::to_lowercase)
        .map(|ch| if ch == '-' { ' ' } else { ch })
        .collect();
    let mut values = Vec::new();
    for (index, ch) in processed.into_iter().enumerate() {
        if config.has_symbol(ch) {
            let flag = flags.get(index).copied().unwrap_or(false);
            values.push(if flag && !FOCUS_SKIP_CHARS.contains(&ch) {
                DEFAULT_FOCUS
            } else {
                0
            });
        }
    }
    place_tokens(&values, seq_len, 0)
}

/// Typ-IDs, Fokusmaske und Satzspannen eines markierten Textes.
#[derive(Debug, Clone)]
pub(crate) struct MarkupConditions {
    /// Fokuswerte je Sequenztoken.
    pub(crate) focus_ids: Vec<u32>,
    /// Satz-Typ-IDs ohne Emphase.
    pub(crate) base_type_ids: Vec<u32>,
    /// Satz-Typ-IDs mit `TYPE_COUNT` für emphasierte Sätze.
    pub(crate) type_ids: Vec<u32>,
    /// Satzspannen über die volle Tokenfolge `|…~`.
    pub(crate) spans: Vec<(usize, usize)>,
    /// Basis-Typ-ID je Satz.
    pub(crate) sentence_types: Vec<u32>,
    /// Je Satz, ob er eine Emphase-Gruppe enthält.
    pub(crate) emphasis_spans: Vec<bool>,
    /// `true`, wenn `**`-Markup vorhanden war.
    pub(crate) has_emphasis: bool,
}

impl MarkupConditions {
    /// Baut die Konditionierung aus Tokenfolge, Fokusmaske und Markup.
    pub(crate) fn build(tokens: &[char], focus_ids: Vec<u32>, markup: &Markup) -> Self {
        let (spans, sentence_types) = sentence_spans_and_types(tokens);
        let base_type_ids = build_type_ids(tokens, &sentence_types, &[]);
        let emphasis_spans = emphasis_spans_from_focus(&spans, &focus_ids, &markup.emphasis_groups);
        let type_ids = build_type_ids(tokens, &sentence_types, &emphasis_spans);
        Self {
            focus_ids,
            base_type_ids,
            type_ids,
            spans,
            sentence_types,
            emphasis_spans,
            has_emphasis: !markup.emphasis_groups.is_empty(),
        }
    }
}

/// `emph_spans_from_focus`: ordnet die Fokus-Gruppen den Satzspannen zu.
fn emphasis_spans_from_focus(
    spans: &[(usize, usize)],
    focus_ids: &[u32],
    emphasis_groups: &[usize],
) -> Vec<bool> {
    let mut result = vec![false; spans.len()];
    let mut span_of = vec![None; focus_ids.len()];
    for (span_index, &(a, b)) in spans.iter().enumerate() {
        for position in a..b {
            if let Some(slot) = span_of.get_mut(position) {
                *slot = Some(span_index);
            }
        }
    }
    let mut group: i64 = -1;
    for position in 1..focus_ids.len().saturating_sub(1) {
        if focus_ids[position] > 0 && (position == 1 || focus_ids[position - 1] == 0) {
            group += 1;
            if group >= 0
                && emphasis_groups.contains(&(group as usize))
                && let Some(span_index) = span_of.get(position).and_then(|slot| *slot)
            {
                result[span_index] = true;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(text: &str) -> Vec<char> {
        text.chars().collect()
    }

    #[test]
    fn parses_focus_and_emphasis_markup() {
        let focus = parse_markup("*привет* мир").expect("Fokus-Markup");
        assert!(focus.has_focus);
        assert_eq!(focus.original, "*привет* мир");
        assert_eq!(focus.clear, "привет мир");
        assert!(focus.emphasis_groups.is_empty());

        let emphasis = parse_markup("**привет** мир").expect("Emphase-Markup");
        assert!(emphasis.has_focus);
        assert_eq!(emphasis.original, "*привет* мир");
        assert_eq!(emphasis.clear, "привет мир");
        assert_eq!(emphasis.emphasis_groups, vec![0]);

        let mixed = parse_markup("**привет** *мир*").expect("gemischtes Markup");
        assert_eq!(mixed.emphasis_groups, vec![0]);

        let reversed = parse_markup("*мир* **привет**").expect("umgekehrtes Markup");
        assert_eq!(reversed.emphasis_groups, vec![1]);

        let plain = parse_markup("привет мир").expect("Klartext");
        assert!(!plain.has_focus);
        assert!(plain.emphasis_groups.is_empty());
        assert_eq!(plain.clear, "привет мир");
    }

    #[test]
    fn chunking_keeps_markup_groups_intact() {
        for (marker, word) in [("*", "слово"), ("**", "слово")] {
            let text = format!("{}{marker}{word}{marker} мир", "а".repeat(396));
            let chunks = split_chunks_markup(&text, 400);
            assert!(
                chunks.len() >= 2,
                "{marker}: langer Text muss geteilt werden"
            );
            for chunk in &chunks {
                parse_markup(chunk).expect("jeder Chunk hält das Markup gültig");
            }
            let group = format!("{marker}{word}{marker}");
            assert_eq!(
                chunks
                    .iter()
                    .filter(|chunk| chunk.contains(group.as_str()))
                    .count(),
                1,
                "{marker}: die Markup-Gruppe bleibt in genau einem Chunk"
            );
        }
    }

    #[test]
    fn rejects_malformed_emphasis() {
        for text in ["**привет мир**", "**привет*", "**привет** **"] {
            assert!(
                matches!(parse_markup(text), Err(Error::Input(_))),
                "{text:?} muss abgelehnt werden"
            );
        }
        // Unpaarige einfache Fokussterne sind im TorchScript-Paket erlaubt.
        assert!(parse_markup("*привет").is_ok());
    }

    #[test]
    fn reconstructs_focus_mask_like_python() {
        let markup = parse_markup("*привет* мир").expect("Markup");
        let config = crate::config::Config::from_json(
            r#"{
                "symbols": "_~|!+, -.:;?абвгдежзийклмнопрстуфхцчшщъыьэюяё–…",
                "symbol_to_id": {
                    "_": 0, "~": 1, "|": 2, "!": 3, "+": 4, ",": 5, "-": 6,
                    ".": 7, ":": 8, ";": 9, "?": 10, " ": 11, "а": 12, "б": 13,
                    "в": 14, "г": 15, "д": 16, "е": 17, "ж": 18, "з": 19, "и": 20,
                    "й": 21, "к": 22, "л": 23, "м": 24, "н": 25, "о": 26, "п": 27,
                    "р": 28, "с": 29, "т": 30, "у": 31, "ф": 32, "х": 33, "ц": 34,
                    "ч": 35, "ш": 36, "щ": 37, "ъ": 38, "ы": 39, "ь": 40, "э": 41,
                    "ю": 42, "я": 43, "ё": 44, "–": 45, "…": 46
                },
                "speakers": {"baya": 0},
                "sample_rate": 48000,
                "n_fft": 16,
                "hop_length": 4,
                "win_length": 16,
                "max_positions": 5000
            }"#,
            "markup-test.json",
        )
        .expect("Testconfig");
        let mask = focus_mask(&config, &markup.original, "прив+ет м+ир", 14);
        assert_eq!(mask, vec![3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn maps_emphasis_groups_to_sentence_spans() {
        let markup = parse_markup("**привет** мир").expect("Markup");
        let focus_ids = vec![3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0];
        let conditions = MarkupConditions::build(&tokens("|прив+ет м+ир~"), focus_ids, &markup);
        assert_eq!(conditions.spans, vec![(1, 13)]);
        assert_eq!(conditions.emphasis_spans, vec![true]);
        assert_eq!(conditions.base_type_ids, vec![0; 14]);
        assert_eq!(conditions.type_ids, vec![6; 14]);

        let multi = parse_markup("**привет** мир. Как дела?").expect("Markup");
        let focus_ids = vec![
            3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let conditions =
            MarkupConditions::build(&tokens("|прив+ет м+ир. к+ак дел+а?~"), focus_ids, &multi);
        assert_eq!(conditions.spans, vec![(1, 14), (15, 26)]);
        assert_eq!(conditions.emphasis_spans, vec![true, false]);
        assert_eq!(conditions.sentence_types, vec![0, 1]);
        let mut expected = vec![6; 15];
        expected.extend(vec![1; 12]);
        assert_eq!(conditions.type_ids, expected);
    }
}
