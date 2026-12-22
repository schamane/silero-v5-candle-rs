//! Fokus- und Emphase-Markup für `v5_6_ru`.
//!
//! Portiert die Markup-Behandlung aus `PartTTSModelMultiAcc_v3.apply_tts`:
//! `*wort*` setzt eine Fokusmaske (Stärke 3), `**wort**` zusätzlich die
//! Emphase-Verschiebung der Satz-Typ-IDs um `TYPE_COUNT`. Die Sterne werden
//! vor der Textnormalisierung entfernt; die Fokus-Flags werden durch dieselbe
//! Normalisierung getragen und über die Akzentor-Ausgabe auf die Sequenztoken
//! übertragen.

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

/// Zerlegt Text in Chunks, ohne eine kürzere `*wort*`- oder `**wort**`-Gruppe zu
/// zerteilen. Eine Gruppe, die länger als `limit` ist, wird in mehrere gültige
/// gleich markierte Gruppen zerlegt, die zusammen weniger als `limit` Zeichen
/// haben.
pub(crate) fn split_chunks_markup(text: &str, limit: usize) -> Vec<String> {
    let limit = limit.max(3);
    let chunks = split_with_markup_cut(text, limit);
    chunks
        .into_iter()
        .flat_map(|chunk| split_overlong_chunk(&chunk, limit))
        .collect()
}

/// Wie [`split_chunks_with_cut`], verschiebt Schnitte aus Stern-Gruppen heraus
/// und berechnet die Gruppen einmal je Satz statt bei jedem Schnitt.
fn split_with_markup_cut(text: &str, limit: usize) -> Vec<String> {
    split_chunks_with_cut(text, limit, |chars| {
        let groups = star_groups(chars);
        let len = chars.len();
        move |start, cut| avoid_star_cut(&groups, len, start, cut)
    })
}

/// Zerlegt einen Chunk, der eine überlange Stern-Gruppe enthält, in gültige
/// Chunks mit rebalancierten Sternen.
fn split_overlong_chunk(chunk: &str, limit: usize) -> Vec<String> {
    if chunk.chars().count() <= limit {
        return vec![chunk.to_owned()];
    }
    let chars: Vec<char> = chunk.chars().collect();
    let overlong: Vec<(usize, usize, usize)> = star_groups(&chars)
        .into_iter()
        .filter(|(start, end, _)| end - start > limit)
        .collect();
    if overlong.is_empty() {
        // Keine überlange Gruppe: der Chunk sollte bereits passen. Als
        // Sicherheitsnetz bleibt der Klartext-Schnitt.
        return split_chunks_with_cut(chunk, limit, |_| |_, cut| cut);
    }
    let mut out = Vec::new();
    let mut cursor = 0;
    for (start, end, star_len) in overlong {
        if start > cursor {
            let prefix: String = chars[cursor..start].iter().collect();
            out.extend(split_with_markup_cut(&prefix, limit));
        }
        let body = &chars[start + star_len..end - star_len];
        if limit <= 2 * star_len {
            let body: String = body.iter().collect();
            out.extend(split_chunks_with_cut(&body, limit, |_| |_, cut| cut));
        } else {
            let marker = "*".repeat(star_len);
            let max_body = limit - 2 * star_len;
            for part in body.chunks(max_body) {
                let part: String = part.iter().collect();
                out.push(format!("{marker}{part}{marker}"));
            }
        }
        cursor = end;
    }
    if cursor < chars.len() {
        let suffix: String = chars[cursor..].iter().collect();
        out.extend(split_with_markup_cut(&suffix, limit));
    }
    out
}

/// Verschiebt einen Schnitt aus einer Stern-Gruppe heraus: an den Gruppenanfang,
/// oder bei einer Gruppe am aktuellen Chunkanfang hinter ihr Ende. Die Gruppen
/// sind einmal je Satz berechnet; die Suche ist binär.
fn avoid_star_cut(
    groups: &[(usize, usize, usize)],
    len: usize,
    chunk_start: usize,
    cut: usize,
) -> usize {
    if cut == 0 || cut >= len {
        return cut;
    }
    let index = groups.partition_point(|&(start, _, _)| start < cut);
    if let Some(&(start, end, _)) = index.checked_sub(1).and_then(|i| groups.get(i))
        && cut < end
    {
        return if start > chunk_start { start } else { end };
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

/// Baut die Fokusmaske über die Sequenz `|…~` aus den Fokus-Flags des
/// vorbereiteten Satzes und dem akzentuierten Satz.
///
/// Die Flags werden zeichenweise auf die Akzentor-Ausgabe übertragen; ein
/// eingefügtes `+` erbt das Flag seines Vokals, ein `е`→`ё`-Tausch behält es.
/// Die Werte werden wie `place_tokens` mit Offset 1 und Endwert 0 gesetzt.
pub(crate) fn focus_mask(
    prepared: &[char],
    focus_flags: &[bool],
    accented: &[char],
    seq_len: usize,
) -> Vec<u32> {
    let accented_flags = transfer_flags(prepared, focus_flags, accented);
    let values: Vec<u32> = accented
        .iter()
        .zip(accented_flags)
        .map(|(&ch, flag)| {
            if flag && !FOCUS_SKIP_CHARS.contains(&ch) {
                DEFAULT_FOCUS
            } else {
                0
            }
        })
        .collect();
    place_tokens(&values, seq_len, 0)
}

/// Überträgt Zeichen-Flags von der vorbereiteten auf die akzentuierte Fassung.
///
/// Der Akzentor fügt `+` ein und ersetzt gelegentlich `е` durch `ё`; der
/// Homograph-Löser ersetzt Wörter bei gleicher Länge. Eingefügte `+` erben das
/// Flag des folgenden, sonst des vorherigen Zeichens.
fn transfer_flags(source: &[char], source_flags: &[bool], dest: &[char]) -> Vec<bool> {
    let mut output = Vec::with_capacity(dest.len());
    let mut source_index = 0usize;
    for &ch in dest {
        if source_index < source.len() && ch == source[source_index] {
            output.push(source_flags.get(source_index).copied().unwrap_or(false));
            source_index += 1;
        } else if ch == '+' {
            let flag = source_flags
                .get(source_index)
                .copied()
                .or_else(|| {
                    source_index
                        .checked_sub(1)
                        .and_then(|index| source_flags.get(index).copied())
                })
                .unwrap_or(false);
            output.push(flag);
        } else if source_index < source.len() {
            output.push(source_flags.get(source_index).copied().unwrap_or(false));
            source_index += 1;
        } else {
            output.push(source_flags.last().copied().unwrap_or(false));
        }
    }
    output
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
        let prepared: Vec<char> = "привет мир".chars().collect();
        let flags = vec![true; 6]
            .into_iter()
            .chain(std::iter::once(false))
            .chain(vec![false; 3])
            .collect::<Vec<_>>();
        let accented: Vec<char> = "прив+ет м+ир".chars().collect();
        let mask = focus_mask(&prepared, &flags, &accented, 14);
        assert_eq!(mask, vec![3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn focus_mask_follows_normalized_dash_yo_and_word_position() {
        // `Да — *нет*` wird zu `да – нет`; der Fokus bleibt auf `нет`.
        let prepared: Vec<char> = "да – нет".chars().collect();
        let flags = vec![false, false, false, false, false, true, true, true];
        let accented: Vec<char> = "да – н+ет".chars().collect();
        let mask = focus_mask(&prepared, &flags, &accented, accented.len() + 2);
        let tokens: Vec<char> = std::iter::once('|')
            .chain(accented.iter().copied())
            .chain(std::iter::once('~'))
            .collect();
        for (index, token) in tokens.iter().enumerate() {
            let focused = matches!(token, 'н' | '+' | 'е' | 'т');
            let expected = if focused { DEFAULT_FOCUS } else { 0 };
            if index == 0 {
                // `place_tokens` kopiert den ersten Wert in den SOS-Slot.
                assert_eq!(mask[index], 0, "SOS-Slot bei {tokens:?}");
            } else {
                assert_eq!(mask[index], expected, "Token {token:?} bei {index}");
            }
        }

        // Der Akzentor schreibt `ещё`; der Fokus auf `*еще*` bleibt erhalten.
        let prepared: Vec<char> = "еще".chars().collect();
        let flags = vec![true; 3];
        let accented: Vec<char> = "ещ+ё".chars().collect();
        let mask = focus_mask(&prepared, &flags, &accented, accented.len() + 2);
        assert_eq!(mask, vec![3, 3, 3, 3, 3, 0], "ё statt е");

        // Fokus auf dem zweiten gleichen Wort, nicht auf dem ersten.
        let prepared: Vec<char> = "нет нет".chars().collect();
        let flags = vec![false, false, false, false, true, true, true];
        let accented: Vec<char> = "н+ет н+ет".chars().collect();
        let mask = focus_mask(&prepared, &flags, &accented, accented.len() + 2);
        let tokens: Vec<char> = std::iter::once('|')
            .chain(accented.iter().copied())
            .chain(std::iter::once('~'))
            .collect();
        let first_end = tokens.iter().position(|ch| *ch == ' ').unwrap_or(0);
        assert!(
            mask[..first_end].iter().all(|value| *value == 0),
            "erstes Wort darf nicht fokussiert sein: {mask:?}"
        );
        assert!(
            mask[first_end + 1..tokens.len() - 1]
                .iter()
                .all(|value| *value == DEFAULT_FOCUS),
            "zweites Wort muss fokussiert sein: {mask:?}"
        );
    }

    #[test]
    fn overlong_star_group_still_respects_limit() {
        let body = "а".repeat(1000);
        for marker in ["*", "**"] {
            let text = format!("{marker}{body}{marker}");
            let chunks = split_chunks_markup(&text, 400);
            assert!(
                chunks.len() >= 3,
                "{marker}: lange Gruppe muss geteilt werden"
            );
            assert!(
                chunks.iter().all(|chunk| chunk.chars().count() <= 400),
                "{marker}: Chunk über 400: {:?}",
                chunks
                    .iter()
                    .map(|chunk| chunk.chars().count())
                    .collect::<Vec<_>>()
            );
            let mut clear = String::new();
            for chunk in &chunks {
                let parsed = parse_markup(chunk).unwrap_or_else(|error| {
                    panic!("{marker}: ungültiger Chunk {chunk:?}: {error}")
                });
                assert_eq!(
                    parsed.emphasis_groups.len(),
                    usize::from(marker.len() == 2),
                    "{marker}: Emphase im Chunk muss erhalten bleiben"
                );
                clear.push_str(&parsed.clear);
            }
            assert_eq!(clear, body, "{marker}: Inhalt bleibt erhalten");
        }
    }

    #[test]
    fn long_markup_input_splits_without_quadratic_rescans() {
        let groups = 100_000;
        let text = "*а*".repeat(groups);
        let chunks = split_chunks_markup(&text, 400);
        assert!(
            chunks.iter().all(|chunk| chunk.chars().count() <= 400),
            "Chunk über dem Limit"
        );
        let total: usize = chunks.iter().map(|chunk| chunk.chars().count()).sum();
        assert_eq!(total, text.chars().count(), "keine Zeichen verloren");
        let clear: String = chunks
            .iter()
            .map(|chunk| parse_markup(chunk).expect("gültiges Markup").clear)
            .collect();
        assert_eq!(clear, "а".repeat(groups));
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
