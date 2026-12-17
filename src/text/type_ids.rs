//! Satztyp-Klassifikation und Token-Typ-IDs für `v5_6_ru`.
//!
//! Portiert `classify_sentence`, `char_sent_ids` und `build_type_ids_tokens` aus
//! `PartTTSModelMultiAcc_v3`. Die Typ-Embeddings der Dauer- und Pitch-Prädiktoren
//! werden pro Token mit diesen Werten addiert; `emphasis` (Werte ab 6) entsteht
//! bei `**`-Markup und wird in `src/text/markup.rs` auf die Satzspannen gelegt.

/// Anzahl der Basis-Satztypen in `TYPE2ID`.
pub(crate) const TYPE_COUNT: u32 = 6;

/// Satztypen in der Reihenfolge von `TYPE2ID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UtteranceType {
    Statement,
    WhQuestion,
    GeneralQuestion,
    AlternativeQuestion,
    TagQuestion,
    Exclamation,
}

impl UtteranceType {
    /// ID im `type_ids`-Tensor des v5_6-Modells.
    pub(crate) fn id(self) -> u32 {
        match self {
            Self::Statement => 0,
            Self::WhQuestion => 1,
            Self::GeneralQuestion => 2,
            Self::AlternativeQuestion => 3,
            Self::TagQuestion => 4,
            Self::Exclamation => 5,
        }
    }
}

const QUOTE_OPEN: [char; 4] = ['"', '«', '“', '„'];
const QUOTE_CLOSE: [char; 4] = ['"', '»', '’', '”'];

const LEADING_FILLERS: &[&str] = &[
    "а",
    "вобще",
    "вообще",
    "вот",
    "и",
    "короче",
    "ну",
    "пожалуйста",
    "скажи",
    "скажите",
    "слушай",
    "слышь",
    "так",
    "типа",
];

const WH_FORMS: &[&str] = &[
    "где",
    "зачем",
    "как",
    "какая",
    "какие",
    "каким",
    "какими",
    "каких",
    "каков",
    "какова",
    "каково",
    "каковы",
    "какого",
    "какое",
    "какой",
    "каком",
    "какому",
    "какую",
    "кем",
    "когда",
    "кого",
    "ком",
    "кому",
    "которая",
    "которого",
    "которое",
    "которой",
    "котором",
    "которому",
    "которую",
    "которые",
    "который",
    "которым",
    "которыми",
    "которых",
    "кто",
    "куда",
    "насколько",
    "откуда",
    "отчего",
    "почему",
    "почём",
    "скольким",
    "сколькими",
    "скольких",
    "сколько",
    "чего",
    "чей",
    "чем",
    "чему",
    "чо",
    "что",
    "чье",
    "чьего",
    "чьей",
    "чьем",
    "чьему",
    "чьи",
    "чьим",
    "чьими",
    "чьих",
    "чью",
    "чья",
    "чьё",
    "чьём",
    "чё",
    "чём",
];

/// `classify_sentence` aus dem TorchScript-Paket.
pub(crate) fn classify_sentence(sentence: &str) -> UtteranceType {
    let trimmed = sentence.trim();
    if trimmed.is_empty() {
        return UtteranceType::Statement;
    }
    let s_clean = strip_outer_quotes(trimmed);
    if s_clean.is_empty() {
        return UtteranceType::Statement;
    }
    let mut tail = s_clean.clone();
    if tail.ends_with("?!") || tail.ends_with("?..") || tail.ends_with("?...") {
        while tail.ends_with('.') || tail.ends_with('!') {
            tail.pop();
        }
    }
    if tail.ends_with('?') {
        let q = normalize_for_clf(&tail);
        if is_tag_question(&q) {
            return UtteranceType::TagQuestion;
        }
        if has_wh_prefix(&q) {
            return UtteranceType::WhQuestion;
        }
        if contains_alternative_word(&q) {
            return UtteranceType::AlternativeQuestion;
        }
        return UtteranceType::GeneralQuestion;
    }
    if s_clean.ends_with('!') {
        return UtteranceType::Exclamation;
    }
    UtteranceType::Statement
}

fn strip_outer_quotes(sentence: &str) -> String {
    let mut text = sentence.trim();
    while let Some(first) = text.chars().next() {
        if QUOTE_OPEN.contains(&first) {
            text = text[first.len_utf8()..].trim_start();
        } else {
            break;
        }
    }
    while let Some(last) = text.chars().next_back() {
        if QUOTE_CLOSE.contains(&last) {
            text = text[..text.len() - last.len_utf8()].trim_end();
        } else {
            break;
        }
    }
    text.to_string()
}

fn normalize_for_clf(sentence: &str) -> String {
    let stripped = strip_outer_quotes(sentence);
    let mapped: String = stripped
        .chars()
        .filter_map(|ch| match ch {
            '+' => None,
            'ё' => Some('е'),
            'Ё' => Some('Е'),
            other => Some(other),
        })
        .collect();
    mapped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_tag_question(q: &str) -> bool {
    if !q.ends_with('?') {
        return false;
    }
    let body = q[..q.len() - 1].trim_end();
    let lower = body.to_lowercase();
    const TAGS: [&str; 9] = [
        "правда",
        "верно",
        "да",
        "не так ли",
        "не правда ли",
        "разве не так",
        "ведь так",
        "ведь",
        "а",
    ];
    TAGS.iter().any(|tag| {
        lower.strip_suffix(tag).is_some_and(|prefix| {
            prefix
                .chars()
                .next_back()
                .is_some_and(|ch| ch == ',' || ch.is_whitespace())
        })
    })
}

fn is_word_letter(ch: char) -> bool {
    matches!(ch, 'а'..='я' | 'ё' | 'a'..='z')
}

fn has_wh_prefix(q: &str) -> bool {
    let lower = q.to_lowercase();
    let mut words: Vec<&str> = Vec::with_capacity(8);
    let mut start = None;
    for (index, ch) in lower.char_indices() {
        if is_word_letter(ch) {
            start.get_or_insert(index);
        } else if let Some(begin) = start.take() {
            words.push(&lower[begin..index]);
            if words.len() >= 8 {
                break;
            }
        }
    }
    if words.len() < 8
        && let Some(begin) = start
    {
        words.push(&lower[begin..]);
    }
    let mut content: Vec<&str> = Vec::with_capacity(4);
    for word in words {
        if LEADING_FILLERS.contains(&word) {
            continue;
        }
        content.push(word);
        if content.len() >= 4 {
            break;
        }
    }
    content.iter().any(|word| WH_FORMS.contains(word))
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn contains_alternative_word(q: &str) -> bool {
    let lower = q.to_lowercase();
    let needle = "или";
    let mut rest = lower.as_str();
    while let Some(position) = rest.find(needle) {
        let before = rest[..position].chars().next_back();
        let after = rest[position + needle.len()..].chars().next();
        let boundary = |ch: Option<char>| ch.is_none_or(|c| !is_word_char(c));
        if boundary(before) && boundary(after) {
            return true;
        }
        let consumed = rest[position..].chars().next().map_or(1, char::len_utf8);
        rest = &rest[position + consumed..];
    }
    false
}

/// `char_sent_ids` aus dem TorchScript-Paket: Satz-ID je Zeichen, wobei der
/// Trenner-Whitespace nach `.!?` noch zum vorangehenden Satz gehört.
fn char_sent_ids(chars: &[char]) -> Vec<u32> {
    let mut ids = Vec::with_capacity(chars.len());
    let mut sentence = 0u32;
    let mut index = 1;
    while index < chars.len() {
        if matches!(chars[index - 1], '.' | '!' | '?') && chars[index].is_whitespace() {
            let mut end = index;
            while end < chars.len() && chars[end].is_whitespace() {
                end += 1;
            }
            ids.resize(end, sentence);
            sentence += 1;
            index = end;
        } else {
            index += 1;
        }
    }
    ids.resize(chars.len(), sentence);
    ids
}

/// Satzspannen und Basis-Typ-IDs über die innere Tokenfolge.
///
/// Entspricht `token_sent_spans` und `build_type_ids_tokens(..., set())`: die
/// Spannen schließen das Start-/Endsymbol aus und kürzen Leerzeichen am Ende;
/// `+` wird vor der Klassifikation entfernt.
pub(crate) fn sentence_spans_and_types(tokens: &[char]) -> (Vec<(usize, usize)>, Vec<u32>) {
    if tokens.len() < 2 {
        return (Vec::new(), Vec::new());
    }
    let inner = &tokens[1..tokens.len() - 1];
    let sent_ids = char_sent_ids(inner);
    if sent_ids.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let sentence_count = sent_ids.last().copied().unwrap_or(0) as usize + 1;
    let mut spans = Vec::with_capacity(sentence_count);
    let mut types = Vec::with_capacity(sentence_count);
    for sentence in 0..sentence_count {
        let Some(first) = sent_ids.iter().position(|&id| id as usize == sentence) else {
            continue;
        };
        let last = sent_ids
            .iter()
            .rposition(|&id| id as usize == sentence)
            .unwrap_or(first);
        let a = first + 1;
        let mut b = last + 2;
        if b > tokens.len() {
            b = tokens.len();
        }
        while b > a && tokens[b - 1] == ' ' {
            b -= 1;
        }
        let text: String = tokens[a..b].iter().collect();
        spans.push((a, b));
        types.push(classify_sentence(&text.replace('+', "")).id());
    }
    (spans, types)
}

/// `place_tokens` aus dem TorchScript-Paket: `values` ab Index 1 in eine
/// Sequenz der Länge `seq_len`, Start- und Endslot aus den Werten beziehungsweise
/// `tail`.
pub(crate) fn place_tokens(values: &[u32], seq_len: usize, tail: u32) -> Vec<u32> {
    let mut out = vec![0u32; seq_len];
    if values.is_empty() || seq_len == 0 {
        return out;
    }
    // v5-Sequenzen beginnen mit `|`; `_` (leeres SOS) kommt hier nicht vor.
    let offset = 1usize;
    for (index, &value) in values.iter().enumerate() {
        let target = index + offset;
        if target < seq_len.saturating_sub(offset) {
            out[target] = value;
        }
    }
    out[0] = values[0];
    out[seq_len - 1] = tail;
    out
}

/// `build_type_ids_tokens`: Typ-ID je Token der Sequenz `|…~`, optional mit
/// `+TYPE_COUNT` für Sätze in `emphasis_spans`.
pub(crate) fn build_type_ids(
    tokens: &[char],
    sentence_types: &[u32],
    emphasis_spans: &[bool],
) -> Vec<u32> {
    if tokens.len() < 2 {
        return vec![0; tokens.len()];
    }
    let inner = &tokens[1..tokens.len() - 1];
    let sent_ids = char_sent_ids(inner);
    if sent_ids.is_empty() {
        return vec![0; tokens.len()];
    }
    let values: Vec<u32> = sent_ids
        .iter()
        .map(|&id| {
            let index = (id as usize).min(sentence_types.len().saturating_sub(1));
            let base = sentence_types.get(index).copied().unwrap_or(0);
            let shift = if emphasis_spans.get(index).copied().unwrap_or(false) {
                TYPE_COUNT
            } else {
                0
            };
            base + shift
        })
        .collect();
    let tail = values.last().copied().unwrap_or(0);
    place_tokens(&values, tokens.len(), tail)
}

/// `build_type_ids_tokens` ohne Emphase (bisheriger v5_6-Pfad).
pub(crate) fn type_ids_for_tokens(tokens: &[char]) -> Vec<u32> {
    if tokens.len() < 2 {
        return vec![0; tokens.len()];
    }
    let (_, types) = sentence_spans_and_types(tokens);
    build_type_ids(tokens, &types, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_all_utterance_types() {
        for (sentence, expected) in [
            (
                "Ты знаешь, где находится ближайшая аптека?",
                UtteranceType::WhQuestion,
            ),
            ("Ты придёшь?", UtteranceType::GeneralQuestion),
            ("Ты или он придёшь?", UtteranceType::AlternativeQuestion),
            ("Ты придёшь, правда?", UtteranceType::TagQuestion),
            ("Ты придёшь, а?", UtteranceType::TagQuestion),
            ("Как дела?!", UtteranceType::WhQuestion),
            ("Привет!", UtteranceType::Exclamation),
            ("Привет.", UtteranceType::Statement),
            ("Он сказал: «Где ты?»", UtteranceType::WhQuestion),
            ("Ты придёшь?...", UtteranceType::GeneralQuestion),
            ("Скажи, пожалуйста, где выход?", UtteranceType::WhQuestion),
            ("И вот так или иначе?", UtteranceType::AlternativeQuestion),
            ("", UtteranceType::Statement),
        ] {
            assert_eq!(classify_sentence(sentence), expected, "Satz {sentence:?}");
        }
    }

    #[test]
    fn type_ids_follow_sentence_spans_without_punctuation_tail() {
        let tokens: Vec<char> = "|привет. как дела?~".chars().collect();
        let ids = type_ids_for_tokens(&tokens);
        assert_eq!(ids.len(), tokens.len());
        assert_eq!(ids[0], UtteranceType::Statement.id());
        // "привет." und das folgende Leerzeichen gehören zum ersten Satz.
        for (index, &id) in ids.iter().enumerate() {
            let expected = if index >= 9 {
                UtteranceType::WhQuestion.id()
            } else {
                UtteranceType::Statement.id()
            };
            assert_eq!(id, expected, "Token {index}");
        }
        assert_eq!(ids[tokens.len() - 1], UtteranceType::WhQuestion.id());
    }

    #[test]
    fn type_ids_handle_exclamation_and_short_sequence() {
        let tokens: Vec<char> = "|да!~".chars().collect();
        let ids = type_ids_for_tokens(&tokens);
        assert_eq!(
            ids,
            vec![
                UtteranceType::Exclamation.id(),
                UtteranceType::Exclamation.id(),
                UtteranceType::Exclamation.id(),
                UtteranceType::Exclamation.id(),
                UtteranceType::Exclamation.id(),
            ]
        );
        assert_eq!(type_ids_for_tokens(&['|', '~']), vec![0, 0]);
        assert!(type_ids_for_tokens(&[]).is_empty());
    }
}
