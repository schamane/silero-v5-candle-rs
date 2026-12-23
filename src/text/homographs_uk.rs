//! Kontextregeln für ukrainische Homographen, deren Wörterbucheintrag nur eine
//! Lesart kennt.
//!
//! Das Wörterbuch enthält pro Oberfläche genau eine Betonung. Vier Regelgruppen
//! ergänzen es, in dieser Reihenfolge:
//!
//! 1. Pronomen ziehen die Betonung nach einer Präposition zurück
//!    (`мен+е`, aber `до м+ене`).
//! 2. Substantive, deren Genitiv Singular und Nominativ Plural gleich
//!    geschrieben werden (`рук+и`/`р+уки`), entscheidet der Satzrahmen.
//! 3. Lexikalische Homographen (`з+амок`/`зам+ок`) entscheiden Stichwörter.
//! 4. [`DEFAULTS`] ersetzt einzelne falsche oder seltene Wörterbuchlesarten.
//!
//! Ohne eindeutigen Hinweis bleibt die Wörterbuchbetonung stehen. Die
//! Positionen sind 0-basierte Zeichenindizes ab dem Wortanfang, an denen der
//! `+`-Marker eingefügt wird.

use crate::text::tokens::{Token, word_bounds};

/// Wie viele Nachbarwörter je Richtung die Regeln sehen.
const WINDOW: usize = 4;

/// Betonung nach Präposition; ohne Präposition gilt der zweite Eintrag.
const PRONOUNS: &[(&str, &str)] = &[
    ("м+ене", "мен+е"),
    ("т+ебе", "теб+е"),
    ("с+ебе", "себ+е"),
    ("т+ого", "тог+о"),
    ("ць+ого", "цьог+о"),
    ("к+ого", "ког+о"),
    ("ч+ого", "чог+о"),
    ("всь+ого", "всьог+о"),
    ("усь+ого", "усьог+о"),
];

/// Wie [`PRONOUNS`], aber der Wechsel gilt nur im Lokativ.
const LOCATIVE_PRONOUNS: &[(&str, &str)] = &[
    ("т+ому", "том+у"),
    ("ць+ому", "цьом+у"),
    ("ч+ому", "чом+у"),
    ("к+ому", "ком+у"),
    ("всь+ому", "всьом+у"),
    ("усь+ому", "усьом+у"),
];

const LOCATIVE_PREPOSITIONS: &[&str] = &["в", "у", "на", "по", "при", "о", "об"];

/// Präpositionen mit Genitiv; `в`/`у`/`за`/`по` stehen wegen des Akkusativs nicht hier.
const GENITIVE_PREPOSITIONS: &[&str] = &[
    "до",
    "від",
    "од",
    "без",
    "для",
    "з",
    "із",
    "зі",
    "біля",
    "після",
    "коло",
    "проти",
    "серед",
    "посеред",
    "навколо",
    "довкола",
    "замість",
    "крім",
    "окрім",
    "щодо",
    "поблизу",
    "неподалік",
    "вздовж",
    "уздовж",
    "заради",
    "задля",
    "поза",
    "всередині",
    "посередині",
    "внаслідок",
    "протягом",
    "упродовж",
    "впродовж",
    "стосовно",
    "навпроти",
    "недалеко",
    "повз",
    "поверх",
];

const ACCUSATIVE_PREPOSITIONS: &[&str] = &[
    "в",
    "у",
    "на",
    "про",
    "через",
    "крізь",
    "за",
    "під",
    "над",
    "по",
    "об",
    "о",
];

const SMALL_NUMERALS: &[&str] = &["два", "дві", "три", "чотири", "обидва", "обидві"];

/// Substantivklasse für [`noun_is_plural`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Noun {
    /// Unbelebt, Form auf `-и`/`-а`.
    Thing,
    /// Belebt: der Akkusativ Plural hat eine andere Form (`жінок`).
    Person,
    /// Form auf `-і`: Dativ und Lokativ Singular lauten gleich (`на земл+і`).
    Locative,
}

/// Genitiv Singular, Nominativ Plural.
const NOUNS: &[(&str, &str, Noun)] = &[
    ("рук+и", "р+уки", Noun::Thing),
    ("ног+и", "н+оги", Noun::Thing),
    ("голов+и", "г+олови", Noun::Thing),
    ("вод+и", "в+оди", Noun::Thing),
    ("гор+и", "г+ори", Noun::Thing),
    ("земл+і", "з+емлі", Noun::Locative),
    ("душ+і", "д+уші", Noun::Locative),
    ("п+існі", "пісн+і", Noun::Locative),
    ("сестр+и", "с+естри", Noun::Person),
    ("ж+інки", "жінк+и", Noun::Person),
    ("т+ітки", "тітк+и", Noun::Person),
    ("дочк+и", "д+очки", Noun::Person),
    ("кн+ижки", "книжк+и", Noun::Thing),
    ("д+умки", "думк+и", Noun::Thing),
    ("з+ірки", "зірк+и", Noun::Thing),
    ("сторон+и", "ст+орони", Noun::Thing),
    ("стін+и", "ст+іни", Noun::Thing),
    ("війн+и", "в+ійни", Noun::Thing),
    ("цін+и", "ц+іни", Noun::Thing),
    ("губ+и", "г+уби", Noun::Thing),
    ("щок+и", "щ+оки", Noun::Thing),
    ("зим+и", "з+ими", Noun::Thing),
    ("весн+и", "в+есни", Noun::Thing),
    ("рік+и", "р+іки", Noun::Thing),
    ("трав+и", "тр+ави", Noun::Thing),
    ("сльоз+и", "сль+ози", Noun::Thing),
    ("бджол+и", "бдж+оли", Noun::Thing),
    ("р+ічки", "річк+и", Noun::Thing),
    ("к+азки", "казк+и", Noun::Thing),
    ("пом+илки", "помилк+и", Noun::Thing),
    ("х+ати", "хат+и", Noun::Thing),
    ("кв+ітки", "квітк+и", Noun::Thing),
    ("л+ожки", "ложк+и", Noun::Thing),
    ("ч+ашки", "чашк+и", Noun::Thing),
    ("р+учки", "ручк+и", Noun::Thing),
    ("с+умки", "сумк+и", Noun::Thing),
    ("пл+яшки", "пляшк+и", Noun::Thing),
    ("коп+ійки", "копійк+и", Noun::Thing),
    ("под+ушки", "подушк+и", Noun::Thing),
    ("к+артки", "картк+и", Noun::Thing),
    ("ш+апки", "шапк+и", Noun::Thing),
    ("сор+очки", "сорочк+и", Noun::Thing),
    ("сл+ова", "слов+а", Noun::Thing),
    ("м+іста", "міст+а", Noun::Thing),
    ("м+ісця", "місц+я", Noun::Thing),
    ("сел+а", "с+ела", Noun::Thing),
    ("вікн+а", "в+ікна", Noun::Thing),
    ("м+оря", "мор+я", Noun::Thing),
    ("п+оля", "пол+я", Noun::Thing),
    ("т+іла", "тіл+а", Noun::Thing),
    ("д+іла", "діл+а", Noun::Thing),
    ("д+ерева", "дер+ева", Noun::Thing),
    ("+озера", "оз+ера", Noun::Thing),
    ("пр+ава", "прав+а", Noun::Thing),
    ("крил+а", "кр+ила", Noun::Thing),
    ("числ+а", "ч+исла", Noun::Thing),
    ("с+ерця", "серц+я", Noun::Thing),
    ("св+ята", "свят+а", Noun::Thing),
    ("к+олеса", "кол+еса", Noun::Thing),
    ("в+ійська", "військ+а", Noun::Thing),
    ("дз+еркала", "дзеркал+а", Noun::Thing),
];

/// Lexikalische Homographen mit Wortstämmen, die irgendwo im Chunk die erste
/// bzw. zweite Lesart belegen. Das nächstgelegene Stichwort gewinnt.
const SENSES: &[(&str, &[&str], &str, &[&str])] = &[
    (
        "з+амок",
        &[
            "старовин",
            "давн",
            "середньовіч",
            "кам'ян",
            "лицар",
            "корол",
            "феодал",
            "княз",
            "граф",
            "казков",
            "неприступн",
            "веж",
            "мур",
            "турист",
            "екскурс",
            "пагорб",
            "скел",
            "принц",
            "руїн",
            "музе",
            "столітт",
            "облог",
            "фортец",
        ],
        "зам+ок",
        &[
            "двер",
            "ключ",
            "навісн",
            "іржав",
            "відімк",
            "замкн",
            "злам",
            "хвіртк",
            "сейф",
            "ворот",
            "засув",
            "кодов",
            "валіз",
            "гараж",
            "шаф",
        ],
    ),
    (
        "м+ука",
        &[
            "душ",
            "серц",
            "нестерпн",
            "гірк",
            "пекельн",
            "страшн",
            "справжн",
            "чекан",
            "розлук",
            "совіст",
        ],
        "мук+а",
        &[
            "пшен",
            "житн",
            "борош",
            "хліб",
            "тіст",
            "млин",
            "пекар",
            "випік",
            "пирог",
            "пиріг",
            "кілограм",
            "мішк",
            "мішок",
            "просі",
            "кукурудз",
            "гречан",
            "вівсян",
            "мелен",
            "кухн",
            "дріждж",
            "цук",
            "ґатунк",
            "сорт",
            "магазин",
            "закінчил",
            "пакет",
            "годиться",
        ],
    ),
    (
        "+атлас",
        &[
            "карт",
            "географ",
            "анатом",
            "школ",
            "шкіл",
            "дорож",
            "зорян",
            "сторін",
            "книг",
            "світу",
            "країн",
        ],
        "атл+ас",
        &[
            "сукн",
            "шовк",
            "тканин",
            "плат",
            "блиск",
            "блищ",
            "шит",
            "шил",
            "рожев",
            "ніжн",
            "подушк",
            "стрічк",
            "крав",
            "швачк",
            "весіл",
            "гладк",
            "підкладк",
            "наречен",
            "метр",
        ],
    ),
    (
        "+орган",
        &[
            "влад",
            "держав",
            "внутрішн",
            "лікар",
            "людськ",
            "людин",
            "важлив",
            "життєв",
            "тіл",
            "організм",
            "пересад",
            "контрол",
            "керівн",
            "донор",
            "хвор",
        ],
        "орг+ан",
        &[
            "концерт",
            "музик",
            "музич",
            "церкв",
            "собор",
            "філармон",
            "грав",
            "грає",
            "звуч",
            "лун",
            "костел",
            "костьол",
            "бах",
            "труб",
            "мелод",
            "клавіш",
            "меса",
        ],
    ),
    (
        "+образи",
        &[
            "худож",
            "роман",
            "картин",
            "літератур",
            "яскрав",
            "митц",
            "поет",
            "жіноч",
            "святих",
            "кіно",
            "актор",
            "письменн",
            "сценічн",
        ],
        "обр+ази",
        &[
            "пробач",
            "вибач",
            "прост",
            "прощ",
            "гірк",
            "забу",
            "принижен",
            "словесн",
            "кривд",
            "бол",
            "біль",
            "сльоз",
            "плак",
            "помст",
            "терп",
            "сварк",
            "зло",
            "серц",
            "давн",
            "погроз",
            "лайк",
            "лайл",
            "тримай",
        ],
    ),
    (
        "ж+ила",
        &[
            "кров",
            "золот",
            "рудн",
            "шахт",
            "набряк",
            "шиї",
            "скрон",
            "пульс",
            "породі",
            "лоб",
            "чол",
            "геолог",
            "здул",
            "руді",
        ],
        "жил+а",
        &[],
    ),
    (
        "шк+ода",
        &[
            "завда",
            "довкіл",
            "збитк",
            "здоров",
            "відшкод",
            "заподі",
            "посів",
            "врожа",
            "урожа",
            "майн",
            "значн",
            "велик",
            "матеріальн",
            "непоправн",
            "користь",
            "екологічн",
        ],
        "шкод+а",
        &[
            "що", "мені", "тобі", "йому", "їй", "нам", "часу", "дуже", "так", "його", "її",
        ],
    ),
];

/// Bessere Vorgabe als der einzige Wörterbucheintrag. Die Tabelle greift nur,
/// wenn keine Kontextregel entscheidet.
const DEFAULTS: &[&str] = &[
    "як+а",
    "як+у",
    "говор+и",
    "куп+и",
    "люб+и",
    "гас+и",
    "м+ісяці",
    "м+узика",
    "м+узики",
    "чоловік+ів",
    "чоловік+ам",
    "чоловік+ами",
    "чоловік+ах",
    "вих+одить",
    "вих+оджу",
    "вих+одиш",
    "вих+одимо",
    "вих+одите",
    "вих+одять",
    "д+ержать",
    "майстр+и",
    "патрул+і",
    "побаж+ання",
    "побаж+аннями",
    "казк+овий",
    "р+ання",
    "підм+ога",
    "весн+у",
    "прибул+и",
    "прибул+о",
    "найнял+и",
    "найнял+а",
    "в+ипадки",
    "п+оказ",
    "ан+алізи",
    "заспів+ай",
    "прос+увається",
    "прос+уваються",
    "заверш+ити",
    "перев+ернуть",
];

/// Nachbarwörter eines Tokens bis zur nächsten Satz- oder Teilsatzgrenze,
/// das nächstliegende zuerst.
struct Context<'a> {
    before: Vec<String>,
    after: Vec<String>,
    /// Ob ein Wort im Wörterbuch steht.
    known: &'a dyn Fn(&str) -> bool,
}

impl<'a> Context<'a> {
    fn new(tokens: &[Token], index: usize, known: &'a dyn Fn(&str) -> bool) -> Self {
        Self {
            before: clause_words(tokens[..index].iter().rev()),
            after: clause_words(tokens[index + 1..].iter()),
            known,
        }
    }

    /// Plural-Adjektiv, -Partizip oder -Pronomen: `нові`, `ці`, `мої`.
    ///
    /// `центрі` und `жителі` enden genauso, sind aber Substantive; ein Adjektiv
    /// braucht deshalb eine Grundform auf `-ий`/`-ій` im Wörterbuch.
    fn is_plural_adjective(&self, word: &str) -> bool {
        PLURAL_PRONOUNS.contains(&word)
            || ends_with_any(word, &["ські", "цькі", "зькі"])
            || word.strip_suffix(['і', 'ї']).is_some_and(|stem| {
                !stem.is_empty()
                    && ["ий", "ій", "їй"]
                        .iter()
                        .any(|ending| (self.known)(&format!("{stem}{ending}")))
            })
    }

    fn prev(&self, skip: usize) -> &str {
        self.before.get(skip).map_or("", String::as_str)
    }

    fn next(&self, skip: usize) -> &str {
        self.after.get(skip).map_or("", String::as_str)
    }
}

fn clause_words<'a>(tokens: impl Iterator<Item = &'a Token>) -> Vec<String> {
    let mut words = Vec::new();
    for token in tokens {
        if token.process {
            words.extend(word_of(token));
            if words.len() == WINDOW {
                break;
            }
        } else if token.raw.iter().any(|ch| is_clause_boundary(*ch)) {
            break;
        }
    }
    words
}

fn is_clause_boundary(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | '!' | '?' | ';' | ':' | '(' | ')' | '…' | '—' | '–' | '\n'
    )
}

/// Wort eines Tokens ohne Randzeichen und `+`, mit ASCII-Apostroph.
fn word_of(token: &Token) -> Option<String> {
    let (start, end) = word_bounds(&token.clean)?;
    Some(
        token.clean[start..end]
            .iter()
            .filter(|ch| **ch != '+')
            .map(|ch| match ch {
                '\u{2018}' | '\u{2019}' | '\u{02bc}' => '\'',
                other => *other,
            })
            .collect(),
    )
}

/// Position des `+` in einer markierten Form, wenn sie ohne Marke `word` ergibt.
fn mark_in(marked: &str, word: &str) -> Option<usize> {
    let (head, tail) = marked.split_once('+')?;
    let rest = word.strip_prefix(head)?;
    (rest == tail).then(|| head.chars().count())
}

fn ends_with_any(word: &str, endings: &[&str]) -> bool {
    endings.iter().any(|ending| word.ends_with(ending))
}

/// Verbform im Plural: `звучали`, `лежать`, `продаються`.
fn is_plural_verb(word: &str) -> bool {
    let stem = word
        .strip_suffix("ся")
        .or_else(|| word.strip_suffix("сь"))
        .unwrap_or(word);
    word != "коли" && ends_with_any(stem, &["ли", "уть", "ють", "ать", "ять"])
}

/// Plural-Pronomen auf `-і`/`-ї`; Adjektive belegt das Wörterbuch.
const PLURAL_PRONOUNS: &[&str] = &[
    "ці",
    "ті",
    "мої",
    "твої",
    "свої",
    "наші",
    "ваші",
    "їхні",
    "всі",
    "усі",
    "такі",
    "які",
    "чиї",
    "самі",
    "інші",
    "деякі",
    "оці",
    "отакі",
    "певні",
    "останні",
];

/// Verbform, auf die ein Akkusativobjekt oder Subjekt folgen kann. Die
/// Endungen sind eine Heuristik; Abstrakta auf `-ість` und ähnliche sind ausgenommen.
fn is_verb_like(word: &str) -> bool {
    const NOUNS: &[&str] = &[
        "сила",
        "могила",
        "хвиля",
        "край",
        "чай",
        "урожай",
        "врожай",
        "звичай",
        "землю",
        "волю",
        "душу",
        "тишу",
    ];
    let stem = word
        .strip_suffix("ся")
        .or_else(|| word.strip_suffix("сь"))
        .unwrap_or(word);
    !NOUNS.contains(&word)
        && !stem.ends_with("ість")
        && ends_with_any(
            stem,
            &[
                "ти", "ить", "їть", "уть", "ють", "ать", "ять", "іть", "ли", "ав", "яв", "ив",
                "ув", "ала", "яла", "ила", "іла", "ула", "ало", "ило", "ємо", "имо", "емо", "єш",
                "еш", "иш", "є", "аю", "яю", "ую", "ію", "лю", "жу", "чу", "шу", "йте", "ай", "яй",
                "мий", "ючи", "ачи", "вши",
            ],
        )
}

/// Wörter, die den Genitiv regieren: Mengen, Mangel und einige Verben.
fn governs_genitive(word: &str) -> bool {
    const WORDS: &[&str] = &[
        "немає",
        "нема",
        "бракує",
        "бракувало",
        "вистачає",
        "вистачить",
        "вистачало",
        "досить",
        "достатньо",
        "багато",
        "мало",
        "трохи",
        "небагато",
        "більше",
        "менше",
        "стільки",
        "скільки",
        "повно",
        "боїться",
        "боюся",
        "боялася",
        "боявся",
        "потребує",
        "потребують",
        "стосується",
        "торкнувся",
        "торкнулася",
        "торкається",
        "дотримав",
        "напився",
        "напилася",
        "пів",
        "половина",
        "позбувся",
        "навчає",
        "зазнав",
        "зазнала",
        "досяг",
        "досягла",
    ];
    WORDS.contains(&word)
}

/// `Some(true)` für Nominativ/Akkusativ Plural, `Some(false)` für Genitiv
/// Singular (und Zählform), `None` ohne Hinweis.
fn noun_is_plural(context: &Context, noun: Noun) -> Option<bool> {
    // Possessiva `його/її/їх` sind unveränderlich und sagen selbst nichts aus.
    let before: Vec<&str> = context
        .before
        .iter()
        .map(String::as_str)
        .filter(|word| !matches!(*word, "його" | "її" | "їх"))
        .collect();
    let next = context.next(0);
    let plural_verb_follows = is_plural_verb(next)
        || (matches!(
            next,
            "не" | "вже" | "уже" | "ще" | "знову" | "завжди" | "часто" | "швидко"
        ) && is_plural_verb(context.next(1)));

    let Some(&prev) = before.first() else {
        // Am Teilsatzanfang ohne Possessivum steht meist das Subjekt.
        return (context.before.is_empty() || plural_verb_follows).then_some(true);
    };
    let numeral = SMALL_NUMERALS.contains(&prev)
        || ((context.is_plural_adjective(prev) || prev.ends_with("их"))
            && before
                .get(1)
                .is_some_and(|word| SMALL_NUMERALS.contains(word)));
    if numeral
        || GENITIVE_PREPOSITIONS.contains(&prev)
        || governs_genitive(prev)
        || (ends_with_any(prev, &["ої", "єї", "ого"]) && !matches!(prev, "мої" | "твої" | "свої"))
    {
        return Some(false);
    }
    if ACCUSATIVE_PREPOSITIONS.contains(&prev) {
        return Some(noun == Noun::Thing);
    }
    if context.is_plural_adjective(prev) {
        return Some(true);
    }
    if noun == Noun::Locative && ends_with_any(prev, &["ій", "їй"]) {
        return Some(false);
    }
    // `Відчини вікна`: Imperative auf `-и` stehen am Anfang des Teilsatzes.
    let imperative = before.len() == 1 && prev.ends_with('и');
    // `на краю села`: Direkt nach einer Präposition steht kein Verb.
    let after_preposition = before.get(1).is_some_and(|word| {
        GENITIVE_PREPOSITIONS.contains(word) || ACCUSATIVE_PREPOSITIONS.contains(word)
    });
    if !after_preposition && (imperative || is_verb_like(prev)) {
        let negated = before.get(1) == Some(&"не") && !is_plural_verb(prev);
        return Some(!negated);
    }
    // `жителі села зібралися`: Das Pluralverb gehört zum Substantiv davor.
    let noun_before = after_preposition || ends_with_any(prev, &["и", "і", "ї"]);
    if plural_verb_follows && !noun_before {
        return Some(true);
    }
    if context.before.len() != before.len() {
        return None;
    }
    // Nach Konjunktionen, Partikeln und Adverbien bleibt es beim Plural; nach
    // einem Substantiv (`край поля`) ist die Form ein Genitivattribut.
    const FUNCTION_WORDS: &[&str] = &[
        "і",
        "й",
        "та",
        "а",
        "але",
        "або",
        "чи",
        "що",
        "як",
        "коли",
        "де",
        "бо",
        "щоб",
        "якщо",
        "не",
        "ні",
        "вже",
        "уже",
        "ще",
        "тут",
        "там",
        "тепер",
        "лише",
        "тільки",
        "навіть",
        "ось",
        "це",
        "дуже",
        "часто",
        "знову",
        "зараз",
        "сьогодні",
        "завтра",
        "вчора",
        "завжди",
        "раптом",
        "мене",
        "мені",
        "тобі",
        "собі",
        "йому",
        "їй",
        "нам",
        "вам",
        "їм",
        "я",
        "ти",
        "він",
        "вона",
        "ми",
        "ви",
        "вони",
        "його",
        "треба",
        "можна",
        "вранці",
        "вночі",
        "ввечері",
        "навесні",
        "восени",
        "влітку",
        "взимку",
        "всюди",
        "скрізь",
        "тоді",
        "потім",
    ];
    Some(FUNCTION_WORDS.contains(&prev) || prev.ends_with('о'))
}

/// Lesart nach dem nächstgelegenen Stichwort im Chunk; bei Gleichstand `None`.
fn sense_position(tokens: &[Token], index: usize, word: &str) -> Option<usize> {
    let (first, first_cues, second, second_cues) = SENSES
        .iter()
        .find(|(first, ..)| mark_in(first, word).is_some())?;
    // Eine Satz- oder Teilsatzgrenze zählt wie vier Wörter Abstand.
    let nearest = |tokens: &mut dyn Iterator<Item = &Token>, cues: &[&str]| {
        let mut distance = 0;
        for token in tokens {
            if token.process {
                let Some(word) = word_of(token) else { continue };
                if cues.iter().any(|cue| word.starts_with(cue)) {
                    return distance;
                }
                distance += 1;
            } else if token.raw.iter().any(|ch| is_clause_boundary(*ch)) {
                distance += WINDOW;
            }
        }
        usize::MAX
    };
    let distance = |cues: &[&str]| {
        nearest(&mut tokens[..index].iter().rev(), cues)
            .min(nearest(&mut tokens[index + 1..].iter(), cues))
    };
    let (left, right) = (distance(first_cues), distance(second_cues));
    match left.cmp(&right) {
        std::cmp::Ordering::Less => mark_in(first, word),
        std::cmp::Ordering::Greater => mark_in(second, word),
        std::cmp::Ordering::Equal => None,
    }
}

/// Einzelregeln für Homographen verschiedener Wortarten.
fn word_class_reading(context: &Context, word: &str) -> Option<&'static str> {
    let prev = context.prev(0);
    let next = context.next(0);
    let infinitive = |word: &str| ends_with_any(word, &["ти", "тися", "тись"]);
    Some(match word {
        "мука" if next == "для" => "мук+а",
        "брати" => {
            let noun = SMALL_NUMERALS.contains(&prev)
                || context.is_plural_adjective(prev)
                || context
                    .after
                    .iter()
                    .take(3)
                    .any(|word| is_plural_verb(word));
            if noun { "брат+и" } else { "бр+ати" }
        }
        "плачу" => {
            const MONEY: &[&str] = &[
                "грош",
                "подат",
                "рахун",
                "карт",
                "готівк",
                "штраф",
                "грив",
                "оренд",
                "квартир",
                "послуг",
                "кредит",
                "комунал",
                "внес",
                "борг",
                "аліменти",
                "більше",
                "менше",
            ];
            let instrumental = ends_with_any(context.next(1), &["ою", "ею", "ним", "ом", "ами"]);
            let pays = (next == "за" && !instrumental)
                || context
                    .before
                    .iter()
                    .chain(&context.after)
                    .any(|word| MONEY.iter().any(|cue| word.starts_with(cue)));
            if pays { "плач+у" } else { "пл+ачу" }
        }
        "мала" => {
            const ADJECTIVE_CUES: &[&str] = &[
                "ця",
                "та",
                "така",
                "моя",
                "твоя",
                "наша",
                "ваша",
                "дуже",
                "зовсім",
                "ще",
                "надто",
                "занадто",
                "ота",
                "одна",
                "була",
                "досить",
                "доволі",
                "замість",
            ];
            let adjective = ADJECTIVE_CUES.contains(&prev)
                || (prev.is_empty() && ends_with_any(next, &["а", "я"]) && next != "вона");
            if adjective { "мал+а" } else { "м+ала" }
        }
        "жила" => "жил+а",
        "дорога" => {
            const DEGREE: &[&str] = &[
                "дуже",
                "надто",
                "занадто",
                "така",
                "досить",
                "доволі",
                "найбільш",
                "ти",
                "мені",
                "надзвичайно",
                "настільки",
                "не",
                "як",
            ];
            let attribute = ends_with_any(next, &["а", "я"])
                && !ends_with_any(next, &["ла", "лася", "ться"])
                && !matches!(next, "на" | "для" | "за" | "а" | "та" | "біля");
            let vocative = matches!(
                next,
                "мамо" | "подруго" | "бабусю" | "моя" | "сестро" | "доню"
            );
            if DEGREE.contains(&prev) || attribute || vocative {
                "дорог+а"
            } else {
                "дор+ога"
            }
        }
        "добра" => {
            const NOUN_CUES: &[&str] = &[
                "багато",
                "бажаю",
                "бажаємо",
                "бажати",
                "зичу",
                "зичимо",
                "стільки",
                "мало",
                "немає",
                "нема",
                "побільше",
                "більше",
                "джерело",
                "шлях",
                "сила",
                "повно",
                "і",
                "й",
                "перемога",
                "крапля",
                "краплю",
            ];
            let conjunct =
                matches!(prev, "і" | "й" | "та") && !ends_with_any(context.prev(1), &["а", "я"]);
            let noun = GENITIVE_PREPOSITIONS.contains(&prev)
                || prev.ends_with("ого")
                || (NOUN_CUES.contains(&prev) && !matches!(prev, "і" | "й"))
                || conjunct
                || context
                    .before
                    .iter()
                    .any(|word| word.starts_with("бажа") || word.starts_with("зичи"));
            if noun { "добр+а" } else { "д+обра" }
        }
        "вина" => {
            if context.is_plural_adjective(prev) || is_plural_verb(next) {
                "в+ина"
            } else {
                "вин+а"
            }
        }
        "роки" => {
            if SMALL_NUMERALS.contains(&prev) {
                "р+оки"
            } else {
                "рок+и"
            }
        }
        "нічого" => {
            let negated = context.before.iter().any(|word| word == "не");
            if !negated && (infinitive(next) || infinitive(context.next(1))) {
                "н+ічого"
            } else {
                "ніч+ого"
            }
        }
        "шкода" => {
            if ends_with_any(prev, &["ка", "на", "ця", "ша"]) {
                "шк+ода"
            } else {
                "шкод+а"
            }
        }
        "тепло" => {
            const GIVING: &[&str] = &[
                "збер",
                "берег",
                "відда",
                "дає",
                "дав",
                "дару",
                "випромін",
                "втрач",
                "відчу",
                "люби",
                "виділ",
                "пропуска",
                "несе",
                "принос",
            ];
            let noun = prev.ends_with('е') && prev != "вже" && prev != "уже" && prev != "де"
                || matches!(
                    prev,
                    "про" | "через" | "за" | "на" | "його" | "її" | "людське"
                )
                || GIVING.iter().any(|cue| prev.starts_with(cue));
            if noun { "тепл+о" } else { "т+епло" }
        }
        "музика" | "музики"
            if prev.ends_with("ий") || (prev.ends_with("ого") && prev != "його") =>
        {
            if word == "музика" {
                "муз+ика"
            } else {
                "муз+ики"
            }
        }
        "образи" if noun_is_plural(context, Noun::Thing) == Some(false) => "обр+ази",
        _ => return None,
    })
}

/// Liefert die kontextabhängige Betonung für ein Homograph-Token.
///
/// `known` sagt, ob ein klein geschriebenes Wort im Wörterbuch steht. Gibt
/// `None` zurück, wenn das Token kein bekanntes Homograph ist oder der
/// Kontext keine eindeutige Lesart erzwingt.
pub(crate) fn override_position(
    tokens: &[Token],
    index: usize,
    known: &dyn Fn(&str) -> bool,
) -> Option<usize> {
    let token = tokens.get(index)?;
    if !token.process {
        return None;
    }
    let word = word_of(token)?;

    for (table, prepositions) in [
        (PRONOUNS, None),
        (LOCATIVE_PRONOUNS, Some(LOCATIVE_PREPOSITIONS)),
    ] {
        for (shifted, free) in table {
            let Some(position) = mark_in(shifted, &word) else {
                continue;
            };
            let context = Context::new(tokens, index, known);
            let prev = context.prev(0);
            let after_preposition = match prepositions {
                Some(list) => list.contains(&prev),
                None => {
                    GENITIVE_PREPOSITIONS.contains(&prev) || ACCUSATIVE_PREPOSITIONS.contains(&prev)
                }
            };
            return if after_preposition {
                Some(position)
            } else {
                mark_in(free, &word)
            };
        }
    }

    for (singular, plural, noun) in NOUNS {
        if let Some(position) = mark_in(singular, &word) {
            return match noun_is_plural(&Context::new(tokens, index, known), *noun)? {
                true => mark_in(plural, &word),
                false => Some(position),
            };
        }
    }

    sense_position(tokens, index, &word)
        .or_else(|| {
            word_class_reading(&Context::new(tokens, index, known), &word)
                .and_then(|marked| mark_in(marked, &word))
        })
        .or_else(|| DEFAULTS.iter().find_map(|marked| mark_in(marked, &word)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::accentor_uk::{VOWELS, tokenize};

    fn known(word: &str) -> bool {
        ["новий", "далекий"].contains(&word)
    }

    /// Satz mit genau einer Marke; sie wird entfernt und muss wiederkommen.
    fn check(marked: &str) {
        let chars: Vec<char> = marked.chars().filter(|ch| *ch != '+').collect();
        let tokens = tokenize(&chars);
        let expected = marked.chars().position(|ch| ch == '+').expect("Marke");
        let mut start = 0;
        for (index, token) in tokens.iter().enumerate() {
            let end = start + token.raw.len();
            if (start..end).contains(&expected) {
                let offset = word_bounds(&token.clean).expect("Wort").0;
                let got = override_position(&tokens, index, &known).map(|at| start + offset + at);
                assert_eq!(got, Some(expected), "{marked}");
                return;
            }
            start = end;
        }
        panic!("Marke außerhalb der Tokens: {marked}");
    }

    fn position(text: &str, word: &str) -> Option<usize> {
        let tokens = tokenize(&text.chars().collect::<Vec<_>>());
        let index = tokens
            .iter()
            .position(|token| token.process && word_of(token).as_deref() == Some(word))
            .expect("Zielwort im Satz");
        override_position(&tokens, index, &known)
    }

    #[test]
    fn tables_mark_vowels_and_have_no_duplicates() {
        let pairs = PRONOUNS.iter().chain(LOCATIVE_PRONOUNS);
        let groups: Vec<Vec<&str>> = pairs
            .map(|(a, b)| vec![*a, *b])
            .chain(NOUNS.iter().map(|(a, b, _)| vec![*a, *b]))
            .chain(SENSES.iter().map(|(a, _, b, _)| vec![*a, *b]))
            .chain(DEFAULTS.iter().map(|a| vec![*a]))
            .collect();
        let mut seen = std::collections::HashSet::new();
        for group in groups {
            let word = group[0].replace('+', "");
            for marked in &group {
                let at = mark_in(marked, &word).expect("beide Lesarten sind dasselbe Wort");
                let vowel = word.chars().nth(at).expect("Position im Wort");
                assert!(VOWELS.contains(vowel), "{marked}");
            }
            assert!(seen.insert(word.clone()), "{word} steht doppelt");
        }
    }

    #[test]
    fn pronouns_shift_after_prepositions_only() {
        for sentence in [
            "Він чекає на м+ене.",
            "Вона бачить мен+е.",
            "Поклади до с+ебе.",
            "Він знає себ+е.",
            "Том+у ми пішли.",
            "На т+ому березі тихо.",
            "Чом+у ти мовчиш?",
            "У ч+ому справа?",
        ] {
            check(sentence);
        }
    }

    #[test]
    fn noun_case_follows_the_clause_frame() {
        for sentence in [
            "Мої р+уки замерзли.",
            "Він торкнувся моєї рук+и.",
            "У неї дві сестр+и.",
            "Я купив дві нові кн+ижки.",
            "На край п+оля впав туман.",
            "Біля вікн+а стоїть стіл.",
            "Відчини в+ікна!",
            "На земл+і лежав сніг.",
            "Замок стоїть на краю сел+а.",
            "У центрі м+іста відкрили парк.",
            "Жителі сел+а зібралися на площі.",
            "У глибині душ+і він сумнівався.",
            "Він їздив у далекі с+ела.",
        ] {
            check(sentence);
        }
    }

    #[test]
    fn castle_context_selects_castle_stress() {
        assert_eq!(position("старовинний замок", "замок"), Some(1));
        assert_eq!(position("кам’яний замок", "замок"), Some(1));
        assert_eq!(position("навісний замок", "замок"), Some(3));
        assert_eq!(position("новий замок", "замок"), None);
    }

    #[test]
    fn organ_follows_the_nearest_cue() {
        assert_eq!(position("У соборі звучав орган.", "орган"), Some(3));
        let text = "Музика звучала. Серце — важливий орган людини.";
        assert_eq!(position(text, "орган"), Some(0));
    }

    #[test]
    fn flour_context_selects_flour_stress() {
        assert_eq!(position("пшенична мука", "мука"), Some(3));
        assert_eq!(position("мука для випікання", "мука"), Some(3));
        assert_eq!(position("мука годиться для випікання", "мука"), Some(3));
        assert_eq!(position("гірка мука", "мука"), Some(1));
        assert_eq!(position("дивна мука", "мука"), None);
    }

    #[test]
    fn possessive_alone_does_not_force_plural() {
        assert_eq!(position("його слова звучали", "слова"), Some(4));
        assert_eq!(position("немає його слова", "слова"), Some(2));
        assert_eq!(position("не чути її слова", "слова"), Some(2));
        assert_eq!(position("обкладинка книжки", "книжки"), Some(2));
        assert_eq!(position("немає його книжки", "книжки"), Some(2));
    }

    #[test]
    fn punctuation_and_case_do_not_break_context() {
        assert_eq!(position("Старовинний, замок!", "замок"), Some(1));
        assert_eq!(position("Старовинний «замок»", "замок"), Some(1));
        assert_eq!(position("Ці, книжки.", "книжки"), Some(5));
    }

    #[test]
    fn unknown_words_have_no_override() {
        assert_eq!(position("тиха вулиця", "вулиця"), None);
    }
}
