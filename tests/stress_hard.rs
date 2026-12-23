//! Pins the hard-case stress-suite scores from `tests/data/`.
//!
//! RU requires `models/silero-v5-ru` with the generated `stress_dict.tsv`;
//! UK requires `models/silero-v5-cis-base-nostress`; the v5 dictionary test
//! also requires `models/silero-v5-cis-base-nostress/stress_dict.tsv`, and the
//! mykyta_v2 score requires `models/mykyta-v2/stress_dict.tsv`. Missing inputs
//! skip the test unless `SILERO_REQUIRE_GOLDEN` is set.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use candle_core::Device;
use serde::Deserialize;
use silero_v5_candle::Silero;

#[derive(Deserialize)]
struct Case {
    id: String,
    text: String,
    target: String,
    gold: String,
    #[serde(default)]
    accept: Vec<String>,
}

fn suite(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn skip(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("SILERO_REQUIRE_GOLDEN gesetzt: {reason}");
    }
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

fn form(token: &str) -> String {
    token
        .trim_matches(|c: char| !(c.is_alphanumeric() || c == '+'))
        .to_lowercase()
}

fn bare(token: &str) -> String {
    form(token).replace('+', "")
}

/// Same rule as `scripts/stress_bench_hard.py`: one researched target per sentence.
fn score(cases: &[Case], lines: &[String]) -> (usize, Vec<String>) {
    assert_eq!(
        cases.len(),
        lines.len(),
        "eine Ausgabezeile pro Fall erwartet"
    );
    let mut passed = 0;
    let mut errors = Vec::new();
    for (case, line) in cases.iter().zip(lines) {
        let target = case.target.to_lowercase();
        let expected: Vec<String> = std::iter::once(&case.gold)
            .chain(case.accept.iter())
            .map(|gold| gold.to_lowercase())
            .collect();
        let tokens: Vec<String> = line.split_whitespace().map(form).collect();
        let bare_tokens: Vec<String> = line.split_whitespace().map(bare).collect();
        if !bare_tokens.contains(&target) {
            errors.push(format!("{}: Ziel {target:?} fehlt in {line:?}", case.id));
        } else if tokens.iter().any(|token| expected.contains(token)) {
            passed += 1;
        } else {
            let got: Vec<&String> = tokens
                .iter()
                .filter(|token| {
                    let naked = bare(token);
                    naked.contains(&target) || target.contains(naked.as_str())
                })
                .collect();
            errors.push(format!(
                "{}: {target:?} erwartet {expected:?}, gelesen {got:?} in {line:?}",
                case.id
            ));
        }
    }
    (passed, errors)
}

fn cases(name: &str) -> Vec<Case> {
    serde_json::from_str(&fs::read_to_string(suite(name)).expect("Suite ist lesbar"))
        .expect("Suite ist gültiges JSON")
}

fn run_model(model: &Silero, cases: &[Case], name: &str, voice: &str, minimum: usize) {
    let lines: Vec<String> = cases
        .iter()
        .map(|case| {
            model
                .accent_text(&case.text, voice)
                .unwrap_or_else(|error| panic!("{}: {error}", case.id))
        })
        .collect();
    let (passed, errors) = score(cases, &lines);
    println!("{name}: {passed}/{} (mindestens {minimum})", cases.len());
    assert!(
        passed >= minimum,
        "{name}: nur {passed}/{} betont, mindestens {minimum} erwartet; Fehler:\n{}",
        cases.len(),
        errors.join("\n")
    );
}

fn run(dir: &str, name: &str, voice: &str, minimum: usize, needs_dict: bool) {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    if !dir.is_dir() {
        skip(&format!("{} fehlt", dir.display()));
        return;
    }
    if needs_dict && !dir.join("stress_dict.tsv").is_file() {
        skip(&format!(
            "{} fehlt; scripts/export_stress_dict.py erzeugt sie",
            dir.join("stress_dict.tsv").display()
        ));
        return;
    }
    let cases = cases(name);
    let model = Silero::load_with_device(&dir, &Device::Cpu).expect("Modell lädt");
    run_model(&model, &cases, name, voice, minimum);
}

#[test]
fn ru_hard_suite_keeps_60_of_60() {
    run(
        "models/silero-v5-ru",
        "stress_hard60.json",
        "baya",
        60,
        true,
    );
}

#[test]
fn uk_hard_suite_keeps_45_of_60() {
    run(
        "models/silero-v5-cis-base-nostress",
        "stress_hard60_uk.json",
        "ukr_igor",
        45,
        false,
    );
}

#[test]
fn mykyta_hard_suite_keeps_60_of_60_with_dictionary() {
    run(
        "models/mykyta-v2",
        "stress_hard60_uk.json",
        "mykyta",
        60,
        true,
    );
}

/// Entwicklungssatz der Kontextregeln in `src/text/homographs_uk.rs`.
#[test]
fn mykyta_homograph_dev_suite_keeps_255_of_260() {
    run(
        "models/mykyta-v2",
        "stress_homographs_uk_dev.json",
        "mykyta",
        255,
        true,
    );
}

/// Unabhängig geschriebene Sätze; Regeln nicht an den Fehlern dieses Satzes ausrichten.
#[test]
fn mykyta_homograph_heldout_suite_keeps_239_of_260() {
    run(
        "models/mykyta-v2",
        "stress_homographs_uk_heldout.json",
        "mykyta",
        239,
        true,
    );
}

/// Wörter außerhalb des Wörterbuchs betont der optionale n-Gramm-Akzentor;
/// Einsilber und explizite Marken bleiben unverändert.
#[test]
fn mykyta_accentor_fallback_stresses_unknown_words() {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    for file in ["stress_dict.tsv", "accentor.safetensors", "ngrams.txt"] {
        if !dir.join(file).is_file() {
            skip(&format!("{} fehlt", dir.join(file).display()));
            return;
        }
    }
    let model = Silero::load_with_device(&dir, &Device::Cpu).expect("Modell lädt");
    let check = |model: &Silero| {
        let accented = model
            .accent_text("Я «спрацює» на спрацю+є", "mykyta")
            .expect("Betonung");
        assert_eq!(accented, "я «спрац+ює» на спрацю+є");
    };
    check(&model);
    let model = model
        .with_ukrainian_dictionary("вода\t4\n")
        .expect("Wörterbuch wird ersetzt");
    check(&model);
}

/// Derselbe Rückfall für Aufrufer ohne Dateisystem: Parts-Loader, Wörterbuch,
/// Akzentor.
#[test]
fn mykyta_parts_accentor_stresses_unknown_words() {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    for file in [
        "config.json",
        "acoustic.safetensors",
        "stress_dict.tsv",
        "accentor.safetensors",
        "ngrams.txt",
    ] {
        if !dir.join(file).is_file() {
            skip(&format!("{} fehlt", dir.join(file).display()));
            return;
        }
    }
    let read = |file: &str| fs::read_to_string(dir.join(file)).expect("Datei ist lesbar");
    let bytes = |file: &str| fs::read(dir.join(file)).expect("Datei ist lesbar");
    let model =
        Silero::load_mykyta_v2_from_parts(&read("config.json"), bytes("acoustic.safetensors"))
            .expect("Parts-Loader lädt")
            .with_ukrainian_dictionary(&read("stress_dict.tsv"))
            .expect("Wörterbuch wird angehängt")
            .with_ukrainian_accentor(&bytes("accentor.safetensors"), &read("ngrams.txt"))
            .expect("Akzentor wird angehängt");
    let accented = model
        .accent_text("Я «спрацює» на спрацю+є", "mykyta")
        .expect("Betonung");
    assert_eq!(accented, "я «спрац+ює» на спрацю+є");
}

#[test]
fn uk_v5_hard_suite_keeps_60_of_60_with_attached_dictionary() {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5-cis-base-nostress");
    if !dir.is_dir() {
        skip(&format!("{} fehlt", dir.display()));
        return;
    }
    let dictionary = dir.join("stress_dict.tsv");
    if !dictionary.is_file() {
        skip(&format!(
            "{} fehlt; scripts/export_stress_dict.py erzeugt sie",
            dictionary.display()
        ));
        return;
    }
    let tsv = fs::read_to_string(&dictionary).expect("stress_dict.tsv ist lesbar");
    let cases = cases("stress_hard60_uk.json");
    let model = Silero::load_with_device(&dir, &Device::Cpu)
        .expect("Modell lädt")
        .with_ukrainian_dictionary(&tsv)
        .expect("Wörterbuch wird angehängt");
    run_model(&model, &cases, "stress_hard60_uk.json", "ukr_igor", 60);
}
