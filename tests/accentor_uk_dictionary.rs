//! `with_ukrainian_dictionary` and `with_stress_options` on the v5 Ukrainian
//! n-gram accentor. The model is required; the test skips when it is absent.

use std::io::Write;
use std::path::Path;

use candle_core::Device;
use silero_v5_candle::{Silero, StressOptions};

fn skip(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("SILERO_REQUIRE_GOLDEN gesetzt: {reason}");
    }
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

fn load_model() -> Option<Silero> {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5-cis-base-nostress");
    if !dir.join("accentor.safetensors").is_file() {
        skip(&format!("{} fehlt", dir.display()));
        return None;
    }
    Some(Silero::load_with_device(&dir, &Device::Cpu).expect("Nostress-Modell lädt"))
}

#[test]
fn v5_ukrainian_dictionary_stresses_unknown_word_and_keeps_explicit_mark() {
    let Some(model) = load_model() else { return };
    let model = model
        .with_ukrainian_dictionary("молоко\t6\nтестен\t2\n")
        .expect("Wörterbuch wird angehängt");

    let accented = model
        .accent_text("тестен молоко", "ukr_igor")
        .expect("Betonung");
    assert!(
        accented.contains("т+естен"),
        "Wörterbuchbetonung fehlt: {accented:?}"
    );
    assert!(
        accented.contains("молок+о"),
        "Wörterbucheintrag für молоко fehlt: {accented:?}"
    );
    let explicit = model
        .accent_text("тестен мол+око", "ukr_igor")
        .expect("Betonung");
    assert!(
        explicit.contains("т+естен")
            && explicit.contains("мол+око")
            && !explicit.contains("молок+о"),
        "explizite Marke muss gewinnen: {explicit:?}"
    );

    let other_voice = model.accent_text("тестен", "ru_igor").expect("Betonung");
    assert_eq!(
        other_voice, "тестен",
        "der ukrainische Akzentor darf für ru_* nicht laufen"
    );
    assert!(!model.has_accentor_for("no_such_voice"));
}

#[test]
fn v5_ukrainian_input_normalizes_and_reports_warnings() {
    let Some(model) = load_model() else { return };
    let accented = model
        .accent_text("Привiт, молоко\u{0301}!", "ukr_igor")
        .expect("Betonung");
    assert!(
        accented.contains("прив+іт") && accented.contains("молок+о"),
        "Normalisierung fehlt: {accented:?}"
    );
    let warnings = model.input_warnings("Привiт, ыэ, abc 123, молоко\u{0301}", "ukr_igor");
    assert!(warnings.iter().any(|w| w.contains("Russian-only")));
    assert!(warnings.iter().any(|w| w.contains("Latin 'i'")));
    assert!(warnings.iter().any(|w| w.contains("Digits")));
    assert!(warnings.iter().any(|w| w.contains("U+0301")));
    assert!(
        model.input_warnings("Привiт, ы", "ru_igor").is_empty(),
        "russischer Pfad darf keine ukrainischen Warnungen liefern"
    );
    assert!(model.input_warnings("Привiт", "no_such_voice").is_empty());
}

#[test]
fn v5_dictionary_prefers_full_hyphenated_entry() {
    let Some(model) = load_model() else { return };
    let model = model
        .with_ukrainian_dictionary("абу\t3\nабу-дабі\t1\nдабі\t2\n")
        .expect("Wörterbuch wird angehängt");
    let accented = model.accent_text("абу-дабі", "ukr_igor").expect("Betonung");
    assert!(
        accented.contains("+абу-") && !accented.contains("аб+у"),
        "volle Kompositform fehlt: {accented:?}"
    );
}

#[test]
fn v5_dictionary_clitics_stay_unmarked_with_option() {
    let Some(model) = load_model() else { return };
    let model = model
        .with_ukrainian_dictionary("вона\t4\n")
        .expect("Wörterbuch wird angehängt");
    assert_eq!(
        model.accent_text("вона", "ukr_igor").expect("Betonung"),
        "вон+а"
    );
    let mut options = StressOptions::default();
    options.skip_clitics = true;
    let skipped = model.with_stress_options(options);
    assert_eq!(
        skipped.accent_text("вона", "ukr_igor").expect("Betonung"),
        "вона"
    );
}

#[test]
fn v5_ukrainian_stress_options_skip_clitics_and_allow_no_single_vowel() {
    let Some(model) = load_model() else { return };
    assert_eq!(
        model.accent_text("на", "ukr_igor").expect("Betonung"),
        "н+а"
    );

    let mut options = StressOptions::default();
    options.skip_clitics = true;
    let skipped = model.with_stress_options(options);
    assert_eq!(
        skipped.accent_text("на", "ukr_igor").expect("Betonung"),
        "на"
    );
    assert_eq!(
        skipped.accent_text("дім", "ukr_igor").expect("Betonung"),
        "д+ім"
    );

    options.stress_single_vowel = false;
    let no_single = skipped.with_stress_options(options);
    assert_eq!(
        no_single.accent_text("дім", "ukr_igor").expect("Betonung"),
        "дім"
    );
}
