//! End-to-End-Test des dedizierten ukrainischen v4_ua-Pakets.
//!
//! Prüft Textfrontend, Loader, Akustik und den 48-kHz-HiFi-GAN/PQMF-Vocoder
//! gegen die Python-Goldens. Läuft nur im Release-Build und mit
//! `models/silero-v4-ua/`; ohne `SILERO_REQUIRE_GOLDEN` wird übersprungen.
#![cfg(feature = "test-util")]

use std::fs;
use std::path::Path;

use candle_core::{DType, Device};

use silero_v5_candle::Silero;

/// Grenzen des Hybridpakets gegen das f32-Golden: größte Einzelabweichung und
/// kleinster Signal-Fehler-Abstand in dB.
///
/// Mit f32-Akustik (`--dtype mixed|f32`): gemessen 3,3e-2 und 44 dB. Der größere
/// Vocoder verstärkt die Mel-Differenz des Ports an einzelnen Stellen.
const HYBRID_LIMITS_F32: (f32, f32) = (5e-2, 40.0);
/// Mit f16-Akustik (`--dtype f16`, Standard) kommt der Rundungsfehler dazu.
const HYBRID_LIMITS_F16: (f32, f32) = (2e-1, 20.0);

fn snr_db(got: &[f32], want: &[f32]) -> f32 {
    let signal: f32 = want.iter().map(|x| x * x).sum();
    let noise: f32 = got.iter().zip(want).map(|(a, b)| (a - b).powi(2)).sum();
    10.0 * (signal / noise.max(f32::MIN_POSITIVE)).log10()
}

fn skip_or_fail(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("{reason}");
    }
    eprintln!("SKIP: {reason}");
}

fn max_abs_diff(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "Audio-Längen weichen ab");
    got.iter()
        .zip(want)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0, f32::max)
}

#[test]
fn v4_ua_pipeline_matches_python() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Golden braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    let text_path = dir.join("golden/text.jsonl");
    let weights = dir.join("acoustic.safetensors");
    if !text_path.is_file() || !weights.is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }

    let lines = fs::read_to_string(&text_path).expect("v4_ua text.jsonl ist lesbar");
    let cases: Vec<serde_json::Value> = lines
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("v4_ua text.jsonl ist gültiges JSON"))
        .collect();
    assert!(!cases.is_empty(), "v4_ua text.jsonl ist leer");

    let model =
        Silero::load_reference_with_device(&dir, &Device::Cpu).expect("v4_ua-Referenzmodell lädt");
    let mut checked = 0;
    for case in cases {
        let id = case["id"].as_u64().expect("id");
        let text = case["text"].as_str().expect("text");
        let prepared = case["prepared"].as_str().expect("prepared");
        let voice = case["voice"].as_str().expect("voice");

        let got_prepared = model
            .accent_text(text, voice)
            .expect("v4_ua-Textfrontend läuft");
        assert_eq!(got_prepared, prepared, "v4_ua prepared für id {id}");

        let audio = model.synthesize(text, voice).expect("v4_ua-Synthese läuft");
        let golden_path = dir.join(format!("golden/uk-{id}.safetensors"));
        let golden =
            candle_core::safetensors::load(&golden_path, &Device::Cpu).expect("v4_ua-Golden lädt");
        let expected = golden
            .get("audio")
            .expect("audio im Golden")
            .to_vec1::<f32>()
            .expect("audio als Vektor");
        let diff = max_abs_diff(&audio, &expected);
        assert!(
            diff < 1e-2,
            "v4_ua audio diff für id {id} ist {diff} >= 1e-2"
        );
        checked += 1;
    }
    assert!(checked > 0, "kein v4_ua-Fall geprüft");
}

#[test]
fn v4_ua_parts_loader_matches_python() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Parts-Golden braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    let config_path = dir.join("config.json");
    let weights_path = dir.join("acoustic.safetensors");
    if !config_path.is_file() || !weights_path.is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }
    let config = fs::read_to_string(&config_path).expect("v4_ua config.json ist lesbar");
    let weights = fs::read(&weights_path).expect("v4_ua acoustic.safetensors ist lesbar");
    let model = Silero::load_v4_ua_from_parts(&config, weights).expect("v4_ua-Parts-Loader lädt");
    let audio = model
        .synthesize("Я любл+ю нос+ити в+оду.", "mykyta")
        .expect("v4_ua-Parts-Synthese läuft");
    let golden_path = dir.join("golden/uk-0.safetensors");
    let golden =
        candle_core::safetensors::load(&golden_path, &Device::Cpu).expect("v4_ua-Golden lädt");
    let expected = golden
        .get("audio")
        .expect("audio im Golden")
        .to_vec1::<f32>()
        .expect("audio als Vektor");
    let diff = max_abs_diff(&audio, &expected);
    assert!(
        diff < 1e-2,
        "v4_ua Parts-Loader audio diff ist {diff} >= 1e-2"
    );
}

#[test]
fn v4_ua_dictionary_stresses_known_words() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Wörterbuchtest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    if !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }
    if !dir.join("stress_dict.tsv").is_file() {
        skip_or_fail("models/silero-v4-ua/stress_dict.tsv fehlt");
        return;
    }
    let model =
        Silero::load_with_device(&dir, &Device::Cpu).expect("v4_ua-Modell mit Wörterbuch lädt");
    let accented = model
        .accent_text(
            "Вона міцно взяла його за руку і повела до виходу.",
            "mykyta",
        )
        .expect("v4_ua-Wörterbuch betont");
    assert!(
        accented.contains("r+uku"),
        "руку nicht aus dem Wörterbuch betont: {accented:?}"
    );

    let manual = model
        .accent_text("Я любл+ю нос+ити в+оду.", "mykyta")
        .expect("manuelle Marken bleiben");
    assert!(
        manual.contains("l+y") && manual.contains("nos+iti"),
        "manuelle Marken verloren: {manual:?}"
    );
}

#[test]
fn v4_ua_parallel_text_equals_sequential_chunks() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Paralleltest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    if !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }
    let model =
        Silero::load_with_device(&dir, &Device::Cpu).expect("v4_ua-Modell mit Wörterbuch lädt");
    let text = "Я любл+ю нос+ити в+оду. К+отики - пухн+асті жив+отики. ".repeat(8);
    let parts: Vec<Vec<f32>> = model
        .synthesize_chunks(&text, "mykyta")
        .collect::<Result<_, _>>()
        .expect("v4_ua-Chunks laufen");
    assert!(parts.len() > 1, "Text muss mehrere Chunks ergeben");
    let sequential = parts.concat();
    let parallel = model
        .synthesize_text(&text, "mykyta")
        .expect("v4_ua parallel läuft");
    assert_eq!(parallel.len(), sequential.len(), "Länge");
    let differing = parallel
        .iter()
        .zip(&sequential)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differing, 0, "{differing} Samples weichen bitweise ab");
}

#[test]
fn v4_ua_metal_matches_cpu() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Metal-Test braucht --release");
        return;
    }
    let device = silero_v5_candle::default_device();
    if !device.is_metal() {
        skip_or_fail("kein Metal-Gerät");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    if !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }
    let cpu =
        Silero::load_reference_with_device(&dir, &Device::Cpu).expect("v4_ua-CPU-Modell lädt");
    let metal = Silero::load_reference_with_device(&dir, &device).expect("v4_ua-Metal-Modell lädt");
    let text = "Я любл+ю нос+ити в+оду.";
    let expected = cpu.synthesize(text, "mykyta").expect("CPU-Synthese");
    let actual = metal.synthesize(text, "mykyta").expect("Metal-Synthese");
    let diff = max_abs_diff(&actual, &expected);
    assert!(diff < 1e-3, "v4_ua Metal vs CPU diff {diff} >= 1e-3");
}

/// Liest `config.json` eines Modellpakets oder überspringt ohne Modelle.
fn optional_config(dir: &str) -> Option<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(dir)
        .join("config.json");
    if !path.is_file() {
        skip_or_fail(&format!("{} fehlt", path.display()));
        return None;
    }
    Some(fs::read_to_string(&path).expect("config.json ist lesbar"))
}

#[test]
fn uk_loader_rejects_v4_ua_config() {
    let Some(config) = optional_config("models/silero-v4-ua") else {
        return;
    };
    // Leere Gewichte: die Architekturprüfung muss vor dem Laden greifen.
    let error = Silero::load_uk_from_parts(&config, Vec::new(), &[], &[], "")
        .expect_err("load_uk_from_parts muss ein v4_ua-Paket ablehnen")
        .to_string();
    assert!(
        error.contains("load_v4_ua_from_parts"),
        "Fehler nennt den falschen Konstruktor: {error}"
    );
}

#[test]
fn v4_ua_loader_rejects_v5_config() {
    let Some(config) = optional_config("models/silero-v5-cis-base-nostress") else {
        return;
    };
    // Leere Gewichte: die Architekturprüfung muss vor dem Laden greifen.
    let error = Silero::load_v4_ua_from_parts(&config, Vec::new())
        .expect_err("load_v4_ua_from_parts muss ein v5-Paket ablehnen")
        .to_string();
    assert!(
        error.contains("load_v4_ua_from_parts") && error.contains("v4_ua"),
        "Fehler nennt den falschen Konstruktor: {error}"
    );
}

#[test]
fn v4_ua_attached_dictionary_stresses_known_words() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Wörterbuchtest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua");
    if !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v4-ua fehlt");
        return;
    }
    let model = Silero::load_reference_with_device(&dir, &Device::Cpu)
        .expect("v4_ua-Referenzmodell lädt")
        .with_ukrainian_dictionary("руку\t2\n")
        .expect("Wörterbuch wird angehängt");
    let accented = model
        .accent_text("Вона взяла його за руку.", "mykyta")
        .expect("Wörterbuch betont");
    assert!(
        accented.contains("r+uku"),
        "руку nicht aus dem angehängten Wörterbuch betont: {accented:?}"
    );
}

/// Hybridpaket: v4_ua-Akustik mit dem `mykyta_v2`-Vocoder (R-TTS-46). Das Golden
/// rechnet mit f32; die Grenzen hängen
/// deshalb vom Datentyp der Akustik ab.
#[test]
fn v4_ua_hybrid_matches_python() {
    if cfg!(debug_assertions) {
        skip_or_fail("v4_ua-Hybrid-Golden braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua-hybrid");
    let text_path = dir.join("golden/text.jsonl");
    if !text_path.is_file() || !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v4-ua-hybrid fehlt");
        return;
    }
    let config = fs::read_to_string(dir.join("config.json")).expect("config.json ist lesbar");
    let weights = fs::read(dir.join("acoustic.safetensors")).expect("Gewichte sind lesbar");
    let tensors = candle_core::safetensors::load_buffer(&weights, &Device::Cpu)
        .expect("Gewichte sind gültig");
    let (max_diff, min_snr) = match tensors["tacotron.lin.weight"].dtype() {
        DType::F16 => HYBRID_LIMITS_F16,
        _ => HYBRID_LIMITS_F32,
    };
    let mut models = vec![
        (
            "CPU",
            Silero::load_reference_with_device(&dir, &Device::Cpu).expect("Hybrid lädt"),
        ),
        (
            "Parts",
            Silero::load_v4_ua_from_parts(&config, weights).expect("Hybrid-Parts-Loader lädt"),
        ),
    ];
    let device = silero_v5_candle::default_device();
    if device.is_metal() {
        models.push((
            "Metal",
            Silero::load_reference_with_device(&dir, &device).expect("Hybrid lädt auf Metal"),
        ));
    }

    let lines = fs::read_to_string(&text_path).expect("text.jsonl ist lesbar");
    let mut checked = 0;
    for line in lines.lines().filter(|line| !line.trim().is_empty()) {
        let case: serde_json::Value = serde_json::from_str(line).expect("gültiges JSON");
        let id = case["id"].as_u64().expect("id");
        let text = case["text"].as_str().expect("text");
        let voice = case["voice"].as_str().expect("voice");
        let golden = candle_core::safetensors::load(
            dir.join(format!("golden/uk-{id}.safetensors")),
            &Device::Cpu,
        )
        .expect("Hybrid-Golden lädt");
        let expected = golden["audio"].to_vec1::<f32>().expect("audio als Vektor");
        for (label, model) in &models {
            let audio = model.synthesize(text, voice).expect("Hybrid-Synthese");
            let diff = max_abs_diff(&audio, &expected);
            let snr = snr_db(&audio, &expected);
            eprintln!("Hybrid {label} id {id}: {diff:.2e}, SNR {snr:.1} dB");
            assert!(snr > min_snr, "Hybrid {label} id {id}: SNR {snr} dB");
            assert!(
                diff < max_diff,
                "Hybrid {label} id {id}: {diff} >= {max_diff}"
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "kein Hybrid-Fall geprüft");
}

/// Hybridpaket aus Speicherpuffern, ohne Wörterbuch und Akzentor; `None`
/// überspringt den Test.
fn hybrid_parts_model() -> Option<Silero> {
    if cfg!(debug_assertions) {
        skip_or_fail("Akzentor-Parts-Test braucht --release");
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua-hybrid");
    for file in [
        "config.json",
        "acoustic.safetensors",
        "stress_dict.tsv",
        "accentor.safetensors",
        "ngrams.txt",
    ] {
        if !dir.join(file).is_file() {
            skip_or_fail(&format!("{} fehlt", dir.join(file).display()));
            return None;
        }
    }
    let config = fs::read_to_string(dir.join("config.json")).expect("config.json ist lesbar");
    let weights = fs::read(dir.join("acoustic.safetensors")).expect("Gewichte sind lesbar");
    Some(Silero::load_v4_ua_from_parts(&config, weights).expect("Hybrid-Parts-Loader lädt"))
}

/// Der angehängte Akzentor macht den Parts-Loader gleich mit `Silero::load`
/// (R-TTS-47).
#[test]
fn v4_ua_parts_accentor_matches_native_load() {
    let Some(model) = hybrid_parts_model() else {
        return;
    };
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua-hybrid");
    let tsv = fs::read_to_string(dir.join("stress_dict.tsv")).expect("stress_dict.tsv ist lesbar");
    let accentor = fs::read(dir.join("accentor.safetensors")).expect("Akzentor ist lesbar");
    let ngrams = fs::read_to_string(dir.join("ngrams.txt")).expect("ngrams.txt ist lesbar");
    // Unbekanntes Wort, Wörterbuchwort und eine Marke, die dem Wörterbuch
    // (`в+оду`) widerspricht.
    let text = "Я спрацює за руку і вод+у.";
    let accent = |model: &Silero| model.accent_text(text, "mykyta").expect("Betonung");
    let unknown = |accented: &str| {
        accented
            .split_whitespace()
            .nth(1)
            .expect("zweites Wort")
            .to_owned()
    };

    let native = accent(&Silero::load_with_device(&dir, &Device::Cpu).expect("Hybrid lädt"));
    let model = model
        .with_ukrainian_dictionary(&tsv)
        .expect("Wörterbuch wird angehängt");
    let without = accent(&model);
    let model = model
        .with_ukrainian_accentor(&accentor, &ngrams)
        .expect("Akzentor wird angehängt");
    let with = accent(&model);

    assert_eq!(with, native);
    assert_ne!(without, native, "der Test unterscheidet den Akzentor nicht");
    assert!(
        !unknown(&without).contains('+'),
        "unbekanntes Wort schon ohne Akzentor betont: {without:?}"
    );
    assert!(
        unknown(&with).contains('+'),
        "unbekanntes Wort nicht betont: {with:?}"
    );
    assert!(
        with.contains("r+uku") && with.contains("vod+u"),
        "Wörterbuch oder explizite Marke verloren: {with:?}"
    );
}

fn accentor_error(model: Silero, accentor: &[u8], ngrams: &str) -> String {
    let Err(error) = model.with_ukrainian_accentor(accentor, ngrams) else {
        panic!("with_ukrainian_accentor muss scheitern");
    };
    error.to_string()
}

#[test]
fn v4_ua_accentor_requires_attached_dictionary() {
    let Some(model) = hybrid_parts_model() else {
        return;
    };
    // Leere Puffer: die Prüfung auf das Wörterbuch muss vor dem Parsen greifen.
    let error = accentor_error(model, &[], "");
    assert!(
        error.contains("with_ukrainian_accentor") && error.contains("with_ukrainian_dictionary"),
        "Fehler nennt die Voraussetzung nicht: {error}"
    );
}

#[test]
fn v4_ua_accentor_rejects_empty_parts() {
    if cfg!(debug_assertions) {
        skip_or_fail("Akzentor-Parts-Test braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v4-ua-hybrid");
    let with_dictionary = || {
        hybrid_parts_model().map(|model| {
            model
                .with_ukrainian_dictionary("вода\t4\n")
                .expect("Wörterbuch wird angehängt")
        })
    };
    let Some(model) = with_dictionary() else {
        return;
    };
    let ngrams = fs::read_to_string(dir.join("ngrams.txt")).expect("ngrams.txt ist lesbar");
    let error = accentor_error(model, &[], &ngrams);
    assert!(error.contains("accentor.safetensors"), "{error}");

    let accentor = fs::read(dir.join("accentor.safetensors")).expect("Akzentor ist lesbar");
    let error = accentor_error(with_dictionary().expect("Modell lädt"), &accentor, "");
    assert!(error.contains("ngrams"), "{error}");
}

#[test]
fn v5_rejects_ukrainian_accentor_fallback() {
    if cfg!(debug_assertions) {
        skip_or_fail("v5-Akzentortest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5-cis-base-nostress");
    if !dir.join("acoustic.safetensors").is_file() {
        skip_or_fail("models/silero-v5-cis-base-nostress fehlt");
        return;
    }
    let model = Silero::load_with_device(&dir, &Device::Cpu).expect("v5-Modell lädt");
    let error = accentor_error(model, &[], "");
    assert!(error.contains("with_ukrainian_accentor"), "{error}");
}
