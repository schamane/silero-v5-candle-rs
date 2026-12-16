//! Golden für den `mykyta_v2`-Port (Tacotron2 + 48-kHz-HiFi-GAN).
//!
//! Die Referenz wurde mit dem TorchScript-Paket und denselben deterministischen
//! Prenet-Dropout-Masken (Seed 176, 148 Mel-Frames, 147 ausgelieferte Frames,
//! 88.200 Samples) erzeugt. Das Paket setzt den Prenet-Dropout im Inferenzpfad
//! hart auf `training=True`; der Rust-Port ersetzt ihn durch eine feste
//! xorshift64*-Maskenfolge. Ohne Modell wird der Test übersprungen.

#![cfg(feature = "test-util")]

use std::path::Path;

use candle_core::{Device, Tensor};
#[cfg(all(feature = "metal", target_os = "macos"))]
use silero_v5_candle::default_device;
use silero_v5_candle::{Silero, StressOptions};

const TEXT: &str = "Я любл+ю нос+ити в+оду.";
const VOICE: &str = "mykyta";

fn skip(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("{reason}");
    }
    eprintln!("SKIP: {reason}");
}

fn max_abs_diff(got: &[f32], want: &Tensor) -> f32 {
    let want = want
        .flatten_all()
        .expect("Golden flach")
        .to_vec1::<f32>()
        .expect("Golden als f32");
    assert_eq!(got.len(), want.len(), "Audio-Länge");
    got.iter()
        .zip(&want)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0, f32::max)
}

#[test]
fn mykyta_v2_pipeline_matches_deterministic_reference() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Golden braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    let golden_path = dir.join("golden/s1.safetensors");
    if !golden_path.is_file() || !dir.join("acoustic.safetensors").is_file() {
        skip("models/mykyta-v2 fehlt");
        return;
    }
    let model = Silero::load_with_device(&dir, &Device::Cpu).expect("mykyta_v2-Modell lädt");

    let prepared = model.accent_text(TEXT, VOICE).expect("Textfrontend");
    assert_eq!(prepared, "я любл+ю нос+ити в+оду.");

    let audio = model.synthesize(TEXT, VOICE).expect("Synthese");
    let golden = candle_core::safetensors::load(&golden_path, &Device::Cpu).expect("Golden lädt");
    let expected = golden.get("audio").expect("audio im Golden");
    let diff = max_abs_diff(&audio, expected);
    eprintln!("mykyta_v2 audio diff: {diff:.6}");
    assert!(diff < 1e-2, "mykyta_v2 audio diff {diff} >= 1e-2");
}

#[test]
fn mykyta_v2_attached_dictionary_stresses_known_words() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Wörterbuchtest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("acoustic.safetensors").is_file() {
        skip("models/mykyta-v2 fehlt");
        return;
    }
    let model = Silero::load_with_device(&dir, &Device::Cpu)
        .expect("mykyta_v2-Modell lädt")
        .with_ukrainian_dictionary("воду\t2\nруку\t2\n")
        .expect("Wörterbuch wird angehängt");

    let accented = model
        .accent_text("Вона взяла його за руку і випила воду.", VOICE)
        .expect("Wörterbuch betont");
    assert!(
        accented.contains("р+уку") && accented.contains("в+оду"),
        "Wörterbuchbetonung fehlt: {accented:?}"
    );

    let manual = model
        .accent_text(TEXT, VOICE)
        .expect("explizite Marken bleiben");
    assert_eq!(manual, "я любл+ю нос+ити в+оду.");
}

#[test]
fn mykyta_v2_file_dictionary_is_loaded_automatically() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Wörterbuchtest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("stress_dict.tsv").is_file() {
        skip("models/mykyta-v2/stress_dict.tsv fehlt");
        return;
    }
    let model =
        Silero::load_with_device(&dir, &Device::Cpu).expect("mykyta_v2-Modell mit Wörterbuch lädt");
    assert!(model.has_accentor(), "Wörterbuch muss geladen sein");
    let accented = model
        .accent_text("Вона взяла його за руку.", VOICE)
        .expect("Wörterbuch betont");
    assert!(
        accented.contains("р+уку"),
        "руку nicht aus dem Dateiwörterbuch betont: {accented:?}"
    );
}

#[test]
fn mykyta_v2_dictionary_respects_skip_clitics_option() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Klitiktest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("acoustic.safetensors").is_file() {
        skip("models/mykyta-v2 fehlt");
        return;
    }
    let model = Silero::load_reference_with_device(&dir, &Device::Cpu)
        .expect("mykyta_v2-Referenzmodell lädt")
        .with_ukrainian_dictionary("вдома\t3\nвона\t4\nсказала\t5\n")
        .expect("Wörterbuch wird angehängt");
    let default = model
        .accent_text("Вона сказала вдома.", VOICE)
        .expect("Standardbetonung");
    assert!(
        default.contains("вон+а") && default.contains("сказ+ала"),
        "Standardbetonung fehlt: {default:?}"
    );
    let mut options = StressOptions::default();
    options.skip_clitics = true;
    let skipped = model
        .with_stress_options(options)
        .accent_text("Вона сказала вдома.", VOICE)
        .expect("Klitika übersprungen");
    assert!(
        !skipped.contains("вон+а") && skipped.contains("сказ+ала"),
        "skip_clitics nicht angewandt: {skipped:?}"
    );
}

#[test]
fn mykyta_v2_normalizes_acute_and_latin_i_before_dictionary() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Normalisierungstest braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("stress_dict.tsv").is_file() {
        skip("models/mykyta-v2/stress_dict.tsv fehlt");
        return;
    }
    let model =
        Silero::load_with_device(&dir, &Device::Cpu).expect("mykyta_v2-Modell mit Wörterbuch lädt");
    let accented = model
        .accent_text("Привiт, молоко\u{0301}.", VOICE)
        .expect("Normalisierung");
    assert!(
        accented.contains("прив+іт") && accented.contains("молок+о"),
        "Normalisierung vor dem Wörterbuch fehlt: {accented:?}"
    );
}

/// Metal-Smoke-Test: derselbe Text muss auf CPU und Metal bis auf Rundung
/// übereinstimmen (Seed 176 erreicht max. 4,59e-3, Toleranz 1e-2). Der
/// Metal-Pfad ist auf dem M1 gut 10× langsamer als die CPU, bleibt aber der
/// einzige GPU-Pfad; ohne Metal-Gerät oder ohne Modell wird der Test
/// übersprungen.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn mykyta_v2_metal_matches_cpu() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Metal-Smoke braucht --release");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("acoustic.safetensors").is_file() {
        skip("models/mykyta-v2 fehlt");
        return;
    }
    if !default_device().is_metal() {
        skip("kein Metal-Gerät; Metal-Smoke übersprungen");
        return;
    }
    let metal = match Device::new_metal(0) {
        Ok(device) => device,
        Err(error) => {
            skip(&format!("Metal-Gerät 0 nicht nutzbar: {error}"));
            return;
        }
    };
    let cpu = Silero::load_with_device(&dir, &Device::Cpu).expect("CPU-Modell lädt");
    let gpu = Silero::load_with_device(&dir, &metal).expect("Metal-Modell lädt");

    let want = cpu.synthesize(TEXT, VOICE).expect("CPU-Synthese");
    let got = gpu.synthesize(TEXT, VOICE).expect("Metal-Synthese");
    assert_eq!(got.len(), want.len(), "Audio-Länge CPU/Metal");
    let diff = got
        .iter()
        .zip(&want)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0, f32::max);
    eprintln!(
        "mykyta_v2 Metal vs. CPU: max {diff:.3e} ({} Samples)",
        got.len()
    );
    assert!(diff < 1e-2, "mykyta_v2 Metal-Abweichung {diff} >= 1e-2");
}
