//! Vergleich gegen die Goldens aus `scripts/export_silero_v5_6.py`.
//!
//! Läuft ohne Modellverzeichnis als übersprungener Test, damit
//! `cargo test --workspace` ohne die (nicht eingecheckten) Gewichte baut.

// `test-util` kommt aus der Selbst-Dev-Dependency dieses Repositories. Cargo
// entfernt path-only Dev-Dependencies beim Paketieren; ohne das Feature muss
// diese Datei trotzdem kompilieren.
#![cfg(feature = "test-util")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_core::{Device, Tensor};
use silero_v5_candle::{AcousticOutput, Silero};

fn skip(reason: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

fn require_golden() -> bool {
    std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some()
}

fn devices() -> Vec<Device> {
    let mut devices = vec![Device::Cpu];
    let default = silero_v5_candle::default_device();
    if default.is_metal() {
        devices.push(default);
    }
    devices
}

fn device_name(device: &Device) -> &'static str {
    if device.is_metal() { "Metal" } else { "CPU" }
}

fn model_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5_6-ru")
}

fn load_model(device: &Device) -> Option<Silero> {
    let dir = model_dir();
    if !dir.is_dir() {
        if require_golden() {
            panic!(
                "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
                dir.display()
            );
        }
        skip(&format!(
            "{} fehlt; v5_6-Golden-Tests übersprungen",
            dir.display()
        ));
        return None;
    }
    Some(Silero::load_reference_with_device(&dir, device).expect("v5_6-Modell lädt"))
}

fn golden(path: &Path) -> HashMap<String, Tensor> {
    candle_core::safetensors::load(path, &Device::Cpu).expect("Golden lädt")
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .flatten_all()
        .expect("Tensor lässt sich flachen")
        .to_vec1::<f32>()
        .expect("Tensor ist als f32 lesbar")
}

fn compare(name: &str, actual: &Tensor, expected: &Tensor, tolerance: f32) {
    compare_relative(name, actual, expected, tolerance, 0.0);
}

fn compare_relative(name: &str, actual: &Tensor, expected: &Tensor, tolerance: f32, relative: f32) {
    assert_eq!(
        actual.dims(),
        expected.dims(),
        "{name}: Shape {:?} statt {:?}",
        actual.dims(),
        expected.dims()
    );
    let actual = values(actual);
    let expected = values(expected);
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name}: Länge {} statt {}",
        actual.len(),
        expected.len()
    );
    let mut max = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
        let diff = (a - e).abs();
        if diff > max {
            max = diff;
        }
        let limit = tolerance + relative * e.abs();
        assert!(
            diff <= limit,
            "{name}: Abweichung {diff} bei Index {index} ({a} statt {e}) > {limit}"
        );
    }
    eprintln!("{name}: max {max:.3e}");
}

/// Der v5_6-Vocoder verstärkt eine 1e-5-Mel-Abweichung um bis zu ~1500x.
/// Gemessen über alle 34 Sätze: `backbone` CPU 6.04e-3, Metal 9.37e-3.
const BACKBONE_TOLERANCE: f32 = 1.5e-2;
const BACKBONE_RELATIVE: f32 = 1e-3;
/// Gemessen `mag` CPU 3.78e-3, Metal 2.26e-3.
const MAG_TOLERANCE: f32 = 5e-3;
const MAG_RELATIVE: f32 = 5e-3;

fn compare_audio(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{name}: Länge {} statt {}",
        actual.len(),
        expected.len()
    );
    let mut max = 0.0f32;
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        let diff = (a - e).abs();
        if diff > max {
            max = diff;
        }
        assert!(
            diff <= tolerance,
            "{name}: Abweichung {diff} bei Sample {index} ({a} statt {e}) > {tolerance}"
        );
    }
    eprintln!("{name}: max {max:.3e}");
}

fn check_stages(
    name: &str,
    output: &AcousticOutput,
    tensors: &HashMap<String, Tensor>,
    full: bool,
) {
    let expected_dur: Vec<u32> = values(&tensors["dur"])
        .into_iter()
        .map(|value| value as u32)
        .collect();
    assert_eq!(output.dur, expected_dur, "{name}: dur_hat");
    compare(
        &format!("{name} dur_raw"),
        &output.dur_raw,
        &tensors["dur_raw"],
        1e-4,
    );
    compare(
        &format!("{name} pitch_raw"),
        &output.pitch_raw,
        &tensors["pitch_raw"],
        1e-3,
    );
    compare(
        &format!("{name} pitch"),
        &output.pitch,
        &tensors["pitch"],
        1e-4,
    );
    compare(&format!("{name} mel"), &output.mel, &tensors["mel"], 1e-3);
    if full {
        compare(
            &format!("{name} encoder"),
            &output.encoder,
            &tensors["encoder"],
            1e-3,
        );
        compare(
            &format!("{name} cond"),
            &output.cond,
            &tensors["cond"],
            1e-3,
        );
        compare(
            &format!("{name} expanded"),
            &output.expanded,
            &tensors["expanded"],
            1e-3,
        );
        compare(
            &format!("{name} decoder"),
            &output.decoder,
            &tensors["decoder"],
            1e-3,
        );
    }
}

#[test]
fn v5_6_goldens_match_python() {
    if cfg!(debug_assertions) {
        if require_golden() {
            panic!(
                "SILERO_REQUIRE_GOLDEN gesetzt, aber Golden-Tests brauchen --release (candle im Debug-Build zu langsam)"
            );
        }
        skip("Golden-Tests brauchen --release (candle im Debug-Build zu langsam)");
        return;
    }
    for device in devices() {
        eprintln!("v5_6_goldens_match_python: Gerät {}", device_name(&device));
        let Some(model) = load_model(&device) else {
            return;
        };
        check_goldens(&model);
    }
}

#[test]
fn v5_6_focus_goldens_match_python() {
    if cfg!(debug_assertions) {
        if require_golden() {
            panic!(
                "SILERO_REQUIRE_GOLDEN gesetzt, aber Golden-Tests brauchen --release (candle im Debug-Build zu langsam)"
            );
        }
        skip("Golden-Tests brauchen --release (candle im Debug-Build zu langsam)");
        return;
    }
    for device in devices() {
        eprintln!(
            "v5_6_focus_goldens_match_python: Gerät {}",
            device_name(&device)
        );
        let Some(model) = load_model(&device) else {
            return;
        };
        check_focus_goldens(&model);
    }
}

fn array_u32(entry: &serde_json::Value, key: &str) -> Vec<u32> {
    entry[key]
        .as_array()
        .unwrap_or_else(|| panic!("Feld {key} ist ein Array"))
        .iter()
        .map(|value| {
            value
                .as_u64()
                .unwrap_or_else(|| panic!("Feld {key} enthält nur Zahlen")) as u32
        })
        .collect()
}

fn check_focus_goldens(model: &Silero) {
    let golden_dir = model_dir().join("golden");
    let texts =
        std::fs::read_to_string(golden_dir.join("focus.jsonl")).expect("golden/focus.jsonl lesbar");
    let entries: Vec<serde_json::Value> = texts
        .lines()
        .map(|line| serde_json::from_str(line).expect("focus.jsonl Zeile ist gültiges JSON"))
        .collect();
    for entry in &entries {
        let id = entry["id"].as_u64().expect("Feld id ist eine Zahl");
        let text = entry["text"].as_str().expect("Feld text ist ein String");
        let stages = model
            .debug_stages(text, "baya")
            .expect("fokussierte Pipeline");
        assert_eq!(
            stages.prepared.sentence.iter().collect::<String>(),
            entry["prepared"]
                .as_str()
                .expect("Feld prepared ist ein String"),
            "Fokus {id}: prepared"
        );
        let sequence = array_u32(entry, "sequence");
        assert_eq!(stages.ids, sequence, "Fokus {id}: sequence");
        let expected_focus = array_u32(entry, "focus_mask");
        assert_eq!(stages.focus_mask, expected_focus, "Fokus {id}: focus_mask");
        let expected_types = array_u32(entry, "type_ids");
        assert_eq!(stages.type_ids, expected_types, "Fokus {id}: type_ids");

        let tensors = golden(&golden_dir.join(format!("focus-{id}.safetensors")));
        let expected_dur: Vec<u32> = values(&tensors["dur"])
            .into_iter()
            .map(|value| value as u32)
            .collect();
        assert_eq!(stages.output.dur, expected_dur, "Fokus {id}: dur");
        compare(
            &format!("Fokus {id} dur_raw"),
            &stages.output.dur_raw,
            &tensors["dur_raw"],
            1e-4,
        );
        compare(
            &format!("Fokus {id} pitch_raw"),
            &stages.output.pitch_raw,
            &tensors["pitch_raw"],
            1e-3,
        );
        compare(
            &format!("Fokus {id} pitch"),
            &stages.output.pitch,
            &tensors["pitch"],
            1e-3,
        );
        compare(
            &format!("Fokus {id} mel"),
            &stages.output.mel,
            &tensors["mel"],
            1e-3,
        );
        if let Some(backbone) = tensors.get("backbone") {
            compare_relative(
                &format!("Fokus {id} backbone"),
                &stages.features,
                backbone,
                BACKBONE_TOLERANCE,
                BACKBONE_RELATIVE,
            );
        }
        if let Some(mag) = tensors.get("mag") {
            compare_relative(
                &format!("Fokus {id} mag"),
                &stages.mag,
                mag,
                MAG_TOLERANCE,
                MAG_RELATIVE,
            );
            compare(
                &format!("Fokus {id} cos"),
                &stages.cos,
                &tensors["cos"],
                2.5e-2,
            );
            compare(
                &format!("Fokus {id} sin"),
                &stages.sin,
                &tensors["sin"],
                2.5e-2,
            );
        }
        let expected_audio = values(&tensors["audio"]);
        compare_audio(
            &format!("Fokus {id} audio"),
            &stages.audio,
            &expected_audio,
            5e-3,
        );
        if id == 0 {
            let synthesized = model
                .synthesize(text, "baya")
                .expect("synthesize mit Markup");
            compare_audio(
                &format!("Fokus {id} synthesize"),
                &synthesized,
                &expected_audio,
                5e-3,
            );
            let chunked = model
                .synthesize_text(text, "baya")
                .expect("synthesize_text mit Markup");
            assert_eq!(
                synthesized, chunked,
                "Fokus {id}: synthesize_text weicht ab"
            );
        }
    }
    let stages = model
        .debug_stages("Да — *нет*", "baya")
        .expect("Fokus nach Gedankenstrich");
    assert_eq!(
        stages.prepared.sentence.iter().collect::<String>(),
        "да – нет",
        "Gedankenstrich-Normalisierung"
    );
    let accented = model
        .accent_text("Да — нет", "baya")
        .expect("Akzentuierung ohne Markup");
    let accented_chars: Vec<char> = accented.chars().collect();
    let focus_start = accented_chars
        .iter()
        .position(|ch| *ch == 'н')
        .expect("нет im akzentuierten Satz");
    let token_count = accented_chars.len() + 2;
    let expected: Vec<u32> = (0..token_count)
        .map(|index| {
            if index > focus_start && index + 1 < token_count {
                3
            } else {
                0
            }
        })
        .collect();
    assert_eq!(
        stages.focus_mask, expected,
        "Fokus für Да — *нет* muss auf нет liegen"
    );

    let stages = model
        .debug_stages("Цена 5 * 3 рубля", "baya")
        .expect("isolierter Stern");
    assert!(
        stages.focus_mask.iter().all(|value| *value == 0),
        "ein isolierter Stern darf keinen Fokus setzen: {:?}",
        stages.focus_mask
    );

    let stages = model.debug_stages("*еще*", "baya").expect("Fokus mit ё");
    assert_eq!(
        stages.focus_mask.last().copied(),
        Some(0),
        "Fokus endet vor dem Tail"
    );
    assert!(
        stages.focus_mask[..stages.focus_mask.len() - 1]
            .iter()
            .all(|value| *value == 3),
        "Fokus auf *еще* darf durch ё nicht verloren gehen: {:?}",
        stages.focus_mask
    );

    let error = model
        .synthesize("**привет мир**", "baya")
        .expect_err("ungültiges Emphase-Markup muss fehlschlagen");
    assert!(
        error.to_string().contains("emphasis"),
        "unerwarteter Fehler: {error}"
    );
    let mut chunks = model.synthesize_chunks("**привет мир**", "baya");
    let error = chunks
        .next()
        .expect("ein Fehler-Element")
        .expect_err("auch synthesize_chunks muss das Markup ablehnen");
    assert!(
        error.to_string().contains("emphasis"),
        "unerwarteter Chunk-Fehler: {error}"
    );
}

fn check_goldens(model: &Silero) {
    let dir = model_dir();
    let golden_dir = dir.join("golden");
    let texts =
        std::fs::read_to_string(golden_dir.join("text.jsonl")).expect("golden/text.jsonl lesbar");
    let entries: Vec<serde_json::Value> = texts
        .lines()
        .map(|line| serde_json::from_str(line).expect("text.jsonl Zeile ist gültiges JSON"))
        .collect();
    for entry in &entries {
        let id = entry["id"].as_u64().expect("Feld id ist eine Zahl");
        let text = entry["text"].as_str().expect("Feld text ist ein String");
        let prepared = model.prepare(text);
        assert_eq!(
            prepared.sentence.iter().collect::<String>(),
            entry["prepared"]
                .as_str()
                .expect("Feld prepared ist ein String"),
            "Satz {id}: prepared"
        );
        assert_eq!(
            prepared.clean.iter().collect::<String>(),
            entry["clean"].as_str().expect("Feld clean ist ein String"),
            "Satz {id}: clean"
        );
        assert_eq!(
            prepared.has_text,
            entry["has_text"]
                .as_bool()
                .expect("Feld has_text ist ein Bool"),
            "Satz {id}: has_text"
        );
        if !prepared.has_text {
            continue;
        }
        let stages = model.debug_stages(text, "baya").expect("Pipeline");
        assert_eq!(
            stages.homo.iter().collect::<String>(),
            entry["homo"].as_str().expect("Feld homo ist ein String"),
            "Satz {id}: homosolver"
        );
        assert_eq!(
            stages.accented.iter().collect::<String>(),
            entry["accented"]
                .as_str()
                .expect("Feld accented ist ein String"),
            "Satz {id}: accentor"
        );
        let sequence: Vec<u32> = entry["sequence"]
            .as_array()
            .expect("Feld sequence ist ein Array")
            .iter()
            .map(|value| value.as_u64().expect("sequence enthält nur Zahlen") as u32)
            .collect();
        assert_eq!(stages.ids, sequence, "Satz {id}: sequence");

        let homo_path = golden_dir.join(format!("homo-{id}.safetensors"));
        if homo_path.is_file() {
            let expected = golden(&homo_path);
            let logits = model
                .homosolver_logits(text)
                .expect("Homosolver-Logits")
                .expect("Golden vorhanden, aber keine Homosolver-Logits");
            compare(
                &format!("Satz {id} homo_logits"),
                &logits,
                &expected["logits"],
                1e-4,
            );
        } else {
            assert!(
                model
                    .homosolver_logits(text)
                    .expect("Homosolver-Logits")
                    .is_none(),
                "Satz {id}: Homosolver-Logits ohne Golden"
            );
        }

        let voices = if id < 5 {
            vec!["baya", "kseniya", "xenia", "aidar", "eugene"]
        } else {
            vec!["baya"]
        };
        for voice in voices {
            let path = golden_dir.join(format!("{id}-{voice}.safetensors"));
            let tensors = golden(&path);
            let stages = model.debug_stages(text, voice).expect("Pipeline");
            check_stages(
                &format!("Satz {id} {voice}"),
                &stages.output,
                &tensors,
                tensors.contains_key("encoder"),
            );
            if let Some(backbone) = tensors.get("backbone") {
                compare_relative(
                    &format!("Satz {id} {voice} backbone"),
                    &stages.features,
                    backbone,
                    BACKBONE_TOLERANCE,
                    BACKBONE_RELATIVE,
                );
            }
            if let Some(mag) = tensors.get("mag") {
                compare_relative(
                    &format!("Satz {id} {voice} mag"),
                    &stages.mag,
                    mag,
                    MAG_TOLERANCE,
                    MAG_RELATIVE,
                );
                // Phase streut bei kleinen Magnituden wie bei v5_cis_nostress (A-144).
                compare(
                    &format!("Satz {id} {voice} cos"),
                    &stages.cos,
                    &tensors["cos"],
                    2.5e-2,
                );
                compare(
                    &format!("Satz {id} {voice} sin"),
                    &stages.sin,
                    &tensors["sin"],
                    2.5e-2,
                );
            }
            let expected_audio = values(&tensors["audio"]);
            compare_audio(
                &format!("Satz {id} {voice} audio"),
                &stages.audio,
                &expected_audio,
                5e-3,
            );
        }
    }
}
