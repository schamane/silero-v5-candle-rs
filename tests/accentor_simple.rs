//! Optional `vocab-<lang>.tsv` accentors for non-Ukrainian CIS voices. The
//! model and generated vocabulary files are required; the test skips otherwise.

#![cfg(feature = "test-util")]

use std::io::Write;
use std::path::{Path, PathBuf};

use candle_core::Device;
use silero_v5_candle::Silero;

fn skip(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("SILERO_REQUIRE_GOLDEN gesetzt: {reason}");
    }
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

fn model_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("models/silero-v5-cis-base-nostress")
}

fn load_model() -> Option<Silero> {
    if cfg!(debug_assertions) {
        skip("Test braucht --release (Modelllast)");
        return None;
    }
    let dir = model_dir();
    if !dir.join("accentor.safetensors").is_file() {
        skip(&format!("{} fehlt", dir.display()));
        return None;
    }
    if !dir.join("vocab-bel.tsv").is_file() {
        skip("vocab-bel.tsv fehlt; scripts/export_simple_accentor.py erzeugt es");
        return None;
    }
    Some(Silero::load_with_device(&dir, &Device::Cpu).expect("CIS-Modell lädt"))
}

#[test]
fn simple_accentor_stresses_non_ukrainian_cis_voices() {
    let Some(model) = load_model() else { return };
    assert!(model.has_accentor_for("bel_anatoliy"));
    assert!(model.has_accentor_for("ukr_igor"));
    assert!(!model.has_accentor_for("no_such_voice"));

    let bel = model
        .accent_text("Прывітанне, як справы?", "bel_anatoliy")
        .expect("bel-Betonung");
    assert!(
        bel.contains("прывіт+анне") && bel.contains("+як") && bel.contains("спр+авы"),
        "bel-Vokabular fehlt: {bel:?}"
    );

    let kaz = model
        .accent_text("Керек, бұл", "kaz_zhadyra")
        .expect("kaz-Betonung");
    assert!(
        kaz.contains("кер+ек") && kaz.contains("б+ұл"),
        "kaz-OOV-Regel fehlt: {kaz:?}"
    );

    let explicit = model
        .accent_text("Прыв+ітанне, як", "bel_anatoliy")
        .expect("explizite Betonung");
    assert!(
        explicit.contains("прыв+ітанне") && !explicit.contains("прывіт+анне"),
        "Vokabular überschreibt explizite Marke: {explicit:?}"
    );
}

#[test]
fn reference_loader_skips_optional_simple_vocabularies() {
    let Some(_model) = load_model() else { return };
    let dir = model_dir();
    let reference =
        Silero::load_reference_with_device(&dir, &Device::Cpu).expect("Referenzmodell lädt");
    assert!(!reference.has_accentor_for("bel_anatoliy"));
    let accented = reference
        .accent_text("Прывітанне, як справы?", "bel_anatoliy")
        .expect("Referenz-Betonung");
    assert!(
        !accented.contains('+'),
        "Referenzmodell darf keine einfachen Vokabulare lesen: {accented:?}"
    );
}
