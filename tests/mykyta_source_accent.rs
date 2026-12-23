//! `mykyta_v2` `accent_text` returns source-level text with apostrophes and
//! punctuation, while synthesis keeps using the symbol-filtered frontend.

use std::io::Write;
use std::path::Path;

use candle_core::Device;
use silero_v5_candle::Silero;

fn skip(reason: &str) {
    if std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some() {
        panic!("SILERO_REQUIRE_GOLDEN gesetzt: {reason}");
    }
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

#[test]
fn mykyta_source_accent_keeps_apostrophes_and_punctuation() {
    if cfg!(debug_assertions) {
        skip("mykyta_v2-Test braucht --release (Modelllast)");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("acoustic.safetensors").is_file() {
        skip(&format!("{} fehlt", dir.display()));
        return;
    }
    let model = Silero::load_with_device(&dir, &Device::Cpu)
        .expect("mykyta_v2-Modell lädt")
        .with_ukrainian_dictionary("його\t4\nоб'єкт\t4\nім'я\t4\n")
        .expect("Wörterbuch wird angehängt");
    let accented = model
        .accent_text("Його   ім'я!\nЦей об'єкт — ось.", "mykyta")
        .expect("Betonung");
    assert_eq!(accented, "йог+о ім'+я! цей об'+єкт — ось.");
    #[cfg(feature = "test-util")]
    {
        let prepared = model.prepare("Його ім'я!");
        let filtered: String = prepared.sentence.iter().collect();
        assert_eq!(
            filtered, "йог+о ім+я!",
            "Synthesefrontend filtert Apostroph, behält aber die Marke"
        );
    }
}
