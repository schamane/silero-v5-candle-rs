//! Textlängen-Grenzen für den `mykyta_v2`-Port: ein sehr kurzer und ein langer
//! einzelner Chunk müssen endlich und auf 600.000 Samples begrenzt bleiben;
//! `synthesize_text` teilt in 100-Zeichen-Chunks, kurze Sätze laufen bis zum
//! Gate-Schluss statt an einem kleineren Budget abzuschneiden, und ein Treffer
//! des 1000-Frame-Limits ist ein Fehler statt stiller Kürzung.
//!
//! Braucht `models/mykyta-v2` (nicht eingecheckt); ohne Modell wird übersprungen.
#![cfg(feature = "test-util")]

use std::io::Write;
use std::path::Path;

use candle_core::Device;
use silero_v5_candle::{SAMPLE_RATE, Silero, split_chunks};

const VOICE: &str = "mykyta";
/// Obergrenze des Decoders: 1000 Frames × 600 Samples bei 48 kHz.
const MAX_SAMPLES: usize = 600_000;
/// Zwei Sätze mit zusammen über 400 Codepoints, also mehrere Chunks.
const FIRST: &str = "Улітку ми часто ходили до річки, ловили рибу, варили кашу на вогні й \
                     слухали, як шумить ліс, а ввечері поверталися додому стежкою через \
                     поле, де цвіли волошки. Ми слухали, як співають птахи, і дивилися, \
                     як сідає сонце.";
const SECOND: &str = "Узимку ми сиділи вдома, пили гарячий чай, читали книжки й згадували \
                      теплі дні, проведені разом, а за вікном тихо падав сніг і вкривав старі \
                      дерева. Ми говорили про все на світі й не хотіли спати.";

fn skip(reason: &str) {
    let _ = writeln!(std::io::stderr(), "SKIP: {reason}");
}

fn require_golden() -> bool {
    std::env::var_os("SILERO_REQUIRE_GOLDEN").is_some()
}

/// Lädt das Modell auf der CPU; `None`, wenn Modell oder Release-Build fehlen.
fn load_model() -> Option<Silero> {
    if cfg!(debug_assertions) {
        assert!(
            !require_golden(),
            "SILERO_REQUIRE_GOLDEN gesetzt, aber die Tests brauchen --release"
        );
        skip("mykyta_v2-Längentests brauchen --release");
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mykyta-v2");
    if !dir.join("acoustic.safetensors").is_file() {
        assert!(
            !require_golden(),
            "SILERO_REQUIRE_GOLDEN gesetzt, aber {} fehlt",
            dir.display()
        );
        skip(&format!("{} fehlt", dir.display()));
        return None;
    }
    Some(Silero::load_with_device(&dir, &Device::Cpu).expect("mykyta_v2-Modell lädt"))
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Ein natürlich beendetes Wort klingt am Ende aus; ein Budgetschnitt endet
/// mitten in lauter Sprache.
fn assert_quiet_tail(label: &str, audio: &[f32]) {
    let tail_len = (SAMPLE_RATE as usize / 20).min(audio.len());
    let tail = &audio[audio.len() - tail_len..];
    let overall = rms(audio).max(f32::EPSILON);
    let tail_rms = rms(tail);
    assert!(
        tail_rms < overall * 0.2,
        "{label}: letzte 50 ms sind zu laut ({tail_rms:.1} vs. {overall:.1}); abgeschnitten?"
    );
}

fn assert_bounded(label: &str, audio: &[f32]) {
    assert!(!audio.is_empty(), "{label}: Audio ist leer");
    assert!(
        audio.iter().all(|sample| sample.is_finite()),
        "{label}: Audio enthält nicht-endliche Samples"
    );
    assert!(
        audio.len() <= MAX_SAMPLES,
        "{label}: {} Samples > {MAX_SAMPLES}",
        audio.len()
    );
    let seconds = audio.len() as f64 / f64::from(SAMPLE_RATE);
    eprintln!("{label}: {} Samples = {seconds:.2} s", audio.len());
}

#[test]
fn very_short_text_stays_bounded() {
    let Some(model) = load_model() else {
        return;
    };
    let audio = model.synthesize("Я.", VOICE).expect("Synthese");
    assert_bounded("kurz (Я.)", &audio);
    assert_quiet_tail("kurz (Я.)", &audio);
}

#[test]
fn short_phrases_do_not_trigger_the_cap_error() {
    let Some(model) = load_model() else {
        return;
    };
    for text in [
        "Так, так, так.",
        "Ні, ні, ні.",
        "Добрий день!",
        "і співали пісень",
    ] {
        let audio = model
            .synthesize(text, VOICE)
            .unwrap_or_else(|error| panic!("{text:?}: {error}"));
        assert_bounded(text, &audio);
        assert_quiet_tail(text, &audio);
        let combined = model
            .synthesize_text(text, VOICE)
            .unwrap_or_else(|error| panic!("{text:?} (synthesize_text): {error}"));
        assert_eq!(combined.len(), audio.len(), "{text:?}: Audio-Länge");
    }
    let combined = model
        .synthesize_text("Добрий день! Ні, ні, ні. і співали пісень", VOICE)
        .expect("mehrere kurze Sätze");
    assert!(!combined.is_empty(), "kombinierte kurze Sätze");
}

#[test]
fn long_single_chunk_stays_bounded() {
    let Some(model) = load_model() else {
        return;
    };
    // 168 Codepoints: über der 100-Zeichen-Chunkgrenze, aber `synthesize`
    // reicht den Text absichtlich als einen Chunk ein.
    let text = "Я люблю носити воду. ".repeat(8);
    let audio = model.synthesize(&text, VOICE).expect("Synthese");
    assert_bounded("lang (168 Zeichen)", &audio);
}

#[test]
fn long_unbroken_text_uses_small_mykyta_chunks() {
    let Some(model) = load_model() else {
        return;
    };
    // 380 Codepoints ohne Satzende: mit 400er-Grenze ein einzelner Chunk, der
    // am 1000-Frame-Limit abgebrochen würde; mit 100er-Grenze sind es vier.
    let text = "Я люблю носити воду ".repeat(19);
    let expected = split_chunks(&text, 100);
    assert_eq!(expected.len(), 4, "380 Zeichen ergeben vier 100er-Chunks");
    let parts: Vec<Vec<f32>> = model
        .synthesize_chunks(&text, VOICE)
        .collect::<Result<_, _>>()
        .expect("Chunks synthetisieren");
    assert_eq!(parts.len(), expected.len(), "mykyta-Chunkgrenze 100");
    for (index, part) in parts.iter().enumerate() {
        assert_bounded(&format!("Chunk {index}"), part);
    }
    let combined = model
        .synthesize_text(&text, VOICE)
        .expect("synthesize_text");
    assert_eq!(combined.len(), parts.concat().len(), "Audio-Länge");
}

#[test]
fn direct_long_chunk_reports_cap_instead_of_truncating() {
    let Some(model) = load_model() else {
        return;
    };
    let text = "Я люблю носити воду ".repeat(19);
    let error = model
        .synthesize(&text, VOICE)
        .expect_err("direkter langer Chunk muss das Frame-Limit melden")
        .to_string();
    assert!(
        error.contains("limit") || error.contains("frames"),
        "unerwarteter Fehler: {error}"
    );
}

#[test]
fn text_equals_sequential_chunks() {
    let Some(model) = load_model() else {
        return;
    };
    let text = format!("{FIRST} {SECOND}");
    let parts: Vec<Vec<f32>> = model
        .synthesize_chunks(&text, VOICE)
        .collect::<Result<_, _>>()
        .expect("Chunks synthetisieren");
    assert!(
        parts.len() > 1,
        "Text muss mehrere Chunks ergeben, waren {}",
        parts.len()
    );
    let sequential = parts.concat();

    let combined = model
        .synthesize_text(&text, VOICE)
        .expect("synthesize_text");
    assert_eq!(combined.len(), sequential.len(), "Audio-Länge");
    // Jeder Chunk rechnet unabhängig mit derselben festen Dropout-Maske; der
    // Rayon-Pool sammelt die Ergebnisse in Eingabereihenfolge ein. Bitgleiche
    // Ausgabe ist damit die schärfste Prüfung der Chunk-Grenzen.
    let differing = combined
        .iter()
        .zip(&sequential)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(differing, 0, "{differing} Samples weichen bitweise ab");
}
