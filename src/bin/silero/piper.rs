//! Native Piper sidecar for the `silero` CLI: stress conversion, process call,
//! WAV parsing and pure-Rust resampling to 48 kHz.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use silero_v5_candle::{Error, Result, write_wav};

/// Repository audio contract: every output is 48 kHz mono 16-bit WAV.
const OUTPUT_SAMPLE_RATE: u32 = 48_000;
/// U+0301 COMBINING ACUTE ACCENT, understood by Piper's Ukrainian espeak frontend.
const COMBINING_ACUTE: char = '\u{0301}';
const TEMP_ATTEMPTS: u32 = 32;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
const PIPER_REVISION: &str = "42be6e3f72a7c6042271236b94e48edffd1f0c63";
const PIPER_ONNX_SHA256: &str = "1206d8447b99632badeb63d6132241f76cf551874e5254eb8836db36aed7c85c";
const PIPER_CONFIG_SHA256: &str =
    "12de3568ea07f32b4ad922667b27c01ac3da9aeeb04f62a0036f9b32a2eb6aee";
const PIPER_MODEL_URL: &str = "https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve";

#[derive(Debug)]
struct ModelFiles {
    onnx: PathBuf,
    config: PathBuf,
}

/// Runs Piper for `text`, resamples its WAV to 48 kHz and writes `out`.
pub(super) fn synthesize(piper_bin: &str, model_dir: &Path, out: &Path, text: &str) -> Result<()> {
    let model = validate_model(model_dir)?;
    let text = convert_stress(text);
    let temp = TempDir::create()?;
    let raw = temp.path().join("piper.wav");
    run_piper(piper_bin, &model, &raw, &text)?;
    let bytes = std::fs::read(&raw).map_err(|source| io_error(&raw, source))?;
    if bytes.is_empty() {
        return Err(Error::Input(format!(
            "Piper hat keine Audiodatei erzeugt: {}",
            raw.display()
        )));
    }
    let wav = parse_wav(&bytes)?;
    if wav.samples.is_empty() {
        return Err(Error::Input("Piper hat keine Audiodaten erzeugt".into()));
    }
    let samples = resample(&wav.samples, wav.sample_rate)?;
    write_wav(out, &samples, OUTPUT_SAMPLE_RATE)?;
    eprintln!("{}", out.display());
    Ok(())
}

fn validate_model(model_dir: &Path) -> Result<ModelFiles> {
    let onnx = model_dir.join("tetiana.onnx");
    let config = model_dir.join("tetiana.onnx.json");
    let mut missing = Vec::new();
    if !onnx.is_file() {
        missing.push(onnx.display().to_string());
    }
    if !config.is_file() {
        missing.push(config.display().to_string());
    }
    if !missing.is_empty() {
        let onnx_part = model_dir.join("tetiana.onnx.part");
        let config_part = model_dir.join("tetiana.onnx.json.part");
        return Err(Error::Input(format!(
            "Piper-Modell unvollständig in {}: {}\nLade es herunter (109 MB, Revision {PIPER_REVISION}):\n  \
             mkdir -p '{}'\n  \
             curl -fL --retry 3 -o '{}' {PIPER_MODEL_URL}/{PIPER_REVISION}/tetiana.onnx\n  \
             printf '%s  %s\\n' {PIPER_ONNX_SHA256} '{}' | shasum -a 256 -c - && mv '{}' '{}'\n  \
             curl -fL --retry 3 -o '{}' {PIPER_MODEL_URL}/{PIPER_REVISION}/tetiana.onnx.json\n  \
             printf '%s  %s\\n' {PIPER_CONFIG_SHA256} '{}' | shasum -a 256 -c - && mv '{}' '{}'\n\
             Details: docs/piper-voice.md",
            model_dir.display(),
            missing.join(", "),
            model_dir.display(),
            onnx_part.display(),
            onnx_part.display(),
            onnx_part.display(),
            onnx.display(),
            config_part.display(),
            config_part.display(),
            config_part.display(),
            config.display()
        )));
    }
    Ok(ModelFiles { onnx, config })
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: Some(path.to_path_buf()),
        source,
    }
}

/// Converts the repository `+` stress syntax like `scripts/piper_uk.sh`.
fn convert_stress(text: &str) -> String {
    let mut converted = String::with_capacity(text.len() + text.len() / 16);
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '+' {
            if let Some(&next) = chars.peek()
                && is_ukrainian_vowel(next)
            {
                converted.push(next);
                converted.push(COMBINING_ACUTE);
                chars.next();
            }
        } else {
            converted.push(ch);
        }
    }
    converted
}

fn is_ukrainian_vowel(ch: char) -> bool {
    matches!(
        ch,
        'а' | 'е'
            | 'є'
            | 'и'
            | 'і'
            | 'ї'
            | 'о'
            | 'у'
            | 'ю'
            | 'я'
            | 'А'
            | 'Е'
            | 'Є'
            | 'И'
            | 'І'
            | 'Ї'
            | 'О'
            | 'У'
            | 'Ю'
            | 'Я'
    )
}

fn run_piper(piper_bin: &str, model: &ModelFiles, wav_path: &Path, text: &str) -> Result<()> {
    let mut child = Command::new(piper_bin)
        .arg("-m")
        .arg(&model.onnx)
        .arg("-c")
        .arg(&model.config)
        .arg("-f")
        .arg(wav_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            Error::Input(format!(
                "Piper konnte nicht gestartet werden ({piper_bin}): {error}; installiere \
                 piper-tts oder setze --piper/PIPER_BIN (siehe docs/piper-voice.md)"
            ))
        })?;

    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(Error::Input(
            "Piper-Prozess hat keine Standardeingabe".into(),
        ));
    };
    let mut payload = String::with_capacity(text.len() + 1);
    payload.push_str(text);
    payload.push('\n');
    // Schreiben und Ausgabepuffer-Leeren müssen parallel laufen, sonst können
    // sich Eltern- und Kindprozess bei großen Texten über volle Pipes blockieren.
    let writer = std::thread::spawn(move || {
        let result = stdin
            .write_all(payload.as_bytes())
            .and_then(|()| stdin.flush());
        drop(stdin);
        result
    });

    let output = child.wait_with_output();
    let write_result = writer.join().unwrap_or_else(|_| {
        Err(std::io::Error::other(
            "Piper-stdin-Schreiber-Thread ist abgestürzt",
        ))
    });
    let output = output
        .map_err(|error| Error::Input(format!("Warten auf Piper fehlgeschlagen: {error}")))?;
    if !output.status.success() {
        let status = match output.status.code() {
            Some(code) => format!("Status {code}"),
            None => "Signal".to_owned(),
        };
        let mut details = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        if details.is_empty() {
            details = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        }
        return Err(Error::Input(if details.is_empty() {
            format!("Piper ist fehlgeschlagen ({status})")
        } else {
            format!("Piper ist fehlgeschlagen ({status}): {details}")
        }));
    }
    if let Err(error) = write_result {
        return Err(Error::Input(format!(
            "Text konnte nicht an Piper geschrieben werden: {error}"
        )));
    }
    Ok(())
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn create() -> Result<Self> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..TEMP_ATTEMPTS {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("silero-piper-{pid}-{nanos}-{sequence}"));
            match create_private_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(io_error(&path, error)),
            }
        }
        Err(Error::Input(format!(
            "temporäres Verzeichnis in {} konnte nicht angelegt werden",
            base.display()
        )))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

/// Legt das temporäre Verzeichnis auf Unix mit Modus 0700 an, damit andere
/// lokale Benutzer weder Piper-Audio lesen noch die Datei ersetzen können.
fn create_private_dir(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug)]
struct PcmWav {
    sample_rate: u32,
    samples: Vec<f32>,
}

fn wav_error(message: impl Into<String>) -> Error {
    Error::Input(format!("ungültige WAV-Datei von Piper: {}", message.into()))
}

/// Reads a 16-bit mono PCM RIFF/WAVE file, tolerating arbitrary extra chunks.
fn parse_wav(bytes: &[u8]) -> Result<PcmWav> {
    if bytes.len() < 12 {
        return Err(wav_error("RIFF-Kopf fehlt"));
    }
    if bytes.get(..4) != Some(b"RIFF".as_slice()) {
        return Err(wav_error("RIFF-Kennung fehlt"));
    }
    if bytes.get(8..12) != Some(b"WAVE".as_slice()) {
        return Err(wav_error("WAVE-Kennung fehlt"));
    }

    let mut offset = 12;
    let mut format = None;
    let mut data: Option<&[u8]> = None;
    while offset < bytes.len() {
        let header = bytes
            .get(offset..offset + 8)
            .ok_or_else(|| wav_error("unvollständiger Chunk-Kopf"))?;
        let id = &header[..4];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        offset += 8;
        let end = offset
            .checked_add(size)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(|| {
                wav_error(format!(
                    "Chunk {} reicht über das Dateiende hinaus",
                    String::from_utf8_lossy(id)
                ))
            })?;
        let payload = &bytes[offset..end];
        if id == b"fmt " {
            if format.is_some() {
                return Err(wav_error("doppelter fmt-Chunk"));
            }
            format = Some(parse_fmt(payload)?);
        } else if id == b"data" {
            if data.is_some() {
                return Err(wav_error("doppelter data-Chunk"));
            }
            data = Some(payload);
        }
        offset = end;
        if size % 2 == 1 {
            if offset >= bytes.len() {
                return Err(wav_error("Pad-Byte nach ungeradem Chunk fehlt"));
            }
            offset += 1;
        }
    }

    let sample_rate = format.ok_or_else(|| wav_error("fmt-Chunk fehlt"))?;
    let data = data.ok_or_else(|| wav_error("data-Chunk fehlt"))?;
    if data.len() % 2 != 0 {
        return Err(wav_error(format!(
            "data-Chunk hat ungerade Länge {} für 16-Bit-PCM",
            data.len()
        )));
    }
    let (chunks, _) = data.as_chunks::<2>();
    let samples = chunks
        .iter()
        .map(|pair| i16::from_le_bytes(*pair) as f32 / 32_768.0)
        .collect();
    Ok(PcmWav {
        sample_rate,
        samples,
    })
}

fn parse_fmt(payload: &[u8]) -> Result<u32> {
    if payload.len() < 16 {
        return Err(wav_error(format!(
            "fmt-Chunk ist nur {} Byte lang (mindestens 16 nötig)",
            payload.len()
        )));
    }
    let format_tag = u16::from_le_bytes([payload[0], payload[1]]);
    let channels = u16::from_le_bytes([payload[2], payload[3]]);
    let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let block_align = u16::from_le_bytes([payload[12], payload[13]]);
    let bits = u16::from_le_bytes([payload[14], payload[15]]);
    if format_tag != 1 {
        return Err(wav_error(format!(
            "nicht unterstütztes WAV-Format {format_tag} (erwartet PCM)"
        )));
    }
    if channels != 1 {
        return Err(wav_error(format!(
            "nur mono wird unterstützt, Datei hat {channels} Kanäle"
        )));
    }
    if bits != 16 {
        return Err(wav_error(format!(
            "nur 16 Bit werden unterstützt, Datei hat {bits} Bit"
        )));
    }
    if sample_rate == 0 {
        return Err(wav_error("Abtastrate ist 0"));
    }
    if block_align != 2 {
        return Err(wav_error(format!(
            "Blockgröße {block_align} passt nicht zu 16-Bit-Mono"
        )));
    }
    Ok(sample_rate)
}

/// Resamples mono audio to 48 kHz with Catmull-Rom interpolation and clamped edges.
fn resample(samples: &[f32], input_rate: u32) -> Result<Vec<f32>> {
    if input_rate == 0 {
        return Err(Error::Input("Abtastrate ist 0".into()));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if input_rate == OUTPUT_SAMPLE_RATE {
        return Ok(samples.to_vec());
    }
    if input_rate > OUTPUT_SAMPLE_RATE {
        return Err(Error::Input(format!(
            "Abtastrate {input_rate} Hz wird nicht unterstützt (erwartet höchstens {OUTPUT_SAMPLE_RATE} Hz)"
        )));
    }
    let input_len = u64::try_from(samples.len())
        .map_err(|_| Error::Input("Audio ist zu groß zum Umrechnen".into()))?;
    let rate = u64::from(input_rate);
    let output_rate = u64::from(OUTPUT_SAMPLE_RATE);
    let output_len = input_len
        .checked_mul(output_rate)
        .and_then(|value| value.checked_add(rate / 2))
        .map(|value| value / rate)
        .and_then(|value| usize::try_from(value.max(1)).ok())
        .ok_or_else(|| Error::Input("Audio ist zu groß zum Umrechnen".into()))?;

    let last_position = (samples.len() - 1) as f64;
    let mut output = Vec::with_capacity(output_len);
    for index in 0..output_len {
        let position = (index as f64 * f64::from(input_rate) / f64::from(OUTPUT_SAMPLE_RATE))
            .min(last_position);
        let base = position.floor() as isize;
        let fraction = position - base as f64;
        let p_minus = sample_clamped(samples, base - 1);
        let p_zero = sample_clamped(samples, base);
        let p_one = sample_clamped(samples, base + 1);
        let p_two = sample_clamped(samples, base + 2);
        let t = fraction;
        let t2 = t * t;
        let t3 = t2 * t;
        let value = 0.5
            * (2.0 * p_zero
                + (-p_minus + p_one) * t
                + (2.0 * p_minus - 5.0 * p_zero + 4.0 * p_one - p_two) * t2
                + (-p_minus + 3.0 * p_zero - 3.0 * p_one + p_two) * t3);
        output.push(value as f32);
    }
    Ok(output)
}

fn sample_clamped(samples: &[f32], index: isize) -> f64 {
    let max = samples.len().saturating_sub(1) as isize;
    let index = index.clamp(0, max) as usize;
    samples.get(index).copied().map_or(0.0, f64::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_chunk(file: &mut Vec<u8>, id: &[u8], payload: &[u8]) {
        file.extend_from_slice(id);
        file.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        file.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            file.push(0);
        }
    }

    fn wav_from_chunks(chunks: &[(&[u8], &[u8])]) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"RIFF");
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(b"WAVE");
        for (id, payload) in chunks {
            push_chunk(&mut file, id, payload);
        }
        file
    }

    fn fmt_payload(
        format_tag: u16,
        channels: u16,
        sample_rate: u32,
        block_align: u16,
        bits: u16,
    ) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&format_tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        fmt
    }

    fn pcm_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let mut data = Vec::new();
        for sample in samples {
            data.extend_from_slice(&sample.to_le_bytes());
        }
        let fmt = fmt_payload(1, 1, sample_rate, 2, 16);
        wav_from_chunks(&[(b"fmt ", fmt.as_slice()), (b"data", data.as_slice())])
    }

    fn parse_error(wav: &[u8], label: &str) -> String {
        let error = parse_wav(wav).expect_err("malformed WAV must fail");
        match error {
            Error::Input(message) => message,
            other => panic!("case {label}: expected input error, got {other}"),
        }
    }

    #[test]
    fn missing_model_instructions_pin_revision_and_hashes() {
        let dir = std::env::temp_dir().join("silero-piper-missing-model-test");
        let error = validate_model(&dir)
            .expect_err("fehlendes Modell muss scheitern")
            .to_string();
        assert!(error.contains(PIPER_REVISION), "Revision fehlt: {error}");
        assert!(
            error.contains(PIPER_ONNX_SHA256),
            "ONNX-Hash fehlt: {error}"
        );
        assert!(
            error.contains(PIPER_CONFIG_SHA256),
            "Config-Hash fehlt: {error}"
        );
        assert!(!error.contains("/resolve/main/"), "ungepinnte URL: {error}");
        assert!(
            error.contains(&format!("{PIPER_MODEL_URL}/{PIPER_REVISION}/tetiana.onnx")),
            "gepinnte ONNX-URL fehlt: {error}"
        );
        assert!(
            error.contains("tetiana.onnx.part") && error.contains("shasum -a 256 -c - && mv '"),
            "Download muss erst als .part geprüft und dann verschoben werden: {error}"
        );
    }

    #[test]
    fn converts_stress_like_shell_script() {
        assert_eq!(
            convert_stress("Я любл+ю нос+ити в+оду."),
            "Я люблю\u{0301} носи\u{0301}ти во\u{0301}ду.",
            "stress moves after each marked vowel"
        );
        assert_eq!(
            convert_stress("+а+е+є+и+і+ї+о+у+ю+я"),
            "а\u{0301}е\u{0301}є\u{0301}и\u{0301}і\u{0301}ї\u{0301}о\u{0301}у\u{0301}ю\u{0301}я\u{0301}",
            "all lowercase vowels"
        );
        assert_eq!(
            convert_stress("+А+Е+Є+И+І+Ї+О+У+Ю+Я"),
            "А\u{0301}Е\u{0301}Є\u{0301}И\u{0301}І\u{0301}Ї\u{0301}О\u{0301}У\u{0301}Ю\u{0301}Я\u{0301}",
            "all uppercase vowels"
        );
        assert_eq!(
            convert_stress("+ б+т ++а а+ +"),
            " бт а\u{0301} а ",
            "other plus signs disappear and doubles collapse like the script"
        );
        assert_eq!(convert_stress("без знаків"), "без знаків", "plain text");
    }

    #[test]
    fn parses_pcm16_wav_with_extra_chunks() {
        let fmt = fmt_payload(1, 1, 22_050, 2, 16);
        let data = [0u8, 0, 0, 64, 0, 128];
        let chunk = [1u8, 2, 3];
        let wav = wav_from_chunks(&[
            (b"JUNK", &chunk),
            (b"fmt ", &fmt),
            (b"data", &data),
            (b"LIST", b"INFO"),
        ]);
        let parsed = parse_wav(&wav).expect("valid WAV is parsed");
        assert_eq!(parsed.sample_rate, 22_050, "fmt sample rate");
        assert_eq!(parsed.samples.len(), 3, "three samples");
        assert!(
            (parsed.samples[0] - 0.0).abs() < 1e-6,
            "zero sample: {}",
            parsed.samples[0]
        );
        assert!(
            (parsed.samples[1] - 0.5).abs() < 1e-6,
            "half scale sample: {}",
            parsed.samples[1]
        );
        assert!(
            (parsed.samples[2] + 1.0).abs() < 1e-6,
            "minimum sample: {}",
            parsed.samples[2]
        );
    }

    #[test]
    fn rejects_malformed_or_unsupported_wavs() {
        let fmt = fmt_payload(1, 1, 22_050, 2, 16);
        let data = [0u8, 0];
        let valid = pcm_wav(22_050, &[0]);
        parse_error(b"", "empty");
        parse_error(b"RIFX\0\0\0\0WAVE", "bad riff id");
        parse_error(b"RIFF\0\0\0\0AVI ", "bad wave id");
        parse_error(&valid[..10], "short header");
        parse_error(&valid[..20], "partial chunk header");

        let mut truncated = valid;
        let fmt_start = 12;
        truncated[fmt_start + 4..fmt_start + 8].copy_from_slice(&10_000u32.to_le_bytes());
        parse_error(&truncated, "chunk beyond file");

        let mut partial_pad = wav_from_chunks(&[(b"JUNK", &[1, 2, 3])]);
        partial_pad.truncate(partial_pad.len() - 1);
        parse_error(&partial_pad, "missing odd chunk pad");

        parse_error(&wav_from_chunks(&[(b"data", &data)]), "missing fmt chunk");
        parse_error(&wav_from_chunks(&[(b"fmt ", &fmt)]), "missing data chunk");
        parse_error(
            &wav_from_chunks(&[(b"fmt ", &fmt), (b"fmt ", &fmt), (b"data", &data)]),
            "duplicate fmt",
        );
        parse_error(
            &wav_from_chunks(&[(b"fmt ", &fmt), (b"data", &data), (b"data", &data)]),
            "duplicate data",
        );
        parse_error(
            &wav_from_chunks(&[(b"fmt ", &[0u8; 15]), (b"data", &data)]),
            "short fmt payload",
        );

        let cases = [
            (
                "non-PCM format",
                fmt_payload(3, 1, 22_050, 2, 16),
                data.to_vec(),
            ),
            ("stereo", fmt_payload(1, 2, 22_050, 2, 16), data.to_vec()),
            ("8-bit", fmt_payload(1, 1, 22_050, 2, 8), data.to_vec()),
            ("zero rate", fmt_payload(1, 1, 0, 2, 16), data.to_vec()),
            (
                "bad block align",
                fmt_payload(1, 1, 22_050, 4, 16),
                data.to_vec(),
            ),
            (
                "odd data length",
                fmt_payload(1, 1, 22_050, 2, 16),
                vec![0u8],
            ),
        ];
        for (label, fmt, data) in cases {
            let wav = wav_from_chunks(&[(b"fmt ", &fmt), (b"data", &data)]);
            let message = parse_error(&wav, label);
            assert!(!message.is_empty(), "case {label} has a message");
        }
    }

    #[test]
    fn resamples_constant_with_clamped_edges() {
        let input = vec![0.25f32; 147];
        let output = resample(&input, 22_050).expect("constant input resamples");
        assert_eq!(output.len(), 320, "147 samples at 22050 Hz become 320");
        for (index, sample) in output.iter().enumerate() {
            assert!(
                (sample - 0.25).abs() < 1e-6,
                "sample {index} drifted to {sample}"
            );
        }
    }

    #[test]
    fn resample_preserves_expected_lengths_and_48k_input() {
        let input = vec![0.0f32; 100];
        let output = resample(&input, 22_050).expect("22050 Hz resamples");
        assert_eq!(output.len(), 218, "100 samples at 22050 Hz round to 218");
        let output = resample(&input, 16_000).expect("16000 Hz resamples");
        assert_eq!(output.len(), 300, "16 kHz to 48 kHz triples the length");
        let input = vec![0.1f32, -0.2, 0.3, 0.4];
        let output = resample(&input, 48_000).expect("48 kHz is accepted");
        assert_eq!(output, input, "48 kHz input is returned unchanged");
        let empty = resample(&[], 22_050).expect("empty input");
        assert!(empty.is_empty(), "empty input stays empty");
        let single = resample(&[0.5], 22_050).expect("single sample");
        assert_eq!(single.len(), 2, "one sample at 22050 Hz rounds to two");
        for (index, sample) in single.iter().enumerate() {
            assert!(
                (sample - 0.5).abs() < 1e-6,
                "single-sample output {index} drifted to {sample}"
            );
        }
        assert!(resample(&[0.0], 0).is_err(), "zero sample rate is rejected");
        assert!(
            resample(&[0.0], 96_000).is_err(),
            "downsampling above 48 kHz is rejected instead of aliasing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn temp_dir_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempDir::create().expect("TempDir");
        let mode = std::fs::metadata(dir.path())
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700, "temporäres Piper-Verzeichnis muss 0700 sein");
    }
}
