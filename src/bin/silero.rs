//! `silero`: WAV aus beliebig langem Text (`synthesize_text`), zum Anhören und für Messungen.

#[path = "silero/piper.rs"]
mod piper;

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use silero_v5_candle::{
    DeviceChoice, Error, Result, Silero, StressOptions, ukrainian_input_warnings, write_wav,
};

const DEFAULT_MODEL: &str = "models/silero-v5-ru";
const DEFAULT_PIPER_MODEL: &str = "models/piper-tetiana";
const DEFAULT_VOICE: &str = "baya";
const USAGE: &str = "\
usage: silero --out DATEI [--engine silero|piper] [--model VERZEICHNIS] [--voice NAME] [--device GERÄT] [--skip-clitics] [--piper BIN] [--] TEXT...

Synthetisiert TEXT zu einer WAV-Datei (16 Bit, 48 kHz, mono).

Optionen:
  --out DATEI           WAV-Datei, die geschrieben wird (Pflicht)
  --engine ENGINE       silero oder piper (Standard: silero)
  --model VERZEICHNIS   Modellverzeichnis (Standard: models/silero-v5-ru; mit --engine piper: models/piper-tetiana)
  --voice NAME          Stimme, etwa baya (nur silero; Standard: baya)
  --device GERÄT        auto, cpu oder metal (nur silero; Standard: $SILERO_DEVICE, sonst auto)
  --skip-clitics        ukrainische Klitika/Funktionswörter unbetont lassen (nur silero)
  --piper BIN           Piper-Programm (nur piper; Standard: $PIPER_BIN, sonst piper)
  -h, --help            diese Hilfe anzeigen
  --                    beendet die Optionen; danach darf TEXT mit -- beginnen

Mit --engine piper wird das externe Programm Piper mit DIR/tetiana.onnx und
DIR/tetiana.onnx.json aufgerufen; `+` vor Vokalen wird zu U+0301, die Ausgabe
auf 48 kHz umgerechnet. --voice, --device und --skip-clitics sind dann nicht erlaubt.
";

/// Welcher Backend-Pfad den Text synthetisiert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Engine {
    Silero,
    Piper,
}

/// Was der Aufruf tun soll.
enum Command {
    Help,
    Synthesize(Request),
}

struct Request {
    dir: PathBuf,
    voice: String,
    out: PathBuf,
    text: String,
    device: DeviceChoice,
    engine: Engine,
    skip_clitics: bool,
    piper_bin: String,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            let mut cause = std::error::Error::source(&error);
            while let Some(source) = cause {
                eprintln!("  caused by: {source}");
                cause = source.source();
            }
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let request = match parse_args(std::env::args().skip(1))? {
        Command::Help => {
            print!("{USAGE}");
            return Ok(());
        }
        Command::Synthesize(request) => request,
    };
    if request.engine == Engine::Piper {
        for warning in ukrainian_input_warnings(&request.text) {
            eprintln!("warning: {warning}");
        }
        return piper::synthesize(
            &request.piper_bin,
            &request.dir,
            &request.out,
            &request.text,
        );
    }
    let start = Instant::now();
    let model = Silero::load_with_choice(&request.dir, request.device)?;
    let model = if request.skip_clitics {
        let mut options = StressOptions::default();
        options.skip_clitics = true;
        model.with_stress_options(options)
    } else {
        model
    };
    for warning in model.input_warnings(&request.text, &request.voice) {
        eprintln!("warning: {warning}");
    }
    let sample_rate = model.sample_rate();
    let load = start.elapsed();
    if model.device().is_metal() && load.as_secs_f64() > 1.0 {
        eprintln!("Metal-Shader werden beim ersten Start einmalig kompiliert (kann ~10 s dauern)");
    }
    let synth = Instant::now();
    let samples = model.synthesize_text(&request.text, &request.voice)?;
    let synth = synth.elapsed();
    let duration = samples.len() as f64 / sample_rate as f64;
    let device = if model.device().is_metal() {
        "metal"
    } else {
        "cpu"
    };
    eprintln!(
        "{duration:.2}s Audio, synth {:.2}s (RTF {:.3}), load {:.2}s, Gerät {device}",
        synth.as_secs_f64(),
        synth.as_secs_f64() / duration,
        load.as_secs_f64()
    );
    write_wav(&request.out, &samples, sample_rate)?;
    eprintln!("{}", request.out.display());
    Ok(())
}

/// Liest die Argumente. `--` beendet die Optionen, danach ist alles Text.
fn parse_args<I>(args: I) -> Result<Command>
where
    I: IntoIterator<Item = String>,
{
    let piper_default = env_piper_bin();
    parse_args_with(args, &piper_default)
}

fn parse_args_with<I>(args: I, default_piper: &str) -> Result<Command>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut engine = Engine::Silero;
    let mut model = None;
    let mut piper_bin = None;
    let mut voice = None;
    let mut device = None;
    let mut skip_clitics = false;
    let mut out = None;
    let mut words = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "--" => {
                words.extend(args.by_ref());
                break;
            }
            "--engine" => {
                let value = value(&mut args, "--engine", "silero oder piper")?;
                engine = match value.as_str() {
                    "silero" => Engine::Silero,
                    "piper" => Engine::Piper,
                    other => {
                        return Err(Error::Input(format!(
                            "unbekannte Engine {other} (erwartet silero oder piper)"
                        )));
                    }
                };
            }
            "--model" => model = Some(PathBuf::from(value(&mut args, "--model", "einen Pfad")?)),
            "--piper" => {
                piper_bin = Some(value(&mut args, "--piper", "eine ausführbare Datei")?);
            }
            "--voice" => voice = Some(value(&mut args, "--voice", "einen Namen")?),
            "--device" => device = Some(value(&mut args, "--device", "ein Gerät")?.parse()?),
            "--skip-clitics" => skip_clitics = true,
            "--out" => out = Some(PathBuf::from(value(&mut args, "--out", "einen Pfad")?)),
            flag if flag.starts_with('-') && flag != "-" => {
                return Err(Error::Input(format!("unbekannte Option {flag}")));
            }
            other => words.push(other.to_string()),
        }
    }
    let out = out.ok_or_else(|| Error::Input("--out fehlt".into()))?;
    let text = words.join(" ");
    if text.trim().is_empty() {
        return Err(Error::Input("text fehlt".into()));
    }
    match engine {
        Engine::Silero => {
            if piper_bin.is_some() {
                return Err(Error::Input(
                    "--piper wird nur mit --engine piper unterstützt".into(),
                ));
            }
            let dir = model.unwrap_or_else(|| PathBuf::from(DEFAULT_MODEL));
            let voice = voice.unwrap_or_else(|| DEFAULT_VOICE.to_string());
            let device = match device {
                Some(device) => device,
                None => env_device()?,
            };
            Ok(Command::Synthesize(Request {
                dir,
                voice,
                out,
                text,
                device,
                engine,
                skip_clitics,
                piper_bin: default_piper.to_owned(),
            }))
        }
        Engine::Piper => {
            if voice.is_some() {
                return Err(Error::Input(
                    "--voice wird mit --engine piper nicht unterstützt".into(),
                ));
            }
            if device.is_some() {
                return Err(Error::Input(
                    "--device wird mit --engine piper nicht unterstützt".into(),
                ));
            }
            if skip_clitics {
                return Err(Error::Input(
                    "--skip-clitics wird mit --engine piper nicht unterstützt".into(),
                ));
            }
            let dir = model.unwrap_or_else(|| PathBuf::from(DEFAULT_PIPER_MODEL));
            let piper_bin = piper_bin.unwrap_or_else(|| default_piper.to_owned());
            Ok(Command::Synthesize(Request {
                dir,
                voice: DEFAULT_VOICE.to_string(),
                out,
                text,
                device: DeviceChoice::Auto,
                engine,
                skip_clitics: false,
                piper_bin,
            }))
        }
    }
}

/// `PIPER_BIN` als Rückfall, wenn `--piper` fehlt.
fn env_piper_bin() -> String {
    std::env::var("PIPER_BIN")
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "piper".to_owned())
}

/// `SILERO_DEVICE` als Rückfall, wenn `--device` fehlt.
fn env_device() -> Result<DeviceChoice> {
    parse_device_env(std::env::var_os("SILERO_DEVICE"))
}

fn parse_device_env(value: Option<OsString>) -> Result<DeviceChoice> {
    match value {
        None => Ok(DeviceChoice::Auto),
        Some(value) => value
            .into_string()
            .map_err(|_| Error::Input("SILERO_DEVICE ist kein gültiges UTF-8".into()))?
            .parse(),
    }
}

fn value(args: &mut impl Iterator<Item = String>, flag: &str, what: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| Error::Input(format!("{flag} braucht {what}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(args: &[&str]) -> Request {
        let args = args.iter().map(|arg| (*arg).to_owned());
        match parse_args(args).expect("Argumente werden gelesen") {
            Command::Synthesize(request) => request,
            Command::Help => panic!("Hilfe statt Synthese"),
        }
    }

    fn request_with_piper_env(args: &[&str], default_piper: &str) -> Request {
        let args = args.iter().map(|arg| (*arg).to_owned());
        match parse_args_with(args, default_piper).expect("Argumente werden gelesen") {
            Command::Synthesize(request) => request,
            Command::Help => panic!("Hilfe statt Synthese"),
        }
    }

    fn input_error(args: &[&str]) -> String {
        let owned = args.iter().map(|arg| (*arg).to_owned());
        match parse_args_with(owned, "piper") {
            Err(Error::Input(message)) => message,
            _ => panic!("expected input error for {args:?}"),
        }
    }

    #[test]
    fn short_help_flag_is_not_spoken() {
        let args = ["-h"].into_iter().map(str::to_owned);
        assert!(
            matches!(parse_args(args), Ok(Command::Help)),
            "-h muss Hilfe anzeigen"
        );
    }

    #[test]
    fn unknown_dash_options_are_rejected_not_spoken() {
        for flag in ["-o", "-x", "--unbekannt"] {
            let message = input_error(&[flag, "--out", "out.wav", "Текст"]);
            assert!(
                message.contains(flag) && message.contains("unbekannte Option"),
                "{flag} muss als Option abgelehnt werden: {message}"
            );
        }
        let request = request(&["--out", "out.wav", "--", "-o", "Текст"]);
        assert_eq!(request.text, "-o Текст", "nach -- bleibt -o Text");
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_device_env_is_rejected() {
        use std::os::unix::ffi::OsStringExt;
        let value = OsString::from_vec(vec![0xff]);
        let error = parse_device_env(Some(value))
            .expect_err("nicht-UTF-8 muss ein Fehler sein")
            .to_string();
        assert!(error.contains("SILERO_DEVICE"), "Fehler: {error}");
    }

    #[test]
    fn parses_device_choices() {
        assert_eq!(
            request(&["--out", "out.wav", "--device", "cpu", "Текст"]).device,
            DeviceChoice::Cpu
        );
        assert_eq!(
            request(&["--out", "out.wav", "--device", "metal", "Текст"]).device,
            DeviceChoice::Metal
        );
        assert_eq!(
            request(&["--out", "out.wav", "Текст"]).device,
            DeviceChoice::Auto
        );
    }

    #[test]
    fn parses_skip_clitics_and_rejects_it_for_piper() {
        let req = request(&["--out", "out.wav", "--skip-clitics", "Текст"]);
        assert!(req.skip_clitics, "skip-clitics flag");
        assert!(!request(&["--out", "out.wav", "Текст"]).skip_clitics);
        let message = input_error(&[
            "--engine",
            "piper",
            "--skip-clitics",
            "--out",
            "out.wav",
            "Текст",
        ]);
        assert!(
            message.contains("--skip-clitics"),
            "skip-clitics rejected for piper: {message}"
        );
    }

    #[test]
    fn rejects_unknown_device() {
        assert!(matches!(
            parse_args(
                ["--out", "out.wav", "--device", "tpu", "Текст"]
                    .map(str::to_owned)
                    .into_iter()
            ),
            Err(Error::Input(_))
        ));
    }

    #[test]
    fn defaults_to_silero_engine() {
        let request = request_with_piper_env(&["--out", "out.wav", "Текст"], "piper");
        assert_eq!(request.engine, Engine::Silero, "default engine");
        assert_eq!(
            request.dir,
            PathBuf::from(DEFAULT_MODEL),
            "silero model directory"
        );
        assert_eq!(request.voice, DEFAULT_VOICE, "silero default voice");
    }

    #[test]
    fn parses_piper_engine_defaults_and_overrides() {
        let request = request_with_piper_env(
            &["--engine", "piper", "--out", "out.wav", "Текст"],
            "fallback-piper",
        );
        assert_eq!(request.engine, Engine::Piper, "piper engine");
        assert_eq!(
            request.dir,
            PathBuf::from(DEFAULT_PIPER_MODEL),
            "piper default model directory"
        );
        assert_eq!(request.piper_bin, "fallback-piper", "PIPER_BIN default");
        assert_eq!(request.text, "Текст", "text");
        assert_eq!(request.out, PathBuf::from("out.wav"), "output path");

        let request = request_with_piper_env(
            &[
                "--engine",
                "piper",
                "--model",
                "/tmp/voice",
                "--piper",
                "/opt/piper",
                "--out",
                "out.wav",
                "--",
                "--kein-flag",
                "Текст",
            ],
            "fallback-piper",
        );
        assert_eq!(
            request.dir,
            PathBuf::from("/tmp/voice"),
            "explicit piper model directory"
        );
        assert_eq!(request.piper_bin, "/opt/piper", "explicit piper binary");
        assert_eq!(
            request.text, "--kein-flag Текст",
            "text after -- keeps leading dashes"
        );

        let request = request_with_piper_env(
            &["--engine", "silero", "--out", "out.wav", "Текст"],
            "fallback-piper",
        );
        assert_eq!(request.engine, Engine::Silero, "explicit silero engine");
    }

    #[test]
    fn rejects_unknown_engine_and_missing_values() {
        let message = input_error(&["--out", "out.wav", "--engine", "espeak", "Текст"]);
        assert!(
            message.contains("espeak"),
            "unknown engine message names the value: {message}"
        );
        for flag in [
            "--engine", "--piper", "--model", "--voice", "--device", "--out",
        ] {
            let args = if flag == "--out" {
                vec![flag]
            } else {
                vec!["--out", "out.wav", flag]
            };
            let message = input_error(&args);
            assert!(
                message.contains(flag) && message.contains("braucht"),
                "missing value for {flag}: {message}"
            );
        }
        let message = input_error(&["--piper", "piper", "--out", "out.wav", "Текст"]);
        assert!(
            message.contains("--engine piper"),
            "piper flag without piper engine: {message}"
        );
    }

    #[test]
    fn piper_rejects_silero_only_options() {
        let message = input_error(&[
            "--engine",
            "piper",
            "--voice",
            "baya",
            "--out",
            "out.wav",
            "Текст",
        ]);
        assert!(
            message.contains("--voice"),
            "voice rejected for piper: {message}"
        );
        let message = input_error(&[
            "--engine",
            "piper",
            "--device",
            "cpu",
            "--out",
            "out.wav",
            "Текст",
        ]);
        assert!(
            message.contains("--device"),
            "device rejected for piper: {message}"
        );
    }
}
