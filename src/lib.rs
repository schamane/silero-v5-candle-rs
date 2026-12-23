//! Silero nativ in Rust: v5 mit russischem und ukrainischem Akzentor,
//! Homograph-Löser, FastPitch-Netzen und ISTFT-Vocoder, dazu das dedizierte
//! ukrainische `v4_ua`-Paket mit HiFi-GAN/PQMF in `candle`.
//!
//! Lizenz: CC BY-NC-SA 4.0 (siehe `LICENSE`); portierte Bestandteile und deren
//! Upstream-Lizenzen stehen in `NOTICE`.

mod acoustic;
mod config;
mod error;
mod text;
mod vocoder;
mod wav;

use std::borrow::Cow;
use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use acoustic::forward::Acoustic;
#[cfg(not(feature = "test-util"))]
use acoustic::forward::AcousticOutput;
use acoustic::tacotron2::{MAX_DECODER_STEPS, Tacotron2};
use config::{Architecture, Config, StressConfig, VocoderKind};
use error::{io_at, stage};
use text::accentor::{AccentOptions, Accentor};
use text::accentor_simple::SimpleAccentor;
use text::homosolver::HomoSolver;
use text::markup::{Markup, MarkupConditions, focus_mask, parse_markup};
#[cfg(not(feature = "test-util"))]
use text::normalize::PreparedText;
use text::normalize::{
    normalize_ukrainian_input, prepare_marked_text_input, prepare_text_input,
    prepare_text_input_lang,
};
use text::stress_dict::StressDictionary;
use vocoder::convnext::Backbone;
use vocoder::hifigan::HifiGan;
use vocoder::hifigan_v2::HifiGanV2;
use vocoder::istft::{Head, Spectrum, SpectrumData};

pub use error::{Error, Result};
pub use text::accentor_uk::{StressOptions, UkrainianAccentor};
pub use text::normalize::{has_cyrillic, split_chunks, ukrainian_input_warnings};
pub use wav::write_wav;

#[cfg(all(feature = "accelerate", feature = "mkl"))]
compile_error!("accelerate and mkl are mutually exclusive; build one CPU backend at a time");

// Nur für die Golden-Tests (opt-in über das Feature `test-util`, nicht Teil der stabilen API).
#[cfg(feature = "test-util")]
pub use acoustic::forward::AcousticOutput;
#[cfg(feature = "test-util")]
pub use text::normalize::PreparedText;

pub const SAMPLE_RATE: u32 = 48_000;

/// Maximale Chunk-Länge in Codepoints; die Satzteilung folgt `SPEC-STE.md`
/// (`split_chunks(text, 400)`) und hält Text unter den Positionsgrenzen von BERT und Akustik.
pub const CHUNK_LIMIT: usize = 400;

/// Chunk-Grenze für `mykyta_v2`: 100 Codepoints. Ein Chunk bleibt damit auch mit
/// Wörterbuchmarken kurz; ein direkt übergebener langer Chunk läuft bis zum
/// Gate-Schluss oder meldet am 1000-Frame-Limit einen Fehler.
const MYKYTA_CHUNK_LIMIT: usize = 100;

/// Rechengerät für [`Silero::load`]: Metal, wenn ein Metal-Gerät existiert und ein
/// kleiner GEMM gelingt, sonst CPU. Ohne das Feature `metal` oder außerhalb von macOS
/// gibt es kein Metal.
///
/// Der Probelauf läuft einmal je Prozess und wird gemerkt: [`Silero::load`] und
/// ein Aufrufer, der das Gerät nur anzeigen will, nennen dasselbe Gerät, und der
/// zweite Aufruf erzeugt keine zweite Metal-Instanz.
pub fn default_device() -> Device {
    static DEVICE: LazyLock<Device> = LazyLock::new(probe_device);
    DEVICE.clone()
}

/// Führt den Probelauf; nur [`default_device`] ruft das.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn probe_device() -> Device {
    // candle indiziert `MTLCopyAllDevices()` und panikt ohne Metal-Gerät. Die
    // Vorprüfung über das Standardgerät vermeidet diesen Pfad.
    if objc2_metal::MTLCreateSystemDefaultDevice().is_none() {
        return Device::Cpu;
    }
    Device::new_metal(0)
        .ok()
        .filter(|device| metal_probe(device).is_ok())
        .unwrap_or(Device::Cpu)
}

#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn probe_device() -> Device {
    Device::Cpu
}

/// Prüft Rechnen und Rücktransfer auf `device`. `Device::new_metal` meldet auch dann
/// Erfolg, wenn der erste Kernel scheitert.
#[cfg(all(feature = "metal", target_os = "macos"))]
fn metal_probe(device: &Device) -> candle_core::Result<()> {
    let square = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), device)?;
    square.matmul(&square)?.to_vec2::<f32>()?;
    Ok(())
}

/// Wahl des Rechengeräts für [`Silero::load_with_choice`].
///
/// Auf Apple Silicon ist Metal bei einem einzelnen Chunk schneller; bei
/// mehrchunkigem Text mit parallelen Chunks hängt es vom Modell ab (v5: Metal
/// schneller, v4_ua: CPU schneller, mykyta_v2: etwa gleich). Mit
/// `SILERO_DEVICE=cpu` lässt sich Metal abschalten.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceChoice {
    /// [`default_device`]: Metal, wenn nutzbar, sonst CPU. Bei `mykyta_v2`
    /// bleibt `Auto` auf der CPU, weil ein kalter Metal-Start die Shader
    /// einmalig übersetzt (~3,0 s Laden plus ~3,9 s erste Synthese für 1,84 s
    /// Audio, gemessen 2026-12-16); warm ist Metal schneller, deshalb
    /// erzwingt `Metal` den GPU-Pfad.
    #[default]
    Auto,
    /// Immer die CPU.
    Cpu,
    /// Metal; Laden schlägt fehl, wenn Metal nicht verfügbar ist.
    Metal,
}

impl FromStr for DeviceChoice {
    type Err = Error;

    /// Liest `auto`, `cpu` oder `metal` ohne Rücksicht auf Groß- und Kleinschreibung.
    fn from_str(value: &str) -> Result<Self> {
        let value = value.trim();
        if value.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else if value.eq_ignore_ascii_case("cpu") {
            Ok(Self::Cpu)
        } else if value.eq_ignore_ascii_case("metal") {
            Ok(Self::Metal)
        } else {
            Err(Error::Input(format!(
                "unbekanntes Gerät {value:?}; erwartet auto, cpu oder metal"
            )))
        }
    }
}

impl DeviceChoice {
    /// Löst die Wahl in ein Gerät auf.
    fn resolve(self) -> Result<Device> {
        match self {
            Self::Auto => Ok(default_device()),
            Self::Cpu => Ok(Device::Cpu),
            Self::Metal => {
                let device = default_device();
                if device.is_metal() {
                    Ok(device)
                } else {
                    Err(Error::Input(
                        "Metal ist nicht verfügbar (kein Metal-Gerät, Feature `metal` \
                         aus oder Ziel nicht macOS)"
                            .into(),
                    ))
                }
            }
        }
    }
}

/// Prozessweite Sperre für alle Zugriffe auf ein Metal-Gerät.
///
/// candle 0.11.1 gibt Metal-Buffer in `metal_backend/device.rs` (`drop_unused_buffers`,
/// aufgerufen aus `MetalStorage::to_cpu`) ohne ausreichende Synchronisation frei:
/// Läuft das in mehreren Threads gleichzeitig, folgt ein `objc_release` auf einen
/// schon freigegebenen Buffer (SIGSEGV, gemessen in rund 10 % der Prozesse mit
/// 8 Threads). Die Sperre ist global und nicht je [`Silero`], weil [`default_device`]
/// allen Modellen dieselbe `MetalDevice` gibt. Sie schützt keine Daten, deshalb ist
/// eine vergiftete Sperre unbedenklich.
static METAL_LOCK: Mutex<()> = Mutex::new(());

/// Nimmt die Metal-Sperre, wenn `device` Metal ist; auf der CPU kostet das nichts.
fn metal_guard(device: &Device) -> Option<MutexGuard<'static, ()>> {
    device
        .is_metal()
        .then(|| METAL_LOCK.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Betonungsmodell eines Pakets; die Variante macht ungültige Kombinationen
/// unrepräsentierbar.
#[expect(
    clippy::large_enum_variant,
    reason = "ein Modell hält genau eine Instanz; Boxen spart hier nichts"
)]
enum StressModel {
    /// `v5_ru`: Homograph-Löser läuft vor dem Akzentor.
    Ru {
        accentor: Accentor,
        homosolver: HomoSolver,
    },
    /// `v5_cis_base_nostress`: ein Akzentor ohne Homograph-Löser.
    Uk(UkrainianAccentor),
    /// `v4_ua`/`mykyta_v2`: ukrainisches Stresswörterbuch; liegen auch
    /// Akzentor-Gewichte im Paket, betonen sie Wörter außerhalb des Wörterbuchs.
    Dictionary {
        dictionary: StressDictionary,
        fallback: Option<UkrainianAccentor>,
    },
}

/// v5-Vocoder: ConvNeXt-Backbone, Spektrum-Kopf und ISTFT.
struct V5Vocoder {
    backbone: Backbone,
    head: Head,
}

impl V5Vocoder {
    fn features(&self, mel: &Tensor) -> Result<Tensor> {
        self.backbone.forward(mel).map_err(stage("vocoder"))
    }

    fn spectrum(&self, features: &Tensor) -> Result<Spectrum> {
        self.head.forward(features).map_err(stage("vocoder-head"))
    }

    fn readback(&self, spectrum: &Spectrum) -> Result<SpectrumData> {
        self.head.readback(spectrum).map_err(stage("istft"))
    }

    fn overlap_add(&self, data: &SpectrumData) -> Result<Vec<f32>> {
        self.head.overlap_add(data).map_err(stage("istft"))
    }

    /// Geräte-Stufen bis zum Readback. Gibt `features` vor dem Readback frei,
    /// damit parallele Chunks nicht beide Tensoren gleichzeitig halten.
    fn analyze(&self, mel: &Tensor) -> Result<SpectrumData> {
        let features = self.features(mel)?;
        let spectrum = self.spectrum(&features)?;
        drop(features);
        self.readback(&spectrum)
    }
}

/// Akustik eines Pakets: FastPitch für v5/v4_ua, Tacotron2 für mykyta_v2.
enum AcousticModel {
    FastPitch(Acoustic),
    Tacotron2(Tacotron2),
}

/// Vocoder eines Pakets. v5 erzeugt ein Spektrum und macht die ISTFT in Rust;
/// v4_ua und mykyta_v2 erzeugen die 48-kHz-Wellenform direkt im HiFi-GAN/PQMF.
/// Das v4_ua-Hybridpaket kombiniert `FastPitch` mit `MykytaV2` (R-TTS-46).
enum VocoderModel {
    V5(V5Vocoder),
    V4(HifiGan),
    MykytaV2(HifiGanV2),
}

/// Quelle des ISTFT-Fensters: Dateiverzeichnis oder Speicherpuffer.
enum WindowSource<'a> {
    File(&'a Path),
    Bytes(&'a [u8]),
}

impl WindowSource<'_> {
    fn load(&self, win_length: usize) -> Result<Vec<f32>> {
        match self {
            Self::File(dir) => load_window(dir, win_length),
            Self::Bytes(bytes) => load_window_bytes(bytes, win_length),
        }
    }
}

impl VocoderModel {
    /// Lädt den Vocoder, den die Konfiguration nennt; `window` wird nur für v5 gelesen.
    fn load(vb: &VarBuilder, config: &Config, window: WindowSource<'_>) -> Result<Self> {
        match config.vocoder_kind() {
            VocoderKind::V5ConvNextIstft => {
                let backbone = Backbone::load(vb.pp("vocoder.backbone"))
                    .map_err(|e| Error::model("vocoder", e))?;
                let window = window.load(config.win_length)?;
                let head = Head::load(
                    vb.pp("vocoder.head"),
                    window,
                    config.n_fft,
                    config.hop_length,
                    config.win_length,
                )
                .map_err(|e| Error::model("vocoder.head", e))?;
                Ok(Self::V5(V5Vocoder { backbone, head }))
            }
            VocoderKind::HifiganPqmf => Ok(Self::V4(
                HifiGan::load(vb.pp("vocoder")).map_err(|e| Error::model("vocoder", e))?,
            )),
            VocoderKind::HifiganV2 => Ok(Self::MykytaV2(
                HifiGanV2::load(vb.pp("vocoder")).map_err(|e| Error::model("vocoder", e))?,
            )),
        }
    }
}

/// Aufgelöste Stimme: Sprecher-ID und ob der Akzentor des Pakets für sie gilt.
#[derive(Clone, Copy, Default)]
struct Voice {
    id: u32,
    accent: bool,
}

/// Ergebnis der Betonungsstufe; `Cow` spart die Kopie, wenn eine Stufe nichts ändert.
struct Accented<'s> {
    #[cfg_attr(
        not(feature = "test-util"),
        expect(dead_code, reason = "nur `debug_stages` liest die Zwischenstufe")
    )]
    homo: Cow<'s, [char]>,
    accented: Cow<'s, [char]>,
}

/// Ein vorbereiteter Chunk samt optionalem Fokus-/Emphase-Markup (`v5_6_ru`).
struct SynthesisInput {
    prepared: PreparedText,
    markup: Option<Markup>,
    /// Fokus-Flags je Zeichen von `prepared.sentence` (nur bei `v5_6`-Fokus).
    focus_flags: Option<Vec<bool>>,
}

/// Obergrenze paralleler Chunks in [`Silero::synthesize_text`], unabhängig vom Backend.
///
/// Auf der CPU bringt der Sprung von 4 auf 8 Threads rund 13 % (frühere Messung
/// auf Apple Silicon, 34 Chunks); auf Metal sättigt der Gewinn schon bei 4 Threads.
/// Acht Chunks halten zusammen etwa 550 MB RSS, deshalb bleibt der Wert bewusst
/// moderat.
pub const MAX_PARALLEL_CHUNKS: usize = 8;

/// Parallele Chunks für die HiFi-GAN-Pfade (v4_ua, mykyta_v2). Die
/// ResBlock-Convs mit Kernel 11 brauchen über `im2col` viel Scratch; auf einem
/// 8-Kern-Apple-Silicon-Mac (16 GiB) maß der v4-Corpus-Peak 1,73 GiB mit 8 Chunks
/// und 0,84 GiB mit 2; der 4-Thread-Default maß 1,18–1,20 GiB (Median 1,19,
/// `v4.rss`). Vier Chunks waren so schnell wie acht, zwei rund 30 %
/// langsamer. mykyta_v2 nutzt denselben Pool, bis eigene Messungen vorliegen.
const V4_PARALLEL_CHUNKS: usize = 4;

/// Eigener Pool statt des globalen: Er begrenzt, wie viele Chunks gleichzeitig ihre
/// Zwischentensoren halten (grob 25 MB je Chunk bei T=1767), und candles eigenes rayon
/// in den Chunks läuft verschachtelt im selben Pool, ohne Deadlock. Wartet ein Thread in
/// einem inneren `join`, kann er einen weiteren Chunk stehlen; die Grenze gilt also
/// näherungsweise. `None`, wenn der Pool nicht startet: dann läuft alles sequentiell.
fn chunk_pool(architecture: Architecture) -> Option<&'static ThreadPool> {
    fn build(max_parallel: usize) -> Option<ThreadPool> {
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(max_parallel);
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("silero-chunk-{index}"))
            .build()
            .ok()
    }
    static V5: LazyLock<Option<ThreadPool>> = LazyLock::new(|| build(MAX_PARALLEL_CHUNKS));
    static V4: LazyLock<Option<ThreadPool>> = LazyLock::new(|| build(V4_PARALLEL_CHUNKS));
    match architecture {
        Architecture::V5 => V5.as_ref(),
        Architecture::V4Ua | Architecture::MykytaV2 => V4.as_ref(),
    }
}

/// Lädt das ISTFT-Fenster aus `istft_window.safetensors` und prüft die Länge gegen
/// `win_length`.
///
/// Das Fenster lebt als `Vec<f32>` weiter; auf der CPU laden spart einen GPU-Umweg über
/// ein Metal-Buffer.
fn load_window(dir: &Path, win_length: usize) -> Result<Vec<f32>> {
    let window = candle_core::safetensors::load(dir.join("istft_window.safetensors"), &Device::Cpu)
        .map_err(|e| Error::model("istft_window.safetensors", e))?;
    window_from_tensors(window, win_length)
}

/// Wie [`load_window`], aber aus einem bereits gelesenen safetensors-Puffer.
fn load_window_bytes(bytes: &[u8], win_length: usize) -> Result<Vec<f32>> {
    let window = candle_core::safetensors::load_buffer(bytes, &Device::Cpu)
        .map_err(|e| Error::model("istft_window.safetensors", e))?;
    window_from_tensors(window, win_length)
}

fn window_from_tensors(mut window: HashMap<String, Tensor>, win_length: usize) -> Result<Vec<f32>> {
    let window = window
        .remove("window")
        .ok_or_else(|| Error::model_msg("istft_window.safetensors: window fehlt"))?
        .flatten_all()
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| Error::model("istft_window.safetensors", e))?;
    if window.len() != win_length {
        return Err(Error::model_msg(format!(
            "ISTFT-Fenster hat {} statt {win_length} Werte",
            window.len()
        )));
    }
    Ok(window)
}

/// Das Silero-Modell: Akustik, Vocoder und gegebenenfalls Betonungsmodell eines
/// v5- oder v4_ua-Pakets.
///
/// # Fehler auf Metal
///
/// Scheitert ein Metal-Aufruf mitten im Lauf, erscheint das als
/// `Err(`[`Error::Pipeline`]`)`; es gibt keinen Rückfall auf die CPU. candles
/// `command_encoder` nimmt seine Sperre mit `lock().unwrap()`: Panikt ein Thread
/// dabei, schlagen alle späteren Metal-Aufrufe fehl oder panikten ebenfalls.
///
/// # Nebenläufigkeit
///
/// Auf Metal serialisiert eine prozessweite Sperre die Geräte-Stufen (Akustik bis
/// Spektrum-Readback), weil candle 0.11.1 beim parallelen Freigeben von Buffern
/// abstürzen kann. Die ISTFT läuft außerhalb der Sperre; auf der CPU gibt es keine Sperre.
pub struct Silero {
    config: Config,
    /// Sprecher-Namen, sortiert; `voices` und `has_voice` brauchen so keine Kopie.
    voices: Vec<String>,
    acoustic: AcousticModel,
    /// `None` bei `v5_cis_ext`: der Aufrufer setzt die Betonung mit `+`.
    stress: Option<StressModel>,
    /// Optionale `vocab-<lang>.tsv`-Akzentoren für weitere CIS-Stimmen.
    simple_accentor: Option<SimpleAccentor>,
    /// Optionen für den ukrainischen Akzentor; `Default` entspricht den Goldens.
    stress_options: StressOptions,
    vocoder: VocoderModel,
    device: Device,
}

/// Parst `SILERO_DEVICE`; ein nicht-UTF-8-Wert ist ein Eingabefehler, kein stilles `auto`.
fn device_choice_from_env(value: Option<OsString>) -> Result<DeviceChoice> {
    match value {
        None => Ok(DeviceChoice::Auto),
        Some(value) => value
            .into_string()
            .map_err(|_| Error::Input("SILERO_DEVICE ist kein gültiges UTF-8".into()))?
            .parse(),
    }
}

impl fmt::Debug for Silero {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Silero")
            .field("device", &self.device)
            .field("voices", &self.voices)
            .finish_non_exhaustive()
    }
}

/// Erkennt `mykyta_v2` an der `config.json`; ein ungültiges Paket bleibt beim
/// gewählten Gerät, damit `load_impl` den eigentlichen Fehler meldet.
fn is_mykyta_v2(dir: &Path) -> bool {
    Config::load(&dir.join("config.json"))
        .is_ok_and(|config| config.architecture() == Architecture::MykytaV2)
}

/// Baut das Modell aus den geladenen Teilen und sortiert die Sprecherliste.
fn assemble(
    config: Config,
    acoustic: AcousticModel,
    stress: Option<StressModel>,
    vocoder: VocoderModel,
    device: &Device,
) -> Silero {
    let mut voices: Vec<String> = config.speakers.keys().cloned().collect();
    voices.sort_unstable();
    Silero {
        config,
        voices,
        acoustic,
        stress,
        simple_accentor: None,
        stress_options: StressOptions::default(),
        vocoder,
        device: device.clone(),
    }
}

/// Kleinschreibung und Whitespace-Kollaps ohne Symbolfilter, für die
/// quellnahe `accent_text`-Ausgabe von `mykyta_v2`.
fn lower_collapsed_chars(text: &str) -> Vec<char> {
    let mut output = Vec::with_capacity(text.len());
    let mut pending_space = false;
    for ch in text.chars() {
        for lower in ch.to_lowercase() {
            if lower.is_whitespace() {
                pending_space = !output.is_empty();
            } else {
                if pending_space {
                    output.push(' ');
                    pending_space = false;
                }
                output.push(lower);
            }
        }
    }
    output
}

impl Silero {
    /// Lädt Konfiguration, Gewichte und Wörterbücher aus `dir` auf das schnellste
    /// verfügbare Gerät: Metal, wenn der Probelauf gelingt, sonst CPU. Die
    /// Umgebungsvariable `SILERO_DEVICE` (`auto`, `cpu` oder `metal`) überstimmt
    /// diese Wahl.
    ///
    /// Auf Apple Silicon ist Metal bei einem einzelnen Chunk schneller; bei
    /// mehrchunkigem Text hängt es vom Modell ab (v5: Metal schneller, v4_ua: CPU
    /// schneller, mykyta_v2: etwa gleich; `SILERO_DEVICE=cpu` schaltet Metal ab).
    /// `mykyta_v2` bleibt bei der automatischen Wahl auf der CPU, damit der erste
    /// Aufruf nicht die Metal-Shader-Kompilierung bezahlt: ein kalter Metal-Start
    /// brauchte 2026-12-16 3,0 s Laden und 3,9 s erste Synthese für 1,84 s Audio,
    /// warm war Metal dagegen schneller (0,19 s kurz, 1,45 s lang, 5,94 s Corpus);
    /// ein explizites `SILERO_DEVICE=metal` lädt trotzdem Metal. Welches Gerät
    /// gewählt wurde, sagt [`Silero::device`].
    ///
    /// Mitten im Lauf scheiternde Metal-Aufrufe erscheinen als [`Error::Pipeline`],
    /// ohne Rückfall auf die CPU; siehe die Hinweise bei [`Silero`].
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Io`] zurück, wenn eine Datei nicht gelesen werden kann, und
    /// [`Error::Model`], wenn eine Datei fehlt, ungültig ist oder nicht zur Architektur
    /// passt. [`Error::Input`] meldet einen ungültigen oder nicht-UTF-8-Wert in
    /// `SILERO_DEVICE` oder `metal` ohne verfügbares Metal.
    pub fn load(dir: &Path) -> Result<Self> {
        let choice = device_choice_from_env(std::env::var_os("SILERO_DEVICE"))?;
        Self::load_with_choice(dir, choice)
    }

    /// Lädt das Modell auf das Gerät, das `choice` benennt. Anders als
    /// [`Silero::load`] liest das nicht `SILERO_DEVICE`.
    ///
    /// # Errors
    ///
    /// Wie [`Silero::load`]; [`DeviceChoice::Metal`] gibt [`Error::Input`] zurück,
    /// wenn Metal nicht verfügbar ist.
    pub fn load_with_choice(dir: &Path, choice: DeviceChoice) -> Result<Self> {
        // mykyta_v2: Der erste Metal-Lauf in einem frischen Prozess bezahlt die
        // Shader-Kompilierung (gemessen 3,0 s Laden + 3,9 s Synthese für 1,84 s
        // Audio); warm ist Metal schneller (0,19 s / 1,45 s / 5,94 s für kurz /
        // lang / Corpus, gemessen 2026-12-16). Nur die automatische Wahl weicht
        // deshalb auf die CPU aus; ein explizites `metal` bleibt erhalten. Die
        // Prüfung steht vor `choice.resolve()`, damit Auto Metal nicht erst startet.
        let device = if choice == DeviceChoice::Auto && is_mykyta_v2(dir) {
            Device::Cpu
        } else {
            choice.resolve()?
        };
        Self::load_impl(dir, &device, true)
    }

    /// Lädt das Modell auf ein explizit gewähltes Gerät, etwa `&Device::Cpu` für einen
    /// Vergleich mit Metal oder für Umgebungen ohne Metal. Akzentor und
    /// Homograph-BERT laufen unabhängig davon auf der CPU.
    ///
    /// # Errors
    ///
    /// Gibt dieselben Fehler wie [`Silero::load`] zurück; ein fehlschlagender
    /// Geräte-Operator erscheint als [`Error::Model`] oder [`Error::Pipeline`].
    pub fn load_with_device(dir: &Path, device: &Device) -> Result<Self> {
        Self::load_impl(dir, device, true)
    }

    /// Hängt ein ukrainisches `stress_dict.tsv` an ein bereits geladenes
    /// `v4_ua`-, `mykyta_v2`-Modell oder ein v5-Paket mit ukrainischem
    /// Akzentor. Für WASM und andere Aufrufer ohne Dateisystem; `Silero::load`
    /// liest die Datei automatisch aus dem Modellverzeichnis.
    ///
    /// Vorhandene `+`-Marken im Text bleiben unangetastet; das Wörterbuch setzt
    /// nur fehlende Markierungen. Die Methode ersetzt ein bereits geladenes
    /// Wörterbuch.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn das Paket weder `v4_ua`/`mykyta_v2`
    /// noch ein v5-Paket mit ukrainischem Akzentor ist, oder wenn das TSV
    /// syntaktisch ungültig, unsortiert oder doppelt ist.
    pub fn with_ukrainian_dictionary(mut self, tsv: &str) -> Result<Self> {
        if matches!(
            self.config.architecture(),
            Architecture::V4Ua | Architecture::MykytaV2
        ) {
            let dictionary = StressDictionary::from_uk_tsv(tsv.to_owned())?;
            let fallback = match self.stress.take() {
                Some(StressModel::Dictionary { fallback, .. }) => fallback,
                _ => None,
            };
            self.stress = Some(StressModel::Dictionary {
                dictionary,
                fallback,
            });
            return Ok(self);
        }
        let Some(StressModel::Uk(accentor)) = &mut self.stress else {
            return Err(Error::model_msg(
                "with_ukrainian_dictionary expects a v4_ua, mykyta_v2 or v5 package \
                 with a Ukrainian accentor",
            ));
        };
        let dictionary = StressDictionary::from_uk_tsv(tsv.to_owned())?;
        accentor.set_dictionary(dictionary);
        Ok(self)
    }

    /// Hängt den n-Gramm-Akzentor (`accentor.safetensors` und `ngrams.txt`) als
    /// Rückfall an das Wörterbuch eines `v4_ua`- oder `mykyta_v2`-Modells. Für
    /// WASM und andere Aufrufer ohne Dateisystem; `Silero::load` liest die
    /// Dateien automatisch aus dem Modellverzeichnis.
    ///
    /// Nach [`Silero::with_ukrainian_dictionary`] aufrufen. Betont werden nur
    /// noch unmarkierte Wörter mit mindestens zwei Vokalen; vorhandene
    /// `+`-Marken und das Wörterbuch haben Vorrang.
    /// [`StressOptions::skip_clitics`] gilt auch hier. Die Methode ersetzt einen
    /// bereits geladenen Rückfall.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn kein `v4_ua`- oder `mykyta_v2`-Paket
    /// mit angehängtem Wörterbuch vorliegt, oder wenn Formen, Anzahl oder
    /// Schichtkette des Akzentors nicht passen.
    pub fn with_ukrainian_accentor(mut self, accentor: &[u8], ngrams: &str) -> Result<Self> {
        let Some(StressModel::Dictionary { fallback, .. }) = &mut self.stress else {
            return Err(Error::model_msg(
                "with_ukrainian_accentor expects a v4_ua or mykyta_v2 package with an \
                 attached dictionary; call with_ukrainian_dictionary first",
            ));
        };
        *fallback = Some(UkrainianAccentor::from_parts(accentor, ngrams)?);
        Ok(self)
    }

    /// Setzt Optionen für den ukrainischen Stresspfad (etwa Klitika oder die
    /// Ein-Vokal-Regel). Ohne Aufruf gelten die Python-Golden-Defaults.
    ///
    /// Betrifft den ukrainischen n-Gramm-Akzentor (`v5_cis_base_nostress` und
    /// `v5_cis_ext` mit Akzentor) sowie das ukrainische Wörterbuch für `v4_ua`,
    /// `mykyta_v2` und v5; der russische Akzentor bleibt unverändert.
    #[must_use]
    pub fn with_stress_options(mut self, options: StressOptions) -> Self {
        self.stress_options = options;
        self
    }

    /// Lädt ein `v5_cis_base_nostress`-Export aus Speicherpuffern: `config.json`,
    /// `acoustic.safetensors`, `istft_window.safetensors`, `accentor.safetensors`
    /// und `ngrams.txt`. Für WASM, wo es kein Dateisystem gibt.
    ///
    /// `acoustic` wird als `Vec<u8>` übernommen, damit der Aufrufer den Puffer nicht
    /// noch einmal kopieren muss. `istft_window` und `accentor` werden nur gelesen.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn eine Datei fehlt, ungültig ist, das Paket
    /// nicht `v5_cis_base_nostress` ist oder der ukrainische Akzentor fehlt.
    pub fn load_uk_from_parts(
        config_json: &str,
        acoustic: Vec<u8>,
        istft_window: &[u8],
        accentor: &[u8],
        ngrams: &str,
    ) -> Result<Self> {
        Self::load_uk_from_parts_with_device(
            config_json,
            acoustic,
            istft_window,
            accentor,
            ngrams,
            &Device::Cpu,
        )
    }

    /// Wie [`Silero::load_uk_from_parts`], aber mit explizitem Gerät. Der Akzentor
    /// bleibt auf der CPU.
    ///
    /// # Errors
    ///
    /// Wie [`Silero::load_uk_from_parts`].
    pub fn load_uk_from_parts_with_device(
        config_json: &str,
        acoustic: Vec<u8>,
        istft_window: &[u8],
        accentor: &[u8],
        ngrams: &str,
        device: &Device,
    ) -> Result<Self> {
        let config = Config::from_json(config_json, "config.json")?;
        if config.architecture() != Architecture::V5 {
            return Err(Error::model_msg(
                "load_uk_from_parts expects v5_cis_base_nostress; \
                 use load_v4_ua_from_parts for v4_ua",
            ));
        }
        let _metal = metal_guard(device);
        let vb = VarBuilder::from_buffered_safetensors(acoustic, DType::F32, device)
            .map_err(|e| Error::model("acoustic.safetensors", e))?;
        let acoustic = AcousticModel::FastPitch(
            Acoustic::load(vb.clone(), device, &config).map_err(|e| Error::model("acoustic", e))?,
        );
        let vocoder = VocoderModel::load(&vb, &config, WindowSource::Bytes(istft_window))?;
        let stress = match config.stress() {
            StressConfig::Uk(_) => Some(StressModel::Uk(UkrainianAccentor::from_parts(
                accentor, ngrams,
            )?)),
            StressConfig::Ru { .. } | StressConfig::None => {
                return Err(Error::model_msg(
                    "load_uk_from_parts expects v5_cis_base_nostress with a Ukrainian accentor",
                ));
            }
        };
        Ok(assemble(config, acoustic, stress, vocoder, device))
    }

    /// Lädt ein `v4_ua`-Export aus `config.json` und `acoustic.safetensors`.
    /// Für WASM, wo es kein Dateisystem gibt.
    ///
    /// Optionales `stress_dict.tsv` wird hier nicht gelesen; der Aufrufer
    /// markiert die Betonung mit `+` oder ruft
    /// [`Silero::with_ukrainian_dictionary`] auf. Danach kann
    /// [`Silero::with_ukrainian_accentor`] den Akzentor für Wörter außerhalb
    /// des Wörterbuchs anhängen.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn die Konfiguration ungültig ist oder das
    /// Paket nicht `v4_ua` ist.
    pub fn load_v4_ua_from_parts(config_json: &str, acoustic: Vec<u8>) -> Result<Self> {
        Self::load_v4_ua_from_parts_with_device(config_json, acoustic, &Device::Cpu)
    }

    /// Wie [`Silero::load_v4_ua_from_parts`], aber mit explizitem Gerät.
    ///
    /// # Errors
    ///
    /// Wie [`Silero::load_v4_ua_from_parts`].
    pub fn load_v4_ua_from_parts_with_device(
        config_json: &str,
        acoustic: Vec<u8>,
        device: &Device,
    ) -> Result<Self> {
        let config = Config::from_json(config_json, "config.json")?;
        if config.architecture() != Architecture::V4Ua {
            return Err(Error::model_msg(
                "load_v4_ua_from_parts expects a v4_ua package",
            ));
        }
        let _metal = metal_guard(device);
        let vb = VarBuilder::from_buffered_safetensors(acoustic, DType::F32, device)
            .map_err(|e| Error::model("acoustic.safetensors", e))?;
        let acoustic = AcousticModel::FastPitch(
            Acoustic::load(vb.clone(), device, &config).map_err(|e| Error::model("acoustic", e))?,
        );
        let vocoder = VocoderModel::load(&vb, &config, WindowSource::Bytes(&[]))?;
        Ok(assemble(config, acoustic, None, vocoder, device))
    }

    /// Lädt ein `mykyta_v2`-Export aus `config.json` und `acoustic.safetensors`.
    /// Für WASM, wo es kein Dateisystem gibt.
    ///
    /// Optionales `stress_dict.tsv` wird hier nicht gelesen; der Aufrufer
    /// markiert die Betonung mit `+` oder ruft
    /// [`Silero::with_ukrainian_dictionary`] auf. Danach kann
    /// [`Silero::with_ukrainian_accentor`] den Akzentor für Wörter außerhalb
    /// des Wörterbuchs anhängen.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] zurück, wenn die Konfiguration ungültig ist oder das
    /// Paket nicht `mykyta_v2` ist.
    pub fn load_mykyta_v2_from_parts(config_json: &str, acoustic: Vec<u8>) -> Result<Self> {
        Self::load_mykyta_v2_from_parts_with_device(config_json, acoustic, &Device::Cpu)
    }

    /// Wie [`Silero::load_mykyta_v2_from_parts`], aber mit explizitem Gerät.
    ///
    /// # Errors
    ///
    /// Wie [`Silero::load_mykyta_v2_from_parts`].
    pub fn load_mykyta_v2_from_parts_with_device(
        config_json: &str,
        acoustic: Vec<u8>,
        device: &Device,
    ) -> Result<Self> {
        let config = Config::from_json(config_json, "config.json")?;
        if config.architecture() != Architecture::MykytaV2 {
            return Err(Error::model_msg(
                "load_mykyta_v2_from_parts expects a mykyta_v2 package",
            ));
        }
        let _metal = metal_guard(device);
        let vb = VarBuilder::from_buffered_safetensors(acoustic, DType::F32, device)
            .map_err(|e| Error::model("acoustic.safetensors", e))?;
        let acoustic = AcousticModel::Tacotron2(
            Tacotron2::load(vb.pp("tacotron"), device, config.symbol_count())
                .map_err(|e| Error::model("acoustic", e))?,
        );
        let vocoder = VocoderModel::MykytaV2(
            HifiGanV2::load(vb.pp("vocoder")).map_err(|e| Error::model("vocoder", e))?,
        );
        Ok(assemble(config, acoustic, None, vocoder, device))
    }

    /// Wie [`Silero::load`], aber ohne `stress_dict.tsv`. Nur für die Golden-Tests:
    /// die Python-Referenz kennt das optionale Wörterbuch nicht.
    #[cfg(feature = "test-util")]
    pub fn load_reference(dir: &Path) -> Result<Self> {
        Self::load_reference_with_device(dir, &default_device())
    }

    /// Wie [`Silero::load_reference`], aber auf einem explizit gewählten Gerät.
    #[cfg(feature = "test-util")]
    pub fn load_reference_with_device(dir: &Path, device: &Device) -> Result<Self> {
        Self::load_impl(dir, device, false)
    }

    fn load_impl(dir: &Path, device: &Device, with_dictionary: bool) -> Result<Self> {
        let config = Config::load(&dir.join("config.json"))?;

        let weights = dir.join("acoustic.safetensors");
        let weights_bytes = std::fs::read(&weights).map_err(io_at(weights.clone()))?;
        let _metal = metal_guard(device);
        let vb = VarBuilder::from_buffered_safetensors(weights_bytes, DType::F32, device)
            .map_err(|e| Error::model(weights.display().to_string(), e))?;
        let acoustic = match config.architecture() {
            Architecture::MykytaV2 => AcousticModel::Tacotron2(
                Tacotron2::load(vb.pp("tacotron"), device, config.symbol_count())
                    .map_err(|e| Error::model("acoustic", e))?,
            ),
            Architecture::V5 | Architecture::V4Ua => AcousticModel::FastPitch(
                Acoustic::load(vb.clone(), device, &config)
                    .map_err(|e| Error::model("acoustic", e))?,
            ),
        };
        let vocoder = VocoderModel::load(&vb, &config, WindowSource::File(dir))?;
        drop(vb);
        let stress = match config.stress() {
            StressConfig::Ru { bert, tokenizer } => Some(StressModel::Ru {
                accentor: Accentor::load(dir, with_dictionary)?,
                // Der Homograph-BERT ist klein und auf der CPU messbar schneller
                // (1,9 ms/Zeile vs. 2,4 ms/Zeile auf Metal). Auf Metal spart das
                // außerdem einen GPU-Sync vor der Akustik.
                homosolver: HomoSolver::load(dir, &Device::Cpu, bert, tokenizer)?,
            }),
            StressConfig::Uk(_) => {
                let mut accentor = UkrainianAccentor::load(dir)?;
                if with_dictionary && let Some(dictionary) = StressDictionary::load_uk(dir)? {
                    accentor.set_dictionary(dictionary);
                }
                Some(StressModel::Uk(accentor))
            }
            StressConfig::None => match config.architecture() {
                Architecture::V4Ua | Architecture::MykytaV2 if with_dictionary => {
                    match StressDictionary::load_uk(dir)? {
                        Some(dictionary) => Some(StressModel::Dictionary {
                            dictionary,
                            fallback: UkrainianAccentor::load_optional(dir)?,
                        }),
                        None => None,
                    }
                }
                Architecture::V4Ua | Architecture::V5 | Architecture::MykytaV2 => None,
            },
        };
        let simple_accentor = if with_dictionary
            && config.architecture() == Architecture::V5
            && !matches!(config.stress(), StressConfig::Ru { .. })
        {
            SimpleAccentor::load_optional(dir)?
        } else {
            None
        };
        let mut model = assemble(config, acoustic, stress, vocoder, device);
        model.simple_accentor = simple_accentor;
        Ok(model)
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    fn normalized_input<'a>(&self, text: &'a str, voice: Option<&str>) -> Cow<'a, str> {
        if self.config.ukrainian_input(voice) {
            normalize_ukrainian_input(text)
        } else {
            Cow::Borrowed(text)
        }
    }

    fn dictionary_accent(
        &self,
        dictionary: &StressDictionary,
        fallback: Option<&UkrainianAccentor>,
        text: &[char],
    ) -> Vec<char> {
        let skip_clitics = self.stress_options.skip_clitics;
        let stressed = dictionary.accent_uk_with_clitics(text, skip_clitics);
        match fallback {
            Some(accentor) => accentor.accent_unknown_words(&stressed, skip_clitics),
            None => stressed,
        }
    }

    fn prepare_text(&self, text: &str, voice: Option<&str>) -> PreparedText {
        let normalized = self.normalized_input(text, voice);
        self.prepare_text_normalized(normalized.as_ref(), voice)
    }

    fn prepare_text_normalized(&self, text: &str, voice: Option<&str>) -> PreparedText {
        let lang = voice.and_then(|voice| voice.split('_').next());
        if let Some(StressModel::Dictionary {
            dictionary,
            fallback,
        }) = &self.stress
        {
            let source: Vec<char> = text.chars().collect();
            let accented: String = self
                .dictionary_accent(dictionary, fallback.as_ref(), &source)
                .into_iter()
                .collect();
            prepare_text_input_lang(&self.config, &accented, lang)
        } else {
            let accented = voice.and_then(|voice| {
                self.simple_accentor
                    .as_ref()
                    .and_then(|accentor| accentor.accent(text, voice))
            });
            match accented {
                Some(accented) => prepare_text_input_lang(&self.config, &accented, lang),
                None => prepare_text_input_lang(&self.config, text, lang),
            }
        }
    }

    fn supports_focus(&self) -> bool {
        match &self.acoustic {
            AcousticModel::FastPitch(acoustic) => acoustic.supports_focus(),
            AcousticModel::Tacotron2(_) => false,
        }
    }

    /// Vorbereitung mit optionalem `v5_6_ru`-Markup; andere Modelle filtrieren
    /// Sterne wie bisher.
    fn prepare_synthesis(&self, text: &str, voice: Option<&str>) -> Result<SynthesisInput> {
        let normalized = self.normalized_input(text, voice);
        let normalized = normalized.as_ref();
        if self.supports_focus() {
            let markup = parse_markup(normalized)?;
            if markup.has_focus {
                let lang = voice.and_then(|voice| voice.split('_').next());
                let (prepared, focus_flags) =
                    prepare_marked_text_input(&self.config, &markup.original, lang);
                Ok(SynthesisInput {
                    prepared,
                    markup: Some(markup),
                    focus_flags: Some(focus_flags),
                })
            } else {
                Ok(SynthesisInput {
                    prepared: self.prepare_text_normalized(&markup.clear, voice),
                    markup: None,
                    focus_flags: None,
                })
            }
        } else {
            Ok(SynthesisInput {
                prepared: self.prepare_text_normalized(normalized, voice),
                markup: None,
                focus_flags: None,
            })
        }
    }

    /// `true`, wenn das Modell Stress selbst setzt (`v5_ru`, `v5_cis_base_nostress`,
    /// optional `v5_cis_ext`, optionale einfache CIS-Vokabulare) oder ein
    /// ukrainisches Stresswörterbuch für `v4_ua`/`mykyta_v2` geladen ist.
    #[must_use]
    pub fn has_accentor(&self) -> bool {
        self.stress.is_some() || self.simple_accentor.is_some()
    }

    /// Hinweise für ukrainischen Eingabetext, etwa russische Buchstaben,
    /// lateinische Buchstaben oder Ziffern. Für russische oder unbekannte
    /// Stimmen ist die Liste leer. Die Normalisierung (`U+0301` zu `+`,
    /// lateinisches `i` zu `і`) läuft unabhängig davon automatisch.
    #[must_use]
    pub fn input_warnings(&self, text: &str, voice: &str) -> Vec<String> {
        if self.has_voice(voice) && self.config.ukrainian_input(Some(voice)) {
            ukrainian_input_warnings(text)
        } else {
            Vec::new()
        }
    }

    /// `true`, wenn der Akzentor für die Sprache dieser Stimme gilt. Ein
    /// ukrainischer Akzentor im CIS-Paket betrifft nur `ukr_*`-Stimmen; ein
    /// Stresswörterbuch für `v4_ua`/`mykyta_v2` gilt für alle Stimmen des Pakets;
    /// optionale `vocab-<lang>.tsv`-Akzentoren gelten für ihre Sprachpräfixe.
    /// Unbekannte Stimmen liefern immer `false`.
    #[must_use]
    pub fn has_accentor_for(&self, voice: &str) -> bool {
        if !self.has_voice(voice) {
            return false;
        }
        match &self.stress {
            Some(StressModel::Ru { .. } | StressModel::Dictionary { .. }) => true,
            Some(StressModel::Uk(_)) => {
                self.config.accentor_matches(voice)
                    || self
                        .simple_accentor
                        .as_ref()
                        .is_some_and(|accentor| accentor.supports_voice(voice))
            }
            None => self
                .simple_accentor
                .as_ref()
                .is_some_and(|accentor| accentor.supports_voice(voice)),
        }
    }

    /// Alle Sprecher-Namen aus `config.json`, sortiert.
    #[must_use]
    pub fn voices(&self) -> &[String] {
        &self.voices
    }

    /// `true`, wenn `config.json` die Stimme `voice` kennt.
    #[must_use]
    pub fn has_voice(&self, voice: &str) -> bool {
        self.voices
            .binary_search_by(|name| name.as_str().cmp(voice))
            .is_ok()
    }

    /// Betont einen Chunk ohne Synthese: Homograph-Löser, Ausnahmen, optionales
    /// `stress_dict.tsv` sowie optionale `vocab-<lang>.tsv`-Akzentoren, danach der
    /// paketgebundene Akzentor. Die Stimme wählt den passenden Akzentor.
    ///
    /// Die Ausgabe setzt `+` vor den betonten Vokal (`он+а`, `он+и`) und ersetzt `е`
    /// durch `ё`, wo das Modell es setzt. Bei `v4_ua` und `mykyta_v2` läuft das
    /// optionale ukrainische Wörterbuch vor der Textvorbereitung; bei `v4_ua` ist
    /// die Ausgabe bereits ASCII, bei `mykyta_v2` bleibt sie quellnah (klein
    /// geschrieben, Whitespace kollabiert, Apostrophe und Satzzeichen erhalten).
    ///
    /// Für längeren Text zuerst mit [`split_chunks`] teilen; die Betonung ist wie bei
    /// [`Silero::synthesize_text`] chunkweise.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Input`] zurück, wenn der Text keine sprechbaren Zeichen enthält oder
    /// `voice` unbekannt ist, und [`Error::Pipeline`], wenn der Homograph-Löser fehlschlägt.
    pub fn accent_text(&self, text: &str, voice: &str) -> Result<String> {
        if self.config.architecture() == Architecture::MykytaV2 {
            let normalized = self.normalized_input(text, Some(voice));
            let lowered = lower_collapsed_chars(&normalized);
            let accented_source = match &self.stress {
                Some(StressModel::Dictionary {
                    dictionary,
                    fallback,
                }) => self.dictionary_accent(dictionary, fallback.as_ref(), &lowered),
                _ => lowered,
            };
            let source: String = accented_source.iter().collect();
            let prepared = prepare_text_input(&self.config, &source);
            if !prepared.has_text {
                return Err(Error::Input("text is empty".into()));
            }
            let voice = self.resolve_voice(voice)?;
            let accented = self.accent(&accented_source, voice)?;
            return Ok(accented.accented.iter().collect());
        }
        let prepared = self.prepare_text(text, Some(voice));
        if !prepared.has_text {
            return Err(Error::Input("text is empty".into()));
        }
        let voice = self.resolve_voice(voice)?;
        let accented = self.accent(&prepared.sentence, voice)?;
        Ok(accented.accented.iter().collect())
    }

    /// `apply_tts` für einen Chunk; Satzteilung und Pausen liegen beim Aufrufer.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Input`] zurück, wenn der Text keine sprechbaren Zeichen enthält,
    /// `voice` unbekannt ist oder ein `mykyta_v2`-Chunk das 1000-Frame-Decoder-Limit
    /// erreicht (dann wird nicht still gekürzt), und [`Error::Pipeline`], wenn eine
    /// Stufe fehlschlägt.
    pub fn synthesize(&self, text: &str, voice: &str) -> Result<Vec<f32>> {
        let input = self.prepare_synthesis(text, Some(voice))?;
        if !input.prepared.has_text {
            return Err(Error::Input("text is empty".into()));
        }
        self.synthesize_prepared(&input, self.resolve_voice(voice)?)
    }

    /// Synthetisiert beliebig langen Text lazy: zerlegt ihn in Chunks von höchstens
    /// [`CHUNK_LIMIT`] Codepoints (`mykyta_v2`: höchstens 100) und liefert pro Chunk
    /// mit sprechbaren Zeichen ein Audio-Stück, der Reihe nach und nacheinander
    /// berechnet. So lässt sich streamen.
    ///
    /// Eine unbekannte Stimme erscheint als einziges Element `Err(`[`Error::Input`]`)`,
    /// bevor ein Chunk berechnet wird. Text ohne sprechbare Zeichen liefert keine Elemente.
    pub fn synthesize_chunks<'model>(
        &'model self,
        text: &str,
        voice: &str,
    ) -> impl Iterator<Item = Result<Vec<f32>>> + use<'model> {
        let voice_name = voice;
        let (voice_error, voice, chunks) = match self.resolve_voice(voice) {
            Ok(voice) => match self.prepared_chunks(text, Some(voice_name)) {
                Ok(chunks) => (None, voice, chunks),
                Err(error) => (Some(error), Voice::default(), Vec::new()),
            },
            Err(error) => (Some(error), Voice::default(), Vec::new()),
        };
        voice_error.map(Err).into_iter().chain(
            chunks
                .into_iter()
                .map(move |prepared| self.synthesize_prepared(&prepared, voice)),
        )
    }

    /// Synthetisiert beliebig langen Text: zerlegt ihn in Chunks von höchstens
    /// [`CHUNK_LIMIT`] Codepoints (`mykyta_v2`: höchstens 100) und hängt die
    /// Audiodaten ohne Pausen aneinander.
    ///
    /// Auf CPU und Metal laufen mehrere Chunks parallel (höchstens
    /// [`MAX_PARALLEL_CHUNKS`] Threads). Auf Metal sind die GPU-Kernel in der
    /// Command-Queue weiterhin FIFO; der Gewinn kommt aus überlappender Host-Arbeit
    /// und dem Füllen von Dispatch-Lücken. Das Ergebnis ist in beiden Fällen
    /// bitgleich zu [`Silero::synthesize_chunks`], aneinandergehängt.
    ///
    /// # Errors
    ///
    /// Gibt einen Fehler zurück, wenn ein Chunk nicht synthetisiert werden kann
    /// ([`Error::Input`] oder [`Error::Pipeline`]), wenn der Text keine sprechbaren
    /// Zeichen enthält ([`Error::Input`]) oder wenn ein `mykyta_v2`-Decoder das
    /// 1000-Frame-Limit erreicht ([`Error::Input`]). Scheitern mehrere Chunks
    /// parallel, ist unbestimmt, welcher Fehler zurückkommt.
    pub fn synthesize_text(&self, text: &str, voice: &str) -> Result<Vec<f32>> {
        let voice_name = voice;
        let voice = self.resolve_voice(voice)?;
        let chunks = self.prepared_chunks(text, Some(voice_name))?;
        if chunks.is_empty() {
            return Err(Error::Input("text is empty".into()));
        }
        if let [prepared] = chunks.as_slice() {
            return self.synthesize_prepared(prepared, voice);
        }
        let pool = chunk_pool(self.config.architecture());
        let mut audio = Vec::new();
        match pool {
            Some(pool) => {
                let batch_size = pool.current_num_threads().max(1);
                for batch in chunks.chunks(batch_size) {
                    let parts: Vec<Vec<f32>> = pool.install(|| {
                        batch
                            .par_iter()
                            .map(|prepared| self.synthesize_prepared(prepared, voice))
                            .collect::<Result<Vec<_>>>()
                    })?;
                    audio.reserve(parts.iter().map(Vec::len).sum::<usize>());
                    for part in parts {
                        audio.extend(part);
                    }
                }
            }
            None => {
                for prepared in &chunks {
                    audio.extend(self.synthesize_prepared(prepared, voice)?);
                }
            }
        }
        Ok(audio)
    }

    /// Zerlegt `text` und bereitet jeden Chunk einmal vor; Chunks ohne sprechbare
    /// Zeichen entfallen. Bei `v5_6` bleibt eine Fokus-/Emphase-Gruppe in einem
    /// Chunk, damit das Markup nicht am Chunk-Rand zerteilt wird.
    fn prepared_chunks(&self, text: &str, voice: Option<&str>) -> Result<Vec<SynthesisInput>> {
        let limit = if self.config.architecture() == Architecture::MykytaV2 {
            MYKYTA_CHUNK_LIMIT
        } else {
            CHUNK_LIMIT
        };
        let chunks = if self.supports_focus() {
            text::markup::split_chunks_markup(text, limit)
        } else {
            split_chunks(text, limit)
        };
        chunks
            .iter()
            .map(|chunk| self.prepare_synthesis(chunk, voice))
            .collect::<Result<Vec<_>>>()
            .map(|chunks| {
                chunks
                    .into_iter()
                    .filter(|chunk| chunk.prepared.has_text)
                    .collect()
            })
    }

    /// Löst die Stimme einmal je Aufruf auf, vor jeder BERT-Arbeit.
    fn resolve_voice(&self, voice: &str) -> Result<Voice> {
        Ok(Voice {
            id: self.config.speaker_id(voice)?,
            accent: self.config.accentor_matches(voice),
        })
    }

    /// Betonung: Homograph-Löser (nur `v5_ru`), für den ukrainischen Akzentor
    /// optionales Wörterbuch samt Homograph-Regeln, dann Akzentor. Ohne Änderung
    /// bleibt der Satz geborgt, es gibt keine Kopie.
    fn accent<'s>(&self, sentence: &'s [char], voice: Voice) -> Result<Accented<'s>> {
        let homo = match &self.stress {
            Some(StressModel::Ru { homosolver, .. }) => {
                Cow::Owned(homosolver.solve(sentence, AccentOptions::default())?)
            }
            _ => Cow::Borrowed(sentence),
        };
        let accented = match &self.stress {
            Some(StressModel::Ru { accentor, .. }) => {
                Cow::Owned(accentor.accent(&homo, AccentOptions::default()))
            }
            Some(StressModel::Uk(accentor)) if voice.accent => {
                let accented = match accentor.dictionary() {
                    Some(dictionary) => {
                        let stressed = dictionary
                            .accent_uk_with_clitics(&homo, self.stress_options.skip_clitics);
                        accentor.accent(&stressed, self.stress_options)
                    }
                    None => accentor.accent(&homo, self.stress_options),
                };
                Cow::Owned(accented)
            }
            Some(StressModel::Uk(_)) | Some(StressModel::Dictionary { .. }) | None => {
                Cow::Borrowed(sentence)
            }
        };
        Ok(Accented { homo, accented })
    }

    fn fast_pitch(&self) -> Result<&Acoustic> {
        match &self.acoustic {
            AcousticModel::FastPitch(acoustic) => Ok(acoustic),
            AcousticModel::Tacotron2(_) => Err(Error::Input(
                "this stage is only available for FastPitch packages".into(),
            )),
        }
    }

    fn acoustic_stage(
        &self,
        ids: &[u32],
        voice: Voice,
        conditions: Option<&MarkupConditions>,
    ) -> Result<AcousticOutput> {
        let acoustic = self.fast_pitch()?;
        match conditions {
            Some(conditions) => acoustic.forward_marked(ids, voice.id, conditions),
            None => acoustic.forward(ids, voice.id),
        }
        .map_err(stage("akustik"))
    }

    /// v4_ua: Akustik und HiFi-GAN komplett unter der Metal-Sperre. `vocode` ist
    /// der eigene Vocoder oder im Hybridpaket der von `mykyta_v2`.
    fn run_v4(
        &self,
        vocode: impl Fn(&Tensor) -> candle_core::Result<Tensor>,
        ids: &[u32],
        voice: Voice,
    ) -> Result<Vec<f32>> {
        let _metal = metal_guard(&self.device);
        let output = self.acoustic_stage(ids, voice, None)?;
        vocode(&output.mel)
            .map_err(stage("vocoder"))?
            .squeeze(0)
            .map_err(stage("vocoder"))?
            .to_vec1::<f32>()
            .map_err(stage("vocoder"))
    }

    /// v5: Geräte-Stufen bis zum Readback unter der Sperre, ISTFT danach ohne.
    fn run_v5(
        &self,
        vocoder: &V5Vocoder,
        ids: &[u32],
        voice: Voice,
        conditions: Option<&MarkupConditions>,
    ) -> Result<Vec<f32>> {
        let data = {
            let _metal = metal_guard(&self.device);
            let output = self.acoustic_stage(ids, voice, conditions)?;
            vocoder.analyze(&output.mel)?
        };
        vocoder.overlap_add(&data)
    }

    /// mykyta_v2: Tacotron2 und der 48-kHz-Vocoder unter der Metal-Sperre.
    fn run_mykyta_v2(
        &self,
        acoustic: &Tacotron2,
        vocoder: &HifiGanV2,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        let (audio, mel_lengths, hit_cap) = {
            let _metal = metal_guard(&self.device);
            let output = acoustic.forward(ids).map_err(stage("akustik"))?;
            let audio = vocoder
                .forward(&output.mel)
                .map_err(stage("vocoder"))?
                .squeeze(0)
                .map_err(stage("vocoder"))?
                .to_vec1::<f32>()
                .map_err(stage("vocoder"))?;
            (audio, output.mel_lengths, output.hit_cap)
        };
        if hit_cap {
            return Err(Error::Input(format!(
                "mykyta_v2: decoder limit of {MAX_DECODER_STEPS} frames reached; split the text into shorter chunks"
            )));
        }
        // Ein Mel-Frame entspricht 600 Samples bei 48 kHz; das Paket trimmt die
        // Ausgabe auf `mel_lengths * 600`.
        let mut audio = audio;
        audio.truncate((mel_lengths * 600).min(audio.len()));
        Ok(audio)
    }

    /// Fokus- und Emphase-Konditionierung für einen markierten Chunk.
    fn markup_conditions(
        &self,
        input: &SynthesisInput,
        ids: &[u32],
        accented: &[char],
    ) -> Result<Option<MarkupConditions>> {
        let Some(markup) = &input.markup else {
            return Ok(None);
        };
        let focus_flags = input.focus_flags.as_deref().unwrap_or(&[]);
        let focus_ids = focus_mask(&input.prepared.sentence, focus_flags, accented, ids.len());
        let tokens = self.config.tokens_for_ids(ids)?;
        Ok(Some(MarkupConditions::build(&tokens, focus_ids, markup)))
    }

    /// Die schlanke Produktionspipeline: gibt jede Zwischengröße frei, sobald die nächste
    /// Stufe sie verbraucht hat, und kopiert den Satz nicht.
    fn synthesize_prepared(&self, input: &SynthesisInput, voice: Voice) -> Result<Vec<f32>> {
        if !input.prepared.has_text {
            return Err(Error::Input("text is empty".into()));
        }
        let accented = self.accent(&input.prepared.sentence, voice)?;
        let ids = self.config.sequence(&accented.accented)?;
        let conditions = self.markup_conditions(input, &ids, &accented.accented)?;
        match &self.vocoder {
            VocoderModel::V4(vocoder) => self.run_v4(|mel| vocoder.forward(mel), &ids, voice),
            VocoderModel::V5(vocoder) => self.run_v5(vocoder, &ids, voice, conditions.as_ref()),
            VocoderModel::MykytaV2(vocoder) => match &self.acoustic {
                AcousticModel::Tacotron2(acoustic) => self.run_mykyta_v2(acoustic, vocoder, &ids),
                AcousticModel::FastPitch(_) => self.run_v4(|mel| vocoder.forward(mel), &ids, voice),
            },
        }
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }
}

/// Hilfen für die Golden-Tests; nur mit dem Feature `test-util`.
#[cfg(feature = "test-util")]
impl Silero {
    /// Normalisierter Text und Satz, wie die Pipeline sie sieht.
    #[must_use]
    pub fn prepare(&self, text: &str) -> PreparedText {
        self.prepare_text(text, None)
    }

    /// Nur für die Golden-Tests (Feature `test-util`): alle Zwischenstände einer Stimme.
    /// Nutzt dieselben Stufen wie [`Silero::synthesize`], behält aber jede Zwischengröße.
    ///
    /// # Errors
    ///
    /// Gibt dieselben Fehler wie [`Silero::synthesize`] zurück.
    pub fn debug_stages(&self, text: &str, voice: &str) -> Result<Stages> {
        let VocoderModel::V5(vocoder) = &self.vocoder else {
            return Err(Error::Input(
                "debug_stages supports only v5 packages".into(),
            ));
        };
        let input = self.prepare_synthesis(text, Some(voice))?;
        if !input.prepared.has_text {
            return Err(Error::Input("text is empty".into()));
        }
        let voice = self.resolve_voice(voice)?;
        let Accented { homo, accented } = self.accent(&input.prepared.sentence, voice)?;
        let (homo, accented) = (homo.into_owned(), accented.into_owned());
        let ids = self.config.sequence(&accented)?;
        let conditions = self.markup_conditions(&input, &ids, &accented)?;
        let (focus_mask, type_ids) = conditions
            .as_ref()
            .map(|conditions| (conditions.focus_ids.clone(), conditions.type_ids.clone()))
            .unwrap_or_default();
        // Der Rest greift auf das Gerät zu (auch die Tensor-Sichten unten): Sperre bis zum Ende.
        let _metal = metal_guard(&self.device);
        let output = self.acoustic_stage(&ids, voice, conditions.as_ref())?;
        let features = vocoder.features(&output.mel)?;
        let spectrum = vocoder.spectrum(&features)?;
        let data = vocoder.readback(&spectrum)?;
        let audio = vocoder.overlap_add(&data)?;
        // Die Stufen liefern `[1, 1201, T]`; die Transposition ist nur eine Sicht ohne Kopie.
        // Der Metal-Spektrum-Graph spart das `minimum` und begrenzt erst in der ISTFT;
        // die Debug-Sicht muss aber den Modellvertrag `min(exp(x), 100)` zeigen.
        let mag = spectrum
            .mag
            .minimum(100f32)
            .map_err(stage("vocoder-head"))?;
        let stage_view = |tensor: &Tensor| tensor.transpose(1, 2).map_err(stage("vocoder-head"));
        let (mag, cos, sin) = (
            stage_view(&mag)?,
            stage_view(&spectrum.cos)?,
            stage_view(&spectrum.sin)?,
        );
        Ok(Stages {
            prepared: input.prepared,
            homo,
            accented,
            ids,
            focus_mask,
            type_ids,
            output,
            features,
            mag,
            cos,
            sin,
            audio,
        })
    }

    /// Nur für die Golden-Tests (Feature `test-util`): Homosolver-Logits pro Homograph.
    ///
    /// # Errors
    ///
    /// Gibt [`Error::Model`] oder [`Error::Pipeline`] zurück, wenn der Homosolver fehlschlägt.
    pub fn homosolver_logits(&self, text: &str) -> Result<Option<Tensor>> {
        let prepared = self.prepare_text(text, None);
        if !prepared.has_text {
            return Ok(None);
        }
        match &self.stress {
            Some(StressModel::Ru { homosolver, .. }) => homosolver.logits(&prepared.sentence),
            _ => Ok(None),
        }
    }
}

// `Silero` muss von mehreren Threads gleichzeitig nutzbar sein (parallele Chunks).
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Silero>();
};

/// Zwischenstände der Pipeline. Nur für die Golden-Tests (Feature `test-util`);
/// die Felder sind lesbar, damit die Tests jede Stufe gegen Python vergleichen können.
#[cfg(feature = "test-util")]
#[expect(
    missing_debug_implementations,
    reason = "Testhilfe; Tensoren der Stufen sind nicht von Interesse"
)]
pub struct Stages {
    pub prepared: PreparedText,
    pub homo: Vec<char>,
    pub accented: Vec<char>,
    pub ids: Vec<u32>,
    pub focus_mask: Vec<u32>,
    pub type_ids: Vec<u32>,
    pub output: acoustic::forward::AcousticOutput,
    pub features: Tensor,
    pub mag: Tensor,
    pub cos: Tensor,
    pub sin: Tensor,
    pub audio: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_choice_parses_case_insensitive() {
        for (text, want) in [
            ("auto", DeviceChoice::Auto),
            ("CPU", DeviceChoice::Cpu),
            (" Metal ", DeviceChoice::Metal),
        ] {
            assert_eq!(
                text.parse::<DeviceChoice>().ok(),
                Some(want),
                "Eingabe {text:?}"
            );
        }
    }

    #[test]
    fn device_choice_rejects_unknown() {
        assert!(matches!(
            "tpu".parse::<DeviceChoice>(),
            Err(Error::Input(_))
        ));
        assert!(matches!("".parse::<DeviceChoice>(), Err(Error::Input(_))));
        assert_eq!(DeviceChoice::default(), DeviceChoice::Auto);
    }

    const V5_PARTS_CONFIG: &str = r#"{
        "symbols": "|~аб",
        "symbol_to_id": {"|": 0, "~": 1, "а": 2, "б": 3},
        "speakers": {"baya": 0},
        "sample_rate": 48000,
        "n_fft": 2400,
        "hop_length": 600,
        "win_length": 2400,
        "max_positions": 5000
    }"#;

    const V4_PARTS_CONFIG: &str = r#"{
        "symbols": "_~|аб+",
        "symbol_to_id": {"а": 0, "б": 1, "+": 2, "|": 3, "~": 4, "_": 5},
        "speakers": {"mykyta": 0},
        "sample_rate": 48000,
        "n_fft": 16,
        "hop_length": 4,
        "win_length": 16,
        "max_positions": 5000,
        "architecture": "v4_ua",
        "source_symbols": "_~|аб+",
        "transliteration": {"а": "а", "б": "б"}
    }"#;

    #[cfg(unix)]
    #[test]
    fn non_utf8_device_env_is_an_input_error() {
        use std::os::unix::ffi::OsStringExt;
        let value = OsString::from_vec(vec![b'c', b'p', b'u', 0xff]);
        let error = device_choice_from_env(Some(value))
            .expect_err("nicht-UTF-8 muss ein Fehler sein")
            .to_string();
        assert!(error.contains("SILERO_DEVICE"), "Fehler: {error}");
        assert!(matches!(
            device_choice_from_env(None),
            Ok(DeviceChoice::Auto)
        ));
    }

    #[test]
    fn parts_loaders_reject_the_other_architecture() {
        let error = Silero::load_v4_ua_from_parts(V5_PARTS_CONFIG, Vec::new())
            .expect_err("v4-Loader muss v5 ablehnen")
            .to_string();
        assert!(error.contains("v4_ua"), "Fehler: {error}");

        let error = Silero::load_uk_from_parts(V4_PARTS_CONFIG, Vec::new(), &[], &[], "")
            .expect_err("v5-Loader muss v4 ablehnen")
            .to_string();
        assert!(error.contains("v5_cis_base_nostress"), "Fehler: {error}");
    }

    #[test]
    fn mykyta_v2_parts_loader_rejects_the_other_architectures() {
        for config in [V4_PARTS_CONFIG, V5_PARTS_CONFIG] {
            let error = Silero::load_mykyta_v2_from_parts(config, Vec::new())
                .expect_err("mykyta_v2-Loader muss v4 und v5 ablehnen")
                .to_string();
            assert!(
                error.contains("load_mykyta_v2_from_parts"),
                "Fehler: {error}"
            );
        }
    }
}
