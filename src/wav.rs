//! WAV-Ausgabe: 16 Bit PCM, mono.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Result;
use crate::error::io_at;

/// Größe von `WAVEfmt `-Block und `data`-Kopf ohne `RIFF`-Kopf, die zu `data_len` addiert wird.
const RIFF_OVERHEAD: u32 = 36;

/// Unterscheidet gleichzeitig laufende Temp-Dateien im selben Prozess.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Schreibziel: reguläre Dateien werden atomar ersetzt, alles andere direkt.
enum OutputTarget {
    /// Sonderdatei, FIFO, Verzeichnis oder nicht auflösbarer Symlink.
    Direct,
    /// Reguläre Datei oder noch nicht vorhandener Pfad; `permissions` erhält
    /// die Rechte einer vorhandenen Zieldatei.
    Atomic {
        target: PathBuf,
        permissions: Option<fs::Permissions>,
    },
}

/// Schreibt `samples` (Gleitkomma in `-1.0..=1.0`, außerhalb wird begrenzt) als
/// 16-Bit-PCM-WAV nach `path`; fehlende Elternverzeichnisse werden angelegt.
///
/// Eine vorhandene reguläre Datei ersetzt die Funktion atomar über eine
/// temporäre Datei im Zielverzeichnis und erhält deren Dateirechte. Symlinks
/// bleiben als Link bestehen und werden wie nicht-reguläre Ziele (`/dev/null`,
/// `/dev/stdout`, FIFOs) direkt beschrieben, damit sie nicht durch eine
/// umbenannte reguläre Datei ersetzt werden.
///
/// # Errors
///
/// Gibt [`Error::Io`](crate::Error::Io) mit dem Pfad zurück, wenn das Schreiben scheitert
/// oder das Audio für den 32-Bit-Größenzähler eines WAV-Containers zu groß ist.
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).map_err(io_at(parent))?;
    }
    let too_large = || io::Error::other("audio zu groß für eine WAV-Datei");
    let sizes = samples
        .len()
        .checked_mul(2)
        .and_then(|bytes| u32::try_from(bytes).ok())
        .and_then(|data_len| Some((data_len, data_len.checked_add(RIFF_OVERHEAD)?)))
        .zip(sample_rate.checked_mul(2));
    let ((data_len, riff_len), byte_rate) = sizes.ok_or_else(too_large).map_err(io_at(path))?;
    let target = output_target(path).map_err(io_at(path))?;
    let result = match target {
        OutputTarget::Direct => {
            write_direct(path, samples, sample_rate, (data_len, riff_len), byte_rate)
        }
        OutputTarget::Atomic {
            target,
            permissions,
        } => write_atomic(
            &target,
            permissions,
            samples,
            sample_rate,
            (data_len, riff_len),
            byte_rate,
        ),
    };
    result.map_err(io_at(path))
}

/// Entscheidet zwischen atomarem Ersetzen und direktem Schreiben.
fn output_target(path: &Path) -> io::Result<OutputTarget> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            // Symlinks (auch `/dev/stdout`) werden direkt beschrieben: das
            // erhält den Link und trifft das ursprüngliche Ziel statt einer
            // umbenannten neuen Datei.
            if let Ok(target_meta) = fs::metadata(path)
                && target_meta.file_type().is_file()
            {
                ensure_writable(path, &target_meta)?;
            }
            Ok(OutputTarget::Direct)
        }
        Ok(meta) if meta.file_type().is_file() => {
            ensure_writable(path, &meta)?;
            if has_multiple_links(&meta) {
                return Ok(OutputTarget::Direct);
            }
            Ok(OutputTarget::Atomic {
                target: path.to_path_buf(),
                permissions: Some(meta.permissions()),
            })
        }
        Ok(_) => Ok(OutputTarget::Direct),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(OutputTarget::Atomic {
            target: path.to_path_buf(),
            permissions: None,
        }),
        Err(error) => Err(error),
    }
}

#[cfg(unix)]
fn has_multiple_links(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() > 1
}

#[cfg(not(unix))]
fn has_multiple_links(_meta: &fs::Metadata) -> bool {
    false
}

/// Öffnet eine vorhandene reguläre Zieldatei schreibend, damit eine
/// schreibgeschützte Datei nicht per Umbenennen überschrieben wird.
fn ensure_writable(path: &Path, meta: &fs::Metadata) -> io::Result<()> {
    if meta.permissions().readonly() {
        return Err(io::Error::new(
            ErrorKind::PermissionDenied,
            "Zieldatei ist schreibgeschützt",
        ));
    }
    OpenOptions::new().write(true).open(path).map(|_| ())
}

fn write_direct(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
    sizes: (u32, u32),
    byte_rate: u32,
) -> io::Result<()> {
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    let mut writer = BufWriter::new(file);
    write_pcm16(&mut writer, samples, sample_rate, sizes, byte_rate)?;
    writer.flush()
}

fn write_atomic(
    target: &Path,
    permissions: Option<fs::Permissions>,
    samples: &[f32],
    sample_rate: u32,
    sizes: (u32, u32),
    byte_rate: u32,
) -> io::Result<()> {
    let (temp_path, file) = match create_temp_file(target) {
        Ok(created) => created,
        // In einem schreibgeschützten Verzeichnis oder auf einem schreibgeschützten
        // Dateisystem lässt sich keine Temp-Datei anlegen; eine vorhandene
        // beschreibbare Zieldatei wird direkt ersetzt. Andere Fehler werden
        // zurückgegeben, damit die bestehende Datei nicht verkürzt wird.
        Err(error) if temp_failure_allows_direct(error.kind()) => {
            return write_direct(target, samples, sample_rate, sizes, byte_rate);
        }
        Err(error) => return Err(error),
    };
    let result = (|| {
        if let Some(permissions) = permissions {
            fs::set_permissions(&temp_path, permissions)?;
        }
        let mut writer = BufWriter::new(file);
        write_pcm16(&mut writer, samples, sample_rate, sizes, byte_rate)?;
        writer.flush()
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    if let Err(error) = fs::rename(&temp_path, target) {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    Ok(())
}

/// Nur diese beiden Fehler beim Anlegen der Temp-Datei rechtfertigen den
/// direkten Schreibpfad; alle anderen werden an den Aufrufer gegeben.
fn temp_failure_allows_direct(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
    )
}

/// Legt eine neue, eindeutig benannte Temp-Datei im Verzeichnis der Zieldatei an.
fn create_temp_file(path: &Path) -> io::Result<(PathBuf, File)> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if path.file_name().is_none() {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "Ausgabepfad ohne Dateinamen",
        ));
    }
    for _ in 0..100 {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        // Kurzer Name: der Zielname darf bereits nahe an `NAME_MAX` liegen.
        let temp_name = OsString::from(format!(".silero-{}-{counter}.tmp", std::process::id()));
        let candidate = parent.join(temp_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        ErrorKind::AlreadyExists,
        "kein freier temporärer Dateiname",
    ))
}

fn write_pcm16(
    writer: &mut impl Write,
    samples: &[f32],
    sample_rate: u32,
    (data_len, riff_len): (u32, u32),
    byte_rate: u32,
) -> io::Result<()> {
    writer.write_all(b"RIFF")?;
    writer.write_all(&riff_len.to_le_bytes())?;
    writer.write_all(b"WAVEfmt ")?;
    writer.write_all(&16u32.to_le_bytes())?;
    writer.write_all(&1u16.to_le_bytes())?; // PCM
    writer.write_all(&1u16.to_le_bytes())?; // mono
    writer.write_all(&sample_rate.to_le_bytes())?;
    writer.write_all(&byte_rate.to_le_bytes())?;
    writer.write_all(&2u16.to_le_bytes())?; // Block-Align
    writer.write_all(&16u16.to_le_bytes())?; // Bits je Sample
    writer.write_all(b"data")?;
    writer.write_all(&data_len.to_le_bytes())?;
    const SAMPLES_PER_BLOCK: usize = 1024;
    let mut block = [0u8; SAMPLES_PER_BLOCK * 2];
    for samples_chunk in samples.chunks(SAMPLES_PER_BLOCK) {
        let mut end = 0;
        for sample in samples_chunk {
            let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            block[end..end + 2].copy_from_slice(&value.to_le_bytes());
            end += 2;
        }
        writer.write_all(&block[..end])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "silero-wav-{label}-{}-{counter}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("Testverzeichnis anlegen");
        dir
    }

    #[test]
    fn only_permission_errors_fall_back_to_direct_temp_write() {
        assert!(temp_failure_allows_direct(ErrorKind::PermissionDenied));
        assert!(temp_failure_allows_direct(ErrorKind::ReadOnlyFilesystem));
        assert!(!temp_failure_allows_direct(ErrorKind::AlreadyExists));
        assert!(!temp_failure_allows_direct(ErrorKind::NotFound));
        assert!(!temp_failure_allows_direct(ErrorKind::Other));
    }

    #[test]
    fn writes_and_replaces_without_leaving_temp_files() {
        let dir = temp_dir("ok");
        let path = dir.join("out.wav");
        fs::write(&path, b"alter inhalt").expect("alte Datei anlegen");
        write_wav(&path, &[0.0, 0.5, -0.5], 48_000).expect("WAV schreiben");
        let bytes = fs::read(&path).expect("WAV lesen");
        assert_eq!(&bytes[..4], b"RIFF", "RIFF-Kopf");
        assert_eq!(bytes.len(), 44 + 6, "WAV-Länge");
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("Verzeichnis lesen")
            .map(|entry| entry.expect("Eintrag").file_name())
            .collect();
        assert_eq!(entries, vec![OsString::from("out.wav")], "keine Temp-Datei");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[test]
    fn directory_target_fails_without_leaving_temp_files() {
        let dir = temp_dir("fail");
        let path = dir.join("out.wav");
        fs::create_dir(&path).expect("Zielverzeichnis anlegen");
        let error =
            write_wav(&path, &[0.0], 48_000).expect_err("Verzeichnis als Ziel muss scheitern");
        assert!(error.to_string().contains("out.wav"), "Fehler: {error}");
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("Verzeichnis lesen")
            .map(|entry| entry.expect("Eintrag").file_name())
            .collect();
        assert_eq!(
            entries,
            vec![OsString::from("out.wav")],
            "keine Temp-Datei darf zurückbleiben"
        );
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn writes_directly_to_non_regular_files() {
        use std::os::unix::fs::FileTypeExt;
        let path = Path::new("/dev/null");
        let before = fs::symlink_metadata(path).expect("/dev/null ist vorhanden");
        write_wav(path, &[0.0, 0.5], 48_000).expect("Schreiben nach /dev/null");
        let after = fs::symlink_metadata(path).expect("/dev/null bleibt vorhanden");
        assert!(
            after.file_type().is_char_device(),
            "/dev/null muss ein Zeichengerät bleiben"
        );
        assert_eq!(
            before.file_type().is_char_device(),
            after.file_type().is_char_device()
        );
    }

    #[cfg(unix)]
    #[test]
    fn writes_directly_to_fifo_without_blocking() {
        use std::io::Read;
        use std::os::unix::fs::FileTypeExt;
        let dir = temp_dir("fifo");
        let path = dir.join("out.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&path)
            .status()
            .expect("mkfifo startet");
        assert!(status.success(), "mkfifo muss den FIFO anlegen");
        let reader_path = path.clone();
        let reader = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            fs::File::open(&reader_path)?.read_to_end(&mut bytes)?;
            Ok::<_, io::Error>(bytes)
        });
        write_wav(&path, &[0.0, 0.5], 48_000).expect("in FIFO schreiben");
        let bytes = reader.join().expect("Reader-Thread").expect("FIFO lesen");
        assert_eq!(&bytes[..4], b"RIFF", "WAV-Kopf im FIFO");
        assert!(
            fs::symlink_metadata(&path)
                .expect("FIFO-Metadaten")
                .file_type()
                .is_fifo(),
            "FIFO muss ein FIFO bleiben"
        );
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn symlink_target_is_preserved_and_updated() {
        use std::os::unix::fs::symlink;
        let dir = temp_dir("symlink");
        let real = dir.join("real.wav");
        let link = dir.join("link.wav");
        fs::write(&real, b"alt").expect("alte Datei anlegen");
        symlink(&real, &link).expect("Symlink anlegen");
        write_wav(&link, &[0.0, 0.5], 48_000).expect("über Symlink schreiben");
        assert!(
            fs::symlink_metadata(&link)
                .expect("Symlink-Metadaten")
                .file_type()
                .is_symlink(),
            "Symlink darf nicht ersetzt werden"
        );
        assert_eq!(fs::read_link(&link).expect("Linkziel"), real, "Linkziel");
        let bytes = fs::read(&real).expect("Ziel lesen");
        assert_eq!(&bytes[..4], b"RIFF", "WAV im Linkziel");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn existing_permissions_are_preserved() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("mode");
        let path = dir.join("out.wav");
        fs::write(&path, b"alt").expect("alte Datei anlegen");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).expect("Modus setzen");
        write_wav(&path, &[0.0], 48_000).expect("WAV schreiben");
        let mode = fs::metadata(&path).expect("Metadaten").permissions().mode() & 0o777;
        assert_eq!(mode, 0o640, "Dateirechte bleiben erhalten");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn writable_target_in_read_only_dir_is_replaced_directly() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("ro-dir");
        let path = dir.join("out.wav");
        fs::write(&path, b"alt").expect("alte Datei anlegen");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555))
            .expect("Verzeichnis schreibgeschützt setzen");
        let result = write_wav(&path, &[0.0, 0.5], 48_000);
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755))
            .expect("Verzeichnisrechte zurücksetzen");
        result.expect("beschreibbare Datei im schreibgeschützten Verzeichnis muss ersetzt werden");
        let bytes = fs::read(&path).expect("Zieldatei lesen");
        assert_eq!(&bytes[..4], b"RIFF", "WAV im Ziel");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn long_target_name_uses_short_temp_name() {
        let dir = temp_dir("long-name");
        let path = dir.join(format!("{}.wav", "a".repeat(250)));
        write_wav(&path, &[0.0, 0.5], 48_000).expect("langer Dateiname");
        let bytes = fs::read(&path).expect("Zieldatei lesen");
        assert_eq!(&bytes[..4], b"RIFF", "WAV im Ziel");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn hard_links_keep_sharing_the_written_file() {
        use std::os::unix::fs::MetadataExt;
        let dir = temp_dir("hardlink");
        let path = dir.join("out.wav");
        let link = dir.join("link.wav");
        fs::write(&path, b"alt").expect("alte Datei anlegen");
        fs::hard_link(&path, &link).expect("Hardlink anlegen");
        write_wav(&path, &[0.0, 0.5], 48_000).expect("WAV schreiben");
        let bytes = fs::read(&path).expect("Zieldatei lesen");
        assert_eq!(&bytes[..4], b"RIFF", "WAV im Ziel");
        assert_eq!(
            fs::read(&link).expect("Link lesen"),
            bytes,
            "Hardlink zeigt denselben Inhalt"
        );
        assert_eq!(
            fs::metadata(&path).expect("Metadaten").ino(),
            fs::metadata(&link).expect("Link-Metadaten").ino(),
            "Hardlink bleibt auf demselben Inode"
        );
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }

    #[cfg(unix)]
    #[test]
    fn read_only_target_is_not_overwritten() {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("readonly");
        let path = dir.join("out.wav");
        fs::write(&path, b"alt").expect("alte Datei anlegen");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).expect("Modus setzen");
        let error = write_wav(&path, &[0.0], 48_000).expect_err("schreibgeschützt muss scheitern");
        assert!(error.to_string().contains("out.wav"), "Fehler: {error}");
        assert_eq!(fs::read(&path).expect("alte Datei lesen"), b"alt");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).expect("Modus zurücksetzen");
        fs::remove_dir_all(&dir).expect("Testverzeichnis entfernen");
    }
}
