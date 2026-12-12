#!/usr/bin/env bash
# Akanye-Folgeexperiment E5: Timbre/Sprachqualität, nicht Vokalreduktion.
# Sechs Aufnahmen desselben kurzen Satzes: v4_ua, mykyta_v2-Referenz und vier
# v5-CIS-ext-Stimmen. Die Zuordnung steht in exp5-map.tsv; vor dem Hören nicht
# öffnen.
set -euo pipefail

cd "$(dirname "$0")/.."

v4=models/silero-v4-ua
ext=models/silero-v5-cis-ext
out=listening/akanye
blind=$out/exp5
map=$out/exp5-map.tsv
readme=$out/exp5-README.txt
bin=target/release/silero
tmp=target/akanye-exp5
text='Я любл+ю нос+ити в+оду.'
v2=listening/uk/dedicated/mykyta_v2-manual.wav

[[ -d "$v4" ]] || { echo "fehlt: $v4" >&2; exit 1; }
[[ -d "$ext" ]] || { echo "fehlt: $ext" >&2; exit 1; }
[[ -f "$v2" ]] || { echo "fehlt: $v2" >&2; exit 1; }
[[ -f "$v4/config.json" && -f "$v4/acoustic.safetensors" ]] || { echo "fehlt: v4-Modelldateien" >&2; exit 1; }
[[ -f "$ext/config.json" && -f "$ext/acoustic.safetensors" && -f "$ext/istft_window.safetensors" ]] || { echo "fehlt: ext-Modelldateien" >&2; exit 1; }

if [[ ! -x "$bin" ]]; then
    cargo build --release --bin silero
fi

if [[ ! -x "$bin" ]]; then
    echo "FEHLER: $bin fehlt" >&2
    exit 1
fi
command -v jq >/dev/null || { echo "FEHLER: jq fehlt" >&2; exit 1; }

# Saubere, wiederholbare Zielordner.
rm -rf "$tmp" "$blind"
mkdir -p "$blind" "$tmp/v4" "$tmp/ext-noaccent"

# v4 ohne optionales stress_dict.tsv.
ln -s "$(realpath "$v4/config.json")" "$tmp/v4/config.json"
ln -s "$(realpath "$v4/acoustic.safetensors")" "$tmp/v4/acoustic.safetensors"

# v5-ext ohne Akzentor.
jq 'del(.accentor)' "$ext/config.json" > "$tmp/ext-noaccent/config.json"
ln -s "$(realpath "$ext/acoustic.safetensors")" "$tmp/ext-noaccent/acoustic.safetensors"
ln -s "$(realpath "$ext/istft_window.safetensors")" "$tmp/ext-noaccent/istft_window.safetensors"
ln -s "$(realpath "$ext/ngrams.txt")" "$tmp/ext-noaccent/ngrams.txt"

synth() {
    local dest=$1
    local model=$2
    local voice=$3
    if ! "$bin" --device cpu --out "$dest" --model "$model" --voice "$voice" -- "$text"; then
        echo "FEHLER: $dest" >&2
        exit 1
    fi
}

synth "$blind/E5-A.wav" "$tmp/v4" mykyta
# Python/Torch-Referenz, unverändert kopiert.
cp "$v2" "$blind/E5-B.wav"
synth "$blind/E5-C.wav" "$tmp/ext-noaccent" ukr_lada
synth "$blind/E5-D.wav" "$tmp/ext-noaccent" ukr_mykyta
synth "$blind/E5-E.wav" "$tmp/ext-noaccent" ukr_oleksa
synth "$blind/E5-F.wav" "$tmp/ext-noaccent" ukr_tetiana

printf 'code\tmodel\tvoice\ttext\tnote\n' > "$map"
{
    printf 'E5-A\t%s\t%s\t%s\tRust v4_ua\n' "$v4" mykyta "$text"
    printf 'E5-B\t%s\t%s\t%s\tPython/Torch mykyta_v2-Referenz\n' "listening/uk/dedicated" mykyta_v2 "$text"
    printf 'E5-C\t%s\t%s\t%s\text ohne Akzentor\n' "$ext" ukr_lada "$text"
    printf 'E5-D\t%s\t%s\t%s\text ohne Akzentor\n' "$ext" ukr_mykyta "$text"
    printf 'E5-E\t%s\t%s\t%s\text ohne Akzentor\n' "$ext" ukr_oleksa "$text"
    printf 'E5-F\t%s\t%s\t%s\text ohne Akzentor\n' "$ext" ukr_tetiana "$text"
} >> "$map"

cat > "$readme" <<'EOF'
Akanye-Folgeexperiment E5 (blind)
=================================

Sechs Aufnahmen desselben kurzen Satzes:
  "Я любл+ю нос+ити в+оду."
Eine Datei ist die Python/Torch-Referenz von mykyta_v2; die anderen sind
Rust-Renders (v4_ua bzw. v5-ext). Es geht diesmal NICHT um Akanye, sondern um
Timbre und allgemeine Sprachqualität.

Aufgabe:
  Alle sechs Dateien E5-A.wav bis E5-F.wav anhören.
  Für jede Datei bewerten:
  1. Timbre/Sprachqualität (1 = dumpf/künstlich/wie niedrige Bitrate,
     5 = klar und natürlich).
  2. Natürlichkeit der Stimme (1 = unnatürlich, 5 = natürlich).
  3. Gesamteindruck (1–5).
  Zusätzlich: Welche klingt am besten? Welche klingt am schlechtesten?
  Klingt eine Datei wie die Python-Referenz, oder gibt es einen hörbaren
  Unterschied?

  Danach erst die Zuordnung in exp5-map.tsv öffnen.

Wiedergabe:
  open listening/akanye/exp5
  afplay listening/akanye/exp5/E5-A.wav

Erzeugen: listening/akanye-exp5.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 6 WAVs in $blind/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $blind"
