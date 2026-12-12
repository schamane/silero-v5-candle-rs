#!/usr/bin/env bash
# Akanye-Experiment E1: vier blinde Aufnahmen desselben Satzes.
# Prüft, ob unbetontes о in "носити"/"холодну" ukrainisch [o] oder russisch [ɐ]
# klingt. Die Zuordnung steht in exp1-map.tsv; vor dem Hören nicht öffnen.
set -euo pipefail

cd "$(dirname "$0")/.."

base=models/silero-v5-cis-base-nostress
v4=models/silero-v4-ua
out=listening/akanye
blind=$out/exp1
map=$out/exp1-map.tsv
bin=target/release/silero
tmp=target/akanye

text='Я любл+ю нос+ити хол+одну в+оду.'

[[ -d "$base" ]] || { echo "fehlt: $base" >&2; exit 1; }
[[ -d "$v4" ]]   || { echo "fehlt: $v4" >&2; exit 1; }

if [[ ! -x "$bin" ]]; then
    cargo build --release --bin silero
fi

if [[ ! -x "$bin" ]]; then
    echo "FEHLER: $bin fehlt" >&2
    exit 1
fi
command -v jq >/dev/null || { echo "FEHLER: jq fehlt" >&2; exit 1; }

# Saubere, wiederholbare Zielordner: keine alten WAVs im Blind-Ordner.
rm -rf "$tmp" "$blind"
mkdir -p "$blind" "$tmp/v4" "$tmp/base-noaccent"

# v4_ua: nur config.json + acoustic.safetensors, kein stress_dict.tsv.
ln -s "$(realpath "$v4/config.json")" "$tmp/v4/config.json"
ln -s "$(realpath "$v4/acoustic.safetensors")" "$tmp/v4/acoustic.safetensors"

# v5 base ohne Akzentor: .accentor aus der Config löschen, Fenster verlinken.
jq 'del(.accentor)' "$base/config.json" > "$tmp/base-noaccent/config.json"
ln -s "$(realpath "$base/acoustic.safetensors")" "$tmp/base-noaccent/acoustic.safetensors"
ln -s "$(realpath "$base/istft_window.safetensors")" "$tmp/base-noaccent/istft_window.safetensors"

synth() {
    local dest=$1
    local model=$2
    local voice=$3
    if ! "$bin" --device cpu --out "$dest" --model "$model" --voice "$voice" -- "$text"; then
        echo "FEHLER: $dest" >&2
        exit 1
    fi
}

# Feste, gemischte Zuordnung (Code -> Modell/Stimme), bei jedem Lauf gleich.
synth "$blind/E1-A.wav" "$tmp/base-noaccent" ukr_roman
synth "$blind/E1-B.wav" "$tmp/v4"            mykyta
synth "$blind/E1-C.wav" "$tmp/base-noaccent" ru_igor
synth "$blind/E1-D.wav" "$tmp/base-noaccent" ukr_igor

printf 'code\tmodel\tvoice\ttext\n' > "$map"
{
    printf 'E1-A\t%s\t%s\t%s\n' "$base" ukr_roman "$text"
    printf 'E1-B\t%s\t%s\t%s\n' "$v4"   mykyta    "$text"
    printf 'E1-C\t%s\t%s\t%s\n' "$base" ru_igor   "$text"
    printf 'E1-D\t%s\t%s\t%s\n' "$base" ukr_igor   "$text"
} >> "$map"

cat > "$out/README.txt" <<'EOF'
Akanye-Experiment E1 (blind)
============================

Vier Aufnahmen desselben Satzes:
  "Я любл+ю нос+ити хол+одну в+оду."
Das + steht vor dem betonten Vokal. Die Stimmen sind nicht beschriftet.

Aufgabe:
  Alle vier Dateien E1-A.wav bis E1-D.wav anhören. Für jede Aufnahme
  beurteilen, wie das unbetonte о in "нос+ити" und "хол+одну" klingt:
  ukrainisch [o] (klar, rund) oder russisch [ɐ] (reduziert, Richtung [a]).

  Danach erst die Zuordnung in exp1-map.tsv öffnen.
  exp1-map.tsv nicht vor dem Hören ansehen, sonst ist der Test blind wertlos.

Wiedergabe:
  open listening/akanye/exp1
  afplay listening/akanye/exp1/E1-A.wav

Erzeugen: listening/akanye-exp1.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 4 WAVs in $blind/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $blind"
