#!/usr/bin/env bash
# Akanye-Experiment E4: fünf blinde Aufnahmen desselben Satzes aus dem
# v5-CIS-ext-Paket, ohne v4_ua und ohne Akzentor.
# Prüft, ob eine v5-CIS-ext-Stimme die Vokalqualität von v4_ua mykyta erreicht.
# Die Zuordnung steht in exp4-map.tsv; vor dem Hören nicht öffnen.
set -euo pipefail

cd "$(dirname "$0")/.."

model=models/silero-v5-cis-ext
out=listening/akanye
blind=$out/exp4
map=$out/exp4-map.tsv
readme=$out/exp4-README.txt
bin=target/release/silero
tmp=target/akanye-exp4

text='Я любл+ю нос+ити хол+одну в+оду.'

[[ -d "$model" ]] || { echo "fehlt: $model" >&2; exit 1; }
[[ -f "$model/config.json" ]] || { echo "fehlt: $model/config.json" >&2; exit 1; }
[[ -f "$model/acoustic.safetensors" ]] || { echo "fehlt: $model/acoustic.safetensors" >&2; exit 1; }
[[ -f "$model/istft_window.safetensors" ]] || { echo "fehlt: $model/istft_window.safetensors" >&2; exit 1; }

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
mkdir -p "$blind" "$tmp/ext-noaccent"

# v5-CIS-ext ohne Akzentor: .accentor aus der Config löschen, modelldateien
# nur verlinken, damit das Modellverzeichnis unverändert bleibt.
jq 'del(.accentor)' "$model/config.json" > "$tmp/ext-noaccent/config.json"
ln -s "$(realpath "$model/acoustic.safetensors")" "$tmp/ext-noaccent/acoustic.safetensors"
ln -s "$(realpath "$model/istft_window.safetensors")" "$tmp/ext-noaccent/istft_window.safetensors"
ln -s "$(realpath "$model/ngrams.txt")" "$tmp/ext-noaccent/ngrams.txt"

synth() {
    local dest=$1
    local voice=$2
    if ! "$bin" --device cpu --out "$dest" --model "$tmp/ext-noaccent" --voice "$voice" -- "$text"; then
        echo "FEHLER: $dest" >&2
        exit 1
    fi
}

# Feste Zuordnung (Code -> Stimme), bei jedem Lauf gleich.
synth "$blind/E4-A.wav" ukr_kateryna
synth "$blind/E4-B.wav" ukr_lada
synth "$blind/E4-C.wav" ukr_mykyta
synth "$blind/E4-D.wav" ukr_oleksa
synth "$blind/E4-E.wav" ukr_tetiana

printf 'code\tmodel\tvoice\ttext\n' > "$map"
{
    printf 'E4-A\t%s\t%s\t%s\n' "$model" ukr_kateryna "$text"
    printf 'E4-B\t%s\t%s\t%s\n' "$model" ukr_lada     "$text"
    printf 'E4-C\t%s\t%s\t%s\n' "$model" ukr_mykyta   "$text"
    printf 'E4-D\t%s\t%s\t%s\n' "$model" ukr_oleksa   "$text"
    printf 'E4-E\t%s\t%s\t%s\n' "$model" ukr_tetiana  "$text"
} >> "$map"

cat > "$readme" <<'EOF'
Akanye-Experiment E4 (blind)
============================

Fünf Aufnahmen desselben Satzes:
  "Я любл+ю нос+ити хол+одну в+оду."
Das + steht vor dem betonten Vokal. Die Stimmen sind nicht beschriftet.
Alle Aufnahmen stammen aus demselben Modellpaket ohne Akzentor.

Aufgabe:
  Alle fünf Dateien E4-A.wav bis E4-E.wav anhören. Für jede Aufnahme
  beurteilen, wie das unbetonte о in "нос+ити" und "хол+одну" klingt:
  ukrainisch [o] (klar, rund) oder russisch [ɐ] (reduziert, Richtung [a]).

  Zusätzlich vergleichen: Erreicht eine dieser Stimmen die Vokalqualität
  von v4_ua mykyta aus E1 (E1-B.wav)?

  Danach erst die Zuordnung in exp4-map.tsv öffnen.
  exp4-map.tsv nicht vor dem Hören ansehen, sonst ist der Test blind wertlos.

Wiedergabe:
  open listening/akanye/exp4
  afplay listening/akanye/exp4/E4-A.wav

Erzeugen: listening/akanye-exp4.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 5 WAVs in $blind/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $blind"
