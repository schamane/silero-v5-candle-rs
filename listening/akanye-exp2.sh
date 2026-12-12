#!/usr/bin/env bash
# Akanye-Experiment E2: drei Stressmarken-Dichten auf v4_ua mykyta.
# Fragt, ob zusätzliche +-Marken die Vokalreduktion verhindern oder nur die
# Betonung verschieben. Die Zuordnung steht in exp2-map.tsv; vor dem Hören
# nicht öffnen.
set -euo pipefail

cd "$(dirname "$0")/.."

model=models/silero-v4-ua
out=listening/akanye
blind=$out/exp2
map=$out/exp2-map.tsv
readme=$out/exp2-README.txt
bin=target/release/silero
tmp=target/akanye-exp2

# (a) nur betonte Vokale, (b) jede Vokalgruppe, (c) keine Marken.
text_stressed='Я любл+ю нос+ити хол+одну в+оду.'
text_all='+Я л+юбл+ю н+ос+ит+и х+ол+одн+у в+од+у.'
text_none='Я люблю носити холодну воду.'

[[ -d "$model" ]] || { echo "fehlt: $model" >&2; exit 1; }
[[ -f "$model/config.json" ]] || { echo "fehlt: $model/config.json" >&2; exit 1; }
[[ -f "$model/acoustic.safetensors" ]] || { echo "fehlt: $model/acoustic.safetensors" >&2; exit 1; }

if [[ ! -x "$bin" ]]; then
    cargo build --release --bin silero
fi

if [[ ! -x "$bin" ]]; then
    echo "FEHLER: $bin fehlt" >&2
    exit 1
fi

# Saubere, wiederholbare Zielordner; v4 ohne optionales stress_dict.tsv.
rm -rf "$tmp" "$blind"
mkdir -p "$blind" "$tmp/v4"
ln -s "$(realpath "$model/config.json")" "$tmp/v4/config.json"
ln -s "$(realpath "$model/acoustic.safetensors")" "$tmp/v4/acoustic.safetensors"

synth() {
    local dest=$1
    local text=$2
    if ! "$bin" --device cpu --out "$dest" --model "$tmp/v4" --voice mykyta -- "$text"; then
        echo "FEHLER: $dest" >&2
        exit 1
    fi
}

synth "$blind/E2-A.wav" "$text_stressed"
synth "$blind/E2-B.wav" "$text_all"
synth "$blind/E2-C.wav" "$text_none"

printf 'code\tmodel\tvoice\tvariant\ttext\n' > "$map"
{
    printf 'E2-A\t%s\t%s\t%s\t%s\n' "$model" mykyta "stressed-only" "$text_stressed"
    printf 'E2-B\t%s\t%s\t%s\t%s\n' "$model" mykyta "every-vowel" "$text_all"
    printf 'E2-C\t%s\t%s\t%s\t%s\n' "$model" mykyta "no-marks" "$text_none"
} >> "$map"

cat > "$readme" <<'EOF'
Akanye-Experiment E2 (blind)
============================

Drei Aufnahmen derselben Stimme (v4_ua mykyta), derselbe Satz, aber
unterschiedliche Stressmarken-Dichte. Das + steht vor einem Vokal.

  Variante 1: nur die betonten Vokale sind markiert.
  Variante 2: jede Vokalgruppe ist markiert.
  Variante 3: keine Marken.

Aufgabe:
  Alle drei Dateien E2-A.wav, E2-B.wav, E2-C.wav anhören.
  Beurteilen:
  1. Klingt das unbetonte о in "нос+ити"/"хол+одну" ukrainisch [o] oder
     russisch [ɐ]? (1 = russisch, 5 = ukrainisch)
  2. Klingt die Aufnahme natürlich, oder sind die zusätzlichen Marken hörbar
     falsch (alle Silben gleich betont, roboterhaft)?
  3. Welche Variante klingt am besten?

  Danach erst die Zuordnung in exp2-map.tsv öffnen.

Wiedergabe:
  open listening/akanye/exp2
  afplay listening/akanye/exp2/E2-A.wav

Erzeugen: listening/akanye-exp2.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 3 WAVs in $blind/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $blind"
