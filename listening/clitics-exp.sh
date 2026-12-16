#!/usr/bin/env bash
# Blinder Hörvergleich für ukrainische Klitika: Standard (Klitika markiert)
# gegen --skip-clitics (Klitika unmarkiert), Modell mykyta_v2 mit Wörterbuch.
# Die WAVs landen in listening/uk/clitics/ (gitignored); die Zuordnung steht
# in listening/uk/clitics-map.tsv und wird erst nach dem Hören geöffnet.
set -euo pipefail

cd "$(dirname "$0")/.."

model=models/mykyta-v2
dict=$model/stress_dict.tsv
out=listening/uk/clitics
map=listening/uk/clitics-map.tsv
bin=target/release/silero

if [[ ! -f "$model/config.json" || ! -f "$model/acoustic.safetensors" ]]; then
    echo "fehlt: $model (scripts/export_mykyta_v2.py)" >&2
    exit 1
fi
if [[ ! -f "$dict" ]]; then
    echo "fehlt: $dict (scripts/export_stress_dict.py --lang uk ...)" >&2
    exit 1
fi

if [[ ! -x "$bin" ]]; then
    cargo build --release --bin silero
fi

rm -rf "$out"
mkdir -p "$out"

synth() {
    local dest=$1
    local mode=$2
    local text=$3
    if [[ "$mode" == "skip_clitics" ]]; then
        "$bin" --device cpu --out "$dest" --model "$model" --voice mykyta --skip-clitics -- "$text" || {
            echo "FEHLER: $dest" >&2
            exit 1
        }
    else
        "$bin" --device cpu --out "$dest" --model "$model" --voice mykyta -- "$text" || {
            echo "FEHLER: $dest" >&2
            exit 1
        }
    fi
}

texts=(
    'Вона сказала, що ми вже вдома.'
    'Коли вони приїдуть, ми підемо до парку.'
    'Після обіду через двір ми вирушили додому.'
    'Перед виходом вона нагадала йому про ключі.'
)

# Feste, gemischte Zuordnung A/B: gerade Fälle kippen die Reihenfolge.
printf 'code\tmode\ttext\n' > "$map"
for i in "${!texts[@]}"; do
    n=$((i + 1))
    text=${texts[$i]}
    if (( n % 2 == 1 )); then
        a=default
        b=skip_clitics
    else
        a=skip_clitics
        b=default
    fi
    synth "$out/C${n}-A.wav" "$a" "$text"
    synth "$out/C${n}-B.wav" "$b" "$text"
    printf 'C%d-A\t%s\t%s\n' "$n" "$a" "$text" >> "$map"
    printf 'C%d-B\t%s\t%s\n' "$n" "$b" "$text" >> "$map"
done

cat > "$out/README.txt" <<'EOF'
Ukrainian clitic listening test (blind)
=======================================

Vier Sätze, jeweils zwei Aufnahmen A/B mit mykyta_v2 + stress_dict.tsv:
  default       = das Wörterbuch setzt + auch auf Klitika/Funktionswörter
  skip_clitics  = --skip-clitics lässt die Klitikliste unmarkiert

Aufgabe:
  C1 bis C4 anhören: Welche Variante klingt natürlicher (Prosodie, Rhythmus,
  unnötige Betonungen auf "вона", "що", "ми", "не", "для", ...)?
  Erst danach die Zuordnung in ../clitics-map.tsv öffnen.

Wiedergabe:
  open listening/uk/clitics
  afplay listening/uk/clitics/C1-A.wav

Erzeugen: listening/clitics-exp.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 8 WAVs in $out/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $out"
