#!/usr/bin/env bash
# Akanye-Experiment E3: Position des unbetonten о auf v4_ua mykyta.
# Vier Wörter mit о vor, auf und nach der Betonung; nur die betonten Vokale
# sind markiert. Die Zuordnung steht in exp3-map.tsv; vor dem Hören nicht öffnen.
set -euo pipefail

cd "$(dirname "$0")/.."

model=models/silero-v4-ua
out=listening/akanye
blind=$out/exp3
map=$out/exp3-map.tsv
readme=$out/exp3-README.txt
bin=target/release/silero
tmp=target/akanye-exp3

# Zielwort je Datei; das + markiert die Betonung.
text_pre='Нос+ити.'       # о vor der Betonung
text_post='Х+олодно.'     # erstes о betont, zweites о nach der Betonung
text_stressed='В+оду.'    # erstes о betont
text_final='Молок+о.'     # letztes о betont, davor zwei о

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

synth "$blind/E3-A.wav" "$text_pre"
synth "$blind/E3-B.wav" "$text_post"
synth "$blind/E3-C.wav" "$text_stressed"
synth "$blind/E3-D.wav" "$text_final"

printf 'code\tmodel\tvoice\tposition\tword\ttext\n' > "$map"
{
    printf 'E3-A\t%s\t%s\t%s\t%s\t%s\n' "$model" mykyta "pretonic" "нос+ити" "$text_pre"
    printf 'E3-B\t%s\t%s\t%s\t%s\t%s\n' "$model" mykyta "posttonic" "х+олодно" "$text_post"
    printf 'E3-C\t%s\t%s\t%s\t%s\t%s\n' "$model" mykyta "stressed" "в+оду" "$text_stressed"
    printf 'E3-D\t%s\t%s\t%s\t%s\t%s\n' "$model" mykyta "pretonic+stressed-final" "молок+о" "$text_final"
} >> "$map"

cat > "$readme" <<'EOF'
Akanye-Experiment E3 (blind)
============================

Vier Wörter derselben Stimme (v4_ua mykyta), nur die betonten Vokale sind
markiert. Jede Datei enthält genau eines dieser Wörter:

  нос+ити    (Ziel: das о vor der Betonung)
  х+олодно   (Ziel: das zweite о nach der Betonung)
  в+оду      (Ziel: das erste, betonte о)
  молок+о    (Ziel: das letzte, betonte о; davor zwei unbetonte о)

Aufgabe:
  Alle vier Dateien E3-A.wav bis E3-D.wav anhören. Für jede Datei das
  gehörte Wort notieren und das jeweilige Ziel-о bewerten:
  1 = russisch reduziert [ɐ]/[a], 5 = ukrainisch [o]/[ɔ].
  Zusätzlich: Klingt ein unbetontes о vor der Betonung anders als eines
  danach? Ist das betonte о klar?

  Danach erst die Zuordnung in exp3-map.tsv öffnen.

Wiedergabe:
  open listening/akanye/exp3
  afplay listening/akanye/exp3/E3-A.wav

Erzeugen: listening/akanye-exp3.sh (erneut ausführbar).
Format: 48 kHz, mono, 16 Bit WAV.
EOF

echo "Fertig: 4 WAVs in $blind/"
echo "Karte:   $map (erst nach dem Hören öffnen)"
echo "Hören:   open $blind"
