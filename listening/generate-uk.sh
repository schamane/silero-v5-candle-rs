#!/usr/bin/env bash
# Ukrainian listening test: base vs ext voices, Russian-voice control,
# automatic vs explicit stress, a no-accentor A/B and the v4_ua package.
# The WAVs land in listening/uk/ (gitignored); no browser is involved.
set -euo pipefail

cd "$(dirname "$0")/.."

base=models/silero-v5-cis-base-nostress
ext=models/silero-v5-cis-ext
v4=models/silero-v4-ua
out=listening/uk
bin=target/release/silero

for dir in "$base" "$ext"; do
    if [[ ! -d "$dir" ]]; then
        echo "fehlt: $dir (scripts/export_silero_cis*.py)" >&2
        exit 1
    fi
done

if [[ ! -x "$bin" ]]; then
    cargo build --release --bin silero
fi

mkdir -p "$out/voices" "$out/stress" "$out/control" "$out/v4"

# Short, unambiguous stress pairs. The manual lines are test material, not a
# general stress dictionary: + stands before the vowel that should be stressed.
s1_plain='Я люблю носити воду.'
s1_stress='Я любл+ю нос+ити в+оду.'
s2_plain="Його ім'я знають далеко за межами країни."
s2_stress="Йог+о ім'+я зн+ають дал+еко за м+ежами країн+и."
# Segment test: Ukrainian ї, ґ and і survive text preparation.
s3_plain='Їжак живе під ґанком.'

synth() {
    local dest=$1
    local model=$2
    local voice=$3
    local text=$4
    if ! "$bin" --device cpu --out "$dest" --model "$model" --voice "$voice" -- "$text"; then
        echo "FEHLER: $dest" >&2
        exit 1
    fi
}

# Voice comparison: same sentence, accentor active.
for voice in ukr_igor ukr_roman; do
    synth "$out/voices/base-$voice.wav" "$base" "$voice" "$s3_plain"
done
synth "$out/voices/base-ru_igor-control.wav" "$base" ru_igor "$s3_plain"
for voice in ukr_kateryna ukr_lada ukr_mykyta ukr_oleksa ukr_tetiana; do
    synth "$out/voices/ext-$voice.wav" "$ext" "$voice" "$s3_plain"
done

# Automatic accentor vs explicit + marks, base and ext.
for pair in "base:$base:ukr_igor" "ext:$ext:ukr_mykyta"; do
    name=${pair%%:*}
    rest=${pair#*:}
    model=${rest%%:*}
    voice=${rest##*:}
    synth "$out/stress/$name-$voice-s1-auto.wav" "$model" "$voice" "$s1_plain"
    synth "$out/stress/$name-$voice-s1-manual.wav" "$model" "$voice" "$s1_stress"
    synth "$out/stress/$name-$voice-s2-auto.wav" "$model" "$voice" "$s2_plain"
    synth "$out/stress/$name-$voice-s2-manual.wav" "$model" "$voice" "$s2_stress"
done

# Russian-voice control: same package, but the accentor is deliberately skipped
# because the voice prefix is not ukr.
synth "$out/control/base-ru_igor-s1.wav" "$base" ru_igor "$s1_plain"
synth "$out/control/base-ru_igor-s2.wav" "$base" ru_igor "$s2_plain"

# Dedicated v4_ua package. Without stress_dict.tsv it has no automatic stress;
# the manual line carries explicit + marks, the plain line relies on the model.
# Load through a temporary directory without the optional stress_dict.tsv so
# the render does not depend on whether that local dictionary was generated.
if [[ -d "$v4" && -f "$v4/config.json" && -f "$v4/acoustic.safetensors" ]]; then
    v4_plain=target/uk-listen/v4-no-dict
    rm -rf "$v4_plain"
    mkdir -p "$v4_plain"
    ln -s "$(realpath "$v4/config.json")" "$v4_plain/config.json"
    ln -s "$(realpath "$v4/acoustic.safetensors")" "$v4_plain/acoustic.safetensors"
    synth "$out/v4/v4-mykyta-s1-manual.wav" "$v4_plain" mykyta "$s1_stress"
    synth "$out/v4/v4-mykyta-s1-implicit.wav" "$v4_plain" mykyta "$s1_plain"
    synth "$out/v4/v4-mykyta-s3.wav" "$v4_plain" mykyta "$s3_plain"
else
    echo "SKIP: $v4 fehlt (scripts/export_silero_v4_ua.py)" >&2
fi

# Clean A/B: remove the accentor from a temp config and keep only explicit +.
# This isolates the accentor from the voice/model.
if command -v jq >/dev/null && command -v realpath >/dev/null; then
    prepare_noaccent() {
        local src=$1
        local dst=$2
        mkdir -p "$dst"
        jq 'del(.accentor)' "$src/config.json" > "$dst/config.json"
        ln -sf "$(realpath "$src/acoustic.safetensors")" "$dst/acoustic.safetensors"
        ln -sf "$(realpath "$src/istft_window.safetensors")" "$dst/istft_window.safetensors"
    }

    prepare_noaccent "$base" target/uk-listen/noaccent-base
    prepare_noaccent "$ext" target/uk-listen/noaccent-ext
    synth "$out/stress/base-ukr_igor-s1-manual-noaccent.wav" \
        target/uk-listen/noaccent-base ukr_igor "$s1_stress"
    synth "$out/stress/base-ukr_igor-s2-manual-noaccent.wav" \
        target/uk-listen/noaccent-base ukr_igor "$s2_stress"
    synth "$out/stress/ext-ukr_mykyta-s1-manual-noaccent.wav" \
        target/uk-listen/noaccent-ext ukr_mykyta "$s1_stress"
    synth "$out/stress/ext-ukr_mykyta-s2-manual-noaccent.wav" \
        target/uk-listen/noaccent-ext ukr_mykyta "$s2_stress"
else
    echo "SKIP: jq/realpath fehlen; no-accentor-Varianten übersprungen." >&2
fi

cat > "$out/README.txt" <<'EOF'
Ukrainian listening test
=======================

All files are 48 kHz, mono, 16-bit WAV. Listen with Quick Look/Finder or:
  open listening/uk
  afplay listening/uk/stress/base-ukr_igor-s1-auto.wav

voices/
  Same sentence ("Їжак живе під ґанком.") with automatic stress.
  base-ukr_igor, base-ukr_roman, ext voices, and base-ru_igor-control.
  The ru_* file is a Russian speaker and has no accentor marks: if it matches
  what you heard in the browser, the player is passing a Russian voice.

stress/
  s1 = "Я люблю носити воду." (stress: люблю, носити, воду)
  s2 = "Його ім'я знають далеко за межами країни."
  auto            = the Ukrainian accentor chooses the stress.
  manual          = explicit + marks; the accentor still runs for unmarked words.
  manual-noaccent = accentor removed; only the explicit + marks remain.
  Compare auto vs manual-noaccent first. If manual-noaccent sounds more
  Ukrainian, the accentor is the main quality problem.

control/
  base-ru_igor-s1/s2: same Ukrainian text with a Russian voice, no accentor.

v4/
  Dedicated v4_ua package (models/silero-v4-ua, voice mykyta), loaded from a
  temporary directory without the optional stress_dict.tsv.
  s1-manual uses explicit + marks; s1-implicit has none, so the package must
  choose the stress itself. s3 is the segment test. Missing package = SKIP.

The manual lines are test material, not a complete stress dictionary. Judge by
ear; a native speaker's correction of the manual marks is welcome.
EOF

count=$(find "$out" -name '*.wav' -type f | wc -l | tr -d ' ')
echo "Fertig: $count WAVs in $out/"
echo "Öffnen:  open $out"
echo "Beispiel: afplay $out/stress/base-ukr_igor-s1-manual-noaccent.wav"
