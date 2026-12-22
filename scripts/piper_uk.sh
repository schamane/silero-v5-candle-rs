#!/usr/bin/env bash
# Renders Ukrainian text with the native Piper voice (uk_UA-tetiana-high).
# The voice is an external ONNX model; this script only converts the repo's
# `+` stress syntax, runs Piper and resamples the result.
set -euo pipefail

# bash 3.2 splits multibyte characters under the C locale, which would corrupt
# Cyrillic during the stress conversion. Prefer a UTF-8 locale when available.
utf8=0
case ${LC_ALL:-${LC_CTYPE:-${LANG:-}}} in
    *[Uu][Tt][Ff]*) utf8=1 ;;
esac
if ((!utf8)); then
    for candidate in C.UTF-8 C.utf8 en_US.UTF-8 en_US.utf8; do
        if grep -qix "$candidate" <<<"$(locale -a 2>/dev/null)"; then
            LC_ALL=$candidate
            export LC_ALL
            utf8=1
            break
        fi
    done
fi
if ((!utf8)); then
    echo "warning: no UTF-8 locale found; stress conversion may be wrong" >&2
fi

usage() {
    cat <<'EOF'
Usage: scripts/piper_uk.sh --out FILE [--model DIR] [--piper BIN] [--] TEXT...

Renders Ukrainian TEXT with the native Piper voice and writes a 48 kHz mono
16-bit WAV. Requires afconvert (macOS) for the 48 kHz conversion; without it
the script exits non-zero and points to `silero --engine piper`.

Options:
  --out FILE     Output WAV file (required).
  --model DIR    Directory with tetiana.onnx and tetiana.onnx.json
                 (default: models/piper-tetiana).
  --piper BIN    Piper executable (default: $PIPER_BIN or `piper`).
  --             Stop option parsing; the rest is text (use for text starting
                 with a dash).
  -h, --help     Show this help.

Stress syntax: `+` directly before a Ukrainian vowel (а е є и і ї о у ю я,
upper or lower case) is rewritten to that vowel followed by U+0301 COMBINING
ACUTE ACCENT, which is what Piper's Ukrainian espeak frontend understands.
Every other `+` is removed, so the text can be fed as-is.

Examples:
  scripts/piper_uk.sh --out out.wav -- "Я любл+ю нос+ити в+оду."
  PIPER_BIN=/path/to/piper scripts/piper_uk.sh \
      --model /path/to/tetiana --out out.wav -- "Прив+іт!"

Install (the model is not downloaded automatically, 109 MB):
  uv tool install piper-tts --python 3.13
  mkdir -p models/piper-tetiana
  curl -fL --retry 3 -o models/piper-tetiana/tetiana.onnx.part \
      https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/42be6e3f72a7c6042271236b94e48edffd1f0c63/tetiana.onnx
  printf '%s  %s\n' 1206d8447b99632badeb63d6132241f76cf551874e5254eb8836db36aed7c85c \
      models/piper-tetiana/tetiana.onnx.part | shasum -a 256 -c - && \
      mv models/piper-tetiana/tetiana.onnx.part models/piper-tetiana/tetiana.onnx
  curl -fL --retry 3 -o models/piper-tetiana/tetiana.onnx.json.part \
      https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/42be6e3f72a7c6042271236b94e48edffd1f0c63/tetiana.onnx.json
  printf '%s  %s\n' 12de3568ea07f32b4ad922667b27c01ac3da9aeeb04f62a0036f9b32a2eb6aee \
      models/piper-tetiana/tetiana.onnx.json.part | shasum -a 256 -c - && \
      mv models/piper-tetiana/tetiana.onnx.json.part models/piper-tetiana/tetiana.onnx.json

Details: docs/piper-voice.md.
EOF
}

model_dir=models/piper-tetiana
out=
piper_bin=${PIPER_BIN:-piper}

while (($#)); do
    case $1 in
        --out)
            (($# >= 2)) || { echo "error: --out needs a file" >&2; exit 2; }
            out=$2
            shift 2
            ;;
        --model)
            (($# >= 2)) || { echo "error: --model needs a directory" >&2; exit 2; }
            model_dir=$2
            shift 2
            ;;
        --piper)
            (($# >= 2)) || { echo "error: --piper needs an executable" >&2; exit 2; }
            piper_bin=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "error: unknown option: $1" >&2
            echo "run scripts/piper_uk.sh --help" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ -z $out ]]; then
    echo "error: --out FILE is required" >&2
    usage >&2
    exit 2
fi

text="$*"
if [[ -z $text ]]; then
    if [[ -t 0 ]]; then
        echo "error: no text given" >&2
        usage >&2
        exit 2
    fi
    text=$(cat)
fi
if [[ -z $text ]]; then
    echo "error: no text given" >&2
    exit 2
fi

model_onnx=$model_dir/tetiana.onnx
model_json=$model_dir/tetiana.onnx.json
missing=0
[[ -f $model_onnx ]] || { echo "missing: $model_onnx" >&2; missing=1; }
[[ -f $model_json ]] || { echo "missing: $model_json" >&2; missing=1; }
if ((missing)); then
    cat >&2 <<EOF

The Piper voice is not installed. Download it once (109 MB):

  mkdir -p '$model_dir'
  curl -fL --retry 3 -o '$model_dir/tetiana.onnx.part' \\
      https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/42be6e3f72a7c6042271236b94e48edffd1f0c63/tetiana.onnx
  printf '%s  %s\n' 1206d8447b99632badeb63d6132241f76cf551874e5254eb8836db36aed7c85c \\
      '$model_dir/tetiana.onnx.part' | shasum -a 256 -c - && \\
      mv '$model_dir/tetiana.onnx.part' '$model_dir/tetiana.onnx'
  curl -fL --retry 3 -o '$model_dir/tetiana.onnx.json.part' \\
      https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/42be6e3f72a7c6042271236b94e48edffd1f0c63/tetiana.onnx.json
  printf '%s  %s\n' 12de3568ea07f32b4ad922667b27c01ac3da9aeeb04f62a0036f9b32a2eb6aee \\
      '$model_dir/tetiana.onnx.json.part' | shasum -a 256 -c - && \\
      mv '$model_dir/tetiana.onnx.json.part' '$model_dir/tetiana.onnx.json'

EOF
    exit 2
fi

piper_ok=1
if [[ $piper_bin == */* ]]; then
    [[ -x $piper_bin ]] || piper_ok=0
else
    command -v "$piper_bin" >/dev/null 2>&1 || piper_ok=0
fi
if ((!piper_ok)); then
    cat >&2 <<'EOF'

Piper is not installed or not on PATH. Install it:

  uv tool install piper-tts --python 3.13
  # or run without installing:
  #   uv run --python 3.13 --with piper-tts piper ...

Then pass the executable with --piper BIN or PIPER_BIN. A wrapper is fine:

  #!/bin/sh
  exec uv run --python 3.13 --with piper-tts piper "$@"

See docs/piper-voice.md.
EOF
    exit 2
fi

if ! command -v afconvert >/dev/null 2>&1; then
    echo "error: afconvert not found; scripts/piper_uk.sh cannot resample Piper's 22050 Hz output to 48 kHz." >&2
    echo "Use the built-in resampler instead: silero --engine piper --out '$out' -- TEXT" >&2
    exit 1
fi

# U+0301 COMBINING ACUTE ACCENT, as UTF-8 bytes, so this also works with
# bash 3.2 and with editors that would normalize a literal combining mark.
acute=$(printf '\314\201')
vowels='аеєиіїоуюяАЕЄИІЇОУЮЯ'

add_stress() {
    local s=$1 out='' ch next i n
    n=${#s}
    for ((i = 0; i < n; i++)); do
        ch=${s:i:1}
        if [[ $ch == '+' ]]; then
            next=${s:i+1:1}
            if [[ -n $next && $vowels == *"$next"* ]]; then
                out+=$next$acute
                i=$((i + 1))
            fi
        else
            out+=$ch
        fi
    done
    printf '%s' "$out"
}

text=$(add_stress "$text")

tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/piper-uk.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT
raw=$tmpdir/piper.wav

printf '%s\n' "$text" | "$piper_bin" \
    -m "$model_onnx" -c "$model_json" -f "$raw"

if [[ ! -s $raw ]]; then
    echo "error: Piper produced no audio" >&2
    exit 1
fi

out_dir=$(dirname "$out")
[[ -d $out_dir ]] || mkdir -p "$out_dir"

afconvert -f WAVE -d LEI16@48000 -c 1 "$raw" "$out"

echo "wrote $out" >&2
