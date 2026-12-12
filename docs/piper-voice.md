# Female Ukrainian voice with Piper

The female production voice for Ukrainian is the native Piper model
`uk_UA-tetiana-high`, run as a sidecar process. It is not part of the Rust
crate, not a WASM module and not a VITS port: `scripts/piper_uk.sh` converts
the repository's stress syntax, calls the external Piper executable and
resamples the audio.

## Why Piper

The dedicated Ukrainian Silero exports are male: `ukr_igor`/`ukr_roman` in the
CIS package and `mykyta` in `v4_ua`/`mykyta_v2`. The older `v5_cis_ext` set has
female voices (`ukr_lada`, `ukr_kateryna`, `ukr_tetiana`), but they scored lower
on accent/naturalness in E4/E5. For female speech the E8 listening comparison
preferred Piper Tetiana high: clearer prosody and fewer accent artefacts than
the available Silero female voices. `mykyta_v2` stays the preferred male voice.

Piper is a small ONNX-based VITS runtime with an espeak-ng frontend for
Ukrainian, so no Python model code, no TorchScript and no 48 kHz vocoder port
are needed. The trade-off is a separate runtime (Python package, GPL-3.0-or-later
licensed) and a 22050 Hz source model.

## Model and license

| Piece | Source | License |
|---|---|---|
| Voice model | [RomanStasyshyn/uk_UA-tetiana-high](https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high) | Apache-2.0, text in [`legal/Apache-2.0.txt`](../legal/Apache-2.0.txt) |
| Training data | [Tetiana subset of ukrainian-tts-datasets](https://github.com/egorsmkv/ukrainian-tts-datasets/tree/master/tetiana) | Apache-2.0 |
| Piper runtime | [OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl) (`piper-tts`) | GPL-3.0-or-later, external process, not distributed here |
| espeak-ng | [espeak-ng/espeak-ng](https://github.com/espeak-ng/espeak-ng) | GPL-3.0-or-later, external phonemizer, not distributed here |

The model files (`tetiana.onnx`, 109 MB, and `tetiana.onnx.json`) are not in
git; `models/` is ignored. The runtime and espeak-ng are invoked as separate programs, so they
are neither linked into nor redistributed with this repository. The voice model
card names the Tetiana subset of `ukrainian-tts-datasets` as training data; that
dataset is Apache-2.0. The older
[Rhasspy/piper](https://github.com/rhasspy/piper) project is MIT; the current
`piper-tts` package is GPL-3.0-or-later.

## Install

Install the runtime once:

```sh
uv tool install piper-tts --python 3.13
# or run it ad hoc:
uv run --python 3.13 --with piper-tts piper --help
```

Download the voice to the default model directory (use `-fL` so the Hugging
Face redirects are followed):

```sh
mkdir -p models/piper-tetiana
curl -fL -o models/piper-tetiana/tetiana.onnx \
    https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/main/tetiana.onnx
curl -fL -o models/piper-tetiana/tetiana.onnx.json \
    https://huggingface.co/RomanStasyshyn/uk_UA-tetiana-high/resolve/main/tetiana.onnx.json
```

`scripts/piper_uk.sh` never downloads anything; it prints these commands and
exits with status 2 when the model or the runtime is missing.

## Usage

```sh
scripts/piper_uk.sh --out out.wav -- "Я любл+ю нос+ити в+оду."
```

Options:

- `--out FILE` — required output WAV.
- `--model DIR` — directory containing `tetiana.onnx` and
  `tetiana.onnx.json`; default `models/piper-tetiana`.
- `--piper BIN` — Piper executable; default `$PIPER_BIN` or `piper`.
- `--` — end of options, so text may start with a dash.
- `--help` — usage.

The text arguments are joined with spaces. With no text argument, stdin is
read. `make piper-uk` renders one sample sentence to `listening/piper-uk.wav`.

If Piper is installed through `uv run` rather than `uv tool install`, wrap it:

```sh
cat > /tmp/piper-wrapper <<'EOF'
#!/bin/sh
exec uv run --python 3.13 --with piper-tts piper "$@"
EOF
chmod +x /tmp/piper-wrapper
PIPER_BIN=/tmp/piper-wrapper scripts/piper_uk.sh --out out.wav -- "Прив+іт!"
```

## Stress syntax: `+` becomes U+0301

The repository marks stress with `+` before the stressed vowel (`Прив+іт`).
Piper's espeak-ng frontend reads stress on the vowel itself as a combining
acute accent, so the script rewrites:

- `+` immediately before `а е є и і ї о у ю я` (both cases) → that vowel
  followed by U+0301 COMBINING ACUTE ACCENT;
- every other `+` → removed.

Examples: `любл+ю` → `люблю́`, `в+оду` → `во́ду`, `+` alone → nothing. The
conversion is done in bash without extra tools and handles UTF-8 correctly.
The output of the script is plain text only; no SSML is produced.

## Sample rate: 22050 → 48000 Hz

The model is 22050 Hz. The repository contract is 48 kHz mono 16-bit WAV
(SPEC R-TTS-31/R-TTS-32), so after Piper writes a temporary WAV the script
resamples with `afconvert` when it is available (macOS):

```sh
afconvert -f WAVE -d LEI16@48000 -c 1 tmp.wav out.wav
```

On systems without `afconvert`, the Piper file is copied unchanged and the
script warns that the output is 22050 Hz. Use `ffmpeg -i in.wav -ar 48000
-ac 1 -sample_fmt s16 out.wav` there if 48 kHz is required.

## Relationship to the Rust/WASM paths

This is a native-only sidecar. The WASM bridge cannot spawn a process and does
not include Piper; the Rust crate does not depend on it. Everything else in the
repository (Silero v5, the `v4_ua` export, `mykyta_v2`) is unchanged. The
script is an optional convenience for producing female Ukrainian audio, not a
new model backend.

## Verification

Quick smoke check with the already downloaded model:

```sh
PIPER_BIN=/tmp/piper-wrapper scripts/piper_uk.sh \
    --model /tmp/piper-tetiana --out /tmp/piper-smoke.wav \
    -- "Я любл+ю нос+ити в+оду."
afinfo /tmp/piper-smoke.wav   # expect 48000 Hz, 1 ch, Int16, > 0.5 s
```
