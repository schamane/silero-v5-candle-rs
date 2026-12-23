# silero-v5-candle-rs

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Silero text-to-speech in Rust on [candle](https://github.com/huggingface/candle).
One plain-text chunk in, 48 kHz mono f32 PCM out. Metal on macOS; CPU where Metal
is unavailable or disabled. Russian (`v5_ru`, including the newer `v5_6_ru`
export), the CIS base model
(`v5_cis_base_nostress`), `v5_cis_ext`, the experimental dedicated Ukrainian
`v4_ua` and the quality winner `mykyta_v2` are supported. Both CIS packages can
bundle the Ukrainian n-gram accentor; for `v5_cis_ext` it is optional and only
applied to `ukr_*` voices. Text in the extended CIS alphabets is converted
through the exported `ext_alph` tables (`aze`, `hye`, `kat`, `uzb`); the other
CIS languages use their Cyrillic letters directly. Non-Ukrainian CIS voices have
no accentor, so mark their stress with `+`. `v4_ua` and `mykyta_v2` have no
automatic stress model and use a direct 48 kHz HiFi-GAN/PQMF vocoder.

**This project is 100% AI-based.** All code, tests, benchmarks and documentation
were written by AI coding agents; the maintainer directs the work, reviews the
result and owns the releases.

The crate is a port of the Silero TorchScript pipeline and owns all of it:

- text frontend: normalization, symbol mapping, chunk splitting;
- `HomoSolver` and Russian accentor (`v5_ru`, `v5_6_ru`): rubert-tiny2-shaped
  BERT plus n-gram stress/`ё` heads, the exception list and an optional
  Wiktionary stress dictionary; for `v5_6_ru` additionally phrase rules from
  `phrases.json`, 300-character context cleaning, utterance type/focus
  conditioning in the predictors and focus/emphasis markup (`*word*`,
  `**word**`); Ukrainian n-gram accentor for
  `v5_cis_base_nostress` and, if bundled, `v5_cis_ext`;
- acoustic model: duration/pitch predictors, encoder, LengthRegulator, HourGlass;
  Tacotron2/LSTM for `mykyta_v2`;
- vocoder: ConvNeXt backbone and ISTFT head for v5; HiFi-GAN/PQMF generator for
  `v4_ua` and `mykyta_v2`.

Not affiliated with or endorsed by Silero.

## Requirements

- Rust 1.88+ (edition 2024, Let-Chains)
- `candle` 0.11.1 with the Metal or CPU backend. The `metal` feature is on by
  default and only compiles on Apple targets; elsewhere build with
  `--no-default-features` for the CPU-only variant.
- Optional on macOS: Apple Accelerate via `--features accelerate` (CPU BLAS;
  about 1.7–1.9× faster than candle's pure-Rust CPU GEMM on Apple Silicon in earlier measurements, not re-measured).
- Optional on x86-64: Intel MKL via `--features mkl`. Its build dependency `ocipkg` 0.2.9
  has a known path-traversal vulnerability (RUSTSEC-2026-0450) and no fixed
  `intel-mkl-src` release exists. Builds without `mkl` do not use it.
- Model files under `models/silero-v5-ru/`, `models/silero-v5-cis-ext/`,
  `models/silero-v5-cis-base-nostress/`, `models/silero-v4-ua/` and/or
  `models/mykyta-v2/` (not in git, see below)

## Usage

```rust
use silero_v5_candle::Silero;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Silero::load(std::path::Path::new("models/silero-v5-ru"))?;
    let samples: Vec<f32> = model.synthesize("Привет, как дела?", "baya")?;
    Ok(())
}
```

`Silero::load` probes Metal once: if the backend starts and a small GEMM round-trips,
all model tensors run there; otherwise the whole model is loaded on the CPU.
`Silero::device()` reports the choice. `default_device()` runs the same probe and
caches its result for the process, so a caller that only reports the device creates
no second Metal instance and `Silero::load` reuses the probed device.
`Silero::load_with_device(dir, &Device::Cpu)`
forces a device, for example for CPU/Metal comparisons.

The CLI selects the backend with `--device auto|cpu|metal`. For the fastest CPU
path on macOS, build without Metal and with Accelerate:

```sh
cargo build --release --no-default-features --features accelerate
target/release/silero --device cpu --out out.wav "Привет, как дела?"
```

`auto` is `Silero::load` (Metal when usable, otherwise CPU); `metal` fails
cleanly when no Metal device is available.

The device can also be set with `SILERO_DEVICE=auto|cpu|metal` (read by `Silero::load` and
the CLI; `--device` wins) or in code with `Silero::load_with_choice(dir, DeviceChoice::Cpu)`.
On Apple Silicon, Metal was faster for a single chunk in the 2026-12-16 measurements; for
multi-chunk text the parallel path depends on the model: v5 is faster on Metal, v4_ua is faster
on CPU, and mykyta_v2 is about equal (see Performance).

Concurrency: on Metal a process-wide lock serialises the GPU stages (candle 0.11.1 can
crash when buffers are released concurrently); the CPU ISTFT runs outside it. A Metal
failure mid-run surfaces as `Err(Error::Pipeline)` with no CPU fallback, and a panic in a
thread poisons candle's command encoder for later Metal calls.

Long text should use `Silero::synthesize_text`, which splits it into chunks of at most 400 characters and joins the audio without a pause. Chunks run in parallel on both CPU and Metal, up to `MAX_PARALLEL_CHUNKS` (8) for v5; `v4_ua` uses 4 because its kernel-11 convs need large `im2col` scratch.

Five voices: `aidar`, `baya`, `kseniya`, `xenia`, `eugene`. Plain text only: no SSML
pauses, no `speaker="random"`; `v5_6_ru` additionally accepts `*word*` focus and
`**word**` emphasis markup (see below).

### Focus and emphasis markup (`v5_6_ru`)

`v5_6_ru` accepts the plain-text emphasis markup of the newer Silero package:
`*слово*` marks a focus word (focus strength 3) and `**слово**` additionally
marks emphasis. Emphasis shifts the sentence's utterance-type IDs in the duration
predictor by 6; the pitch predictor keeps the base types because its table has six
rows. Malformed `**` markup fails with `Error::Input` (`invalid emphasis markup`).
The markup is parsed before text normalization: `**слово**` becomes `*слово*`,
 all stars are removed from the model text, and the focus flags are carried
 through the same normalization and the accentor output (dash mapping, `е`→`ё`,
 and repeated words keep their positional focus). A star applies only to its own
 whitespace-delimited word; a lone `*` between words focuses nothing. Long text
 is chunked without cutting inside a `*слово*` or `**слово**` group shorter than
 the limit; an overlong group is split into chunks with rebalanced markers, so
 every chunk stays valid and within the limit. Multi-sentence focus follows the
 TorchScript package's per-sentence pitch window and neighbour-window duration
 refinement. Other packages keep the previous behavior and drop `*` as an
 unsupported character.

### Optional stress dictionary

`v5_ru` already ships a 16,969-entry `exceptions.tsv` (`v5_6_ru` has 19,660).
For broader coverage, the RU accentor also reads an optional
`models/silero-v5-ru/stress_dict.tsv` or `models/silero-v5_6-ru/stress_dict.tsv`
(`word<TAB>position`, lowercase, 1-based stressed character, sorted by word). Generate it
from the public [Wiktionary-derived list](https://github.com/eugenysilin/russian-ukrainian-stress-data):

```sh
uv run scripts/export_stress_dict.py /tmp/stress-data/ru-stress-dict.gz \
    models/silero-v5-ru/stress_dict.tsv
```

The dictionary takes precedence over the n-gram heads but not over the package's
`exceptions.tsv`, explicit `+` marks or the checked `она`/`оно`/`они` forms (the
Wiktionary table stores `они` at the first vowel; the accentor corrects it). On
the 60-sentence stress benchmark it raises the Rust accentor from 331/335 to
335/335 and from 56/60 to 60/60 exact sentences. The source data is CC BY-SA 4.0;
the file is not part of the repo.

The Ukrainian v5 accentor (`v5_cis_base_nostress`, and `v5_cis_ext` with a
bundled accentor) also reads an optional `stress_dict.tsv` from the package
directory, or one attached with `Silero::with_ukrainian_dictionary`. Its
dictionary and homograph context rules run before the n-gram heads; explicit
`+` marks win and `load_reference` stays dictionary-free for the Python goldens.
The dictionary lookup tries a full hyphenated token (for example `абу-дабі`)
before the separate hyphen parts, so multi-part entries are not shadowed by their
parts. The context rules cover four groups: pronouns after a preposition
(`мен+е`, but `до м+ене`), about 60 nouns whose genitive singular and nominative
plural share a spelling (`біля рук+и`, `мої р+уки`, `дві рук+и`), lexical
homographs (`з+амок`/`зам+ок`, `пл+ачу`/`плач+у`), and corrections of wrong
dictionary readings (`як+а`, `гов+орить`). Without a clear cue the dictionary
reading stays.
`StressOptions::skip_clitics` (default `false`) can leave the Ukrainian clitic list
unmarked; pass it through `Silero::with_stress_options` or the CLI
`--skip-clitics`. It applies to the Ukrainian n-gram accentor and to
dictionary-backed `v4_ua`, `mykyta_v2` and v5 paths. The default stays `false`
so the Python parity goldens are unchanged.

`Silero::accent_text(text, voice)` marks stress with `+` **before** the stressed
vowel (`он+а`, `он+и`) and exposes the same stress stage without synthesizing
audio, for A/B tests. Context homographs are handled where the
package's classifier is insufficient: `на двери` uses the prepositional
`двер+и` (the genitive/dative `дв+ери` is kept after `у`/`к`).

A separate 60-sentence hard-case suite (mobile stress, short forms, `-ся`,
compounds, homographs, clitics) lives in `tests/data/stress_hard60.json` and scores
60/60 with the dictionary. Context rules decide `двер+и` after a preposition,
`прав+а` after a copula and plural `ст+ены` before a copula. A separate Ukrainian
hard-case suite
(`tests/data/stress_hard60_uk.json`, voice `ukr_igor`, 15 categories) scores 46/60
with the n-gram accentor alone and 60/60 with a `stress_dict.tsv` attached; the
`mykyta_v2` path also scores 60/60 with the dictionary. The `автобус` case accepts
the Wiktionary dictionary variant `авт+обус` alongside the gold `автоб+ус`.

The scores above are reproducible and pinned by `tests/stress_hard.rs`; the
held-out evaluation set `tests/data/stress_eval_uk.json` (60 new sentences in ten
categories) was held out until 2026-12-23. On 2026-12-16 it measured
53/60 with the v5 Ukrainian n-gram accentor (`ukr_igor`, no dictionary) and 54/60
with the dictionary (`mykyta_v2`); all six held-out homographs missed with the
single-reading dictionary. Dictionary target coverage was 60/60, sentence token
coverage 80.5% and type coverage 87.4%. The current rules score 60/60, but they now
cover its homographs, so this is a regression score.

The homograph suites `tests/data/stress_homographs_uk_dev.json` and
`tests/data/stress_homographs_uk_heldout.json` (260 sentences each, `mykyta_v2`
with dictionary) measured on 2026-12-23:

| Suite | Before | Context rules |
|---|---:|---:|
| dev (used for the rules) | 135/260 | 255/260 |
| held-out | 132/260 | 239/260 |

A language model wrote both suites; no native speaker has reviewed them. Report a
suite with:

```sh
cargo run --release --example accent_suite -- models/silero-v5-cis-base-nostress \
    tests/data/stress_eval_uk.json ukr_igor > /tmp/uk-eval-ngram.txt
cargo run --release --example accent_suite -- models/mykyta-v2 \
    tests/data/stress_eval_uk.json mykyta > /tmp/uk-eval-dict.txt
python3 scripts/eval_stress_uk.py tests/data/stress_eval_uk.json \
    --dictionary models/mykyta-v2/stress_dict.tsv \
    --run ngram=/tmp/uk-eval-ngram.txt --run dict=/tmp/uk-eval-dict.txt
```

`scripts/audit_stress_dict.py` compares the optional dictionary with a second
stress source (a TSV or an acute-accented word list such as lang-uk's
`stress.txt`) and/or corpus/frequency files; it reports conflicting positions,
comparison variants and missing high-frequency words without modifying data.
A local 2026-12-16 audit against the 2.93M-line lang-uk list found 4,815
position conflicts and 18,730 comparison variants among 475,943 common surface
forms; that list's own licensing/provenance must be clarified before using it as
a source (the script was used read-only for comparison).

```sh
cargo test --release --test stress_hard -- --nocapture
# or manually, per suite:
cargo run --release --example accent_suite -- models/silero-v5-ru \
    tests/data/stress_hard60.json baya > /tmp/ru.txt
python3 scripts/stress_bench_hard.py tests/data/stress_hard60.json /tmp/ru.txt
cargo run --release --example accent_suite -- models/silero-v5-cis-base-nostress \
    tests/data/stress_hard60_uk.json ukr_igor > /tmp/uk.txt
python3 scripts/stress_bench_hard.py tests/data/stress_hard60_uk.json /tmp/uk.txt
```

The RU score includes the optional `stress_dict.tsv` layer; without the generated
dictionary the test skips.

A small CLI writes a WAV:

```sh
cargo run --release --bin silero -- --out out.wav --voice baya "Привет, как дела?"
```

Options end at `--`; any other argument starting with `-` (for example an
unknown `-o`) is rejected as an unknown option instead of being spoken. Regular
output files are replaced atomically with their permissions preserved. If a
temporary file cannot be created because of permissions or a read-only
filesystem, writable hard-linked files and files in a read-only directory are
written directly; any other temporary-file error is returned without truncating
the existing file. Symlinks stay intact and non-regular targets such as
`/dev/null`, `/dev/stdout` or FIFOs are written directly.

`examples/read_text.rs` reads a text file:

```sh
cargo run --release --example read_text -- \
    --file examples/ukrainian.txt --lang uk --out ukrainian.wav
```

`--lang ru` uses `models/silero-v5-ru`; `--lang uk` uses
`models/silero-v5-cis-base-nostress`. `--voice` defaults to `baya` / `ukr_igor`;
`--no-play` skips playback. If the voice exists only in `v5_cis_ext` (for example
`ukr_mykyta`), `read_text` loads `models/silero-v5-cis-ext` automatically unless
`--model` is given.

### Ukrainian

`v5_cis_base_nostress` has no built-in stress model, but the crate loads the
Ukrainian `silero-stress` accentor and applies it after text preparation. Plain
Ukrainian text is enough:

```sh
cargo run --release --example read_text -- \
    --file examples/ukrainian-long.txt --lang uk --out ukrainian-long.wav
```

Voices: `ukr_igor`, `ukr_roman`. The accentor is imperfect (it is a per-word
n-gram model, not a language model); explicit `+` marks are preserved and take
precedence.

`v5_cis_ext` ships without an accentor, but the export can bundle the same
Ukrainian accentor (see below). If it is present, `read_text` applies it to
`ukr_*` voices automatically and leaves other languages alone. Without the
bundle, put `+` before the stressed vowel (`Прив+іт`); the model still speaks,
but the stress may be wrong. Voices: `ukr_kateryna`, `ukr_lada`, `ukr_mykyta`,
`ukr_oleksa`, `ukr_tetiana`. Selecting one of them loads `v5_cis_ext`
automatically; `--model` forces a directory.

```sh
cargo run --release --example read_text -- \
    --file examples/ukrainian.txt --lang uk \
    --voice ukr_mykyta --out ukrainian.wav
```

`scripts/stress_uk.py` remains a standalone way to produce `+` marks with the
Python `silero-stress` package, for a `v5_cis_ext` export without the bundled
accentor or for checking the Rust accentor:

```sh
uv run scripts/stress_uk.py examples/ukrainian-long.txt -o /tmp/ukrainian_stressed.txt
```

The Rust text frontend maps typographic apostrophes to `'` and keeps `!`, `'` and
dashes, which the original CIS filter used to drop. For Ukrainian voices it also
normalizes input before the dictionary and frontend: a combining acute `U+0301`
after a Ukrainian vowel becomes `+` before that vowel, and Latin `i`/`I` become
Ukrainian `і`/`І`. Russian `v5_ru` is unchanged. `Silero::input_warnings(text,
voice)` and `ukrainian_input_warnings(text)` report remaining advisories
(Russian-only letters `ы/э/ъ/ё`, other Latin letters, digits, `U+0301` and Latin
`i`); the CLI prints them on stderr and the WASM bridge exposes
`warnings(text, voice)` as a JSON array. `StressOptions::skip_clitics` also
applies to the dictionary-backed `v4_ua`/`mykyta_v2` paths, so
`silero --skip-clitics --model models/mykyta-v2 --voice mykyta ...` renders the
same sentence without clitic marks.

#### Other CIS voices

The CIS exports contain voices for other languages, such as aze_gamat,
hye_zara, kat_vika, kaz_zhadyra, tat_albina, uzb_anora and xal_delghir. Without
optional vocabulary files, put `+` before every stressed vowel. Packages with
`ext_alph` also accept input in the extended Latin/script table for `aze`,
`hye`, `kat` and `uzb`; the language is derived from the voice prefix
(`aze_gamat` -> `aze`) and the conversion runs after lower-casing and before
symbol filtering. The upstream tables contain unreachable multi-character keys,
which the exporter drops. The WASM `prepare` gate still restricts
accentor-bearing packages to the accentor language, so use the native API/CLI
for these voices.

Optional `vocab-<lang>.tsv` files bring the MIT `silero-stress` SimpleAccentor
vocabularies (`word<TAB>position`, 0-based character index of the stressed
vowel) for `aze`, `uzb`, `bak`, `bel`, `chv`, `erz`, `hye`, `kat`, `kaz`, `kbd`,
`kir`, `kjh`, `mdf`, `sah`, `tat`, `tgk`, `udm` and `xal` (plus the
`aze_lat`/`aze_cyr` and `uzb_lat`/`uzb_cyr` script variants). Generate them into
a CIS model directory with:

```sh
uv run scripts/export_simple_accentor.py models/silero-v5-cis-base-nostress
```

`Silero::load` discovers these files automatically and applies them before
`ext_alph`/normalization for matching voice prefixes; explicit `+` wins, and
`load_reference*` skips them so the Python goldens stay unchanged. Unknown
words follow the upstream per-language OOV rules (single vowel, `kat`/`bel`
exceptions, otherwise the last vowel). Stress positions map back to the raw
token, so leading quotes/brackets and Unicode lowercase expansions keep the `+`
in place; apostrophe variants compare canonically, apostrophes around a word
(`'справы'`) are treated as quotes only when the full token is not a vocabulary
entry, so words ending in `'` (`tog'`) match, and a leading BOM is ignored.
The files are optional and not distributed with the repository;
`has_accentor_for(voice)` reports the active language support.

```sh
cargo run --release --bin silero -- \
    --model models/silero-v5-cis-base-nostress --voice aze_gamat \
    --out /tmp/aze.wav -- "S+alam, necəs+ən?"
```

#### Female voice (Piper)

The female Ukrainian voice is Piper `uk_UA-tetiana-high`, run as an external
sidecar: the voice and Piper runtime are not redistributed, and the library and
WASM paths do not invoke Piper. Put the model in
`models/piper-tetiana/` (see [`docs/piper-voice.md`](docs/piper-voice.md)) and
run:

```sh
scripts/piper_uk.sh --out ukrainian-female.wav -- "Я любл+ю нос+ити в+оду."
# or the native CLI backend (pure-Rust 48 kHz resampling, no afconvert):
cargo run --release --bin silero -- --engine piper \
    --out ukrainian-female.wav -- "Я любл+ю нос+ити в+оду."
```

The CLI `--engine piper` path takes `--piper BIN` (or `$PIPER_BIN`, default
`piper`) and validates `DIR/tetiana.onnx` and `DIR/tetiana.onnx.json`; it converts
`+` marks to combining acute accents, runs Piper as an external process without a
shell, parses its 16-bit mono WAV and resamples to 48 kHz in pure Rust. Its
download hint pins revision `42be6e3f72a7c6042271236b94e48edffd1f0c63`, downloads
both files as `.part`, prints SHA-256 checks, and moves them into place only
after verification. The shell script remains available and requires `afconvert`;
without it, it exits non-zero and points to `silero --engine piper`. Install
commands, licenses and the `make piper-uk` target are documented in
[`docs/piper-voice.md`](docs/piper-voice.md).

### Experimental `v4_ua` export

The dedicated Ukrainian `v4_ua` package is exported with
`scripts/export_silero_v4_ua.py` (SHA-256 `ee14ace1…`, CC BY-NC-SA 4.0) to
`models/silero-v4-ua/`: 48 ASCII symbols, 3 speaker rows, 48 kHz and a direct
HiFi-GAN/PQMF waveform. The v4 text frontend, loader, acoustic/predictor path and
48 kHz vocoder run through `Silero::load`; `synthesize` and `synthesize_text`
work. The WASM bridge loads v4 with `loadV4(config, acoustic)` or, with a
UTF-8 dictionary, `loadV4WithDictionary(config, acoustic, dictionary)`.
`loadV4WithDictionaryAndAccentor` also adds the accentor for unknown words. The
model directory is gitignored.

```sh
cargo run --release --bin silero -- \
    --model models/silero-v4-ua --voice mykyta \
    --out /tmp/uk-v4.wav -- "Я любл+ю нос+ити в+оду."
```

The v4_ua package has no n-gram accentor of its own. Without a dictionary, put `+` before the stressed
vowel; the acoustic model otherwise uses its implicit stress. For broader
coverage, generate the optional Ukrainian word dictionary from the public
Wiktionary-derived list:

```sh
uv run scripts/export_stress_dict.py --lang uk /tmp/uk-stress-dict.gz \
    models/silero-v4-ua/stress_dict.tsv
```

When the file exists, `Silero::load` applies it to source words before the v4
transliteration; explicit `+` marks win. Words outside the dictionary stay unmarked
unless the package also holds the Ukrainian accentor (MIT, 9.6 MB). It then stresses
unknown words with two or more vowels, for `v4_ua`, the hybrid and `mykyta_v2`:

```sh
cp models/silero-v5-cis-base-nostress/accentor.safetensors \
    models/silero-v5-cis-base-nostress/ngrams.txt models/mykyta-v2/
```

On 2,601 frequent words outside the dictionary this raised the correct marks from 20
to 2,462 (2026-12-23, compared with the lang-uk list, which includes names and
Russian words). The in-memory/WASM v4 loader
(`Silero::load_v4_ua_from_parts`, `loadV4`) does not read the dictionary file;
pass `+` there or attach it with `Silero::with_ukrainian_dictionary` (WASM:
`loadV4WithDictionary`).

The parts loaders do not load the accentor. Attach the dictionary first. Then
call `Silero::with_ukrainian_accentor(accentor, ngrams)` with the bytes of
`accentor.safetensors` and the text of `ngrams.txt`. This works for `v4_ua`, the
hybrid and `mykyta_v2`. In WASM, use `loadV4WithDictionaryAndAccentor(config,
acoustic, accentor, ngrams, dictionary)` for `v4_ua` and the hybrid.

#### `v4_ua` hybrid with the `mykyta_v2` vocoder

The small `v4_ua` vocoder sounds synthetic. `scripts/export_v4_ua_hybrid.py`
combines the `v4_ua` acoustic model with the larger `mykyta_v2` vocoder. Export
both source packages first, then run:

```sh
uv run scripts/export_v4_ua_hybrid.py
cp models/silero-v4-ua/stress_dict.tsv models/silero-v4-ua-hybrid/   # optional
cargo run --release --bin silero -- \
    --model models/silero-v4-ua-hybrid --voice mykyta \
    --out /tmp/uk-hybrid.wav -- "Моя країна — Україна."
```

The package is 29 MB (`v4_ua` 35 MB, `mykyta_v2` about 130 MB). Synthesis is
slower than `v4_ua` and faster than `mykyta_v2`. In listening it is better than
`v4_ua`, but `mykyta_v2` stays the best voice. `--dtype mixed` keeps the
acoustic model in f32 (44 MB); in listening it was almost identical. All `v4_ua` loaders accept the
package, including `loadV4` and `loadV4WithDictionaryAndAccentor` in WASM.

### `mykyta_v2` export (Tacotron2, 48 kHz)

The quality winner from the Ukrainian listening tests is the Silero `mykyta_v2`
package (`v22_mykyta_48k.pt`, 133 MiB, CC BY-NC-SA 4.0). The Rust port uses only the
48-kHz HiFi-GAN/PQMF branch and runs the Tacotron2/LSTM acoustic model
end-to-end:

```sh
uv run --with torch --with safetensors scripts/export_mykyta_v2.py \
    /tmp/v22_mykyta_48k.pt
cargo run --release --bin silero -- \
    --model models/mykyta-v2 --voice mykyta \
    --out /tmp/mykyta-v2.wav -- "Я любл+ю нос+ити в+оду."
```

The package's TorchScript prenet hardcodes dropout in inference. The Rust port
replaces it with a fixed xorshift64* mask sequence (seed 176), so the output is
deterministic; `scripts/mykyta_v2_golden.py` generates a reference with the
same masks and `tests/golden_mykyta_v2.rs` compares it (max 0.005146, tolerance
1e-2); seed 176 was chosen after a final-pipeline listening comparison against
the E7-D reference. The decoder runs until the sigmoid gate closes or the
package's `tacotron2.max_decoder_steps` limit of 1000 frames; reaching the
1000-frame cap returns `Error::Input` instead of silently truncating, while
short phrases stop at the gate with their natural quiet ending.
`synthesize_text` and `synthesize_chunks` split `mykyta_v2` at 100 codepoints.
In the 2026-12-16 benchmark with seed 176, warm CPU synthesis of the
short input took 0.38 s (RTF 0.207) and warm Metal 0.19 s (RTF 0.104); the first
Metal synthesis in a fresh process pays ~3.0 s load plus ~3.9 s shader
compilation for 1.84 s of audio, so `DeviceChoice::Auto` stays on the CPU for
`mykyta_v2` and only an explicit `metal` forces the GPU. The optional
Ukrainian `stress_dict.tsv` is applied before the mykyta_v2 text frontend just
like for v4_ua; explicit `+` marks win. Generate it with
`scripts/export_stress_dict.py --lang uk ... models/mykyta-v2/stress_dict.tsv`
or attach it to an already loaded model with
`Silero::with_ukrainian_dictionary`. With the generated dictionary the Ukrainian
hard suite reaches **60/60** (46/60 without a dictionary). The context rules in
`src/text/homographs_uk.rs` and the optional accentor for unknown words work as
described above. After a final consonant the frontend sends `:.` instead of `.`,
because the model otherwise often adds a vowel (`парк.` sounded like `парки`).
`accent_text`
returns source-level lower-cased text preserving apostrophes and punctuation,
while synthesis uses the filtered model alphabet. The parts/WASM API exposes
`Silero::load_mykyta_v2_from_parts`, `loadV2` and `loadV2WithDictionary`. The
Rust parts API adds the accentor with `Silero::with_ukrainian_accentor` after
`with_ukrainian_dictionary`. The WASM bridge has no accentor export for
`mykyta_v2`.
Details: [`docs/mykyta-v2-port.md`](docs/mykyta-v2-port.md).

### Ukrainian listening test

`./listening/generate-uk.sh` (or `make listen-uk`) writes a local A/B set to
`listening/uk/`: base vs ext voices, a Russian-voice control, automatic vs
explicit stress, and a no-accentor variant. No browser or WASM build is needed.

```sh
./listening/generate-uk.sh
open listening/uk
```

The generated WAVs are gitignored. The manual `+` test lines are not a general
stress dictionary; use the pairs to hear whether the accentor or the voice is
the dominant problem. `./listening/clitics-exp.sh` (or `make listen-clitics`)
renders a blind A/B set for the clitic policy in `listening/uk/clitics/`:
`mykyta_v2` with dictionary, default stress versus `--skip-clitics`; the mapping
is in `listening/uk/clitics-map.tsv` and should be opened only after listening.
The implementation plan is in `docs/uk-quality-plan.md`.

## Model files

The weights are **not** distributed here. They derive from the Silero v5_ru package,
which is licensed CC BY-NC-SA 4.0. `scripts/export_silero.py` reads the package from
the torch-hub cache (SHA-256 `7ba04d42…97ab4`), dequantises the BERT embeddings once
and writes f32 safetensors plus golden tensors to `models/silero-v5-ru/` (~298 MB).
Run it once with `uv run scripts/export_silero.py`. An optional
`stress_dict.tsv` (see above) can be added afterwards.

The newer Russian package `v5_6_ru.pt` (SHA-256 `04cc9b1d…b2e`) is exported by
`scripts/export_silero_v5_6.py` to `models/silero-v5_6-ru/` (~309 MB with goldens).
It uses the same voices, symbols and loader as `v5_ru`; the forward pass adds
utterance-type/focus embeddings, loads the 19,660-entry exception list, and
dispatches homographs through phrase rules plus cleaned 300-character context
windows. The exporter also extracts `phrases.json` from the package's compiled
phrase regexes, writes row-wise homograph logits, and emits the nine
`golden/focus-*.safetensors` plus `golden/focus.jsonl` focus/emphasis cases
(focus, emphasis, punctuation, hyphen, question and multi-sentence windows). Run
`uv run scripts/export_silero_v5_6.py /tmp/v5_6_ru.pt`; the optional
`stress_dict.tsv` works the same way.

For Ukrainian, `scripts/export_silero_cis.py` reads `v5_cis_ext.pt`
(SHA-256 `e8185323…06eed2`) and writes `models/silero-v5-cis-ext/` (~97 MB with
the accentor). Both CIS exporters write `alphabet` and the single-character-key
`ext_alph` tables into `config.json`; the base exporter also writes the
`golden/ext.json`/`golden/ext-0.safetensors` Azerbaijani golden.
`scripts/export_accentor_uk.py --out models/silero-v5-cis-ext` adds the
Ukrainian accentor; the exporter updates the model config, so the order of the
two commands does not matter:

```sh
uv run scripts/export_silero_cis.py /tmp/v5_cis_ext.pt
uv run scripts/export_accentor_uk.py --out models/silero-v5-cis-ext
```

The script declares `torch`, `safetensors` and `numpy` in its `uv` header; the
weights are CC BY-NC-SA 4.0 (the upstream README abbreviates this as
"CC-NC-BY"; the authoritative LICENSE file is CC BY-NC-SA 4.0), the accentor is MIT.

For the CIS base model, `scripts/export_silero_cis_nostress.py` reads
`v5_cis_base_nostress.pt` (SHA-256 `0405777e…1b8761`) and writes
`models/silero-v5-cis-base-nostress/`; `scripts/export_accentor_uk.py` adds the
Ukrainian `silero-stress` accentor (MIT, SHA-256 `3a649441…0ce13c`):

```sh
uv run scripts/export_silero_cis_nostress.py /tmp/v5_cis_base_nostress.pt
uv run scripts/export_accentor_uk.py
```

## Tests

```sh
cargo test                                    # unit tests; goldens skip without the model
cargo test --features test-util               # published crate: compiles the golden tests
cargo test --release --test golden            # 34 sentences against the Python reference
cargo test --release --test golden_v5_6       # 34 sentences + 9 focus/emphasis cases of v5_6_ru
cargo test --release --no-default-features --test golden   # same suite on the CPU
cargo test --release --no-default-features --features accelerate --test golden
cargo test --release --test golden_cis        # Ukrainian sentence against the Python reference
cargo test --release --test golden_cis_nostress   # 2 CIS-base sentences + ext_alph golden against Python
cargo test --release --test golden_v4              # v4_ua and hybrid: text frontend, parts loader, dictionary and 2 sentences
cargo test --release --test golden_mykyta_v2       # Tacotron2 + 48-kHz vocoder, dictionary, CPU/Metal smoke
cargo test --release --test mykyta_lengths         # 100-char chunking, quiet short phrases, cap error, determinism
cargo test --release --test golden_accentor_uk    # Ukrainian accentor logits and sentences
cargo test --release --test accent_dictionary      # optional stress_dict.tsv + accent_text
cargo test --release --test accentor_simple        # optional CIS vocab-<lang>.tsv accentors
cargo test --release --test accentor_uk_dictionary # v5 UK dictionary, hyphen lookup, normalization, warnings, stress options
cargo test --release --test mykyta_source_accent    # source-level mykyta accent_text
cargo test --release --test parallel               # synthesize_chunks vs synthesize_text, bit-identical
cargo test --release --test metal_vs_cpu           # Metal against CPU audio (macOS, Metal)
cargo test --release --test metal_concurrency      # concurrent synthesize on Metal (macOS, Metal)
make test                                         # all tests, release build (goldens run)
make test-debug                                   # all tests, debug build (goldens skip)
make check-linux                                  # cargo check --lib for Linux; skips if the target is not installed
make check-wasm                                   # cargo check for the wasm workspace; skips if the target is missing
make lint-wasm                                    # clippy for the wasm workspace; skips if the target is missing
make test-wasm                                    # host unit tests for the wasm workspace
make audit                                        # cargo audit if installed; otherwise SKIP
make lint-rust                                    # clippy, default, CPU and Accelerate paths
make check                                        # lint + docs + Linux/wasm + wasm tests + audit + release tests
```

Set `SILERO_REQUIRE_GOLDEN=1` to fail instead of skipping when the model is missing, and to make a debug build fail instead of skipping the golden test. Golden tests run on the default device (Metal on macOS); `--no-default-features` pins the CPU path; `--features accelerate` runs the CPU path through Apple's BLAS. Compare the runs before changing tolerances. The golden test files are gated with `#![cfg(feature = "test-util")]`; the repository enables the feature through its self dev-dependency, while a published crate lets Cargo drop that path-only dependency, so use `--features test-util` there.

Golden tests compare token IDs exactly, per-stage tensors within 1e-4…5e-3 (shapes must
match) and audio within 5e-3. The v4_ua end-to-end test uses 1e-2 because the 2.3e-3
acoustic-mel difference is amplified by the HiFi-GAN; its vocoder with the golden mel
stays at 1.4e-5. On Metal, `backbone` uses 5e-3 (measured 3.7e-3) and `mag`
2.5e-2 (measured 1.7e-2) because f32 GEMMs accumulate in a different order; all other
bounds, including audio at 5e-3, are shared. The Accelerate/MKL CPU path uses a
`backbone` bound of 2e-3 (measured 1.43e-3) for the same reason; the CIS goldens
already pass unchanged. The `v5_6_ru` vocoder amplifies a 1e-5 mel difference by
up to ~1500x, so `tests/golden_v5_6.rs` uses `backbone` 1.5e-2 + 1e-3·|expected|
(measured CPU 6.04e-3, Metal 9.37e-3), `mag` 5e-3 + 5e-3·|expected| (measured
3.78e-3), `cos`/`sin` 2.5e-2 (measured 1.48e-2) and audio 5e-3 (measured 1.94e-3).
The nine focus/emphasis goldens use the same bounds; measured maxima are
`dur_raw` 4.8e-6 CPU / 1.5e-5 Metal, `pitch` 1.6e-6, `mel` 1.4e-5 and audio
2.2e-4 CPU / 1.1e-4 Metal.
Its homograph logits are evaluated one row at a time because the TorchScript
model has no attention mask while the Rust forward masks padding. Metal and CPU audio differ by at most 1.6e-5 on a short
text, 2.1e-4 on a long text and 2.8e-4 over the corpus (about 9 int16 LSB; test tolerance
1e-3 in `tests/metal_vs_cpu.rs`); Accelerate vs. pure CPU differs by at most 2.2e-3
over the 34-sentence corpus. The largest measured audio difference is 2.9e-3 (sentence 4,
aidar); sentence 33 is about 3.9e-5. Sentence 33 covers the multi-homograph path.
`HomoSolver::forward` masks padding; in `v5_ru` each batch row marks the same
sentence, so its rows have equal BERT token counts and the mask is all ones; the
padding path is covered separately by the `padded_rows_match_single_rows` unit
test (and `v5_6` windows can differ in length, so its homo logits are stored
row-wise). For
`v5_cis_base_nostress`, the ConvNeXt and magnitude
intermediates use scaled tolerances because a 1e-5 mel difference amplifies to ~5e-3; the
same Rust backbone on Python's mel differs by only 1e-4, and the measured audio difference
is 6.5e-4. The accentor compares logits with a relative term and exact accented
strings. `chunks_match_python` is a regression snapshot of
`split_chunks` against `golden/chunks.json`, a mirror of the chunking in
`scripts/export_silero.py`; it does not compare against the Python reference. See
`SPEC-STE.md` for the pipeline contract and the finding register.

## Performance

Die folgende russische A/B/C-Messreihe ist historisch (2026-11-16, frühere 8-Kern-Maschine
mit 16 GiB): Apple Silicon (8 Cores, 16 GiB), macOS 27.2.1, rustc 1.100.0, candle 0.11.1,
`--release`, Stimme `baya`. Die aktuellen Messungen vom 2026-12-16 auf Apple Silicon
(12 Kerne, 32 GiB) stehen unter [Ukrainian](#ukrainian-v5_cis_base_nostress-ukr_igor) und
[All model families](#all-model-families-2026-12-16).
`MAX_PARALLEL_CHUNKS` ist 8 für v5; v4_ua nutzt 4, weil die Kernel-11-Convs viel
`im2col`-Scratch brauchen (Entwicklungsmessung 1,73 GiB bei 8, 0,84 GiB bei 2; aktueller 4-Thread-Default 1,18–1,20 GiB, Median 1,19 GiB, Rohdaten `v4.rss`).
Die Chunks laufen auf CPU und Metal parallel.

Gemessen am 2026-11-16 auf dem Endstand (Median aus 55 Läufen (Laden: 45), 5 Runden, je 2 Aufwärmläufe),
ohne `stress_dict.tsv`. Eingaben: kurz = 32 Zeichen (2,14 s Audio), lang = 305 Zeichen, ein Chunk
(22,09 s), Corpus = die ersten 20 Zeilen von `tests/corpus.txt` (58,6 s, parallele Chunks
über `synthesize_text`). RTF = Zeit / Audiodauer. Die Spalte „Faktor“ ist die Beschleunigung gegenüber
dem Stand vor der Optimierung (`67cbc11`) auf CPU / Metal.

| Eingabe | CPU ms | Metal ms | RTF CPU | RTF Metal | Faktor CPU / Metal |
|---|---:|---:|---:|---:|---:|
| kurz | 45,7 | 29,2 | 0,0214 | 0,0137 | 1,32× / 1,71× |
| lang | 345 | 282 | 0,0156 | 0,0127 | 1,42× / 1,52× |
| Corpus, parallel | 694 | 666 | 0,0118 | 0,0114 | 2,12× / 1,99× |
| Corpus, `synthesize_chunks` sequenziell | 1 132 | 812 | 0,0193 | 0,0139 | – |

Metal ist bei einem einzelnen Chunk schneller (kurz 1,56×, lang 1,23×). Beim Corpus mit parallelen
Chunks liegen CPU und Metal dicht beieinander, und die Streuung zwischen den Runden überlappt;
sequenziell ist Metal schneller. Metal streut auf diesem Rechner stärker als die CPU.
Alle Zahlen, Streubereiche, Stufenaufteilung und Methodik: [docs/messungen.html](docs/messungen.html),
Rohdaten: [docs/messungen-rohdaten.json](docs/messungen-rohdaten.json).

Messprogramm: `benches/sbench.rs` (Bench-Ziel ohne Harness). Aufruf zum Beispiel
`cargo bench --bench sbench -- run cpu short,long,corpus`; `RUNS` setzt die Zahl der
gemessenen Läufe (Standard 11, je Eingabe zwei Aufwärmläufe davor), `MODEL` den Modellordner
(Standard `models/silero-v5-ru` im Repo) und `VOICE` die Stimme (Standard `baya`).
`SILERO_LANG=uk` schaltet auf den ukrainischen Pfad: Standardmodell
`models/silero-v5-cis-base-nostress`, Stimme `ukr_igor`, `tests/corpus_uk.txt`.
`SILERO_LANG=v4` nimmt `models/silero-v4-ua` mit Stimme `mykyta` und demselben
ukrainischen Corpus; `SILERO_LANG=mykyta` nimmt `models/mykyta-v2`.
Die Zahlen der Stände A, B und C stammen aus je einem
Build desselben Programms gegen den jeweiligen Commit; das Programm im Baum misst nur den
aktuellen Stand.
Weitere Modi: `load`, `rss`, `dump` und `cold` (Laden plus erste Synthese in einem frischen Prozess).

Kaltstart: Die erste Synthese eines frischen Metal-Starts kompilierte in der Messung vom
2026-11-16 die Shader (Stand `67cbc11`: 509 ms Laden, 11 120 ms erste Synthese; frühere Messung: 595 ms und 11 176 ms in einem neuen Verzeichnis). Die danach gestarteten Stände
`911e96d` und der Endstand (`15e24c1` plus Arbeitsbaum) brauchten in neuen Verzeichnissen nur 53 bzw. 48 ms für die erste Synthese,
der Cache war dann warm. Wovon er abhängt, wurde nicht untersucht. Die CPU hat keinen Kaltstart.
Die Ladezeiten dieser Kaltstarts sind nicht direkt vergleichbar: Stand A hatte noch keinen
Wörterbuch-Lader, B und C luden `stress_dict.tsv`, falls es im Modellordner lag.

Laden und Speicher (Median, ohne `stress_dict.tsv`): warmes Laden 43 ms (CPU) und 56 ms (Metal);
Spitzen-RSS von Laden plus Corpus 431 MiB (CPU) und 448 MiB (Metal). Mit dem 75 MB großen
`stress_dict.tsv` im Modellordner liegt die Ladezeit bei etwa 240 ms.

Die folgenden Zahlen sind historische Generationenvergleiche vor Accelerate und
Chunk-Parallelität:

| Generation | Commit | Device | Synth | RTF |
|---|---|---|---:|---:|
| CPU-only, whole text | `3317ffc` | CPU | 0.270 s | 0.033 |
| Metal implementation | `67cbc11` | Metal | 0.145 s | 0.018 |
| Post-Metal | `f024297` | Metal | 0.110 s | 0.014 |

Historisches Profil eines 4,94-s-Chunks (395 Mel-Frames, Median aus 9 Läufen, vor
Accelerate und Chunk-Parallelität; das aktuelle Profil steht in
[docs/messungen.html](docs/messungen.html), Abschnitt e):

| Stage | ms | Share |
|---|---:|---:|
| Backbone (ConvNeXt) | 91 | 62 % |
| Acoustic (predictors, Tacotron, HourGlass) | 28 | 19 % |
| Head (`lin` 512 → 2402) | 14 | 10 % |
| ISTFT | 7.4 | 5 % |
| Homosolver (BERT) | 4.7 | 3 % |
| Accentor and text frontend | 0.3 | <1 % |

Inside the backbone about 62 % are the GEMMs (`pwconv1`/`pwconv2`). GELU (erf) was
about 31 %; the CPU path now uses a parallel polynomial approximation (max error
<1e-6, covered by `gelu_matches_gelu_erf_on_cpu`), other devices keep `gelu_erf`.
LayerNorm, layout copies and the depthwise conv together are about 4 %; the layout
stays NTC. The hand-written depthwise conv is roughly eleven times faster than
`conv1d(groups = 512)`, because candle splits the groups into 512 separate
convolutions.

### Ukrainian (`v5_cis_base_nostress`, `ukr_igor`)

Gemessen am 2026-12-16 auf Apple Silicon (12 Kerne, 32 GiB), macOS 27.3,
rustc 1.100.1, candle 0.11.1 (Median aus 55 Läufen, 5 Runden, je 2 Aufwärmläufe,
erster Metal-Prozess verworfen), Stimme `ukr_igor`, ohne `stress_dict.tsv`.
Eingaben: kurz = 34 Zeichen (2,74 s Audio), lang = 307 Zeichen (24,11 s),
Corpus = erste 20 Zeilen von `tests/corpus_uk.txt` (757 Zeichen, 53,13 s,
parallele Chunks).

| Eingabe | CPU ms | Metal ms | RTF CPU | RTF Metal | Faktor CPU / Metal |
|---|---:|---:|---:|---:|---:|
| kurz | 54,5 | 8,6 | 0,0199 | 0,0032 | 6,32× |
| lang | 417,1 | 60,4 | 0,0173 | 0,0025 | 6,90× |
| Corpus, parallel | 333,1 | 173,0 | 0,0063 | 0,0033 | 1,93× |

Methodik, Streubereiche und Rundenmediane: [docs/messungen-uk.md](docs/messungen-uk.md),
Rohdaten: [docs/messungen-uk-rohdaten.json](docs/messungen-uk-rohdaten.json).
Die ukrainischen Zahlen sind wegen Modell, Stimme und Texten nicht direkt mit der
historischen russischen Messreihe oben vergleichbar.

### All model families (2026-12-16)

A comparable CPU/Metal measurement of `v5_ru`, `v4_ua` and `mykyta_v2` with
`benches/sbench.rs` (short, long, parallel corpus; seed 176; warm Metal and
cold-start mykyta Metal) is in
[docs/messungen-familien.md](docs/messungen-familien.md), with raw runs in
[docs/messungen-familien-rohdaten.json](docs/messungen-familien-rohdaten.json).
It records warm Metal speedups for v5 and mykyta_v2, the CPU/Metal split for
v4_ua, and that the first cold Metal synthesis pays the shader compilation and
`DeviceChoice::Auto` therefore stays on the CPU.

## WebAssembly

`wasm/` is a separate workspace with a `wasm-bindgen` bridge for the Ukrainian
`v5_cis_base_nostress`, `v4_ua` and `mykyta_v2` exports. It reads the model files
from byte buffers through `Silero::load_uk_from_parts` (v5),
`Silero::load_v4_ua_from_parts` (v4) and `Silero::load_mykyta_v2_from_parts`
(mykyta_v2), splits the text with `split_chunks`, and synthesizes one chunk per
`next_chunk` call so a worker can yield between chunks. `prepare` filters out
chunks without speakable text using the model alphabet, so its chunk count
matches the chunks `next_chunk` yields; for Ukrainian voices it accounts for
Ukrainian input normalization, so a chunk such as `I.` (Latin `I` becoming
`І`) is kept. For `mykyta_v2`, `prepare` caps the requested chunk limit at 100
codepoints, matching the native chunking.

For v5, the constructor takes config, acoustic, `istft_window.safetensors`,
`accentor.safetensors` and `ngrams.txt`; `loadUkWithDictionary(config, acoustic,
istft_window, accentor, ngrams, dictionary)` additionally attaches a UTF-8
`stress_dict.tsv`. For v4, use `loadV4(config, acoustic)` or
`loadV4WithDictionary(config, acoustic, dictionary)`.
`loadV4WithDictionaryAndAccentor(config, acoustic, accentor, ngrams,
dictionary)` also stresses unknown words with two or more vowels, for `v4_ua`
and the hybrid. For mykyta_v2 use
`loadV2(config, acoustic)` or `loadV2WithDictionary(config, acoustic,
dictionary)`. `hasAccentorFor(voice)` and `voices()` (JSON array) expose the
accentor gating and speaker list; `warnings(text, voice)` returns a JSON array
of Ukrainian input warnings (empty for Russian or unknown voices); `prepare`
rejects an unknown voice and a known voice for which a loaded language-gated
accentor does not apply. The constructor rejects v4/mykyta packages.

The optional Ukrainian `stress_dict.tsv` is 12.1 MB raw (542,260 entries,
1.94 MB gzip / 1.54 MB zstd) and adds about 43 ms to a native model load. It is
an optional asset for the dictionary loaders, not part of the WASM module
itself: fetch and decompress it lazily, then pass the UTF-8 text to
`loadUkWithDictionary`, `loadV4WithDictionary`,
`loadV4WithDictionaryAndAccentor` or `loadV2WithDictionary`.

The accentor for unknown words needs two more assets:
`accentor.safetensors` (8,438,448 bytes) and `ngrams.txt` (1,114,168 bytes).
Together they are 9,552,616 bytes raw and about 2.8 MB with gzip. Configure the
server to compress `.safetensors` files. Otherwise it sends them raw.

```sh
cargo build --manifest-path wasm/Cargo.toml \
    --target wasm32-unknown-unknown --release
```

The module is written to
`wasm/target/wasm32-unknown-unknown/release/silero_v5_candle_wasm.wasm`; run
`wasm-bindgen` or `wasm-pack` to generate the JavaScript glue.

## License

The Rust port and the repository's original contents are licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); the full
text is [`LICENSE`](LICENSE). Copyright (c) 2026 Nazar Kulyk; portions
Copyright (c) Silero Team. [`NOTICE`](NOTICE) lists the ported components,
upstream sources and the components that use a different license.
[`legal/`](legal/) contains the license texts for the redistributed components;
the external runtime links are in the table.

| Component | License | License text |
|---|---|---|
| Rust crate, CLI, tests, examples, bench, docs | CC BY-NC-SA 4.0 | [`LICENSE`](LICENSE) |
| `v5_ru`, `v5_cis_ext`, `v5_6_ru` weights | CC BY-NC-SA 4.0 | not distributed; see [`NOTICE`](NOTICE) |
| `v4_ua` weights | CC BY-NC-SA 4.0 | not distributed; see [`NOTICE`](NOTICE) |
| `mykyta_v2` weights | CC BY-NC-SA 4.0 | not distributed; see [`NOTICE`](NOTICE) |
| `v5_cis_base_nostress` weights | MIT | [`legal/MIT-silero-cis.txt`](legal/MIT-silero-cis.txt) |
| Ukrainian accentor port (`silero-stress`) | MIT | [`legal/MIT-silero-stress.txt`](legal/MIT-silero-stress.txt) |
| optional Piper voice `uk_UA-tetiana-high` (not in the repo), trained on `ukrainian-tts-datasets` | Apache-2.0 | [`legal/Apache-2.0.txt`](legal/Apache-2.0.txt) |
| optional Piper runtime `piper-tts` + espeak-ng (external, not distributed) | GPL-3.0-or-later | [Piper COPYING](https://github.com/OHF-Voice/piper1-gpl/blob/main/COPYING); [espeak-ng COPYING](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING) |
| `tests/data/stress_hard*.json`, `tests/data/stress_eval_uk.json`, results, `tests/corpus_uk.txt` | CC BY-SA 4.0 | [`legal/CC-BY-SA-4.0.txt`](legal/CC-BY-SA-4.0.txt) |
| optional `stress_dict.tsv` (not in the repo) | CC BY-SA 4.0 | [`legal/CC-BY-SA-4.0.txt`](legal/CC-BY-SA-4.0.txt) |

The MIT-licensed portions remain available under MIT; their notices are
retained in `legal/`. The CC BY-SA 4.0 data is a separate component and is
not relicensed under the crate's CC BY-NC-SA 4.0 license.

GitHub's license detector reports "Other" for this repository because
CC BY-NC-SA 4.0 is not in GitHub's recognized license list (the upstream
Silero repository shows the same). The SPDX identifier is declared in
`Cargo.toml` as `CC-BY-NC-SA-4.0`, and `LICENSE` is the authoritative text.
