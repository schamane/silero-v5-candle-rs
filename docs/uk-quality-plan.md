# Ukrainian quality plan: voice, pronunciation, stress

Status: 2026-12-16. Scope: the Ukrainian path (`v5_cis_base_nostress`, optional
`v5_cis_ext`), native and WASM. The Russian path must not change behaviour.

**Status 2026-12-16:** P1 WASM voice gating and input handling are implemented:
`prepare` rejects voices without a matching accentor, `hasAccentorFor`/`voices`
expose the query, Ukrainian input normalizes `U+0301` to `+` and Latin `i`/`I`
to `і`/`І`, and `input_warnings`/`warnings` report Russian-only letters, other
Latin letters, digits, `U+0301` and Latin `i`. P2/P4 dictionary and homograph
layers now also cover the v5 Ukrainian accentor (`Silero::load` auto-loads
`stress_dict.tsv`, `with_ukrainian_dictionary` attaches one), and the mykyta_v2
hard suite reaches 60/60. The full-token hyphen lookup and the `його/її слова`
false positive are fixed. P3 is available as an opt-in:
`StressOptions::skip_clitics` / `Silero::with_stress_options` (default `false`
keeps Python goldens exact; `stress_single_vowel = false` is testable), also on
dictionary-backed v4_ua/mykyta_v2, with CLI `--skip-clitics`; listening still
decides whether the player should enable it (`listening/clitics-exp.sh`,
`make listen-clitics`). The Piper female voice is available through both
`scripts/piper_uk.sh` and `silero --engine piper`. WASM can load v5, v4_ua and
mykyta_v2 (`new`, `loadUkWithDictionary`, `loadV4*`, `loadV2*`).
`loadV4WithDictionaryAndAccentor` also loads the accentor fallback for unknown
words (v4_ua and hybrid).

## Goal

Make Ukrainian output sound native rather than like a Russian speaker reading
Ukrainian, without weakening the existing port parity, latency or the Russian
path. Separate three questions:

1. **Voice/model**: does `ukr_igor`/`ukr_roman` (base) or an `ukr_*` voice from
   `v5_cis_ext` sound native?
2. **Stress**: does the accentor put `+` on the right vowel, and only where it
   belongs?
3. **Text frontend**: does the model receive Ukrainian letters and apostrophes,
   not Russian or Latin lookalikes?

The listening tool is `listening/generate-uk.sh` (`make listen-uk`). It writes
22 WAVs to `listening/uk/` and is the human acceptance test for every phase.

## Baseline (measured 2026-12-09)

| Check | Result |
|---|---|
| Accentor, 60 hard-case targets | 45/60 correct |
| Wiktionary `uk-stress-dict.gz` on the same targets | 60/60 covered, 55/60 correct |
| Accentor failures fixed by the dictionary | 10 of 15 |
| Base Ukrainian voices | `ukr_igor`, `ukr_roman` (plus `ru_*` twins) |
| Ext Ukrainian voices | `ukr_kateryna`, `ukr_lada`, `ukr_mykyta`, `ukr_oleksa`, `ukr_tetiana` |
| UTMOS base-nostress Ukrainian | 3.24 ± 0.04 (control 3.37 ± 0.01) |
| WASM bridge voice check | only `has_voice`; `ru_*` is accepted, accentor then skipped |

Known accentor errors include `руку` → `рук+у`, `воду` → `вод+у`,
`носити` → `н+осити`, `тобі` → `т+обі`, `Дніпро` → `дн+іпро`.
It also stresses single-vowel function words (`+я`, `з+а`, `д+о`, `+а`, `м+и`).

### Listening findings (2026-12-09)

- `ukr_igor` is clearly better than the `ru_igor` control, so the player is not
  using a `ru_*` voice.
- `manual-noaccent` is better than `auto`, so the accentor errors are real.
- But with correct stress, `нос+ити` still sounds like `н+асити`: unstressed
  `о` is reduced toward `а`. That is Russian vowel reduction (akanye), not a
  stress-placement error.
- The five `v5_cis_ext` voices sound somewhat more Ukrainian; all five are
  rendered under `listening/uk/vowels/`.
- Of the female `v5_cis_ext` voices, `ukr_lada` sounds best (listening,
  2026-12-10). It probably comes from the largest native dataset
  (Lada, about 10.6 h, egorsmkv/ukrainian-tts-datasets; inference, not
  confirmed by Silero). The ext/model license is CC BY-NC-SA 4.0.
- Dedicated `v4_ua` and `mykyta_v2` references are rendered under
  `listening/uk/dedicated/` with Python/Torch. They are the two best voices;
  the manual `+` variants are the reference, while the auto variants remain
  unacceptable. **`mykyta_v2` is now the chosen quality target** (E5: 5/5
  timbre, 5/5 naturalness); `v4_ua` remains the akanye reference (E1: 5/5) but
  sounds too synthetic (E5: 3/5). The mykyta_v2 port is in
  [`mykyta-v2-port.md`](mykyta-v2-port.md).

**Consequence:** the voice/model is now the primary quality problem. A stress
dictionary can fix `руку`/`воду`/`тобі`, but it cannot remove akanye. Do not
start with P2/P3 before the voice passes the "носити" test.

## Principles

- Gate every UK change by the voice prefix or `accentor.lang`, never globally.
- Keep explicit `+` marks authoritative.
- A dictionary is data, not code: generate it locally, do not commit it.
- A change is accepted only with the hard-suite score, the listening test and
  the existing golden tests. Golden tests compare against the Python accentor,
  so they prove parity, not native correctness.
- Do not start with fine-tuning. First remove avoidable errors from voice
  selection and stress; but do not invest in the stress dictionary while the
  voice still has Russian vowel reduction. Voice/model first, then stress and
  clitics.

## Phases

### P0 — Listening baseline (done)

`listening/generate-uk.sh` renders base/ext voices, a `ru_igor` control,
automatic vs explicit stress, and a no-accentor variant. Acceptance: the user
can hear which pair differs and can name the dominant problem.

### P1 — Voice guard and input validation (partially done)

- Done: `wasm/src/lib.rs` `prepare` rejects any voice for which a loaded
  language-gated accentor does not apply; `hasAccentorFor`/`voices` expose the
  query for player filtering, and `warnings(text, voice)` returns the input
  warnings as a JSON array.
- Done: Ukrainian input normalization maps `U+0301` after a Ukrainian vowel to
  `+` before that vowel and Latin `i`/`I` to `і`/`І` before dictionary lookup
  and the text frontend; `Silero::input_warnings` / `ukrainian_input_warnings`
  warn about Russian-only letters (`ы`, `э`, `ъ`, `ё`), other Latin letters,
  digits, `U+0301` and Latin `i`; the CLI prints the same `warning: ...` lines.
  The Russian path is unchanged.
- Open: log the exact voice string in the player and show the prepared text in
  debug.
- Open: decide the default voice for the player after P0: base or ext.

Acceptance: no `ru_*` voice in the Ukrainian player; a wrong voice fails loudly;
input warnings are visible; listening confirms the chosen default.

Effort: 0.5–1 day. Files: `wasm/src/lib.rs`, `src/config.rs`, `src/lib.rs`,
README/SPEC.

### P2 — Ukrainian stress dictionary (done)

- Data: `eugenysilin/russian-ukrainian-stress-data`,
  `data/uk-stress-dict.gz`, 542,259 entries, 12.1 MB raw / 1.9 MB gz,
  CC BY-SA 4.0. Generate `stress_dict.tsv`, do not commit it.
- Done: `scripts/export_stress_dict.py --lang uk` validates the Ukrainian vowel
  set (`аеєиіїоуюя`); `src/text/stress_dict.rs` parses with the matching
  by-language vowel predicate (`load`, `load_uk`, `from_uk_tsv`).
- Done: `UkrainianAccentor` holds an optional dictionary consulted after an
  explicit `+` and before the n-gram heads; `Silero::load` auto-loads
  `stress_dict.tsv`, `with_ukrainian_dictionary` attaches one, and
  `load_reference*` stays dictionary-free for the Python goldens.
- Done: WASM loaders `loadUkWithDictionary`, `loadV4WithDictionary` and
  `loadV2WithDictionary` exist.
- Done: `Silero::with_ukrainian_accentor` attaches the accentor fallback from
  memory (v4_ua and mykyta_v2). `loadV4WithDictionaryAndAccentor` exposes it in
  WASM for v4_ua and the hybrid. There is no mykyta_v2 WASM variant.
- Done (2026-12-17): measured the UK dictionary and WASM payload:
  `stress_dict.tsv` is 12,117,123 bytes (542,260 entries), 1,936,694 bytes gzip
  and 1,540,130 bytes zstd; the release WASM module is 3,973,671 bytes raw
  (708,936 bytes gzip). Parsing the dictionary adds about 43 ms to native model
  load (median 52.6 ms with versus 9.4 ms without, 11 runs, CPU,
  `models/mykyta-v2`). Decision: acceptable as an optional lazy-loaded asset;
  no pre-stress/no-restress mode is needed. If bundle space becomes a
  constraint, serve the zstd or gzip asset and decompress it before
  `loadUkWithDictionary`/`loadV4WithDictionary`/`loadV2WithDictionary`.

Acceptance (met): hard suite 60/60 with the dictionary (v5 without: 45/60;
mykyta_v2 without: 46/60); no regression on the normal corpus; explicit `+`
still wins; `make check` green. The P4 homographs and the apostrophe/`автобус`
cases are fixed and pinned by `tests/stress_hard.rs`.

Effort: 1–2 days native, +0.5–1 day WASM.

### P3 — Clitics and single-vowel policy (implemented; default decision open)

- Done: `src/text/accentor_uk.rs` has a Ukrainian clitic/function-word list;
  `StressOptions::skip_clitics` (default `false`) and `stress_single_vowel`
  are available through `Silero::with_stress_options` and apply to the v5
  accentor and dictionary-backed v4_ua/mykyta_v2/v5 paths. Explicit `+` still
  wins and tests cover both values. The CLI exposes `--skip-clitics`.
- Done: `stress_single_vowel = false` and the skip list are testable; the
  Python goldens remain unchanged while `skip_clitics` stays `false`.
- Done: `listening/clitics-exp.sh` (`make listen-clitics`) renders a blind A/B
  set with `mykyta_v2` + dictionary, default versus `--skip-clitics`, mapping
  in `listening/uk/clitics-map.tsv`.
- Open (2026-12-17): the blind listening set is generated in
  `listening/uk/clitics/` (mapping in `listening/uk/clitics-map.tsv`); choose
  the player/CLI default after listening. The default stays `false`.
- Do not simply strip all `+` marks: the CIS model was trained with stress
  marks; use listening and the hard suite.

Acceptance: no `+` on function words when the option is enabled; listening is
more natural; hard suite does not drop below 55/60.

Effort: 0.5–1 day. Files: `src/text/accentor_uk.rs`, tests.

### P4 — Homographs and context (done)

- Done: `src/text/homographs_uk.rs` has four cue-word rules for the hard-suite
  homographs (`замок`, `мука`, `слова`, `книжки`); explicit `+` wins and
  `mykyta_v2` reaches 60/60 with the dictionary. Possessive `його`/`її` before
  `слова` is not a standalone plural cue: `немає його слова` stays genitive
  singular (`сл+ова`); a plural verb or determiner is still needed for
  `слов+а`. `StressDictionary` first looks up a whole hyphenated token before
  the per-part lookup (1,681 multi-part entries in the local dictionary, e.g.
  `абу-дабі`); this is tested independently of the hard suite.
- BERT homograph solving was not ported; the rule table is sufficient for the
  current suite and keeps WASM small, but the held-out set shows the limit:
  all six unseen homographs fall back to the single dictionary reading.

Update 2026-12-23: the rules now cover pronouns after prepositions, about 60
genitive/plural nouns, lexical homographs and dictionary corrections (SPEC
R-TTS-47). Held-out homograph suite: 132/260 before, 239/260 after. The n-gram
accentor is an optional fallback for unknown words in `v4_ua`/`mykyta_v2`. Parts
loaders attach it with `Silero::with_ukrainian_accentor`.

Acceptance: 60/60 on the Ukrainian hard suite with dictionary; no false
positives on the normal corpus; rules covered by tests.

Effort: 1–2 days.

### P5 — Voice and model (priority; decision 2026-12-09)

`v4_ua` and `mykyta_v2` are the best-sounding variants; the auto variants are
not acceptable, explicit `+` marks are. `v4_ua` was the initial port target;
E5 selected `mykyta_v2` as the quality target:

| | `v4_ua` | `mykyta_v2` |
|---|---:|---:|
| Package size | 35 MB | 139 MB |
| Parameters | 6.8M | 34.6M |
| Acoustic | `tacotron` 5.85M | Tacotron2/LSTM 28.5M |
| Vocoder | v4 HiFi-GAN/PQMF, 0.5M | v2 waveform vocoder, 6.2M |
| Reuse of existing Rust acoustic | high | low |

`v4_ua` acoustic/predictor comparison against the v5 CIS export:

- `tacotron`: 112 common keys, 108 with identical shapes. Differences are the
  symbol rows (48 vs 85), speaker rows (3 vs 60), `lin` (128 vs 192) and the
  missing `energy_proj` in v4.
- `dur_predictor`: 54/56 identical shapes; v4 lacks `emotion_embedding`.
- `pitch_predictor`: 54/56 identical; v4 has `pitch_proj`, v5 removed it.
- `vocoder`: **0 common keys**. v4 uses a HiFi-GAN/PQMF vocoder (156 keys);
  v5 uses ConvNeXt + ISTFT (80 keys). This is the main port work.

Port work:

1. `scripts/export_silero_v4_ua.py`: read `/tmp/v4_ua.pt`, write `config.json`
   (48 symbols, 3 speaker rows, 48 kHz, no BERT, no accentor), the acoustic
   safetensors, the v4 vocoder tensors and Python goldens.
2. Add a `v4_ua` model family to `Config`/`Silero`: no homograph BERT, no
   accentor; stress must come from the caller (`+`) or a dictionary.
3. Reuse `Acoustic` with v4 dimensions and branche out `energy_proj`; adapt the
   pitch predictor's `pitch_proj`.
4. Implement the v4 HiFi-GAN/PQMF vocoder; verify the direct 48 kHz waveform
   against the Python package. This is the largest task.
5. Add the Ukrainian stress dictionary path (P2/P3) because `v4_ua` has no
   working auto-stress; do not ship the current auto accentor as the default.
6. Add goldens (tokens, tensors, audio), WASM loading of the 35 MB model,
   license/attribution, SPEC/README.

Status 2026-12-10: steps 1–5 and the WASM/golden part of step 6 are done.
`models/silero-v4-ua/` contains 382 tensors (35 MB), 48 ASCII symbols, 3 speaker
rows and two 48 kHz goldens; `golden/uk-0.wav` is bit-identical to the earlier
`v4_ua-manual` render. The Rust `Config` understands
`architecture`/`vocoder`/`mel_bins`, validates `source_symbols`/`transliteration`,
and `prepare_text_input` implements the v4 frontend. `Architecture` is the only
source for mel width and duration handling; `Acoustic` loads the v4 `lin=128`
path; `HifiGan` implements `conv_pre.1`, four zero-padded upsample stages,
twelve ResBlock2 kernels, SnakeBeta and the 4-band PQMF synthesis.
`Silero::load` selects the v5 or v4 vocoder by architecture;
`synthesize`/`synthesize_text` run v4 end-to-end. `Silero::load_v4_ua_from_parts`
loads v4 from `config.json` + `acoustic.safetensors`, and the WASM bridge exposes
`UkSilero.loadV4(config, acoustic)`; the v5 constructor rejects v4 packages and
the wasm32 build succeeds. The optional
Ukrainian `stress_dict.tsv` is generated with
`scripts/export_stress_dict.py --lang uk` and applied to source words before
transliteration; explicit `+` marks win. The unit test
`v4_ua_acoustic_matches_python` checks the acoustic path and vocoder;
`tests/golden_v4.rs` checks the complete text-to-audio path, the parts loader and
the dictionary against the Python goldens (`prepared` exact, audio within 1e-2).
Licence/attribution is recorded in `NOTICE`, `legal/` and README. WASM
dictionary loading is available as `loadV4WithDictionary`, and with the accentor
fallback as `loadV4WithDictionaryAndAccentor`; `tests/golden_v4.rs`
covers the v4 dictionary path, while `tests/stress_hard.rs` pins the v5 and
mykyta_v2 hard suites.

Status 2026-12-16: `mykyta_v2` (Tacotron2/LSTM + 48-kHz-HiFi-GAN/PQMF) is ported
end-to-end. `models/mykyta-v2/` contains the 48-kHz export (130 MiB), config and
a deterministic golden; `src/acoustic/tacotron2.rs`, `src/vocoder/hifigan_v2.rs`
and `run_mykyta_v2` implement the pipeline. The TorchScript prenet hardcodes
dropout in inference; the Rust port uses a fixed xorshift64* mask sequence
(seed 176). Golden diff 0,005146 (tolerance 1e-2); `mykyta_v2_metal_matches_cpu`
covers Metal (max. 4,59e-3) and `tests/mykyta_lengths.rs` covers the frame cap.
An optional `stress_dict.tsv`
is loaded before the mykyta_v2 text frontend (or attached with
`Silero::with_ukrainian_dictionary`); explicit `+` marks win. With the
dictionary plus four context rules in `src/text/homographs_uk.rs` the UK hard
suite reaches 60/60 instead of 46/60. WASM/parts loading is available with
`Silero::load_mykyta_v2_from_parts` and `loadV2`/`loadV2WithDictionary`; the
package is still ~130 MiB, so native CPU remains the default path.
Licence/attribution is in `NOTICE`, `legal/` and README. E1–E8 are documented
in `docs/akanye-experimente.md`.

Acceptance: `v4_ua` matches Python within the existing tolerances, the manual
stress sentence passes the "носити" test, and the WASM size stays below the
current CIS package.

Effort: roughly 3–5 days for config/acoustic/exporter; +1–2 days for the v4
vocoder and WASM. `mykyta_v2` is ported; WASM loaders exist, but at 130 MiB and
with a different Tacotron2 architecture the native CPU remains the default path.

Historical fallback: switching to the best `v5_cis_ext` voice would have been a
0.5–1 day change, but E4 rejected ext on quality and the same v5 acoustic model
still has some akanye.

### P6 — Verification and release (done 2026-12-16)

- Pin the hard-suite scores: 46/60 without dictionary, 60/60 with dictionary
  (mykyta_v2 and v5 attached dictionary; `tests/stress_hard.rs`).
- Run `make listen-uk`, `make check`, `make test-release*`; update SPEC and
  README; check `make check-docs`.
- Keep generated WAVs and `stress_dict.tsv` out of git.

### Held-out evaluation and dictionary audit (2026-12-16)

Added `tests/data/stress_eval_uk.json` (60 new sentences, ten categories,
including six homographs outside the four rules) and `scripts/eval_stress_uk.py`;
the file is held out and must not be tuned against. Baseline:

| Run | Targets | Notes |
|---|---:|---|
| v5 n-gram accentor (`ukr_igor`, no dictionary) | 53/60 | misses in mobile stress, past tense, plural, one homograph |
| Dictionary (`mykyta_v2`) | 54/60 | misses all six held-out homographs; non-homograph targets 100% |

Dictionary coverage on the held-out set: 60/60 targets, 80.5% of sentence word
tokens (236/293) and 87.4% of word types (221/253). The top missing frequent
words are mostly single-syllable function words (`на`, `у`, `до`, `він`, `за`,
`ми`, `не`, `в`, `я`, `і`), which also explains why clitic policy is audible;
the upstream table does not contain them.

`scripts/audit_stress_dict.py` compares a dictionary with a second stress list
or corpus/frequency files without modifying data. A read-only local comparison
of the 542,260-entry dictionary with the 2.93M-line lang-uk `stress.txt`
(2,852,325 marked entries) found 4,815 position conflicts and 18,730 entries
where the comparison has multiple readings among 475,943 common words;
2,376,382 comparison words are absent from our dictionary and 66,317 of ours
are absent there. Provenance check (2026-12-17):
`lang-uk/ukrainian-word-stress-dictionary` has no `LICENSE` file (GitHub reports
`license: null`) and its README attributes the data to ULIF's «Словники
України». The separate `lang-uk/ukrainian-word-stress` package is MIT-licensed
and bundles a derived `stress.trie`; that is the only documented open-license
distribution of this data, but the ULIF attribution still applies and the data
has not been adopted as a dictionary source. Until licensing is confirmed with
lang-uk/ULIF, keep the raw list as a read-only audit reference only.

## Decision gates

1. **Dedicated model**: `mykyta_v2` is the quality target (E5–E7); `v4_ua`
   remains the akanye reference and fallback. Both support explicit `+` marks
   and the optional UK dictionary.
2. **Ext voices**: Decided in E4/E8: ext voices were rejected as a quality
   path; Piper `uk_UA-tetiana-high` is the female production voice and
   `mykyta_v2` the male voice.
3. **Stress dictionary**: Implemented in P2/P3; required for `v4_ua` and
   optional for the v5/mykyta_v2 paths.
4. **Dictionary in WASM**: Accepted as an optional fetched asset (2026-12-17):
   12.1 MB raw / 542,260 entries, 1.94 MB gzip or 1.54 MB zstd, about 43 ms
   native parse overhead; no pre-stress/no-restress mode.

## Risks

- Wiktionary coverage is not a native-speaker gold; heteronyms remain.
- CC BY-SA 4.0 for the dictionary and CC BY-NC-SA 4.0 for ext need attribution and
  compatible distribution.
- The base model may simply have a Russian-accented Ukrainian voice; stress
  fixes cannot repair segmental quality.
- The accentor is a per-word n-gram model; a dictionary improves coverage but
  not context.
- Golden tests pin the Python accentor. Add separate quality tests instead of
  changing the goldens.
