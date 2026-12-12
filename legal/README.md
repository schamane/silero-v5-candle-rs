# License texts

The primary license of this repository is CC BY-NC-SA 4.0, in
[`../LICENSE`](../LICENSE).

| File | Applies to |
|---|---|
| [`../LICENSE`](../LICENSE) | Rust crate, CLI, tests, examples, bench and docs |
| [`MIT-silero-stress.txt`](MIT-silero-stress.txt) | Ukrainian accentor ported from `silero-stress` |
| [`MIT-silero-cis.txt`](MIT-silero-cis.txt) | `v5_cis_base` / `v5_cis_base_nostress` model packages (not distributed) |
| [`Apache-2.0.txt`](Apache-2.0.txt) | optional Piper voice `uk_UA-tetiana-high` (not distributed) and its `ukrainian-tts-datasets` training data |
| [`CC-BY-SA-4.0.txt`](CC-BY-SA-4.0.txt) | `tests/data/stress_hard*.json`, `tests/corpus_uk.txt` and the optional `stress_dict.tsv` |

The MIT and Apache texts are included verbatim from the upstream
repositories. The CC BY-NC-SA 4.0 text is the unmodified Creative Commons legal
code. The optional Piper runtime (`piper-tts`) and espeak-ng are
GPL-3.0-or-later external dependencies; they are installed by the user and are
not distributed with this repository. Upstream texts:
<https://github.com/OHF-Voice/piper1-gpl/blob/main/COPYING> and
<https://github.com/espeak-ng/espeak-ng/blob/master/COPYING>.

GitHub's license detector reports "Other" for this repository because
CC BY-NC-SA 4.0 is not in GitHub's recognized license list (the upstream
Silero repository shows the same). The SPDX identifier is declared in
`Cargo.toml` as `CC-BY-NC-SA-4.0`; `LICENSE` is the authoritative text.
