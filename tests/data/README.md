# Hard-case stress suites

`stress_hard60.json` and `stress_hard60_uk.json` contain the 60 Russian and
60 Ukrainian hard-case sentences; `stress_hard60_results.json` and
`stress_hard60_uk_results.json` contain the recorded results; `accept` lists
accepted stress variants for a target.
`tests/corpus_uk.txt` contains the first 20 sentences of the Ukrainian suite
and is covered by the same license.

`stress_eval_uk.json` is a held-out 60-sentence Ukrainian evaluation set in ten
categories (mobile stress, verb classes, past tense, plural, clitics,
apostrophe/ґ, loanwords, proper names, homographs). Its non-homograph targets
match the Wiktionary-derived dictionary; the six homographs intentionally use
the reading the single-entry dictionary does not store (`атл+ас`, `орг+ан`,
`брат+и`, `плач+у`, `п+оля`, `жил+а`). Do not use it to tune the context
rules in `src/text/homographs_uk.rs`; report it with `scripts/eval_stress_uk.py`.
Since 2026-12-23 the rules cover its homographs by design, so it is a regression
suite for them and no longer a held-out measurement.

`stress_homographs_uk_dev.json` and `stress_homographs_uk_heldout.json` contain
260 sentences each: 130 readings of Ukrainian homographs (genitive singular versus
nominative plural, pronouns with and without a preposition, lexical homographs),
two sentences per reading and file. Use the dev file to work on the rules. Do not
read the errors of the held-out file while tuning. A language model (Claude Sonnet)
wrote sentences and gold marks without seeing the rules; no native speaker has
reviewed them. The gold follows the prescriptive norm, for example `дві рук+и`.
All stress data here is CC BY-SA 4.0.

## License

CC BY-SA 4.0: <https://creativecommons.org/licenses/by-sa/4.0/>
Full text: [`../../legal/CC-BY-SA-4.0.txt`](../../legal/CC-BY-SA-4.0.txt).

This data is a separate component and is not covered by the crate's
CC BY-NC-SA 4.0 license.

## Sources and modifications

- Stress data derived from Wiktionary (<https://www.wiktionary.org>), with the
  per-case `source` field pointing at the relevant page, and from
  <https://github.com/eugenysilin/russian-ukrainian-stress-data> (CC BY-SA 4.0).
- Additional checks against Gramota.ru and the Avanesov orthoepic dictionary.
- The sentence contexts and gold annotations were written for this project.
- The data is a selection, normalization and re-annotation of the sources;
  modifications are marked by the `gold`, `category`, `note` and `source`
  fields.
- `u45` (`автобус`) additionally accepts the Wiktionary dictionary variant
  `авт+обус` in its `accept` list; the gold `автоб+ус` remains from the
  Ukrainian Wiktionary annotation.
- `stress_eval_uk.json` was written for this project on 2026-12-16 as a
  held-out check; the non-homograph gold marks were cross-checked against the
  generated `stress_dict.tsv`, and the homograph gold marks follow the sense
  described in each `note`.

Attribution: Wiktionary contributors and the Silero Team for the upstream
stress data.
