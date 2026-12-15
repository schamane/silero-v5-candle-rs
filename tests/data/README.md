# Hard-case stress suites

`stress_hard60.json` and `stress_hard60_uk.json` contain the 60 Russian and
60 Ukrainian hard-case sentences; `stress_hard60_results.json` and
`stress_hard60_uk_results.json` contain the recorded results; `accept` lists
accepted stress variants for a target.
`tests/corpus_uk.txt` contains the first 20 sentences of the Ukrainian suite
and is covered by the same license.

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

Attribution: Wiktionary contributors and the Silero Team for the upstream
stress data.
