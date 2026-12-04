# Messungen: ukrainisches Silero (`v5_cis_base_nostress`)

Lies das, wenn du Synthesezeiten oder den RTF des ukrainischen Pfads brauchst.
Russische Referenz: [README §Performance](../README.md#performance),
[messungen.html](messungen.html), [messungen-rohdaten.json](messungen-rohdaten.json).
Rohdaten dieser Messung: [messungen-uk-rohdaten.json](messungen-uk-rohdaten.json).

## Aufbau

- 2026-12-05, Apple M1 (8 Kerne, 16 GiB), macOS 27.2.1, rustc 1.100.0, candle 0.11.1,
  Commit `f4728be` plus Arbeitsbaum (`benches/sbench.rs`, `tests/corpus_uk.txt`).
- Modell `models/silero-v5-cis-base-nostress`, Stimme `ukr_igor`, ohne `stress_dict.tsv`;
  der ukrainische Akzentor kommt aus dem Paket.
- Messprogramm `benches/sbench.rs`:
  `SILERO_LANG=uk cargo bench --bench sbench -- run <cpu|metal> short,long,corpus`.
  5 Runden à 11 Läufe, je Prozess zwei Aufwärmläufe; der erste Metal-Prozess
  (Shader-Kompilierung) wurde verworfen. Median aus 55 Läufen, RTF = Zeit / Audiodauer.
- Eingaben: kurz = 34 Zeichen (2,74 s Audio), lang = 307 Zeichen (24,11 s, ein Chunk),
  Corpus = die ersten 20 Zeilen von `tests/corpus_uk.txt` (757 Zeichen, 53,13 s,
  parallele Chunks über `synthesize_text`).
- `tests/corpus_uk.txt` enthält die ersten 20 Sätze aus
  `tests/data/stress_hard60_uk.json`. Das sind ukrainische Hard-Case-Sätze, keine
  russischen; das Audio ist deshalb länger als beim russischen Corpus gleicher Zeichenzahl.

## Ergebnis

| Eingabe | CPU ms | Metal ms | RTF CPU | RTF Metal | Faktor CPU / Metal |
|---|---:|---:|---:|---:|---:|
| kurz (34 Zeichen, 2,74 s) | 49,4 | 30,4 | 0,0180 | 0,0111 | 1,63× |
| lang (307 Zeichen, 24,11 s) | 334,9 | 242,1 | 0,0139 | 0,0100 | 1,38× |
| Corpus, parallel (757 Zeichen, 53,13 s) | 616,7 | 550,9 | 0,0116 | 0,0104 | 1,12× |

Metal ist bei einem einzelnen Chunk deutlich schneller; beim Corpus mit parallelen
Chunks liegen beide dicht beieinander. Die Streuung ist auf Metal größer, und die
ersten Runden sind langsamer (Shader-Cache und Takt): die Rundenmediane fallen von
35,2 / 34,0 / 30,4 / 27,7 / 27,8 ms (kurz) und 741 / 640 / 551 / 522 / 525 ms
(Corpus). Der Median über alle 55 Läufe ist für Metal damit konservativ.

| Eingabe | CPU min–max | Metal min–max |
|---|---|---|
| kurz | 48,1–70,8 ms | 26,4–44,3 ms |
| lang | 328,5–369,4 ms | 210,3–396,3 ms |
| Corpus | 587,1–811,3 ms | 506,1–775,7 ms |

Die russischen und ukrainischen Zahlen sind nicht direkt vergleichbar: anderes Modell,
andere Stimme, andere Texte und damit andere Audiodauern. Innerhalb dieser Messung
gelten dieselben Bedingungen für CPU und Metal.
