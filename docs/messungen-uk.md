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

## v4_ua (experimentell)

Zusätzliche Messung vom 2026-12-10 auf demselben M1: Modell
`models/silero-v4-ua`, Stimme `mykyta`, `SILERO_LANG=v4`, sonst dieselbe
Methodik (kurz = 1,91 s Audio, lang = 23,09 s, Corpus = 60,64 s). Rohdaten
stehen unter `v4` in [messungen-uk-rohdaten.json](messungen-uk-rohdaten.json).

| Upsample-Pfad | kurz ms | lang ms | Corpus ms |
|---|---:|---:|---:|
| `padding`/`output_padding` (alt) | 90,2 | 1088,5 | 1221,5 |
| `padding = 0` + `narrow` (neu) | 90,9 | 1118,8 | 1212,6 |
| alt, `accelerate` | 85,5 | 1056,6 | 1285,1 |
| neu, `accelerate` | 83,7 | 1077,2 | 1201,8 |

Der erwartete große CPU-Gewinn bleibt aus: die vier transponierten Faltungen
sind nur ein kleiner Teil der v4-FLOPs, die ResBlock-Convs mit Kernel 11
dominieren. Der neue Pfad bleibt trotzdem drin, weil er candles col2im/GEMM
nutzt und die Goldens unverändert bestehen; die Messung ist als neutrale
A/B-Referenz dokumentiert.

Speicher (Corpus, `synthesize_text`): Entwicklungsmessung 1,73 GiB Peak mit 8
parallelen Chunks und 0,84 GiB mit 2; der aktuelle 4-Thread-Default maß in drei
Läufen 1,17–1,20 GiB (Median 1,19 GiB, Rohdaten unter `v4.rss`). Deshalb nutzt v4_ua vier Chunks
(`src/lib.rs`, R-TTS-38).
