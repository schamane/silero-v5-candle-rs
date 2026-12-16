# Messungen: ukrainisches Silero (`v5_cis_base_nostress`)

Lies das, wenn du Synthesezeiten oder den RTF des ukrainischen Pfads brauchst.
Russische Referenz: [README §Performance](../README.md#performance),
[messungen.html](messungen.html), [messungen-rohdaten.json](messungen-rohdaten.json).
Rohdaten dieser Messung: [messungen-uk-rohdaten.json](messungen-uk-rohdaten.json).

## Aufbau

- 2026-12-16, Apple Silicon (12 Kerne, 32 GiB), macOS 27.3, rustc 1.100.1, candle 0.11.1,
  Commit `6bdbe8e` plus Arbeitsbaum (Docs).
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
| kurz (34 Zeichen, 2,74 s) | 54,5 | 8,6 | 0,0199 | 0,0032 | 6,32× |
| lang (307 Zeichen, 24,11 s) | 417,1 | 60,4 | 0,0173 | 0,0025 | 6,90× |
| Corpus, parallel (757 Zeichen, 53,13 s) | 333,1 | 173,0 | 0,0063 | 0,0033 | 1,93× |

Metal ist bei einem einzelnen Chunk deutlich schneller (6,32× kurz, 6,90× lang);
beim Corpus mit parallelen Chunks bleibt ein Faktor von 1,93×. Die Streuung ist auf
Metal größer; die Rundenmediane liegen bei 8,5 / 8,7 / 8,5 / 8,8 / 8,5 ms (kurz),
61,8 / 57,9 / 80,1 / 69,5 / 59,4 ms (lang) und 209 / 173 / 170 / 186 / 169 ms
(Corpus). Der Median über alle 55 Läufe glättet diese Ausreißer.

| Eingabe | CPU min–max | Metal min–max |
|---|---|---|
| kurz | 50,9–61,7 ms | 8,3–10,7 ms |
| lang | 390,8–433,2 ms | 57,6–87,7 ms |
| Corpus | 313,4–365,0 ms | 161,4–242,7 ms |

Die russischen und ukrainischen Zahlen sind nicht direkt vergleichbar: anderes Modell,
andere Stimme, andere Texte und damit andere Audiodauern. Innerhalb dieser Messung
gelten dieselben Bedingungen für CPU und Metal.

## v4_ua (historische Zusatzmessung)

Historische Messung vom 2026-12-10 (ältere Messreihe, nicht Teil der Messung vom
2026-12-16): Modell `models/silero-v4-ua`, Stimme `mykyta`, `SILERO_LANG=v4`, sonst
dieselbe Methodik (kurz = 1,91 s Audio, lang = 23,09 s, Corpus = 60,64 s). Rohdaten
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
Läufen 1,18–1,20 GiB (Median 1,19 GiB, Rohdaten unter `v4.rss`). Deshalb nutzt v4_ua vier Chunks
(`src/lib.rs`, R-TTS-38).
