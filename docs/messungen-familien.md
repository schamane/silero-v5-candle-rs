# Messungen: Modellfamilien (`v5_ru`, `v4_ua`, `mykyta_v2`)

Lies das, wenn du CPU- und Metal-Synthesezeiten der drei Modellfamilien
vergleichst. Russische Referenz: [README §Performance](../README.md#performance),
[messungen.html](messungen.html), [messungen-rohdaten.json](messungen-rohdaten.json).
Ukrainisch v5: [messungen-uk.md](messungen-uk.md),
[messungen-uk-rohdaten.json](messungen-uk-rohdaten.json).
Rohdaten dieser Messung: [messungen-familien-rohdaten.json](messungen-familien-rohdaten.json).

## Aufbau

- 2026-12-15, Apple M1 (8 Kerne, 16 GiB), macOS 27.3, rustc 1.100.1, candle 0.11.1,
  Version 0.4.0 mit Arbeitsbaum (Benchmarks und Doku).
- Modelle mit vorhandenem `stress_dict.tsv`: `models/silero-v5-ru`,
  `models/silero-v4-ua` (Stimme `mykyta`), `models/mykyta-v2` (Stimme `mykyta`).
- Messprogramm `benches/sbench.rs`, jeweils zwei Aufwärmläufe pro Prozess:
  `SILERO_LANG=ru RUNS=5 cargo bench --bench sbench -- run <cpu|metal> short,long,corpus`,
  `SILERO_LANG=v4 RUNS=5 ...`, `SILERO_LANG=mykyta RUNS=5 ... run cpu ...`,
  `SILERO_LANG=mykyta RUNS=3 ... run metal ...`. Median der `RUNS` Läufe je Serie.
- Eingaben: `short` = 32 Zeichen (2,14 s bei v5, 1,91 s bei v4, 1,88 s bei mykyta),
  `long` = 305 Zeichen ein Chunk (22,01 s / 23,09 s / 12,50 s; mykyta kappt bei
  600 000 Samples), `corpus` = erste 20 Zeilen von `tests/corpus.txt` bzw.
  `tests/corpus_uk.txt` über `synthesize_text` (58,54 s / 60,64 s / 58,84 s).
  Die unterschiedlichen Audiodauern ergeben sich aus den Modellen und Texten.
  Die `mykyta_v2`-Serien liefen am 2026-12-15 noch mit dem damaligen
  Dropout-Seed 1; seit 2026-12-16 ist Seed 176 der Default (Länge und Latenz
  ändern sich dadurch leicht).

## Ergebnis

| Modell | Eingabe | CPU ms | Metal ms | RTF CPU | RTF Metal |
|---|---|---:|---:|---:|---:|
| `v5_ru` (`baya`) | kurz | 48,2 | 9,8 | 0,0226 | 0,0046 |
| `v5_ru` | lang | 435,5 | 91,1 | 0,0198 | 0,0041 |
| `v5_ru` | Corpus, parallel | 379,8 | 182,8 | 0,0065 | 0,0031 |
| `v4_ua` (`mykyta`) | kurz | 57,4 | 20,4 | 0,0300 | 0,0107 |
| `v4_ua` | lang | 643,6 | 265,6 | 0,0279 | 0,0115 |
| `v4_ua` | Corpus, parallel | 683,4 | 644,2 | 0,0113 | 0,0106 |
| `mykyta_v2` (`mykyta`) | kurz | 452,0 | 196,4 | 0,2411 | 0,1047 |
| `mykyta_v2` | lang | 3 409,9 | 1 459,6 | 0,2728 | 0,1168 |
| `mykyta_v2` | Corpus, parallel | 6 381,8 | 6 348,2 | 0,1085 | 0,1079 |

Die v5-Zahlen dieser Messung sind wegen der geänderten Prozessumgebung nicht
direkt mit der älteren 55-Lauf-Tabelle in der README vergleichbar; innerhalb
dieser Messung gelten CPU und Metal dieselben Bedingungen.

## mykyta_v2 Metal: kalt und warm

`DeviceChoice::Auto` bleibt für `mykyta_v2` auf der CPU, weil ein frischer
Metal-Prozess die Shader einmalig übersetzt. Gemessen mit dem CLI auf 1,88 s
Audio (`"Я любл+ю нос+ити в+оду."`):

| Lauf | Laden | Synthese | RTF |
|---|---:|---:|---:|
| CPU | 0,07 s | 0,46 s | 0,247 |
| Metal, erster Lauf im frischen Prozess | 3,41 s | 3,96 s | 2,113 |
| Metal, warmer Lauf | 0,12 s | 0,26 s | 0,137 |

Warm ist Metal für kurze und lange Texte deutlich schneller; beim parallelen
Corpus liegen beide nahezu gleich (Tabelle oben). `--device metal` bzw.
`SILERO_DEVICE=metal` wählt den warmen GPU-Pfad bewusst.
