# Messungen: Modellfamilien (`v5_ru`, `v4_ua`, `mykyta_v2`)

Lies das, wenn du CPU- und Metal-Synthesezeiten der drei Modellfamilien
vergleichst. Russische Referenz: [README §Performance](../README.md#performance),
[messungen.html](messungen.html), [messungen-rohdaten.json](messungen-rohdaten.json).
Ukrainisch v5: [messungen-uk.md](messungen-uk.md),
[messungen-uk-rohdaten.json](messungen-uk-rohdaten.json).
Rohdaten dieser Messung: [messungen-familien-rohdaten.json](messungen-familien-rohdaten.json).

## Aufbau

- 2026-12-16, Apple Silicon (12 Kerne, 32 GiB), macOS 27.3, rustc 1.100.1, candle 0.11.1,
  Version 0.4.0 mit Arbeitsbaum (Benchmarks und Doku).
- Modelle mit vorhandenem `stress_dict.tsv`: `models/silero-v5-ru`,
  `models/silero-v4-ua` (Stimme `mykyta`), `models/mykyta-v2` (Stimme `mykyta`).
- Messprogramm `benches/sbench.rs`, jeweils zwei Aufwärmläufe pro Prozess:
  `SILERO_LANG=ru RUNS=5 cargo bench --bench sbench -- run <cpu|metal> short,long,corpus`,
  `SILERO_LANG=v4 RUNS=5 ...`, `SILERO_LANG=mykyta RUNS=5 ... run cpu ...`,
  `SILERO_LANG=mykyta RUNS=3 ... run metal ...`. Median der `RUNS` Läufe je Serie.
- Eingaben: `short` = 32 Zeichen (2,14 s bei v5, 1,91 s bei v4, 1,84 s bei mykyta),
  `long` = 305 Zeichen ein Chunk (22,01 s / 23,09 s / 12,50 s; mykyta kappt bei
  600 000 Samples), `corpus` = erste 20 Zeilen von `tests/corpus.txt` bzw.
  `tests/corpus_uk.txt` über `synthesize_text` (58,54 s / 60,64 s / 58,88 s).
  Die unterschiedlichen Audiodauern ergeben sich aus den Modellen und Texten.
  Die `mykyta_v2`-Serien liefen mit dem aktuellen Dropout-Seed 176.

## Ergebnis

| Modell | Eingabe | CPU ms | Metal ms | RTF CPU | RTF Metal |
|---|---|---:|---:|---:|---:|
| `v5_ru` (`baya`) | kurz | 42,1 | 9,9 | 0,0197 | 0,0046 |
| `v5_ru` | lang | 357,9 | 84,9 | 0,0163 | 0,0039 |
| `v5_ru` | Corpus, parallel | 334,5 | 184,0 | 0,0057 | 0,0031 |
| `v4_ua` (`mykyta`) | kurz | 48,6 | 29,4 | 0,0254 | 0,0154 |
| `v4_ua` | lang | 539,3 | 359,9 | 0,0234 | 0,0156 |
| `v4_ua` | Corpus, parallel | 583,0 | 730,1 | 0,0096 | 0,0120 |
| `mykyta_v2` (`mykyta`) | kurz | 380,0 | 190,9 | 0,2068 | 0,1039 |
| `mykyta_v2` | lang | 2 964,5 | 1 447,6 | 0,2372 | 0,1158 |
| `mykyta_v2` | Corpus, parallel | 5 944,4 | 5 937,8 | 0,1010 | 0,1009 |

Die v5-Zahlen dieser Messung sind wegen der kürzeren Serie (`RUNS=5`) und der
geänderten Prozessumgebung nicht direkt mit der 55-Lauf-Tabelle der ukrainischen
Messung vergleichbar; innerhalb dieser Messung gelten CPU und Metal dieselben
Bedingungen.

## mykyta_v2 Metal: kalt und warm

`DeviceChoice::Auto` bleibt für `mykyta_v2` auf der CPU, weil ein frischer
Metal-Prozess die Shader einmalig übersetzt. Gemessen mit dem CLI auf 1,84 s
Audio (`"Я любл+ю нос+ити в+оду."`):

| Lauf | Laden | Synthese | RTF |
|---|---:|---:|---:|
| CPU | 0,14 s | 0,41 s | 0,224 |
| Metal, erster Lauf im frischen Prozess | 3,01 s | 3,91 s | 2,129 |
| Metal, warmer Lauf | 0,11 s | 0,24 s | 0,133 |

Warm ist Metal für kurze und lange Texte deutlich schneller; beim parallelen
Corpus liegen beide nahezu gleich (Tabelle oben). `--device metal` bzw.
`SILERO_DEVICE=metal` wählt den warmen GPU-Pfad bewusst.
