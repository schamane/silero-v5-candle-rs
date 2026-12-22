# mykyta_v2 Port (Ukrainisch, 48 kHz)

Status: 2026-12-16 (Seed 176). Entscheidung nach den Akanye-Experimenten: `mykyta_v2`
gewinnt Timbre und Natürlichkeit (E5: 5/5), v4_ua ist zu synthetisch. Der
48-kHz-Pfad ist portiert: Config/Textfrontend, Tacotron2 und HiFi-GAN/PQMF
laufen end-to-end. v4_ua bleibt als Akanye-Referenz.

## Paket

- URL: `https://models.silero.ai/models/tts/ua/v22_mykyta_48k.pt`
- Größe: 133 MiB (139.082.455 Bytes), TorchScript-Package
- SHA-256: `75d7428b8f355412aa1b6811f4e9d866022208347cbddf0f12659f8c158e3c50`
- Stimme: `mykyta` (eine Stimme), 48 kHz
- 46 Symbole:
  `_~абвгдеёжзийклмнопрстуфхцчшьюяєіїґ +.,!?…:;–`
- Referenz-WAVs: `listening/uk/dedicated/mykyta_v2-{auto,manual}.wav`
  (Python/Torch, nicht bitgenau reproduzierbar, siehe Dropout)

## Status

- Export: `scripts/export_mykyta_v2.py` schreibt `models/mykyta-v2/config.json`
  und `acoustic.safetensors` (130 MiB, 138 Tensoren, nur 48-kHz-Zweig +
  Tacotron2).
- Rust: `Architecture::MykytaV2`, eigener Textfrontend-Pfad, `Tacotron2`
  (`src/acoustic/tacotron2.rs`), `HifiGanV2` (`src/vocoder/hifigan_v2.rs`),
  `run_mykyta_v2` in `src/lib.rs`.
- Golden: `scripts/mykyta_v2_golden.py` erzeugt dieselbe deterministische
  Dropout-Maskenfolge wie der Rust-Port (Seed 176; 148 Frames, 147 ausgeliefert,
  88.200 Samples); der End-to-End-Vergleich liegt bei max. **0,005146**
  (1e-2-Toleranz).
- E7-Hörtest: historisch gewann Seed 1 gegen Seed 2/6; nach einem erneuten
  Hörtest auf der finalen Pipeline (2026-12-16) ist **Seed 176 der Default**,
  weil sein emotionales Profil der E7-D-Referenz (nicht geseedete Python-Dropout-
  Aufnahme) am nächsten kommt. Der Golden-Test verwendet Seed 176.
- Latenz (Messtag 2026-12-16, Seed 176, `docs/messungen-familien.md`):
  warm CPU 0,38 s (RTF 0,207) bzw. warm Metal 0,19 s (RTF 0,104) für den
  kurzen Text; lang 2,96 s CPU bzw. 1,45 s Metal, Corpus parallel 5,94 s CPU
  bzw. 5,94 s Metal.
  Der erste Metal-Lauf in einem frischen Prozess bezahlt zusätzlich die
  Shader-Kompilierung (3,01 s Laden + 3,91 s erste Synthese für 1,84 s Audio),
  deshalb bleibt `DeviceChoice::Auto` für `mykyta_v2` auf der CPU; explizites
  `metal` nutzt den warmen GPU-Pfad.
- Metal: funktioniert; der Smoke-Test `mykyta_v2_metal_matches_cpu` vergleicht
  CPU und Metal und liegt mit Seed 176 bei max. **4,59e-3** (88.200 Samples,
  1e-2-Toleranz).
- Längen: `tests/mykyta_lengths.rs` prüft `Я.` (24.000 Samples), kurze Sätze mit
  leisem Ausklang statt Budgetschnitt, einen einzelnen Chunk mit 168 Zeichen
  (297.600 Samples, Deckel 600.000), die 100-Zeichen-Chunkung und die bitgleiche
  Übereinstimmung von `synthesize_text` mit der Aneinanderreihung von
  `synthesize_chunks`.
- Wörterbuch: Ein optionales `stress_dict.tsv` im Modellverzeichnis wird vor
  dem mykyta_v2-Textfrontend angewendet; explizite `+`-Marken gewinnen.
  Erzeugen mit
  `uv run scripts/export_stress_dict.py --lang uk /tmp/uk.gz \
  models/mykyta-v2/stress_dict.tsv`. Für einen bereits geladenen Port hängt
  `Silero::with_ukrainian_dictionary` ein TSV an. Vier Kontextregeln in
  `src/text/homographs_uk.rs` lösen die Homographen `замок`, `мука`, `слова`
  und `книжки` nur bei eindeutigen Signalwörtern; sonst gilt die
  Wörterbuchlesart. Tests: `mykyta_v2_file_dictionary_is_loaded_automatically`
  (nur wenn die Datei existiert) und
  `mykyta_v2_attached_dictionary_stresses_known_words`.
- Tests: `cargo test --release --test golden_mykyta_v2` → 6 bestanden
  (Golden-Diff 0,005146; Metal max. 4,59e-3; Wörterbuch, Toleranz 1e-2).
  `cargo test --release --test mykyta_lengths` → 6 bestanden.
- UK-Hard-Suite mit Wörterbuch: **60/60** (ohne Wörterbuch 46/60);
  `tests/stress_hard.rs::mykyta_hard_suite_keeps_60_of_60_with_dictionary`.
  Der Fall `автобус` akzeptiert zusätzlich die Wiktionary-Variante `авт+обус`.
  `Silero::accent_text` liefert für `mykyta_v2` quellnahen kleingeschriebenen
  Text mit Apostrophen und Satzzeichen; die Synthese filtert weiterhin auf das
  Modellalphabet.
- WASM/In-Memory: `Silero::load_mykyta_v2_from_parts` (plus `_with_device`)
  sowie `UkSilero.loadV2` / `loadV2WithDictionary`; das Paket bleibt mit
  ~130 MiB groß, weshalb die native CPU der Standardpfad bleibt.

### Dropout und Länge

Das TorchScript-Prenet ruft `functional.dropout(..., training=True)` hart auf,
auch in `eval()`. Ohne Dropout wird die Gate-Schleife degeneriert (kein
verständliches Audio); mit dem Paket-Dropout ist die Ausgabe stochastisch. Der
Rust-Port ersetzt den Dropout durch eine feste xorshift64*-Maskenfolge (Seed
176) und ist damit deterministisch. Der Decoder läuft bis das Gate über 0,5
steigt oder der Paketdeckel `tacotron2.max_decoder_steps = 1000` Frames
erreicht ist; für den Testtext stoppt Seed 176 nach 148 Frames (147
ausgeliefert). Ein Treffer des 1000-Frame-Limit ist ein Fehler statt stiller
Kürzung; kurze Sätze laufen bis zum Gate-Schluss und klingen aus. Das Paket
trimmt die Ausgabe auf `mel_lengths * 600` Samples.

## Architektur

### Textfrontend

`prepare_text_input` im Paket:

1. `text.lower()`
2. alle Zeichen außer `symbols[2:]` entfernen (also `_` und `~` raus)
3. Whitespace zu einem Leerzeichen, trimmen
4. wenn das letzte Zeichen nicht `.`, `!` oder `?` ist: `.` anhängen
5. `symbols[1]` (`~`) anhängen
6. Zeichen auf IDs abbilden

Kein `|`-Präfix (anders als v5/v4), keine Transliteration, kein Akzentor. Der
`+`-Stressmarker bleibt im Alphabet. `synthesize_text` teilt in 100-Zeichen-
Chunks; ein einzelner `synthesize`-Chunk bleibt ungeteilt und meldet am
1000-Frame-Limit einen Fehler statt still zu kürzen.

### Akustik (Tacotron2)

- `embedding`: 46 × 512
- Encoder: 3 × (Conv1d 512→512, kernel 5, padding 2, BatchNorm1d, ReLU,
  Dropout 0.5 im Training) + bidirektionaler LSTM 256 (Ausgabe 512)
- Decoder:
  - Prenet: Linear 128→256, ReLU, Dropout 0.5; Linear 256→256, ReLU, Dropout
  - Attention-RNN: LSTMCell 768→1024 (Prenet 256 + Context 512)
  - Location-Layer: Conv1d 2→32, kernel 31, padding 15; Linear 32→128
  - Attention: Query 1024→128, Memory 512→128, V 128→1, tanh, softmax,
    `bmm` über den Encoder-Speicher
  - Decoder-RNN: LSTMCell 1536→1024 (Attention-Hidden 1024 + Context 512)
  - Linear-Projektion 1536→128, Gate 1536→1
  - autoregressive Schleife bis Gate ≤ 0.5 oder 1000 Schritte
  - Postnet: 5 × (Conv1d 512→512/128, kernel 5, padding 2, BatchNorm, tanh),
    Restverbindung zum Mel
- Mel: 128 Bänder; ein Mel-Frame entspricht 600 Samples bei 48 kHz
- **Dropout-Quirk:** Das TorchScript-Prenet ruft
  `functional.dropout(..., training=True)` hart auf, auch in `eval()`. Die
  Python-Referenz ist deshalb stochastisch (gleicher Satz, unterschiedliche
  Länge/Audio). Der Rust-Port läuft ohne Dropout; bitgenaue Golden-Parität ist
  nicht möglich. Für Tests: deterministische Python-Referenz mit Dropout aus
  oder Listening-/Struktur-Goldens.

### Vocoder (48-kHz-Zweig)

Nur dieser Zweig wird gebraucht; `conv_pre.0`, `ups`, `resblocks`, `conv_post`
und `pqmf_layer.H` sind der 8/16/24-kHz-Zweig und können entfallen.

- `conv_pre.1`: Conv1d 128→512, kernel 7, padding 3
- 4 Upsample-Stufen `ups_u`: (512→256, k6, s3), (256→128, k10, s5),
  (128→64, k10, s5), (64→64, k4, s2)
- je Stufe 3 ResBlock2 (`resblocks_u` 0–11): LeakyReLU 0.1, Conv k3/k7/k11,
  Rest, LeakyReLU, Conv, Rest
- LeakyReLU 0.1 vor jedem Upsample; Summe der drei ResBlocks / 3
- LeakyReLU 0.01, `conv_post_u` 64→4, kernel 7, padding 3
- PQMF-Synthese: `updown_filter * 4` als ConvTranspose1d (stride 4),
  `G` Conv1d 4→1, kernel 63, padding 31, tanh-Gate bei Peak > 1
- Ausgabe: 48 kHz mono

## Rust-Arbeit

1. **Config/Architektur**: `Architecture::MykytaV2`, `mel_bins=128`,
   Vocoder-Name `hifigan_v2_48k`; v5-ISTFT-Felder (`n_fft`, `hop`, `win`)
   dürfen 0 sein; `sequence` ohne `|`, mit `~` am Ende.
2. **Textfrontend**: eigener Pfad in `prepare_text_input`; Symbole 46,
   `.`-Ergänzung, `~`-Suffix, 100-Zeichen-Chunkgrenze für `synthesize_text`.
3. **Tacotron2**: neues Modul `src/acoustic/tacotron2.rs`; LSTM/LSTMCell aus
   `candle_nn`; BatchNorm-Inferenz aus running stats; Attention; autoregressive
   Decoder-Schleife; Postnet.
4. **Vocoder**: `HifiGanV2` (48-kHz-Zweig) mit LeakyReLU statt SnakeBeta;
   PQMF wie v4.
5. **Pipeline**: `VocoderModel::MykytaV2`, `run_mykyta_v2`; Metal-Sperre wie
   v5/v4; `synthesize`/`synthesize_text`; `accent_text` bleibt ohne Akzentor.
6. **Export/Goldens**: `scripts/export_mykyta_v2.py` schreibt `config.json`,
   `acoustic.safetensors` (nur 48-kHz-Zweig + Tacotron), `golden/`.
7. **Tests**: Textfrontend, Config, Tacotron2-Formen, Vocoder-Formen, ein
   End-to-End-Audio-Test gegen eine deterministische Python-Referenz oder
   Listening.
8. **WASM/Größe**: `loadV2`/`loadV2WithDictionary` und
   `Silero::load_mykyta_v2_from_parts` sind vorhanden; wegen der 130 MiB
   Paketgröße bleibt die native CPU der Standardpfad (Metal optional).

## Risiken

- Der autoregressive Decoder ist langsamer als v4/v5 (RTF 0,207 kurz auf CPU,
  0,104 warm auf Metal); ein kalter Metal-Start kompiliert die Shader, deshalb
  bleibt `DeviceChoice::Auto` auf der CPU. WASM ist über `loadV2` möglich, aber
  wegen der Paketgröße kein Standardpfad.
- Die Frame-Obergrenze von 1000 Frames ist der Paketdeckel; kurze Sätze enden am
  Gate, lange Texte und der Cap-Fehler sind durch `tests/mykyta_lengths.rs`
  abgedeckt.
- BatchNorm/LSTM-Numerik auf Metal weicht von der CPU ab; der Smoke-Test hält
  die Abweichung unter 1e-2 (Seed 176: gemessen max. 4,59e-3).
- 130 MiB Paketgröße; Ladezeit und Speicherbedarf bleiben entsprechend hoch.
- Lizenz: Silero-Modell, CC BY-NC-SA 4.0; Attribution in `NOTICE`, README und
  `legal/` ist ergänzt.

## Nächster Schritt

1. Regressionslauf `make check` inkl. v5/v4/mykyta-Goldens (erledigt 2026-12-16).
2. Der Kontext-Homograph-Layer bleibt modellseitig offen; das Wörterbuch
   erreicht 60/60 (inklusive akzeptierter Wiktionary-Variante) und ist der
   aktuelle Rust-Stand.
