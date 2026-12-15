#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Export the dedicated Ukrainian Silero v4_ua package for the Rust port.

Rust consumes the export through `Silero::load`, which runs the v4 text
frontend, the acoustic/predictor path and the 48 kHz HiFi-GAN/PQMF vocoder.
An optional `stress_dict.tsv` is applied before transliteration; without it
the caller marks stress with `+`. WASM loads the same fields with
`UkSilero.loadV4(config, acoustic)` (`Silero::load_v4_ua_from_parts`) and does
not read the dictionary.

The v4 vocoder generates the waveform directly, so `n_fft`, `hop_length` and
`win_length` are zero in `config.json`; the loader dispatches on `architecture`
instead of using the v5 ConvNeXt + ISTFT head.

`v4_ua` has no effective Ukrainian auto-stress (`put_accent` is a no-op for
this package), so the goldens use explicit `+` marks.

Usage: `uv run scripts/export_silero_v4_ua.py /path/to/v4_ua.pt`.
Output (`models/silero-v4-ua/`) is gitignored (CC BY-NC-SA 4.0 weights).
"""

import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.package import PackageImporter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models/silero-v4-ua"
EXPECTED_SHA256 = "ee14ace1b9ef79ab6af53cf14fdba17d80de209ee6c34dc69efc65a5a5458165"
VOICE = "mykyta"
TEXTS = [
    "Я любл+ю нос+ити в+оду.",
    "К+отики - пухн+асті жив+отики.",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().clone()


def write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: contiguous(value) for name, value in tensors.items()}, str(path))


def write_wav(path: Path, audio: torch.Tensor) -> None:
    samples = audio.detach().cpu().numpy().reshape(-1)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes(pcm.tobytes())


def v4_stages(
    model, wrapper, tsm, text: str
) -> tuple[dict[str, torch.Tensor], str, str]:
    """Reproduce `apply_tts` manually and return the acoustic stages.

    The v4 model has no `symb_durs` for plain text and, unlike v5, no fixed
    duration corrections. `make_token_len_mask` is exactly `(sequence == 0)`.
    """
    speaker_id = int(model.speaker_to_ids[0][VOICE])
    sentences, clean, break_lens, rates, pitches, sp_ids = model.prepare_tts_model_input(
        text, False, [speaker_id]
    )
    sequence, symb_durs, durs_rate, pitch_coefs, _ = wrapper.merge_batch_model(
        sentences, break_lens, rates, pitches
    )
    if symb_durs:
        raise SystemExit("v4_ua exporter: symb_durs/pauses not supported in this spike")
    mask = torch.eq(sequence, 0)
    dur_raw = tsm.dur_predictor(sequence, sp_ids, mask, 1.0)
    dur = torch.exp(dur_raw) - 1
    dur = torch.where(dur < 0, torch.zeros_like(dur), dur)
    dur = torch.round(dur)
    dur = torch.round(dur / durs_rate)
    pitch_raw = tsm.pitch_predictor(sequence, sp_ids, mask, 1.0)
    # `update_pitch_coef` mutiert sein Argument; der Golden braucht den Rohwert.
    pitch = tsm.update_pitch_coef(pitch_raw.clone(), pitch_coefs, sp_ids)
    mel = tsm.tacotron(sequence, sp_ids, mask, dur, pitch)
    audio = tsm.vocoder(mel, 48000, 0.0, True).reshape(-1)
    reference = model.apply_tts(
        text=text,
        speaker=VOICE,
        sample_rate=48000,
        put_accent=False,
        put_yo=False,
    ).reshape(-1)
    if audio.shape != reference.shape or not torch.equal(audio, reference):
        raise SystemExit(
            f"v4_ua manual pipeline differs from apply_tts for {text!r}: "
            f"{tuple(audio.shape)} vs {tuple(reference.shape)}"
        )
    return {
        "sequence": sequence.detach().cpu(),
        "dur": dur.detach().cpu(),
        "dur_raw": dur_raw.detach().cpu(),
        "pitch_raw": pitch_raw.detach().cpu(),
        "pitch": pitch.detach().cpu(),
        "mel": mel.detach().cpu(),
        "audio": audio.detach().cpu(),
    }, sentences[0], clean[0]


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: export_silero_v4_ua.py /path/to/v4_ua.pt")
    package = Path(sys.argv[1])
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    digest = sha256(package)
    if digest != EXPECTED_SHA256:
        raise SystemExit(f"{package}: sha256 {digest} != {EXPECTED_SHA256}")

    print(f"loading {package}", file=sys.stderr)
    model = PackageImporter(str(package)).load_pickle("tts_models", "model")
    wrapper = model.models[0]
    tsm = wrapper.tts_model

    state = {
        name.removeprefix("tts_model."): contiguous(value)
        for name, value in wrapper.state_dict().items()
    }
    if not any(name.startswith("tacotron.") for name in state):
        raise SystemExit("v4_ua: kein tacotron.* im State-Dict")
    if not any(name.startswith("vocoder.") for name in state):
        raise SystemExit("v4_ua: kein vocoder.* im State-Dict")

    rows = int(tsm.tacotron.embedding.weight.shape[0])
    symbol_to_id = {key: int(value) for key, value in wrapper.symbol_to_id.items()}
    if len(symbol_to_id) != rows or sorted(symbol_to_id.values()) != list(range(rows)):
        raise SystemExit("symbol_to_id ist nicht dicht 0..rows-1")
    by_id = {value: key for key, value in symbol_to_id.items()}
    symbols = "".join(by_id[index] for index in range(rows))
    if len(symbols) != rows:
        raise SystemExit("ASCII-Symboltabelle ist nicht eindeutig")
    transliteration = {cyr: ascii_ for ascii_, cyr in model.ascii_symb_dict.items()}

    speakers = {key: int(value) for key, value in model.speaker_to_ids[0].items()}
    speaker_rows = int(tsm.tacotron.speaker_embedding.weight.shape[0])
    max_speaker = max(speakers.values())
    if speaker_rows <= max_speaker:
        raise SystemExit(f"speaker_rows {speaker_rows} deckt ID {max_speaker} nicht ab")

    OUT.mkdir(parents=True, exist_ok=True)
    write_safetensors(OUT / "acoustic.safetensors", state)

    reloaded = load_file(str(OUT / "acoustic.safetensors"))
    if set(reloaded) != set(state):
        raise SystemExit("safetensors key set changed on round trip")
    for name, value in state.items():
        if not torch.equal(reloaded[name], value):
            raise SystemExit(f"{name}: tensor changed on round trip")

    config = {
        "architecture": "v4_ua",
        "vocoder": "hifigan_pqmf",
        "symbols": symbols,
        "source_symbols": "".join(model.symbols),
        "transliteration": transliteration,
        "symbol_to_id": symbol_to_id,
        "speakers": speakers,
        "speaker_rows": speaker_rows,
        "sample_rate": 48000,
        # The v4 vocoder generates the waveform directly; there is no v5 ISTFT.
        "n_fft": 0,
        "hop_length": 0,
        "win_length": 0,
        "mel_bins": int(tsm.tacotron.lin.weight.shape[0]),
        "max_positions": int(tsm.tacotron.encoder.pos_encoder.pe.shape[0]),
        "window": float(model.window),
        "emb_dim": int(model.emb_dim),
        "phons": bool(model.phons),
        "sil_value": float(tsm.sil_value),
        "mean_std_coef": [float(x) for x in tsm.mean_std_coef],
        "point_id": int(tsm.point_id),
        "comma_ids": [int(x) for x in tsm.comma_ids],
    }
    (OUT / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    golden = OUT / "golden"
    golden.mkdir(exist_ok=True)
    lines = []
    for index, text in enumerate(TEXTS):
        stages, prepared, clean = v4_stages(model, wrapper, tsm, text)
        write_safetensors(golden / f"uk-{index}.safetensors", stages)
        write_wav(golden / f"uk-{index}.wav", stages["audio"])
        lines.append(
            json.dumps(
                {
                    "id": index,
                    "text": text,
                    "prepared": prepared,
                    "clean": clean,
                    "voice": VOICE,
                    "speaker_id": int(model.speaker_to_ids[0][VOICE]),
                    "sample_rate": 48000,
                },
                ensure_ascii=False,
            )
        )
        print(
            f"golden {index}: {len(stages['audio'])} samples, "
            f"{tuple(stages['mel'].shape)} mel",
            file=sys.stderr,
        )
    (golden / "text.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"wrote {OUT}: {len(state)} tensors, {len(symbols)} symbols, "
        f"{speaker_rows} speaker rows, {len(TEXTS)} goldens",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
