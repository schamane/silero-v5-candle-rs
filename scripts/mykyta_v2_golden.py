#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Deterministic golden for the `mykyta_v2` Rust port.

The TorchScript prenet hardcodes dropout with `training=True`.  The Rust port
replaces it with a fixed xorshift64* mask sequence (seed 176).  This script runs
the package's encoder/decoder with the same masks and writes
`models/mykyta-v2/golden/s1.safetensors`.

Usage:
    uv run --with torch --with safetensors --with numpy \
        scripts/mykyta_v2_golden.py /tmp/v22_mykyta_48k.pt
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.package import PackageImporter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models/mykyta-v2/golden"
TEXT = "Я любл+ю нос+ити в+оду."
SEED = 176
# The package's `tacotron2.max_decoder_steps`; the gate stops much earlier.
MAX_STEPS = 1000
MASK = (1 << 64) - 1
EXPECTED_SHA256 = "75d7428b8f355412aa1b6811f4e9d866022208347cbddf0f12659f8c158e3c50"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Rng:
    def __init__(self, seed: int) -> None:
        self.state = seed or 1

    def next_u32(self) -> int:
        x = self.state
        x ^= x >> 12
        x ^= (x << 25) & MASK
        x ^= x >> 27
        self.state = x & MASK
        return ((x * 0x2545F4914F6CDD1D) >> 32) & 0xFFFFFFFF

    def next_f32(self) -> float:
        return self.next_u32() / 0xFFFFFFFF


def dropout(x: torch.Tensor, rng: Rng) -> torch.Tensor:
    batch, channels = x.shape
    values = [2.0 if rng.next_f32() < 0.5 else 0.0 for _ in range(batch * channels)]
    mask = torch.tensor(values, dtype=x.dtype, device=x.device).reshape(batch, channels)
    return x * mask


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: mykyta_v2_golden.py /path/to/v22_mykyta_48k.pt")
    package = Path(sys.argv[1]).expanduser()
    if not package.is_file():
        raise SystemExit(f"package missing: {package}")
    digest = sha256(package)
    if digest != EXPECTED_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch:\n  expected {EXPECTED_SHA256}\n  got      {digest}"
        )
    model = PackageImporter(str(package)).load_pickle("tts_models", "model")
    sequence, _ = model.prepare_tts_model_input(TEXT, model.symbols)
    tacotron = model.model.tacotron
    decoder = tacotron.decoder
    rng = Rng(SEED)

    with torch.inference_mode():
        memory = tacotron.encoder(tacotron.embedding(sequence).transpose(1, 2))
        decoder.initialize_decoder_states(memory)
        layer0 = getattr(decoder.prenet.layers, "0")
        layer1 = getattr(decoder.prenet.layers, "1")
        decoder_input = torch.zeros(1, 128)
        mels = []
        mel_lengths = 0
        for _ in range(MAX_STEPS):
            x = dropout(torch.relu(layer0(decoder_input)), rng)
            x = dropout(torch.relu(layer1(x)), rng)
            mel, gate, _ = decoder.decode(x)
            finished = bool(torch.sigmoid(gate).flatten()[0] > 0.5)
            if not finished:
                mel_lengths += 1
            mels.append(mel)
            decoder_input = mel
            if finished:
                break
        mel = torch.stack(mels, 1).transpose(1, 2)
        mel = mel + tacotron.postnet(mel)
        audio = model.model.vocoder(mel, 48000).reshape(-1).cpu()
        audio = audio[: mel_lengths * 600]
        print(
            "frames",
            mel.shape[2],
            "mel_lengths",
            mel_lengths,
            "samples",
            audio.numel(),
            "peak",
            float(audio.abs().max()),
        )
        OUT.mkdir(parents=True, exist_ok=True)
        save_file(
            {"mel": mel.contiguous(), "audio": audio.contiguous()},
            str(OUT / "s1.safetensors"),
        )
        with (OUT / "text.jsonl").open("w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "id": 0,
                        "text": TEXT,
                        "sequence": sequence.flatten().tolist(),
                        "voice": "mykyta",
                        "frames": mel.shape[2],
                        "mel_lengths": mel_lengths,
                        "dropout_seed": SEED,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
