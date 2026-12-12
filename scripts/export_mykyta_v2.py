#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Export the 48-kHz branch of the Silero `mykyta_v2` package for the Rust port.

The package is a TorchScript package with a Tacotron2/LSTM acoustic model and a
multi-rate HiFi-GAN/PQMF vocoder. The Rust crate only needs the 48-kHz branch:
`conv_pre.1`, `ups_u`, `resblocks_u`, `conv_post_u` and the PQMF synthesis
weights. The 8/16/24-kHz branch (`conv_pre.0`, `ups`, `resblocks`, `conv_post`)
and the PQMF analysis filter `H` are dropped.

Usage:
    uv run --with torch --with safetensors scripts/export_mykyta_v2.py \
        /tmp/v22_mykyta_48k.pt

Output: models/mykyta-v2/{config.json,acoustic.safetensors}
The output is gitignored (CC BY-NC-SA 4.0 weights).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.package import PackageImporter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models/mykyta-v2"
EXPECTED_SHA256 = "75d7428b8f355412aa1b6811f4e9d866022208347cbddf0f12659f8c158e3c50"
VOICE = "mykyta"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def keep(name: str) -> bool:
    if name.startswith("tacotron."):
        return not name.endswith(".num_batches_tracked")
    if name.startswith("vocoder.conv_pre.1."):
        return True
    if name.startswith("vocoder.ups_u."):
        return True
    if name.startswith("vocoder.resblocks_u."):
        return True
    if name.startswith("vocoder.conv_post_u."):
        return True
    if name.startswith("vocoder.pqmf_layer."):
        return not name.endswith(".H")
    return False


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: export_mykyta_v2.py /path/to/v22_mykyta_48k.pt"
        )
    package = Path(sys.argv[1]).expanduser()
    if not package.is_file():
        raise SystemExit(f"package missing: {package}")
    digest = sha256(package)
    if digest != EXPECTED_SHA256:
        raise SystemExit(
            f"SHA-256 mismatch:\n  expected {EXPECTED_SHA256}\n  got      {digest}"
        )

    model = PackageImporter(str(package)).load_pickle("tts_models", "model")
    symbols = model.symbols
    if len(symbols) != 46:
        raise SystemExit(f"unexpected symbol count: {len(symbols)}")
    if not isinstance(symbols, str):
        symbols = "".join(symbols)

    state = model.model.state_dict()
    selected = {}
    dropped = 0
    for name, tensor in state.items():
        if keep(name):
            selected[name] = tensor.detach().contiguous().to(torch.float32).clone()
        else:
            dropped += 1
    if not selected:
        raise SystemExit("no tensors selected")

    OUT.mkdir(parents=True, exist_ok=True)
    weights = OUT / "acoustic.safetensors"
    save_file(selected, str(weights))

    config = {
        "architecture": "mykyta_v2",
        "vocoder": "hifigan_v2_48k",
        "symbols": symbols,
        "symbol_to_id": {ch: index for index, ch in enumerate(symbols)},
        "speakers": {VOICE: 0},
        "speaker_rows": 1,
        "sample_rate": 48_000,
        "n_fft": 0,
        "hop_length": 0,
        "win_length": 0,
        "max_positions": 5000,
        "mel_bins": 128,
        "tacotron2": {
            "n_mel_channels": 128,
            "n_frames_per_step": 1,
            "encoder_embedding_dim": 512,
            "attention_rnn_dim": 1024,
            "decoder_rnn_dim": 1024,
            "prenet_dim": 256,
            "max_decoder_steps": 1000,
            "gate_threshold": 0.5,
        },
        "vocoder_config": {
            "num_kernels": 3,
            "num_upsamples": 4,
            "multiband": True,
            "resample": 1,
        },
        "source_sha256": EXPECTED_SHA256,
    }
    (OUT / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    total = sum(t.numel() * t.element_size() for t in selected.values())
    print(f"package: {package}")
    print(f"sha256:  {digest}")
    print(f"symbols: {len(symbols)}")
    print(f"tensors: {len(selected)} kept, {dropped} dropped")
    print(f"weights: {weights} ({total / 1e6:.1f} MB)")
    print(f"config:  {OUT / 'config.json'}")


if __name__ == "__main__":
    main()
