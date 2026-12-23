#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""Build the `v4_ua` hybrid: v4_ua acoustics with the larger mykyta_v2 vocoder.

Both packages use the same speaker, 128 mel bands and 600 samples per frame, but
their mel levels differ. `v4_ua_hybrid_calibration.json` holds one scale and
offset per mel band. The values match mean and standard deviation of the mels
that the Rust port computes with both packages (each with its
`stress_dict.tsv`) for the first 20 lines of `tests/corpus_uk.txt`, 2026-12-23.
The affine map is folded into `tacotron.lin`, so the runtime needs no extra step.

The input is the output of `export_silero_v4_ua.py` and `export_mykyta_v2.py`.
There is no upstream reference for this combination. The golden comes from an
independent PyTorch version of the vocoder, fed with the Python v4_ua mels; that
version must first reproduce the existing mykyta_v2 golden.

Usage: uv run scripts/export_v4_ua_hybrid.py [--dtype f16|mixed|f32] [--out DIR]
`f16` (default) is the smallest package; in listening it was almost identical to
`mixed`. It keeps the duration predictor in f32, because f16 can flip a rounded
duration and change the audio length. `mixed` stores only the vocoder as f16, which is nearly lossless.
Output (default `models/silero-v4-ua-hybrid/`) is gitignored (CC BY-NC-SA 4.0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
V4 = ROOT / "models/silero-v4-ua"
V2 = ROOT / "models/mykyta-v2"
OUT = ROOT / "models/silero-v4-ua-hybrid"
CALIBRATION = Path(__file__).with_name("v4_ua_hybrid_calibration.json")
# (acoustic model, vocoder)
DTYPES = {
    "mixed": (torch.float32, torch.float16),
    "f16": (torch.float16, torch.float16),
    "f32": (torch.float32, torch.float32),
}
VOCODER_TOLERANCE = 1e-3

Tensors = dict[str, torch.Tensor]


def vocode(weights: Tensors, mel: torch.Tensor) -> torch.Tensor:
    """48-kHz branch of the mykyta_v2 HiFi-GAN/PQMF vocoder."""

    def conv(name: str, x: torch.Tensor, dilation: int = 1) -> torch.Tensor:
        weight = weights[f"vocoder.{name}.weight"]
        padding = dilation * (weight.shape[2] - 1) // 2
        bias = weights[f"vocoder.{name}.bias"]
        return F.conv1d(x, weight, bias, padding=padding, dilation=dilation)

    x = conv("conv_pre.1", mel)
    # (stride, padding, output_padding)
    for stage, (stride, padding, extra) in enumerate(
        [(3, 2, 1), (5, 3, 1), (5, 3, 1), (2, 1, 0)]
    ):
        x = F.conv_transpose1d(
            F.leaky_relu(x, 0.1),
            weights[f"vocoder.ups_u.{stage}.weight"],
            weights[f"vocoder.ups_u.{stage}.bias"],
            stride=stride,
            padding=padding,
            output_padding=extra,
        )
        blocks = []
        for block in range(stage * 3, stage * 3 + 3):
            y = x
            for index, dilation in enumerate((1, 3)):
                name = f"resblocks_u.{block}.convs.{index}"
                y = y + conv(name, F.leaky_relu(y, 0.1), dilation)
            blocks.append(y)
        x = torch.stack(blocks).mean(0)
    x = conv("conv_post_u", F.leaky_relu(x, 0.01))
    x = F.conv_transpose1d(x, weights["vocoder.pqmf_layer.updown_filter"] * 4, stride=4)
    x = F.conv1d(x, weights["vocoder.pqmf_layer.G"], padding=31)
    return (torch.tanh(x) if x.abs().max() > 1 else x).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the v4_ua hybrid package")
    parser.add_argument("--dtype", choices=DTYPES, default="f16")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.out.resolve() in (V4, V2):
        raise SystemExit("--out must not be a source package")
    for package in (V4, V2):
        if not (package / "golden/text.jsonl").is_file():
            raise SystemExit(f"package or golden missing: {package}")
    torch.set_grad_enabled(False)

    v2 = load_file(str(V2 / "acoustic.safetensors"))
    reference = load_file(str(V2 / "golden/s1.safetensors"))
    audio = vocode(v2, reference["mel"])[: reference["audio"].numel()]
    diff = float((audio - reference["audio"]).abs().max())
    print(f"vocoder check against mykyta_v2 golden: {diff:.2e}")
    if diff > VOCODER_TOLERANCE:
        raise SystemExit(f"PyTorch vocoder differs from the golden: {diff}")

    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    scale = torch.tensor(calibration["scale"], dtype=torch.float32)
    offset = torch.tensor(calibration["offset"], dtype=torch.float32)
    if scale.shape != (128,) or offset.shape != (128,):
        raise SystemExit("calibration must hold 128 scales and 128 offsets")

    v4 = load_file(str(V4 / "acoustic.safetensors"))
    weights = {k: v for k, v in v4.items() if not k.startswith("vocoder.")}
    weights |= {k: v for k, v in v2.items() if k.startswith("vocoder.")}
    weights["tacotron.lin.weight"] = v4["tacotron.lin.weight"] * scale[:, None]
    weights["tacotron.lin.bias"] = v4["tacotron.lin.bias"] * scale + offset
    acoustic, vocoder = DTYPES[args.dtype]

    def dtype(name: str) -> torch.dtype:
        if name.startswith("dur_predictor."):
            return torch.float32
        return vocoder if name.startswith("vocoder.") else acoustic

    stored = {k: v.to(dtype(k)).contiguous() for k, v in weights.items()}
    if not all(bool(v.isfinite().all()) for v in stored.values()):
        raise SystemExit(f"a tensor overflows in {args.dtype}")

    golden = args.out / "golden"
    golden.mkdir(parents=True, exist_ok=True)
    save_file(stored, str(args.out / "acoustic.safetensors"))
    config = json.loads((V4 / "config.json").read_text(encoding="utf-8"))
    config["vocoder"] = "hifigan_v2_48k"
    (args.out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # The golden always uses the f32 weights, so the test also bounds the rounding loss.
    cases = (V4 / "golden/text.jsonl").read_text(encoding="utf-8")
    for line in cases.splitlines():
        index = json.loads(line)["id"]
        mel = load_file(str(V4 / f"golden/uk-{index}.safetensors"))["mel"]
        mel = mel * scale[None, :, None] + offset[None, :, None]
        save_file(
            {"mel": mel.contiguous(), "audio": vocode(v2, mel).contiguous()},
            str(golden / f"uk-{index}.safetensors"),
        )
    (golden / "text.jsonl").write_text(cases, encoding="utf-8")
    size = (args.out / "acoustic.safetensors").stat().st_size
    print(f"wrote {args.out}: {len(stored)} tensors, {args.dtype}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
