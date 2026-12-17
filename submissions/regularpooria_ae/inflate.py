#!/usr/bin/env python
"""Decode the archive back to raw RGB frames. inflate.sh calls it as:

    python -m submissions.regularpooria_ae.inflate <archive_dir> <output_dir> <video_names_file>

Each video becomes <output_dir>/<name>.raw: uint8 RGB frames of shape (N, 874, 1164, 3), no header.
Only torch, numpy and brotli are needed here; the judge models are never imported.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from nncodec import codec
from nncodec.model import decode_batch, make_model, to_full

CHUNK = 8


def main() -> None:
    archive, out_dir, names_file = (Path(a) for a in sys.argv[1:4])
    meta = json.loads((archive / "meta.json").read_text())
    model = make_model(meta["config"]).eval()
    model.load_state_dict(codec.unpack_state_dict(codec.decompress((archive / "weights.bin").read_bytes())))
    chunk = getattr(model, "temporal_frames", 0) or CHUNK
    total = sum(meta["videos"].values())
    latents = codec.unpack_latents(
        (archive / "latents.bin").read_bytes(), (total, model.quantizer.log_step.shape[1], *meta["latent_hw"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    offset = 0
    with torch.inference_mode():
        for name in names_file.read_text().split():
            n = meta["videos"][name]
            with open(out_dir / Path(name).with_suffix(".raw"), "wb") as f:
                for s in range(0, n, chunk):
                    q = torch.from_numpy(latents[offset + s:offset + min(s + chunk, n)].astype(np.float32))
                    frames = to_full(decode_batch(model, q)).round().clamp(0, 255).to(torch.uint8)
                    f.write(frames.permute(0, 2, 3, 1).numpy().tobytes())
            print(f"inflated {name}: {n} frames")
            offset += n


if __name__ == "__main__":
    main()
