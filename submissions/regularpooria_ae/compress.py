#!/usr/bin/env python
"""Build archive.zip for the nncodec autoencoder submission.

    python -m submissions.regularpooria_ae.compress --ckpt runs/<run>/ckpt.pt \
        [--in-dir videos] [--video-names-file public_test_video_names.txt] [--out-dir <submission dir>]

Frames are decoded the way the CPU evaluator decodes ground truth (PyAV, then the
evaluator's 512x384 resize), encoded to integer latents, and packed with int8 weights.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import torch

from nncodec import codec
from nncodec.data import judge_view
from nncodec.model import encode_batch, latent_hw, make_model
from frame_utils import yuv420_to_rgb

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CHUNK = 16


@torch.inference_mode()
def encode_video(model, path: Path) -> np.ndarray:
    import av

    out: list[np.ndarray] = []
    buf: list[torch.Tensor] = []
    chunk = getattr(model, "temporal_frames", 0) or CHUNK

    def flush() -> None:
        if buf:
            out.append(encode_batch(model, torch.stack(buf)).numpy())
            buf.clear()

    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            buf.append(judge_view(yuv420_to_rgb(frame)).permute(2, 0, 1).float().div_(255.0))
            if len(buf) == chunk:
                flush()
    flush()
    return np.concatenate(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default=str(ROOT / "runs" / "cpu_v1" / "ckpt.pt"))
    p.add_argument("--in-dir", default=str(ROOT / "videos"))
    p.add_argument("--video-names-file", default=str(ROOT / "public_test_video_names.txt"))
    p.add_argument("--out-dir", default=str(HERE))
    a = p.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu")
    model = make_model(ck["config"]).eval()
    model.load_state_dict(codec.unpack_state_dict(codec.pack_state_dict(ck["model"])))  # ship int8 weights
    in_dir, out_dir = Path(a.in_dir), Path(a.out_dir)
    names = [line.strip() for line in Path(a.video_names_file).read_text().splitlines() if line.strip()]
    latents = {name: encode_video(model, in_dir / name) for name in names}

    archive = out_dir / "archive"
    shutil.rmtree(archive, ignore_errors=True)
    archive.mkdir(parents=True)
    weights = codec.compress(codec.pack_state_dict(model.state_dict()))
    packed = codec.pack_latents(np.concatenate([latents[n] for n in names]), temporal=True)
    (archive / "weights.bin").write_bytes(weights)
    (archive / "latents.bin").write_bytes(packed)
    (archive / "meta.json").write_text(json.dumps({
        "config": ck["config"], "latent_hw": list(latent_hw(ck["config"].get("downsample", 4))),
        "temporal_delta": True,
        "videos": {n: int(len(latents[n])) for n in names},
    }))
    zip_path = out_dir / "archive.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # contents are already compressed
        for f in sorted(archive.iterdir()):
            z.write(f, f.name)
    per_frame = len(packed) / sum(len(v) for v in latents.values())
    print(f"latents {len(packed):,} B ({per_frame:.0f} B/frame), weights {len(weights):,} B, archive {zip_path.stat().st_size:,} B")


if __name__ == "__main__":
    main()
