"""Fast proxy score for a checkpoint: official SegNet/PoseNet distortions on a few public-clip
frames plus the real compressed size of latents and int8 weights. Run from the repo root.
The projection to 1200 frames is indicative; `bash evaluate.sh` is the real score.

    python -m nncodec.proxy_score --ckpt runs/cpu_v1/ckpt.pt --frames 64
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nncodec import codec, harness
from nncodec.data import CACHE, ClipStore, as_tensor
from nncodec.model import decode_batch, encode_batch, latent_hw, make_model

ROOT = Path(__file__).resolve().parent.parent
VIDEO_FRAMES = 1200


def original_bytes() -> int:
    """evaluate.py divides by the size of every file under videos/."""
    return sum(f.stat().st_size for f in (ROOT / "videos").rglob("*") if f.is_file())


@torch.inference_mode()
def run(ckpt: str, frames: int, pairs_per_chunk: int, device: torch.device, threads: int) -> dict:
    torch.set_num_threads(threads)
    ck = torch.load(ckpt, map_location=device)
    model = make_model(ck["config"]).to(device).eval()
    model.load_state_dict(ck["model"])
    weights = codec.pack_state_dict(model.state_dict())
    model.load_state_dict(codec.unpack_state_dict(weights))  # score the int8 weights that will actually ship
    judges = harness.load_judges(device)
    store = ClipStore(CACHE)
    clip = store.frames(store.public_id())[: frames - frames % 2]
    n_pairs = len(clip) // 2

    latents = np.empty((len(clip), model.quantizer.log_step.shape[1], *latent_hw(ck["config"].get("downsample", 4))), dtype=np.int8)
    temporal = getattr(model, "temporal_frames", 0)
    chunk = temporal if temporal else 2 * pairs_per_chunk
    seg_sum, pose_sum, t0 = 0.0, 0.0, time.time()
    for s in range(0, len(clip), chunk):
        x = torch.stack([as_tensor(f) for f in clip[s:s + chunk]]).to(device)
        q = encode_batch(model, x)
        latents[s:s + len(x)] = q.cpu().numpy()
        full = harness.to_full(decode_batch(model, q))
        target_pose, target_seg = judges(harness.as_pairs(x) * 255.0)
        pose, seg = judges(harness.as_pairs(full))
        seg_sum += float(judges.segnet.compute_distortion(target_seg, seg).sum())
        pose_sum += float(judges.posenet.compute_distortion(target_pose, pose).sum())
    decode_s = time.time() - t0

    raw_bytes = len(codec.pack_latents(latents)) / len(latents) * VIDEO_FRAMES
    latent_bytes = len(codec.pack_latents(latents, temporal=True)) / len(latents) * VIDEO_FRAMES
    weight_bytes = len(codec.compress(weights))
    archive = latent_bytes + weight_bytes
    seg, pose = seg_sum / n_pairs, pose_sum / n_pairs
    rate = archive / original_bytes()
    return {
        "frames": len(clip), "segnet": seg, "posenet": pose, "rate": rate,
        "score": 100 * seg + (10 * pose) ** 0.5 + 25 * rate,
        "temporal_frames": temporal,
        "latent_bytes_per_frame": latent_bytes / VIDEO_FRAMES,
        "latent_bytes_total": latent_bytes,
        "latent_bytes_per_frame_raw": raw_bytes / VIDEO_FRAMES,
        "temporal_delta_saving": 1 - latent_bytes / raw_bytes if raw_bytes else 0.0,
        "weight_bytes_int8": len(weights), "weight_bytes_compressed": weight_bytes,
        "decode_seconds_per_frame": decode_s / len(clip),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="runs/cpu_v1/ckpt.pt")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--pairs-per-chunk", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=max(1, __import__("os").cpu_count() - 2))
    a = p.parse_args()
    r = run(a.ckpt, a.frames, a.pairs_per_chunk, torch.device(a.device), a.threads)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
