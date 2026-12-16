"""Train the autoencoder. Run from the repo root.

    python -m nncodec.train --name cpu_v1 --steps 1500                 # pre-train on the 63 other clips
    python -m nncodec.train --name v1_ft --init runs/cpu_v1/ckpt.pt \\
        --public --steps 200 --w-pose 1 --w-seg 0.5                    # fine-tune on the public clip against the judges

The training loss sees the decoder output exactly as the judges do: upsampled to
1164x874, rounded to uint8, resized back to 512x384. `--lambda-rate` penalizes latent
magnitude (rate); `--w-pose/--w-seg` add the judge losses, which need pairs of frames.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from nncodec import harness
from nncodec.data import CACHE, ClipStore, as_tensor
from nncodec.model import AutoEncoder

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def sample_batch(store: ClipStore, ids: list[str], n_frames: int, pairs: bool) -> torch.Tensor:
    frames = []
    while len(frames) < n_frames:
        cid = random.choice(ids)
        if pairs:  # evaluator pairs are (0, 1), (2, 3), ...
            i = random.randrange(0, store.clips[cid]["frames"] - 1, 2)
        else:
            i = random.randrange(store.clips[cid]["frames"])
        for k in range(2 if pairs else 1):
            frames.append(as_tensor(store.frames(cid)[i + k]))
    return torch.stack(frames)  # (n_frames, 3, 384, 512)


def bits_per_value(q: torch.Tensor, levels: int) -> float:
    """Zero-order entropy of the integer latent, per channel (a lower bound for simple coding)."""
    total = 0.0
    for c in range(q.shape[1]):
        counts = torch.bincount((q[:, c] + levels).flatten().clamp(0, 2 * levels).long(), minlength=2 * levels + 1).float()
        p = counts[counts > 0] / counts.sum()
        total += float(-(p * p.log2()).sum() * counts.sum())
    return total / q.numel()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="cpu_v1")
    p.add_argument("--init", default=None, help="checkpoint to start from")
    p.add_argument("--resume", action="store_true", help="continue runs/<name>/ckpt.pt if it exists")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=8, help="frames per step")
    p.add_argument("--public", action="store_true", help="train on the public clip only")
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--latent-ch", type=int, default=2)
    p.add_argument("--downsample", type=int, default=4, choices=(3, 4), help="latent stride = 2**downsample")
    p.add_argument("--levels", type=int, default=3, help="latent indices live in [-levels, levels]")
    p.add_argument("--step", type=float, default=0.1, help="initial quantizer step")
    p.add_argument("--lambda-rate", type=float, default=0.02)
    p.add_argument("--w-mse", type=float, default=1.0, help="pixel MSE weight (0 = off)")
    p.add_argument("--w-pose", type=float, default=0.0, help="PoseNet MSE weight (0 = off)")
    p.add_argument("--w-seg", type=float, default=0.0, help="SegNet cross-entropy weight (0 = off)")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--device", default="cpu")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    cfg = {"width": a.width, "latent_ch": a.latent_ch, "levels": a.levels, "step": a.step, "downsample": a.downsample}
    out_dir = RUNS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    if a.resume and (out_dir / "ckpt.pt").exists():
        start = int(torch.load(out_dir / "ckpt.pt", map_location="cpu")["step"])
        a.init = str(out_dir / "ckpt.pt")
    init_ck = torch.load(a.init, map_location=device) if a.init else None
    if init_ck is not None and "config" in init_ck:
        cfg = init_ck["config"]
    model = AutoEncoder(**cfg).to(device)
    if init_ck is not None:
        model.load_state_dict(init_ck["model"])
    store = ClipStore(CACHE)
    ids = [store.public_id()] if a.public else store.ids()
    use_judges = bool(a.w_pose or a.w_seg)
    pairs = use_judges
    if pairs:
        a.batch -= a.batch % 2
        judges = harness.load_judges(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    (out_dir / "config.json").write_text(json.dumps(vars(a), indent=1))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; {len(ids)} clips; {a.threads} threads; "
          f"resuming at step {start}", flush=True)

    t0, log = time.time(), {}
    for step in range(start + 1, a.steps + 1):
        for g in opt.param_groups:
            warm = min(1.0, step / a.warmup)
            g["lr"] = a.lr * warm * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        x = sample_batch(store, ids, a.batch, pairs).to(device)
        rec, q = model(x)
        full = harness.to_full(rec)
        mse = F.mse_loss(harness.judge_view(full) / 255.0, x)
        rate = q.abs().float().mean()
        loss = a.w_mse * mse + a.lambda_rate * rate
        log = {"psnr": 10 * math.log10(1 / max(mse.item(), 1e-12)), "mean_abs_q": rate.item(),
               "zeros": (q == 0).float().mean().item(), "bits_per_frame": bits_per_value(q, a.levels) * q[0].numel() / 8}
        if pairs:
            with torch.no_grad():
                target_pose, target_seg = judges(harness.as_pairs(x) * 255.0)
            pose_loss, seg_loss = harness.judge_losses(judges, harness.as_pairs(full), target_pose, target_seg)
            loss = loss + a.w_pose * pose_loss + a.w_seg * seg_loss
            log.update({"pose_mse": pose_loss.item(), "seg_ce": seg_loss.item()})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % a.log_every == 0 or step == a.steps:
            sps = (step - start) / (time.time() - t0)
            line = (f"step {step:5d}  loss {loss.item():.4f}  psnr {log['psnr']:5.2f}  mean|q| {log['mean_abs_q']:.3f}  "
                    f"zeros {log['zeros']:5.1%}  ~{log['bits_per_frame']:6.0f} B/frame  "
                    + (f"pose {log['pose_mse']:.4f}  seg_ce {log['seg_ce']:.4f}  " if pairs else "")
                    + f"{sps:.2f} it/s")
            print(line, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "config": cfg, "step": step, "metrics": log}, out_dir / "ckpt.pt")
    print(f"saved {out_dir / 'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
