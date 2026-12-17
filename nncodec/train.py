"""Train the autoencoder on the 63 non-public clips. Run from the repo root.

    python -m nncodec.train --name cpu_v1 --steps 1500
    python -m nncodec.train --device cuda --name gpu_v2 --epochs 2 --augment \\
        --temporal-frames 8 --temporal-context 2 \\
        --downsample 3 --latent-ch 6 --levels 5 --width 2

Every non-public clip is in the epoch sampler, so a full epoch sees every training frame once
(shuffled). The public clip is held out for proxy scoring / evaluation and is never trained on.
`--augment` applies horizontal flips, brightness/contrast/saturation jitter and Gaussian noise to
each sampled batch. `--epochs` computes the step count for full passes over all training frames.
`--temporal-frames N` (even N) switches to a causal predictive autoencoder over keyframe-aligned
N-frame segments: each segment starts with a keyframe and later frames are encoded relative to a
prediction from the last `--temporal-context` reconstructed frames.

The training loss sees the decoder output exactly as the judges do: upsampled to
1164x874, rounded to uint8, resized back to 512x384. `--lambda-rate` penalizes latent
magnitude (rate); `--w-pose/--w-seg` add the judge losses on training-clip pairs (batch frames
must be even).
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
from nncodec.model import make_model

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def make_units(store: ClipStore, ids: list[str], pairs: bool, temporal_frames: int = 0) -> list[tuple[str, int]]:
    """All frame / pair / keyframe-aligned segment positions that make up one training epoch."""
    units: list[tuple[str, int]] = []
    for cid in ids:
        n = store.clips[cid]["frames"]
        if temporal_frames:
            units.extend((cid, i) for i in range(0, n - temporal_frames + 1, temporal_frames))
        elif pairs:
            units.extend((cid, i) for i in range(0, n - 1, 2))
        else:
            units.extend((cid, i) for i in range(n))
    return units


class EpochSampler:
    """Shuffled pass over all sampling units; each full epoch sees every unit once."""

    def __init__(self, units: list[tuple[str, int]], units_per_batch: int, seed: int):
        self.units = units
        self.units_per_batch = units_per_batch
        self.rng = random.Random(seed)
        self.epoch = 0
        self.pos = 0
        self.order: list[tuple[str, int]] = []
        self._reshuffle()

    def _reshuffle(self) -> None:
        self.order = list(self.units)
        self.rng.shuffle(self.order)
        self.pos = 0

    def next_batch(self) -> list[tuple[str, int]]:
        batch: list[tuple[str, int]] = []
        for _ in range(self.units_per_batch):
            if self.pos >= len(self.order):
                self.epoch += 1
                self._reshuffle()
            batch.append(self.order[self.pos])
            self.pos += 1
        return batch

    @property
    def epochs_seen(self) -> float:
        return self.epoch + self.pos / max(1, len(self.order))


def sample_batch(store: ClipStore, units: list[tuple[str, int]], pairs: bool) -> torch.Tensor:
    frames = []
    for cid, i in units:
        arr = store.frames(cid)
        if pairs:  # evaluator pairs are (0, 1), (2, 3), ...
            frames.append(as_tensor(arr[i]))
            frames.append(as_tensor(arr[i + 1]))
        else:
            frames.append(as_tensor(arr[i]))
    return torch.stack(frames)  # (n_frames, 3, 384, 512)


def sample_sequence_batch(store: ClipStore, units: list[tuple[str, int]], temporal_frames: int) -> torch.Tensor:
    seqs = []
    for cid, start in units:
        arr = store.frames(cid)
        seqs.append(torch.stack([as_tensor(arr[start + k]) for k in range(temporal_frames)]))
    return torch.stack(seqs)  # (B, T, 3, 384, 512)


def augment_batch(x: torch.Tensor, flip: float, color: float, noise: float, group_size: int = 1) -> torch.Tensor:
    """Augment frames while keeping geometry consistent per group (frame/pair/segment).

    Applying augmentations to x also changes the reconstruction target (x is the target).
    """
    if flip > 0:
        g = x.shape[0] // group_size
        mask = (torch.rand(g, 1, 1, 1, device=x.device) < flip).repeat_interleave(group_size, dim=0)
        x = torch.where(mask, x.flip(-1), x)
    if color > 0:
        def factor() -> torch.Tensor:
            g = x.shape[0] // group_size
            f = 1 + (torch.rand(g, 1, 1, 1, device=x.device) * 2 - 1) * color
            return f.repeat_interleave(group_size, dim=0)

        x = (x * factor()).clamp(0, 1)  # brightness
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * factor() + mean).clamp(0, 1)  # contrast
        weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        gray = (x * weights).sum(dim=1, keepdim=True)
        x = (gray + (x - gray) * factor()).clamp(0, 1)  # saturation
    if noise > 0:
        x = (x + torch.randn_like(x) * noise).clamp(0, 1)
    return x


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
    p.add_argument("--epochs", type=float, default=None,
                   help="if set, override --steps with this many full passes over all training frames")
    p.add_argument("--batch", type=int, default=8, help="frames per step (temporal: rounded down to whole segments)")
    p.add_argument("--width", type=int, default=1)
    p.add_argument("--latent-ch", type=int, default=2)
    p.add_argument("--downsample", type=int, default=4, choices=(3, 4), help="latent stride = 2**downsample")
    p.add_argument("--levels", type=int, default=3, help="latent indices live in [-levels, levels]")
    p.add_argument("--step", type=float, default=0.1, help="initial quantizer step")
    p.add_argument("--temporal-frames", type=int, default=0,
                   help=">0 enables causal predictive autoencoder with keyframes every N frames (N even)")
    p.add_argument("--temporal-context", type=int, default=2,
                   help="number of previous reconstructed frames the temporal predictor sees")
    p.add_argument("--lambda-rate", type=float, default=0.02)
    p.add_argument("--w-mse", type=float, default=1.0, help="pixel MSE weight (0 = off)")
    p.add_argument("--w-pose", type=float, default=0.0, help="PoseNet MSE weight on training-clip pairs (0 = off)")
    p.add_argument("--w-seg", type=float, default=0.0, help="SegNet cross-entropy weight on training-clip pairs (0 = off)")
    p.add_argument("--augment", action="store_true", help="augment sampled training frames")
    p.add_argument("--aug-flip", type=float, default=0.5, help="horizontal flip probability")
    p.add_argument("--aug-color", type=float, default=0.1, help="brightness/contrast/saturation jitter amplitude")
    p.add_argument("--aug-noise", type=float, default=0.01, help="Gaussian noise std added to input/target frames")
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
    if a.temporal_frames:
        cfg.update({"temporal_frames": a.temporal_frames, "temporal_context": a.temporal_context})
    out_dir = RUNS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    start = 0
    if a.resume and (out_dir / "ckpt.pt").exists():
        start = int(torch.load(out_dir / "ckpt.pt", map_location="cpu")["step"])
        a.init = str(out_dir / "ckpt.pt")
    init_ck = torch.load(a.init, map_location=device) if a.init else None
    if init_ck is not None and "config" in init_ck:
        cfg = init_ck["config"]
    model = make_model(cfg).to(device)
    if init_ck is not None:
        model.load_state_dict(init_ck["model"])
    temporal_frames = int(cfg.get("temporal_frames", 0) or 0)
    if temporal_frames and temporal_frames % 2:
        raise ValueError("--temporal-frames must be even (evaluator pairs are aligned pairs of frames)")
    store = ClipStore(CACHE)
    ids = store.ids()  # 63 non-public clips; the public test clip is held out
    use_judges = bool(a.w_pose or a.w_seg)
    pairs = use_judges
    if pairs:
        a.batch = max(2, a.batch - a.batch % 2)
        judges = harness.load_judges(device)
    units = make_units(store, ids, pairs, temporal_frames)
    if temporal_frames:
        units_per_batch = max(1, a.batch // temporal_frames)
        unit_name = "segments"
    elif pairs:
        units_per_batch = a.batch // 2
        unit_name = "pairs"
    else:
        units_per_batch = a.batch
        unit_name = "frames"
    if a.epochs is not None:
        a.steps = max(1, int(math.ceil(a.epochs * len(units) / units_per_batch)))
    sampler = EpochSampler(units, units_per_batch, a.seed + start)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    (out_dir / "config.json").write_text(json.dumps({**vars(a), "model_config": cfg}, indent=1))
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; {len(ids)} clips; "
          f"{len(units):,} {unit_name} per epoch; {a.threads} threads; "
          f"{a.steps} steps ({a.steps * units_per_batch / len(units):.2f} epochs); "
          f"temporal={temporal_frames or 'off'}; augment={a.augment}; resuming at step {start}", flush=True)

    t0, log = time.time(), {}
    for step in range(start + 1, a.steps + 1):
        for g in opt.param_groups:
            warm = min(1.0, step / a.warmup)
            g["lr"] = a.lr * warm * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        batch_units = sampler.next_batch()
        if temporal_frames:
            x_seq = sample_sequence_batch(store, batch_units, temporal_frames).to(device)
            b = x_seq.shape[0]
            x = x_seq.reshape(b * temporal_frames, 3, 384, 512)
            if a.augment:
                x = augment_batch(x, a.aug_flip, a.aug_color, a.aug_noise, group_size=temporal_frames)
                x_seq = x.reshape(b, temporal_frames, 3, 384, 512)
            rec_seq, q_seq = model(x_seq)
            rec = rec_seq.reshape(b * temporal_frames, 3, 384, 512)
            q = q_seq.reshape(-1, *q_seq.shape[2:])
        else:
            x = sample_batch(store, batch_units, pairs).to(device)
            if a.augment:
                x = augment_batch(x, a.aug_flip, a.aug_color, a.aug_noise, group_size=2 if pairs else 1)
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
            line = (f"step {step:5d}  ep {sampler.epochs_seen:4.2f}  loss {loss.item():.4f}  psnr {log['psnr']:5.2f}  "
                    f"mean|q| {log['mean_abs_q']:.3f}  zeros {log['zeros']:5.1%}  ~{log['bits_per_frame']:6.0f} B/frame  "
                    + (f"pose {log['pose_mse']:.4f}  seg_ce {log['seg_ce']:.4f}  " if pairs else "")
                    + f"{sps:.2f} it/s")
            print(line, flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save({"model": model.state_dict(), "config": cfg, "step": step, "metrics": log}, out_dir / "ckpt.pt")
    print(f"saved {out_dir / 'ckpt.pt'}", flush=True)


if __name__ == "__main__":
    main()
