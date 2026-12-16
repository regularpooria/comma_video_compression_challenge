#!/usr/bin/env python
"""Isolated compress -> inflate preview on a handful of frames.

Run from the repo root:
    python preview_frames.py --submission-dir submissions/regularpooria_v0 --frames 12

It copies the submission's scripts into .prototype/<name>/, makes a lossless short
clip from the requested frames, runs the real compress.sh and inflate.sh there,
and saves .prototype/<name>/preview.json for notebooks/compression_preview.ipynb.

The full evaluation compares PoseNet/SegNet on the original decoded frames vs the
inflated .raw frames, i.e. original -> compress -> inflate -> compare. This tool
uses the same scripts; it only shortens the input.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import av
import numpy as np

from frame_utils import camera_size, segnet_model_input_size, yuv420_to_rgb

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT = camera_size
FRAME_BYTES = WIDTH * HEIGHT * 3
SKIP_NAMES = {"archive", "archive.zip", "inflated", "report.txt", "__pycache__", "preview.json", "names.txt", "videos"}
COPY_SUFFIXES = {".sh", ".py", ".json", ".txt", ".toml", ".yaml", ".yml"}


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def _run(cmd: list, *, cwd: Path = ROOT) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(ROOT / ".venv")
    env["PATH"] = str(ROOT / ".venv/bin") + os.pathsep + env.get("PATH", "")
    subprocess.run([str(x) for x in cmd], cwd=cwd, env=env, check=True)


def make_short_clip(video: Path, dst: Path, n_frames: int, start_frame: int = 0) -> int:
    """Write exactly n_frames frames, losslessly, into an mkv usable by compress.sh."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
        "-r", "20", "-i", "pipe:0", "-an",
        "-c:v", "libx265", "-preset", "ultrafast", "-qp", "0", "-pix_fmt", "yuv420p",
        "-x265-params", "log-level=none", str(dst),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    written = 0
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            for i, frame in enumerate(container.decode(stream)):
                if i < start_frame:
                    continue
                if written >= n_frames:
                    break
                rgb = yuv420_to_rgb(frame)
                assert (rgb.shape[1], rgb.shape[0]) == (WIDTH, HEIGHT), rgb.shape
                proc.stdin.write(rgb.numpy().tobytes())
                written += 1
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while writing the short clip")
    return written


def prepare_scratch(submission_dir: Path, scratch_root: Path) -> Path:
    """Copy the submission's scripts into an isolated dir; symlink other assets."""
    scratch = scratch_root / submission_dir.name
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for entry in sorted(submission_dir.iterdir()):
        if entry.name in SKIP_NAMES:
            continue
        target = scratch / entry.name
        if entry.is_file() and entry.suffix in COPY_SUFFIXES:
            shutil.copy2(entry, target)
        elif entry.is_file() or entry.is_dir():
            target.symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return scratch


def run_preview(
    submission_dir: str | Path = "submissions/regularpooria_v0",
    video: str | Path = "videos/0.mkv",
    frames: int = 12,
    start_frame: int = 0,
    scratch_root: str | Path = ".prototype",
) -> dict:
    """Compress/inflate only `frames` frames; return the preview metadata dict."""
    submission_dir, video = _resolve(submission_dir), _resolve(video)
    scratch_root = _resolve(scratch_root)
    for script in ("compress.sh", "inflate.sh"):
        if not (submission_dir / script).is_file():
            raise FileNotFoundError(f"{script} not found in {submission_dir}")

    scratch = prepare_scratch(submission_dir, scratch_root)
    clip_name = video.name
    names_file = scratch / "names.txt"
    names_file.write_text(clip_name + "\n")

    n = make_short_clip(video, scratch / "videos" / clip_name, frames, start_frame)
    _run(["bash", scratch / "compress.sh", "--in-dir", scratch / "videos", "--video-names-file", names_file])
    _run(["bash", scratch / "inflate.sh", scratch / "archive", scratch / "inflated", names_file])

    archive = scratch / "archive.zip"
    raw = scratch / "inflated" / f"{video.stem}.raw"
    expected = n * FRAME_BYTES
    if not raw.is_file() or raw.stat().st_size != expected:
        raise RuntimeError(f"{raw} has {raw.stat().st_size if raw.exists() else 0} bytes, expected {expected}")

    meta = {
        "dir": str(scratch),
        "submission": str(submission_dir),
        "source_video": str(video),
        "start_frame": start_frame,
        "frames": n,
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "raw": str(raw),
        "raw_bytes": raw.stat().st_size,
    }
    (scratch / "preview.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def read_source_frames(video: str | Path, start_frame: int = 0, n_frames: int | None = None) -> np.ndarray:
    """Decode original RGB frames with the evaluator's YUV -> RGB conversion."""
    frames = []
    with av.open(str(_resolve(video))) as container:
        for i, frame in enumerate(container.decode(container.streams.video[0])):
            if i < start_frame:
                continue
            if n_frames is not None and len(frames) >= n_frames:
                break
            frames.append(yuv420_to_rgb(frame).numpy())
    return np.stack(frames)


def load_frames(preview_dir: str | Path, max_frames: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Load (original RGB, inflated RGB) arrays of shape (N, 874, 1164, 3)."""
    meta = json.loads((Path(preview_dir) / "preview.json").read_text())
    n = meta["frames"] if max_frames is None else min(max_frames, meta["frames"])
    original = read_source_frames(meta["source_video"], meta["start_frame"], n)
    raw = np.memmap(meta["raw"], dtype=np.uint8, mode="r", shape=(meta["frames"], HEIGHT, WIDTH, 3))
    return original, np.asarray(raw[:n])


def segmentation_previews(
    original: np.ndarray,
    reconstructed: np.ndarray,
    device: str = "cpu",
    batch_size: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame SegNet argmax IDs for both versions and their disagreement mask.

    The official metric only scores the last frame of each 2-frame sequence; these
    per-frame predictions are for visualization. Use `pair_distortions` below for
    the exact metric on the preview clip.
    """
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    from modules import SegNet, segnet_sd_path

    net = SegNet().eval().to(device)
    net.load_state_dict(load_file(segnet_sd_path, device=str(device)))

    def predict(frames: np.ndarray) -> np.ndarray:
        x = torch.tensor(frames, dtype=torch.float32).permute(0, 3, 1, 2).to(device)
        x = F.interpolate(x, size=(segnet_model_input_size[1], segnet_model_input_size[0]), mode="bilinear")
        preds = []
        with torch.inference_mode():
            for i in range(0, len(x), batch_size):
                preds.append(net(x[i:i + batch_size]).argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)

    seg_original, seg_reconstructed = predict(original), predict(reconstructed)
    return seg_original, seg_reconstructed, seg_original != seg_reconstructed


def pair_distortions(original: np.ndarray, reconstructed: np.ndarray, device: str = "cpu", batch_size: int = 8) -> tuple[float, float]:
    """Exact PoseNet MSE and SegNet disagreement over complete 2-frame pairs."""
    import torch

    from modules import DistortionNet, posenet_sd_path, segnet_sd_path

    n = min(len(original), len(reconstructed)) // 2 * 2
    if n == 0:
        raise ValueError("need at least 2 frames")
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, device)
    x = torch.from_numpy(original[:n].copy()).reshape(-1, 2, HEIGHT, WIDTH, 3).to(device)
    y = torch.from_numpy(reconstructed[:n].copy()).reshape(-1, 2, HEIGHT, WIDTH, 3).to(device)
    pose, seg = [], []
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            p, s = net.compute_distortion(x[i:i + batch_size], y[i:i + batch_size])
            pose.append(p.mean().item())
            seg.append(s.mean().item())
    return float(np.mean(pose)), float(np.mean(seg))


def plot_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    seg_original: np.ndarray,
    seg_reconstructed: np.ndarray,
    disagree: np.ndarray,
    start: int = 0,
    count: int = 6,
):
    import matplotlib.pyplot as plt

    stop = min(start + count, len(original), len(reconstructed))
    rows = [
        ("original RGB", original, None, None, None),
        ("original SegNet", seg_original, "tab10", 0, 9),
        ("inflated RGB", reconstructed, None, None, None),
        ("inflated SegNet", seg_reconstructed, "tab10", 0, 9),
        ("class disagreement", disagree, "gray", 0, 1),
    ]
    fig, axes = plt.subplots(len(rows), stop - start, figsize=(3 * (stop - start), 13), squeeze=False)
    for row, (title, data, cmap, vmin, vmax) in enumerate(rows):
        for col, idx in enumerate(range(start, stop)):
            kwargs = {"cmap": cmap, "vmin": vmin, "vmax": vmax} if cmap else {}
            axes[row, col].imshow(data[idx], **kwargs)
            axes[row, col].set_title(f"{title} #{idx}")
            axes[row, col].axis("off")
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-dir", default="submissions/regularpooria_v0")
    parser.add_argument("--video", default="videos/0.mkv")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--scratch-root", default=".prototype")
    args = parser.parse_args()
    meta = run_preview(args.submission_dir, args.video, args.frames, args.start_frame, args.scratch_root)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
