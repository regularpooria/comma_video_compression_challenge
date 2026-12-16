"""Judge-view frame cache: decode every clip once into the 512x384 view the judges see.

    python -m nncodec.data --workers 3     # build / resume data_cache/judge_view/

Both judge models consume a frame only after `F.interpolate(size=(384, 512), bilinear)`
(see modules.py), so this cache holds the complete judge-relevant content of each frame.
The public test clip is cached too (needed for fine-tuning and evaluation) but flagged
so it is never sampled for pre-training.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from frame_utils import yuv420_to_rgb

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache" / "judge_view"
JUDGE_H, JUDGE_W = 384, 512
FRAME_SHAPE = (JUDGE_H, JUDGE_W, 3)
PUBLIC_SEGMENT = (ROOT / "public_test_segments.txt").read_text().strip()


def judge_view(rgb: torch.Tensor) -> torch.Tensor:
    """(H, W, 3) uint8 full-res frame -> (384, 512, 3) uint8, using the evaluator's resize."""
    x = rgb.permute(2, 0, 1).unsqueeze(0).float()
    x = F.interpolate(x, size=(JUDGE_H, JUDGE_W), mode="bilinear", align_corners=False)
    return x[0].round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0)


def clip_id(src: Path, src_root: Path) -> str:
    """b0c9...|2018-07-27--06-03-57/10/video.hevc -> b0c9..._2018-07-27--06-03-57__10"""
    return str(src.relative_to(src_root).parent).replace("/", "__").replace("|", "_")


def build_clip(src: str, src_root: str, out_dir: str) -> tuple[str, int, float]:
    """Decode one clip to <out_dir>/<id>.bin (+ .json). Frames are appended, so a
    missing .json marks an interrupted clip and it is rebuilt from scratch."""
    import av

    torch.set_num_threads(1)
    src, out_dir = Path(src), Path(out_dir)
    cid = clip_id(src, Path(src_root))
    bin_path, json_path = out_dir / f"{cid}.bin", out_dir / f"{cid}.json"
    json_path.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    with av.open(str(src), format="hevc") as container, open(bin_path, "wb") as f:
        for frame in container.decode(container.streams.video[0]):
            f.write(judge_view(yuv420_to_rgb(frame)).numpy().tobytes())
            n += 1
    json_path.write_text(json.dumps({"id": cid, "frames": n, "shape": FRAME_SHAPE, "src": str(src)}))
    return cid, n, time.time() - t0


def build(src_dir: Path, out_dir: Path, workers: int) -> None:
    clips = sorted(src_dir.rglob("*.hevc"))
    todo = [(str(s), str(src_dir), str(out_dir)) for s in clips if not (out_dir / f"{clip_id(s, src_dir)}.json").exists()]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(clips)} clips found, {len(todo)} to decode", flush=True)
    if todo:
        with get_context("spawn").Pool(workers) as pool:
            for cid, n, sec in pool.starmap(build_clip, todo):
                print(f"  {cid}: {n} frames in {sec:.0f}s", flush=True)
    index = []
    for meta in sorted(out_dir.glob("*.json")):
        if meta.name == "index.json":
            continue
        d = json.loads(meta.read_text())
        index.append({**d, "bin": str(meta.with_suffix(".bin")), "is_public": d["src"].endswith(PUBLIC_SEGMENT)})
    (out_dir / "index.json").write_text(json.dumps({"clips": index}, indent=1))
    print(f"cached {len(index)} clips, {sum(c['frames'] for c in index)} frames", flush=True)


class ClipStore:
    """Lazy read-only access to the cached clips."""

    def __init__(self, cache: str | Path = CACHE):
        self.cache = Path(cache)
        self.clips = {c["id"]: c for c in json.loads((self.cache / "index.json").read_text())["clips"]}
        self._maps: dict[str, np.memmap] = {}

    def ids(self, include_public: bool = False) -> list[str]:
        return [k for k, c in self.clips.items() if include_public or not c["is_public"]]

    def public_id(self) -> str:
        return next(k for k, c in self.clips.items() if c["is_public"])

    def frames(self, clip_id: str) -> np.memmap:
        """(N, 384, 512, 3) uint8 memmap for one clip."""
        if clip_id not in self._maps:
            c = self.clips[clip_id]
            self._maps[clip_id] = np.memmap(c["bin"], dtype=np.uint8, mode="r", shape=(c["frames"], *FRAME_SHAPE))
        return self._maps[clip_id]


def as_tensor(frame: np.ndarray) -> torch.Tensor:
    """(384, 512, 3) uint8 -> (3, 384, 512) float in [0, 1]."""
    return torch.from_numpy(np.array(frame)).permute(2, 0, 1).float() / 255.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src-dir", default="test_videos")
    p.add_argument("--out", default=str(CACHE.relative_to(ROOT)))
    p.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1), help="one core and ~300 MB each")
    a = p.parse_args()
    build(ROOT / a.src_dir, ROOT / a.out, a.workers)


if __name__ == "__main__":
    main()
