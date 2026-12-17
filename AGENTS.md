# AGENTS.md

## Policy (read first)
- The README's "coding agents and LLMs policy" applies to agents too: assist with parts of the code, review, and internal analysis, but do not write all submitted code or the full PR description / public comments. Humans must write most of the submission.

## Setup
- Python 3.11 with `uv`. Install exactly one dependency group: `uv sync --group cpu|cu126|cu128|cu130|mps`; the groups are mutually exclusive (`[tool.uv].conflicts`). CI's GPU runner uses `cu128` (includes NVIDIA DALI); CPU uses `cpu`.
- `videos/0.mkv` and `models/*.safetensors` are Git LFS files: run `git lfs install && git lfs pull` before evaluation. Also needs system `ffmpeg` and `unzip`.
- Root `ffmpeg-new` is a checked-in executable used by several `submissions/*/compress.sh` scripts; use it where a script expects it rather than assuming system ffmpeg has the codecs.

## Layout and execution flow
- Root entrypoints: `evaluate.py` (driver/scoring), `frame_utils.py` (datasets, frame conversion), `modules.py` (PoseNet/SegNet `DistortionNet`, weights loaded from `models/`). There is no test suite or linter/typecheck config; `python frame_utils.py` and `python modules.py` are the smoke checks (`modules.py` tries to open an image viewer).
- Device paths differ: CUDA decodes ground truth with DALI; CPU/MPS use PyAV via `yuv420_to_rgb()` in `frame_utils.py`. Custom decoders must match that conversion to preserve score comparability.
- A submission dir is an importable package under `submissions/` (see `baseline_fast`): `compress.sh` builds `archive.zip`, `inflate.sh` receives (archive dir, output dir, video names file) and typically calls `python -m submissions.<dirname>.inflate` from the repo root; keep `submissions/__init__.py` intact.
- Public test data is one 1-minute video: `videos/0.mkv`, listed in `public_test_video_names.txt`. `download_and_remux.sh` restores it from a 2.4 GB zip and rewrites that names file from `public_test_segments.txt`; don't run it casually. The full training zip is kept at `test_videos.zip` / `test_videos/` (both gitignored).
- Fast prototyping: `python preview_frames.py --submission-dir submissions/<name> --frames 12` runs the real compress/inflate on a lossless short clip in `.prototype/<name>/` (gitignored); `notebooks/compression_preview.ipynb` shows SegNet masks for original vs inflated frames. Notebook deps come from `uv sync --group cpu --group notebook`.
- Neural codec work lives in `nncodec/` (training tooling, not used by the harness); see [MODEL.md](MODEL.md) for the architecture, training process, packing/inflation flow, and file map. `python -m nncodec.data` caches every training clip's 512x384 judge view into `data_cache/` (gitignored, ~45 GB, ~20 min with 10 workers at one core and ~300 MB each); `nncodec.train` trains the autoencoder (CPU by default, `--device cuda` also works) on the 63 non-public clips only — the public clip is held out for `nncodec.proxy_score` and official evaluation and must never be trained on. Training uses a shuffled epoch sampler over every frame (every evaluator-style pair when judge losses are on); `--epochs N` overrides `--steps` with N full passes, and `--augment` enables horizontal flips plus brightness/contrast/saturation jitter and Gaussian noise (judge losses `--w-pose/--w-seg` need even batch frames and use training-clip pairs). `--downsample 3` selects the stride-8 (48x64) latent, `4` is stride-16; `--resume` continues `runs/<name>/ckpt.pt`. `--temporal-frames N` (even N) switches to a causal predictive autoencoder with keyframe-aligned N-frame segments and `--temporal-context` previous reconstructed frames (see `MODEL.md`). `nncodec.proxy_score --ckpt runs/<name>/ckpt.pt` gives SegNet/PoseNet distortions and real archive bytes on a few frames (indicative, not the official full score). `submissions/regularpooria_ae/` builds its archive from a checkpoint and inflates by importing `nncodec`; `runs/` is gitignored.
- Both judges read frames only at 512x384 (SegNet: just the second frame of each pair), so the decoder works at that size and `inflate` upsamples to 1164x874. Decoder weights ship inside the archive as int8, and ~147 KB of archive costs 0.1 score.

## Evaluation
- Run `bash evaluate.sh --submission-dir ./submissions/<name> --device cpu|cuda|mps` (or `uv run --group <group> bash evaluate.sh ...`). Option flags also accept underscores; unknown args fail.
- `evaluate.sh` unzips `archive.zip` into `archive/`, runs `inflate.sh`, requires `<basename>.raw` for every line in the names file, then calls `evaluate.py` to write `<submission>/report.txt`.
- Inflated `.raw` files are headerless uint8 RGB `(N, 1164, 874, 3)`; `evaluate.py` hard-asserts 2-frame sequences and matching ground-truth shape. The public video inflates to about 3.7 GB — check disk space.
- `evaluate.sh` recreates `archive/` but does **not** clear `inflated/`; delete stale `.raw` files when changing `inflate.sh`, or missing output can be masked by old files.
- Score (`evaluate.py`, lower is better): `100*segnet_dist + sqrt(10*posenet_dist) + 25*rate`; rate uses the size of all files under `videos/` as the denominator, so don't leave extra files there.

## Submission workflow
- PR needs a downloadable `archive.zip` link plus `inflate.sh`; `archive.zip`, `archive/`, `inflated/`, and `report.txt` are gitignored. Follow `.github/pull_request_template.md` (submission name, report text, GPU requirement for inflation, whether to merge the compression script).
- Evaluation is via `workflow_dispatch` of `.github/workflows/eval.yml`: 30-minute limit, unique `submission_name` vs `master`; CI picks `cu128`/`cuda` on T4 and `cpu`/`cpu` otherwise. Maintainers trigger it after PRs.
- The README leaderboard between `<!-- TABLE-START -->` and `<!-- TABLE-END -->` is regenerated nightly from comma.ai/leaderboard; don't hand-edit that block.
