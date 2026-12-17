# GPU training run — 2026-12-16/17

Reference notes for training `nncodec` on a RunPod GPU and bringing checkpoints back into this repo.
All pods used here were terminated at the end of the session.

## Current clean training recipe (no public-clip training)

The public test clip (`videos/0.mkv` / the `is_public` clip in `data_cache/judge_view/index.json`) is
held out for `nncodec.proxy_score` and official evaluation. Never train on it. There is a single
training stage on the 63 non-public clips, with a shuffled epoch sampler over every frame and
optional augmentations:

```bash
# inside a fresh pod clone of the repo
cd /workspace/repo
pip install -q einops timm safetensors segmentation-models-pytorch av brotli tqdm pillow
mkdir -p models
curl -sL -o models/segnet.safetensors \
  https://media.githubusercontent.com/media/regularpooria/comma_video_compression_challenge/master/models/segnet.safetensors
curl -sL -o models/posenet.safetensors \
  https://media.githubusercontent.com/media/regularpooria/comma_video_compression_challenge/master/models/posenet.safetensors
curl -sL -o /workspace/test_videos.zip \
  https://huggingface.co/datasets/commaai/comma2k19/resolve/main/compression_challenge/test_videos.zip
mkdir -p test_videos
python -m zipfile -e /workspace/test_videos.zip test_videos
rm -f /workspace/test_videos.zip

# build 384x512 judge-view cache: 64 clips, 76,778 frames, ~43 GB
python -m nncodec.data --workers 6

# train: 2 full epochs over all 75,578 frames of the 63 non-public clips, with augmentation
# (--epochs N overrides --steps; --threads 4 avoids OpenMP oversubscription on hosts exposing host CPU count)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
python -m nncodec.train --device cuda --name gpu_v2 --epochs 2 --augment \
  --downsample 3 --latent-ch 6 --levels 5 --width 2 --threads 4

# proxy score on the held-out public clip (needs videos/0.mkv byte size under videos/;
# a sparse file of the same size as the real video works if LFS media is not fetched)
mkdir -p videos && truncate -s 37545489 videos/0.mkv
python -m nncodec.proxy_score --ckpt runs/gpu_v2/ckpt.pt --device cuda --frames 64 --threads 4
```

`--augment` applies random horizontal flips (pair-consistent), brightness/contrast/saturation jitter
(`--aug-color` default 0.1), and Gaussian noise (`--aug-noise` default 0.01). `nncodec.train` no
longer has a `--public` option, so the public clip cannot be included in training.

## Pod history

### Clean run attempt — pod `l9n471jh8kp17s` (stopped and deleted)

- **Name:** `nncodec-gpu-v2`
- **Image:** `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`
- **GPU:** NVIDIA RTX 2000 Ada Generation 16 GB, 6 vCPU / 31 GB RAM, EUR-IS-1 / EU-RO-1, $0.24/hr
  (catalog read confirmed LOW availability; A4000 placement failed with a capacity error first).
- **Disk:** 60 GB container disk, no network volume (network volumes require a $5 minimum balance).
- **Status:** data cache built (64 clips, 76,778 frames); training ran with `--epochs 2 --augment`
  at ~4.95 it/s and was stopped by the user at step ~3,840 (~0.41 epoch) before completion.
  Pod was deleted with `delete-pod` (204) and confirmed gone (`get-pod` 404). No checkpoint was
  retrieved from this pod; its container disk was deleted with it.
- **Balance:** $0.9967791431 before → $0.8688327654 after.

### Earlier leaky run — pod `oiuy0wvijp68qz` (terminated; do not use its fine-tuned model)

- **Name:** `nncodec-gpu-v1`; NVIDIA RTX A4000, EUR-IS-1, $0.25/hr, 60 GB container disk.
- Trained `runs/gpu_v1` for 3000 steps (~0.32 epoch) on 63 clips with no augmentation, then
  `runs/gpu_v1_ft` for 1000 steps (~6.7 epochs) on the **public clip** with judge losses. The
  public-clip fine-tune is leaky and `runs/gpu_v1_ft` must not be used for honest evaluation or
  submission. Proxy score on the public clip was 10.66, not meaningful for generalization.
- Pod deleted with `delete-pod` (204), confirmed absent (`get-pod` 404).
- Both checkpoints were copied to local `runs/gpu_v1/ckpt.pt` (SHA-256
  `4af9a1ee9c182d312f02a06d16ed8f2e843cb290bf7a04fc7a5d78081cd9d89c`) and
  `runs/gpu_v1_ft/ckpt.pt` (SHA-256
  `50ba946a45141e2e7cd218c2a6044f545413336fb2b8eddc2934cb539eb26c74`), both width-2/stride-8/6-ch,
  113,935 params.
- Balance: $1.1177712265 → $1.0080946987.

No recharge was ever performed; all pods created in this session are deleted.

## Temporal run `gpu_v2` — 2026-12-17

- **Pod:** `yxz5tdeycjy3dk` (`nncodec-temporal-gpu`), SECURE RTX A4000 16 GB, EUR-IS-1, 60 GB disk, image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`, CUDA floor 12.8, `stopAt` 2026-12-17T06:00:00Z. Terminated after checkpoint download; `get-pod` returned 404.
- **Price / spend:** $0.25/hr listed; balance went $0.8505349654 → $0.5795109376 (~$0.271 spent).
- **Code:** commit `130ae29` cloned from `https://github.com/regularpooria/comma_video_compression_challenge`.
- **Setup:** pip-installed `einops timm safetensors segmentation-models-pytorch av brotli tqdm pillow`; downloaded judge weights from the fork's LFS media URLs and `test_videos.zip` from HuggingFace; extracted to `test_videos/`; built cache with `python -m nncodec.data --workers 16` (64 clips, 76,778 frames, ~43 GB).
- **Training command (inside `/workspace/repo`):**
  ```bash
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m nncodec.train --device cuda --name gpu_v2 \
    --epochs 2 --augment --temporal-frames 8 --temporal-context 2 \
    --downsample 3 --latent-ch 6 --levels 5 --width 2 --batch 16 --threads 4 \
    --save-every 100 --log-every 10
  ```
- **Training result:** 9,435 steps / 2.00 epochs in ~57 min at ~3.06 it/s; final metrics PSNR 32.48, mean|q| 2.068, 115,666 parameters.
- **Proxy score (128 public frames, GPU):**
  ```json
  {"segnet": 0.010710478178225458, "posenet": 0.8378232549875975, "rate": 0.13314030215454112,
   "score": 7.294073043056551, "latent_bytes_per_frame": 4101.328125, "weight_bytes_compressed": 77224}
  ```
- **Checkpoint copied locally before terminate:** `runs/gpu_v2/ckpt.pt` (462 KB, SHA-256 `5e6f12630a6cf83011e7c836568a74609757d68f719d3b84a347e5a3700b7758`), plus `runs/gpu_v2/config.json`, `train.log`, `proxy_score_128.json`.

The unrelated pre-existing EXITED pod `9vdk1auijaa8mg` was left untouched.
