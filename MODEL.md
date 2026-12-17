# nncodec model and training/inflation process

This document describes the neural codec in `nncodec/` and `submissions/regularpooria_ae/`: what the
model is, how it is trained, and how a checkpoint becomes an `archive.zip` and inflated `.raw` frames.

## 1. What the challenge scores

The harness (`evaluate.py`) scores the inflated video with two frozen judge networks at **512x384**
(the resize is applied inside both judges):

- **SegNet**: per-pixel classification on the *second* frame of each 2-frame sequence (5 classes).
- **PoseNet**: predicts pose features from each 2-frame pair; distortion is MSE on the first 6 dims.
- **Rate**: total size of the archive divided by the size of every file under `videos/`.

The score is lower-is-better:

```text
score = 100 * segnet_dist + sqrt(10 * posenet_dist) + 25 * rate
```

The codec does not try to compress the 1164x874 full-resolution video directly. Both judges only ever
read a 384x512 view (`F.interpolate(..., size=(384, 512), mode="bilinear")`), so the model operates in
that 384x512 judge space, and the decoder's output is bilinearly upsampled to 1164x874 when writing the
`.raw` files. The full-resolution output is only needed for the file format/shape the harness expects.

## 2. The model (`nncodec/model.py`)

`AutoEncoder` is a tiny convolutional encoder / quantizer / decoder:

```text
384x512 RGB frame (3 ch)
        │
   Encoder  (stride 2^downsample)
        │
   latent z (latent_ch x H/2^d x W/2^d)
        │
   Quantizer: u = levels * tanh(z); q = round(u); decoder input = q_ste * step
        │
   Decoder  (upsample x2 + depthwise-separable blocks)
        │
384x512 RGB reconstruction (~[0,1])
        │
   to_full(): bilinear upsample to 874x1164, *255, round/clamp STE
        │
   judge_view(): bilinear resize back to 384x512 for losses / judges
```

### Building blocks

- **`DWSep(cin, cout, stride)`**: depthwise 3x3 convolution (groups=`cin`, no bias) → GELU → pointwise
  1x1 convolution. Cheap in parameters and MACs.
- **`Encoder(width, latent_ch, downsample)`**:
  - stem: 3x3 conv, `3 → 32*width`, stride 2
  - `downsample - 1` `DWSep(..., stride=2)` blocks with channels `[32, 64, 96, 96][:downsample] * width`
  - 1x1 conv to `latent_ch`
  - Total stride is `2**downsample`: 8 (`downsample=3`) or 16 (`downsample=4`).
- **`Decoder(width, latent_ch, downsample)`**:
  - 1x1 conv `latent_ch → base[0] * width`
  - for each stage: bilinear 2x upsample, then `DWSep` to the next channel width
  - base widths are `[96, 96, 96, 64, 32]` for stride 16 (`downsample=4`) and `[96, 96, 64, 32]` for
    stride 8 (`downsample=3`), each multiplied by `width`; final 1x1 conv to 3 channels.
  - Because every stage doubles spatially, the decoder returns to 384x512.
- **`PredictiveAutoEncoder`** (`temporal_frames > 0`, `downsample`, `latent_ch`, etc.): wraps the same
  encoder/decoder/quantizer with a `TemporalPredictor` (a small depthwise-separable conv net with a
  zero-initialised output) that predicts a residual update to the latest reconstructed frame from the
  last `temporal_context` reconstructed frames. Within a keyframe-aligned segment of
  `temporal_frames`, frame 0 is a keyframe (`pred = 0`, same as the per-frame AutoEncoder); later
  frames encode `x_t - pred_t` and decode `clamp(pred_t + r_hat_t, 0, 1)`. Context frames are detached
  in the graph, so training is stable and segment loops match inference exactly. `make_model(config)`
  dispatches to `AutoEncoder` or `PredictiveAutoEncoder`; `encode_batch` / `decode_batch` handle one
  keyframe-aligned chunk for either model.
- **`Quantizer(latent_ch, levels, step)`**:
  - index space is bounded by `levels * tanh(z)`, so values cannot saturate the integer range;
  - `q = round(u)` in `[-levels, levels]`; the gradient is a straight-through estimator
    (`u + (q - u).detach()`);
  - each channel has one learned scale `step = exp(log_step)`, stored as a float parameter and kept as
    float32 when packing weights; decoder input is `q * step`.

### Latent shapes (per frame)

| Config | Latent grid | Channels | Values per frame |
| --- | --- | --- | --- |
| `downsample=3` (stride 8) | 48x64 | `latent_ch` | `latent_ch * 3072` |
| `downsample=4` (stride 16) | 24x32 | `latent_ch` | `latent_ch * 768` |

Latents are integers in `[-levels, levels]` and are stored as int8 before brotli compression.

### Trained checkpoints in this workspace (all local; `runs/` is gitignored)

`runs/gpu_v1/ckpt.pt` (pre-trained) and `runs/gpu_v1_ft/ckpt.pt` (legacy judge fine-tuned on the
public clip under the old `--public` flag; do not reproduce under the current holdout rule) use
`width=2, latent_ch=6, levels=5, downsample=3 (stride 8)`.

`runs/gpu_v2/ckpt.pt` is the first causal predictive model checkpoint (2 epochs on the 63 public-held-out
clips, `--augment --temporal-frames 8 --temporal-context 2 --downsample 3 --latent-ch 6 --levels 5 --width 2
--batch 16`):

```text
parameters: 115,666 (including predictor)
latent per frame: 6 x 48 x 64 (18,432 integers in [-5, 5])
temporal segments: 8 frames (1 keyframe + 7 predicted residuals), context 2 reconstructed frames
proxy score on 128 public frames: segnet 0.01071, posenet 0.8378, rate 0.1331, score 7.294
```

The earlier CPU checkpoints (`cpu_v1`..`cpu_v5`, `ft_v3`, etc.) used smaller `width=1` models; see the
historical run logs under `runs/` when present. `--width 2` quadruples the channel counts of both encoder
and decoder; `--latent-ch 6` and `--downsample 3` trade rate for a larger spatial latent and better judge
fidelity.

## 3. Training data and `nncodec/data.py`

- `python -m nncodec.data --workers N` decodes all `.hevc` clips under `test_videos/` into raw uint8
  RGB frames already resized to the **384x512 judge view** with the evaluator's bilinear resize
  (`judge_view(yuv420_to_rgb(frame))`).
- Each clip is stored as `<clip_id>.bin` + `.json`; `index.json` records frame counts and marks the
  public clip (`public_test_segments.txt`) with `is_public`.
- `ClipStore` memory-maps the `.bin` files lazily. `ids()` returns the 63 non-public clips for
  training; `public_id()` returns the public clip, which is held out for proxy scoring and official
  evaluation and never trained on. The cache is ~43 GB for the 64 clips / 76,778 frames and is
  gitignored.
- CPU decoding uses PyAV + `frame_utils.yuv420_to_rgb`; training samples are read from the cache as
  `(3, 384, 512)` float tensors in `[0, 1]`.

## 4. Training (`nncodec/train.py`)

```bash
python -m nncodec.data --workers 6
python -m nncodec.train --device cuda --name gpu_v2 --epochs 2 --augment \
  --downsample 3 --latent-ch 6 --levels 5 --width 2 --threads 4
python -m nncodec.train --device cuda --name gpu_v2_temporal --epochs 2 --augment \
  --temporal-frames 8 --temporal-context 2 \
  --downsample 3 --latent-ch 6 --levels 5 --width 2 --batch 16 --threads 4
```

There is a single training stage on the 63 non-public clips; the public clip is never included in
training. With `--temporal-frames N` (even N), sampling units are keyframe-aligned N-frame segments
(`start = 0, N, 2N, ...`), frame 0 of each segment is a keyframe, later frames are conditional on the
last `--temporal-context` reconstructed frames, and augmentation geometry is kept consistent across all
frames of a segment. The MSE/rate/judge losses are computed on the flattened frames as usual. For each
step:

1. The `EpochSampler` builds all sampling units — every frame of every non-public clip, or every
   evaluator-aligned pair `(0,1), (2,3), ...` when judge losses are on — shuffles them, and consumes
   them sequentially, so one full epoch sees every frame once. `--epochs N` overrides `--steps` with
   `ceil(N * len(units) / units_per_batch)` steps.
2. Sample the batch from the next shuffled units. With `--augment`, `augment_batch` applies:
   - random horizontal flip (`--aug-flip`, default 0.5; both frames of a pair flip together);
   - brightness, contrast and saturation jitter (`--aug-color`, default ±0.1);
   - Gaussian noise (`--aug-noise`, default std 0.01).
   The frame tensor is clamped to `[0, 1]` after augmentations and is used as both input and
   reconstruction target; judge targets are also computed on the augmented frames.
3. Forward through `AutoEncoder` to get `(rec, q)`.
4. Upsample `rec` to full resolution with `to_full()` and take the judge view back:
   `mse = MSE(judge_view(to_full(rec))/255, x)`.
5. Rate proxy: `rate = mean(|q|)` (L1 on the integer indices); the log also reports zero fraction and
   an entropy lower bound (`bits_per_value`) for diagnostics, but the actual archive uses brotli.
6. Base loss: `w_mse * mse + lambda_rate * rate`.
7. If `--w-pose` or `--w-seg` is non-zero, load frozen `DistortionNet` judges and compute:
   - PoseNet MSE on the first 6 pose dims against the augmented pair's PoseNet output;
   - SegNet cross-entropy against the augmented pair's argmax class (SegNet's argmax has no gradient,
     so the loss matches its logits to the target's chosen class).
   - Targets are computed under `no_grad` on the augmented frames, but gradients flow *through* the
     frozen judges into the decoded frames, so this is expensive compared with MSE-only training.
8. Backprop, gradient clip to 1.0, Adam step with warmup + cosine decay.

Checkpoints (`runs/<name>/ckpt.pt`) contain `model` state dict, `config` (the architecture config),
`step`, and last-step metrics. `runs/<name>/config.json` records the CLI arguments (`vars(args)`);
when a run is initialized from another checkpoint it inherits the model config from that checkpoint,
so the checkpoint's own `config` key is authoritative.

The public clip (`runs/gpu_v1_ft` from the earlier experiment was trained on it) must not be used for
training; it is only read by `proxy_score.py` and the official evaluation.

## 5. Proxy scoring vs official evaluation

`python -m nncodec.proxy_score --ckpt runs/<name>/ckpt.pt --device cuda --frames 64`:

- loads the checkpoint, quantizes/unpacks weights through the exact int8 `codec.pack_state_dict` path
  that ships in the archive, so it scores the weights the submission would actually use;
- encodes the first N public frames in chunks, collects int8 latents, computes SegNet/PoseNet
  distortions on pairs exactly as the evaluator does (on `to_full` output), and computes:
  - `latent_bytes_total` = brotli-compressed latents of N frames, scaled linearly to 1200 frames,
  - `weight_bytes_compressed` = brotli-compressed int8 weights,
  - `rate = (latent_bytes + weights) / size_of_videos/`,
  - `score = 100*segnet + sqrt(10*posenet) + 25*rate`.
- `proxy_score.py` requires `videos/` to contain the real public video (or at least a file of the same
  byte size) because it divides by the total size of files under `videos/`.

`proxy_score` is indicative; `bash evaluate.sh --submission-dir ./submissions/regularpooria_ae ...`
runs the full 1200-frame official evaluation with the real ground truth and reports the official
score in `submissions/<name>/report.txt`.

## 6. Packing, archive and inflation

`submissions/regularpooria_ae/compress.py` (called by `compress.sh`):

1. Decode each listed video frame-by-frame with PyAV + `yuv420_to_rgb` + `judge_view` (same CPU
   evaluator conversion) in chunks of 16 frames.
2. Run only the encoder + quantizer to get integer latent indices per frame, stored as int8.
3. Pack model weights with `codec.pack_state_dict`:
   - every float tensor is symmetrically quantized per tensor to int8 (`scale = max|w| / 127`),
   - `quantizer.log_step` stays raw float32,
   - container is brotli-compressed (`quality=11`, `lgwin=24`) into `archive/weights.bin`.
4. Concatenate all videos' latents and pack with `codec.pack_latents(latents, temporal=True)`: sparse
   frame-to-frame delta coding (nonzero-position mask + values) is tried and kept only when smaller
   than raw brotli; the stream has a small `NNTD` header for the temporal delta variant.
5. Write `archive/meta.json` with model config, latent spatial size and per-video frame counts.
6. Zip the three files with `ZIP_STORED` (already compressed) as `archive.zip`.

For temporal models, `compress.py` and `inflate.py` process each video in keyframe-aligned chunks of
`temporal_frames` frames (last chunk may be shorter); `encode_batch`/`decode_batch` handle both model
types.

`submissions/regularpooria_ae/inflate.py` (called by `inflate.sh`):

1. Decompress `weights.bin` and rebuild the int8-quantized model.
2. Decompress the flat int8 latents, reshape to `(N, latent_ch, H_lat, W_lat)`.
3. For each frame, multiply integer indices by the learned step (`decode_indices`) and run the
   decoder; upsample with `to_full` to 874x1164, round/clamp to uint8 RGB, and write headerless
   `<name>.raw` frames `(N, 874, 1164, 3)`.
4. Inflation imports only `torch`, `numpy`, `brotli` and `nncodec.model`/`codec`; no judge weights
   are needed at inflate time.

## 7. Source map

| File | Role |
| --- | --- |
| `nncodec/model.py` | `AutoEncoder`, `PredictiveAutoEncoder`, `TemporalPredictor`, `Encoder`, `Decoder`, `DWSep`, `Quantizer`, `to_full`, `make_model`, `encode_batch`, `decode_batch` |
| `nncodec/data.py` | HEVC → 384x512 judge-view cache, `ClipStore`, `as_tensor` |
| `nncodec/train.py` | epoch sampler over all training frames, augmentation, MSE/rate/judge losses, checkpointing |
| `nncodec/harness.py` | exact `judge_view` / pair-layout / judge loss helpers |
| `nncodec/proxy_score.py` | fast proxy score on N public frames |
| `nncodec/codec.py` | int8 weight packing, brotli compression, latent pack/unpack |
| `submissions/regularpooria_ae/` | `compress.sh`/`compress.py`, `inflate.sh`/`inflate.py` |
| `GPU_TRAINING_RUN.md` | record of the GPU training run, pod and exact commands |
