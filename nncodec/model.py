"""Small depthwise-separable convolutional autoencoder with a quantized sparse latent.

The latent is a (latent_ch, 24, 32) grid per frame (stride 16 from the 384x512 judge view).
Values are uniformly quantized to small integers; an L1 penalty on those integers makes
the code sparse and cheap to entropy-code. Everything is convolutional, so the same
weights run at any resolution, and the decoder is tiny (~50k parameters by default).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_HW = (24, 32)  # for downsample=4; use latent_hw(downsample) for other configs
FULL_HW = (874, 1164)  # the .raw frame size evaluate.py asserts


def latent_hw(downsample: int = 4) -> tuple[int, int]:
    return (384 // (2 ** downsample), 512 // (2 ** downsample))


def to_full(y: torch.Tensor) -> torch.Tensor:
    """(B, 3, 384, 512) decoder output in ~[0,1] -> (B, 3, 874, 1164) float frames.

    This is what inflate writes to the .raw file: bilinearly upsampled and rounded to uint8.
    Rounding uses a straight-through estimator so gradients still flow while training.
    """
    full = F.interpolate(y, size=FULL_HW, mode="bilinear", align_corners=False) * 255.0
    return full + (full.round().clamp(0, 255) - full).detach()


class DWSep(nn.Module):
    """Depthwise 3x3 followed by pointwise 1x1: few parameters, few MACs."""

    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(F.gelu(self.dw(x)))


class Encoder(nn.Module):
    def __init__(self, width: int = 1, latent_ch: int = 2, downsample: int = 4):
        super().__init__()
        c = [x * width for x in [32, 64, 96, 96][:downsample]]  # total stride 2**downsample
        self.stem = nn.Conv2d(3, c[0], 3, stride=2, padding=1)
        self.blocks = nn.Sequential(*[DWSep(c[i], c[i + 1], 2) for i in range(downsample - 1)])
        self.out = nn.Conv2d(c[-1], latent_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.gelu(self.blocks(F.gelu(self.stem(x)))))


class Decoder(nn.Module):
    def __init__(self, width: int = 1, latent_ch: int = 2, downsample: int = 4):
        super().__init__()
        if downsample not in (3, 4):
            raise ValueError("downsample must be 3 (stride 8) or 4 (stride 16)")
        base = [96, 96, 96, 64, 32] if downsample == 4 else [96, 96, 64, 32]
        c = [x * width for x in base]
        self.inp = nn.Conv2d(latent_ch, c[0], 1)
        self.blocks = nn.ModuleList([DWSep(c[i], c[i + 1]) for i in range(len(c) - 1)])  # x2 each: 2**downsample
        self.out = nn.Conv2d(c[-1], 3, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.inp(z))
        for block in self.blocks:
            x = block(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return self.out(x)


class Quantizer(nn.Module):
    """Uniform scalar quantizer over integer indices in [-levels, levels].

    The encoder output is squashed into index space with `levels * tanh(z)` so it can
    never saturate the clamp; round() uses a straight-through gradient. The per-channel
    step (learned, stored as log) maps indices back to decoder input scale.
    """

    def __init__(self, latent_ch: int, levels: int = 3, step: float = 0.1):
        super().__init__()
        self.levels = levels
        self.log_step = nn.Parameter(torch.full((1, latent_ch, 1, 1), float(torch.log(torch.tensor(step)))))

    @property
    def step(self) -> torch.Tensor:
        return torch.exp(self.log_step)

    def _index_space(self, z: torch.Tensor) -> torch.Tensor:
        return self.levels * torch.tanh(z)

    def indices(self, z: torch.Tensor) -> torch.Tensor:
        """Integer indices (floats in [-levels, levels]) for storing / entropy coding."""
        return torch.round(self._index_space(z))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self._index_space(z)
        q = torch.round(u)
        q_ste = u + (q - u).detach()
        return q_ste * self.step, q


class AutoEncoder(nn.Module):
    def __init__(self, width: int = 1, latent_ch: int = 2, levels: int = 3, step: float = 0.1, downsample: int = 4):
        super().__init__()
        self.encoder = Encoder(width, latent_ch, downsample)
        self.decoder = Decoder(width, latent_ch, downsample)
        self.quantizer = Quantizer(latent_ch, levels, step)
        self.levels = levels
        self.downsample = downsample
        self.temporal_frames = 0

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (reconstruction in ~[0,1], integer latent indices)."""
        zq, q = self.quantizer(self.encoder(x))
        return self.decoder(zq), q

    def decode_indices(self, q: torch.Tensor) -> torch.Tensor:
        return self.decoder(q * self.quantizer.step)


class TemporalPredictor(nn.Module):
    """Predicts a residual update to the latest reconstructed frame from the last `context` frames.

    The final layer is zero-initialised, so the model starts by predicting "copy the previous
    frame" and learns motion/corrections from there.
    """

    def __init__(self, context: int = 2, hidden: int = 16):
        super().__init__()
        self.context = context
        self.inp = nn.Conv2d(3 * context, hidden, 3, padding=1)
        self.block = DWSep(hidden, hidden)
        self.out = nn.Conv2d(hidden, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, context, 3, H, W) -> (B, 3, H, W) residual added to the newest frame."""
        x = F.gelu(self.inp(frames.flatten(1, 2)))
        return self.out(self.block(x))


class PredictiveAutoEncoder(nn.Module):
    """Causal predictive autoencoder: encode residual of each frame relative to a prediction from
    the last reconstructed frames. Every segment of `temporal_frames` starts with a keyframe
    (prediction = 0); both training and inference reset context at segment boundaries."""

    def __init__(self, width: int = 1, latent_ch: int = 2, levels: int = 3, step: float = 0.1,
                 downsample: int = 4, temporal_frames: int = 8, temporal_context: int = 2):
        super().__init__()
        if temporal_frames < 2:
            raise ValueError("temporal_frames must be >= 2")
        self.encoder = Encoder(width, latent_ch, downsample)
        self.decoder = Decoder(width, latent_ch, downsample)
        self.quantizer = Quantizer(latent_ch, levels, step)
        self.predictor = TemporalPredictor(temporal_context)
        self.levels = levels
        self.downsample = downsample
        self.temporal_frames = temporal_frames
        self.temporal_context = temporal_context

    def _context_stack(self, ctx: list[torch.Tensor]) -> torch.Tensor:
        """Last `context` reconstructions, (B, context, 3, H, W), detached from autograd."""
        frames = [f.detach() for f in ctx[-self.temporal_context:]]
        pad = self.temporal_context - len(frames)
        if pad > 0:
            frames = [frames[0]] * pad + frames
        return torch.stack(frames, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, 3, 384, 512) -> reconstructions (B, T, 3, 384, 512), indices (B, T, C, h, w)."""
        recs, qs, ctx = [], [], []
        for t in range(x.shape[1]):
            x_t = x[:, t]
            if t == 0:
                pred = torch.zeros_like(x_t)
            else:
                pred = ctx[-1].detach() + self.predictor(self._context_stack(ctx))
            zq, q = self.quantizer(self.encoder(x_t - pred))
            rec = (pred + self.decoder(zq)).clamp(0.0, 1.0)
            recs.append(rec)
            qs.append(q)
            ctx.append(rec)
            if len(ctx) > self.temporal_context:
                ctx = ctx[-self.temporal_context:]
        return torch.stack(recs, dim=1), torch.stack(qs, dim=1)

    def decode_sequence(self, q: torch.Tensor) -> torch.Tensor:
        """Indices (B, T, C, h, w) -> reconstructed (B, T, 3, 384, 512) in [0,1]."""
        step = self.quantizer.step  # (1, C, 1, 1)
        recs, ctx = [], []
        for t in range(q.shape[1]):
            r_hat = self.decoder(q[:, t] * step)
            if t == 0:
                rec = r_hat.clamp(0.0, 1.0)
            else:
                pred = ctx[-1].detach() + self.predictor(self._context_stack(ctx))
                rec = (pred + r_hat).clamp(0.0, 1.0)
            recs.append(rec)
            ctx.append(rec)
            if len(ctx) > self.temporal_context:
                ctx = ctx[-self.temporal_context:]
        return torch.stack(recs, dim=1)


def make_model(config: dict) -> nn.Module:
    """Build the model stored in a checkpoint config (temporal keys absent -> per-frame AutoEncoder)."""
    cfg = dict(config)
    tf = int(cfg.pop("temporal_frames", 0) or 0)
    ctx = int(cfg.pop("temporal_context", 2) or 2)
    if tf > 0:
        return PredictiveAutoEncoder(**cfg, temporal_frames=tf, temporal_context=ctx)
    return AutoEncoder(**cfg)


def encode_batch(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Encode one batch/chunk of frames (N,3,H,W) in [0,1] -> int8 indices (N,C,h,w).

    For a temporal model the chunk is one keyframe-aligned segment (N <= temporal_frames).
    """
    if isinstance(model, PredictiveAutoEncoder):
        _, q = model(x.unsqueeze(0))
        return q[0].to(torch.int8)
    return model.quantizer.indices(model.encoder(x)).to(torch.int8)


def decode_batch(model: nn.Module, q: torch.Tensor) -> torch.Tensor:
    """Decode integer indices (N,C,h,w) -> reconstructed frames (N,3,384,512) in [0,1].

    For a temporal model the chunk is one keyframe-aligned segment (N <= temporal_frames).
    """
    qf = q.float()
    if isinstance(model, PredictiveAutoEncoder):
        return model.decode_sequence(qf.unsqueeze(0))[0]
    return model.decoder(qf * model.quantizer.step)
