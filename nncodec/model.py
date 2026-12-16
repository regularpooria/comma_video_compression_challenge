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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (reconstruction in ~[0,1], integer latent indices)."""
        zq, q = self.quantizer(self.encoder(x))
        return self.decoder(zq), q

    def decode_indices(self, q: torch.Tensor) -> torch.Tensor:
        return self.decoder(q * self.quantizer.step)
