"""Packing model weights and latents into bytes, and back. Used by evaluation and by the submission."""
from __future__ import annotations

import struct

import brotli
import numpy as np
import torch

MAGIC = b"NNAE"


def pack_state_dict(sd: dict) -> bytes:
    """Float tensors become symmetric per-tensor int8 (scale kept as float32), except
    `quantizer.log_step`, which stays float32. Returns the uncompressed container."""
    out = bytearray(MAGIC)
    items = [(k, v) for k, v in sd.items()]
    out += struct.pack("<I", len(items))
    for name, t in items:
        raw = name.endswith("log_step")
        t = t.detach().float().cpu().contiguous()
        scale = 1.0
        if raw:
            data = t.numpy().tobytes()
        else:
            peak = float(t.abs().max()) if t.numel() else 0.0
            scale = peak / 127.0 if peak > 0 else 1.0
            data = torch.round(t / scale).clamp(-127, 127).to(torch.int8).numpy().tobytes()
        nb = name.encode()
        out += struct.pack("<B", len(nb)) + nb
        out += struct.pack("<BfB", int(raw), scale, t.dim()) + struct.pack(f"<{t.dim()}I", *t.shape) + data
    return bytes(out)


def unpack_state_dict(buf: bytes) -> dict:
    assert buf[:4] == MAGIC
    pos, (n,) = 4, struct.unpack_from("<I", buf, 4)
    pos += 4
    sd = {}
    for _ in range(n):
        (nl,) = struct.unpack_from("<B", buf, pos)
        pos += 1
        name = buf[pos:pos + nl].decode()
        pos += nl
        raw, scale, ndim = struct.unpack_from("<BfB", buf, pos)
        pos += 6
        shape = struct.unpack_from(f"<{ndim}I", buf, pos)
        pos += 4 * ndim
        numel = int(np.prod(shape))
        if raw:
            arr = np.frombuffer(buf, dtype=np.float32, count=numel, offset=pos).copy()
        else:
            arr = np.frombuffer(buf, dtype=np.int8, count=numel, offset=pos).astype(np.float32) * scale
        pos += numel * (4 if raw else 1)
        sd[name] = torch.from_numpy(arr.reshape(shape))
    return sd


def compress(data: bytes) -> bytes:
    return brotli.compress(data, quality=11, lgwin=24)


def decompress(data: bytes) -> bytes:
    return brotli.decompress(data)


def pack_latents(q: np.ndarray) -> bytes:
    """(N, C, 24, 32) int8 indices -> compressed bytes."""
    assert q.dtype == np.int8
    return compress(q.tobytes())


def unpack_latents(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    raw = np.frombuffer(decompress(buf), dtype=np.int8)
    assert raw.size == int(np.prod(shape)), f"latent size {raw.size} != shape {shape}"
    return raw.reshape(shape)
