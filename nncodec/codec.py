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


LATENT_MAGIC = b"NNTD"  # temporal-delta latent stream marker


def _delta_encode(latents: np.ndarray) -> np.ndarray:
    """q_t - q_{t-1} over the frame axis (first frame stays absolute)."""
    d = latents.astype(np.int8, copy=True)
    if len(latents) > 1:
        diff = latents[1:].astype(np.int16) - latents[:-1].astype(np.int16)
        if diff.min() < -128 or diff.max() > 127:
            raise ValueError("latent delta does not fit int8; reduce --levels")
        d[1:] = diff.astype(np.int8)
    return d


def _delta_decode(delta: np.ndarray) -> np.ndarray:
    out = delta.astype(np.int16)
    if len(out) > 1:
        np.cumsum(out, axis=0, out=out)
    if out.size and (out.min() < -128 or out.max() > 127):
        raise ValueError("latent delta decode overflow")
    return out.astype(np.int8)


def _pack_sparse_delta(latents: np.ndarray) -> bytes:
    delta = _delta_encode(latents)
    flat = delta.reshape(-1)
    nz = flat != 0
    mask_c = compress(np.packbits(nz).tobytes())
    vals_c = compress(flat[nz].tobytes())
    return struct.pack("<II", len(mask_c), len(vals_c)) + mask_c + vals_c


def _unpack_sparse_delta(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    total = int(np.prod(shape))
    (mask_len, vals_len) = struct.unpack_from("<II", buf, 0)
    pos = 8
    mask = np.unpackbits(np.frombuffer(decompress(buf[pos:pos + mask_len]), dtype=np.uint8))[:total].astype(bool)
    vals = np.frombuffer(decompress(buf[pos + mask_len:pos + mask_len + vals_len]), dtype=np.int8)
    assert int(mask.sum()) == vals.size, "sparse latent value count mismatch"
    flat = np.zeros(total, dtype=np.int8)
    flat[mask] = vals
    return _delta_decode(flat.reshape(shape))


def pack_latents(latents: np.ndarray, temporal: bool = False) -> bytes:
    """Pack int8 latents. With `temporal=True`, tries sparse temporal-delta coding
    (frame-to-frame differences, mostly zeros) and keeps it only if it beats raw brotli."""
    assert latents.dtype == np.int8
    raw = compress(latents.tobytes())
    if not temporal or len(latents) <= 1:
        return raw
    delta = LATENT_MAGIC + b"\x01" + _pack_sparse_delta(latents)
    return delta if len(delta) < len(raw) else raw


def unpack_latents(buf: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of `pack_latents`; accepts legacy raw brotli streams and temporal-delta ones."""
    if buf[:4] == LATENT_MAGIC:
        assert buf[4] == 1, f"unknown latent stream version {buf[4]}"
        out = _unpack_sparse_delta(buf[5:], shape)
        assert out.shape == shape, f"latent shape {out.shape} != {shape}"
        return out
    raw = np.frombuffer(decompress(buf), dtype=np.int8)
    assert raw.size == int(np.prod(shape)), f"latent size {raw.size} != shape {shape}"
    return raw.reshape(shape)
