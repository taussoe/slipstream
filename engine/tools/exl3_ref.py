"""EXL3 tile decode, numpy reference (research/15-exl3-spec.md section 4).

reconstruct(trellis [K/16, N/16, 16*bits] int16, cb) -> Q [K, N] float16 (before Hadamards / suh / svh).
cb: "3inst" | "mcg".
"""
import numpy as np

_TC = None


def tc_order():
    """code position p -> row-major index r*16 + c of the 16x16 tile (mma.m16n8k16 B-fragment order)"""
    global _TC
    if _TC is None:
        p = np.arange(256)
        L, j = p // 8, p % 8
        r = 2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1)
        c = L // 4 + 8 * (j >> 2)
        _TC = r * 16 + c
    return _TC


def codebook(states, cb):
    """16-bit states (uint32 array) -> float16 values"""
    s = states.astype(np.uint64)
    if cb == "mcg":
        x = (s * 0xCBAC1FED) & 0xFFFFFFFF
    else:
        x = (s * 89226354 + 64248484) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    lo = (x & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (x >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
    return (lo + hi).astype(np.float16)   # exact in fp32, one rounding to fp16 (== __hadd)


def tile_states(words, bits):
    """words: int16 [..., 16*bits] -> uint32 states [..., 256] in code-position order"""
    u16 = words.astype(np.uint16).astype(np.uint32)
    w32 = u16[..., 0::2] | (u16[..., 1::2] << 16)                         # [..., 8*bits]
    R = 256 * bits
    bit_idx = np.arange(R)
    ring = (w32[..., bit_idx >> 5] >> (31 - (bit_idx & 31))) & 1          # [..., R] MSB-first per uint32
    p = np.arange(256)
    g = ((p[:, None] + 1) * bits - 16 + np.arange(16)[None, :]) % R      # [256, 16] window bits
    win = ring[..., g]                                                    # [..., 256, 16]
    return (win * (1 << np.arange(15, -1, -1))).sum(axis=-1).astype(np.uint32)


def reconstruct(trellis, cb):
    kt, nt, nw = trellis.shape
    bits = nw // 16
    st = tile_states(trellis, bits)                    # [kt, nt, 256]
    vals = codebook(st, cb)                            # [kt, nt, 256] in code order
    tile = np.empty_like(vals)
    tile[..., tc_order()] = vals                        # -> row-major 16x16
    tile = tile.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3)
    return tile.reshape(kt * 16, nt * 16)
