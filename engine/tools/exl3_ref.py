"""EXL3 tile decode, numpy reference (research/15-exl3-spec.md section 4 + Slipstream half-bit mcg 2.5/3.5 bpw).

reconstruct(trellis [K/16, N/16, 8*bits_x2] int16, cb) -> Q [K, N] float16 (before Hadamards / suh / svh).
Supports integer bitrates (2, 3, 4 bpw -> nw = 32, 48, 64) and half-integer bitrates (2.5, 3.5 bpw -> nw = 40, 56)
using the alternating 0xAAAA bit mask (D(p) = floor(K) + (p & 1)).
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


def bit_ends(bits_x2):
    """End bit offsets S(p) (exclusive) of the 16-bit window for code positions p = 0..255."""
    p = np.arange(256)
    ka = bits_x2 // 2
    half = bits_x2 & 1
    return (p + 1) * ka + (half * ((p + 1) // 2))


def tile_states(words, bits):
    """words: int16 [..., 8*bits_x2] -> uint32 states [..., 256] in code-position order.
    bits: float/int bitrate (e.g. 2, 2.5, 3, 3.5, 4)."""
    bits_x2 = int(round(bits * 2))
    u16 = words.astype(np.uint16).astype(np.uint32)
    w32 = u16[..., 0::2] | (u16[..., 1::2] << 16)                         # [..., 4*bits_x2]
    R = 128 * bits_x2
    bit_idx = np.arange(R)
    ring = (w32[..., bit_idx >> 5] >> (31 - (bit_idx & 31))) & 1          # [..., R] MSB-first per uint32
    ends = bit_ends(bits_x2)                                              # [256]
    g = (ends[:, None] - 16 + np.arange(16)[None, :]) % R                 # [256, 16] window bits
    win = ring[..., g]                                                    # [..., 256, 16]
    return (win * (1 << np.arange(15, -1, -1))).sum(axis=-1).astype(np.uint32)


def pack_states_np(states, bits):
    """Numpy inverse of tile_states: states [..., 256] -> int16 [..., 8*bits_x2] (MSB-first, uint16-pair swapped)."""
    bits_x2 = int(round(bits * 2))
    ka = bits_x2 // 2
    half = bits_x2 & 1
    lead = states.shape[:-1]
    st = states.reshape(-1, 256).astype(np.uint64)
    T = st.shape[0]
    R = 128 * bits_x2
    ring = np.zeros((T, R), dtype=np.uint8)
    pos = 0
    for p in range(256):
        d = ka + (half & (p & 1))
        for b in range(d - 1, -1, -1):
            ring[:, pos] = (st[:, p] >> b) & 1
            pos += 1
    assert pos == R
    words = (ring.reshape(T, 8 * bits_x2, 16) * (1 << np.arange(15, -1, -1))).sum(axis=-1).astype(np.uint16)
    words = words.reshape(T, -1, 2)[..., ::-1].reshape(T, 8 * bits_x2)
    return words.view(np.int16).reshape(*lead, 8 * bits_x2)


def reconstruct(trellis, cb="mcg"):
    kt, nt, nw = trellis.shape
    assert nw % 8 == 0, f"unexpected trellis width {nw}"
    bits = (nw // 8) / 2.0
    st = tile_states(trellis, bits)                    # [kt, nt, 256]
    vals = codebook(st, cb)                            # [kt, nt, 256] in code order
    tile = np.empty_like(vals)
    tile[..., tc_order()] = vals                       # -> row-major 16x16
    tile = tile.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3)
    return tile.reshape(kt * 16, nt * 16)
