"""slipstream weight packing (numpy).

One weight format for every linear layer in the engine: FP4 E2M1 + one E4M3 scale per 16 contiguous
k + one fp32 scale per tensor (NVFP4 numerics), stored in *fragment-native* tile order for
mma.sync.m16n8k16 (see bench/phase0/gemv_mma.cu, measured 88% of DRAM bandwidth at R=1):

  tile (mt, kt) covers rows mt*16..+15 and k kt*64..+63; tiles are ordered [mt][kt] (row-tile major).
  weights: 512 B per tile; byte  lane*16 + j*4 + b  (lane = g*4+t, k16 step j, fragment register b)
           holds rows  r = mt*16 + g + (b&1)*8, k = kt*64 + j*16 + 2t + (b>>1)*8  (low nibble) and k+1 (high).
  scales:  64 B per tile; byte  rr*4 + j  = e4m3 scale of row mt*16+rr, k-block kt*4+j.

W[n, k] = e2m1(code) * e4m3(scale[n, k//16]) * scale2
"""
import numpy as np

E2M1_POS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def f32_to_e4m3(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> e4m3fn byte (saturating at 448), via exhaustive table."""
    codes = np.arange(256, dtype=np.uint8)
    from_ref = _e4m3_table()
    valid = ~np.isnan(from_ref) & (codes < 0x80)          # non-negative finite codes
    vals = from_ref[valid]; cods = codes[valid]
    order = np.argsort(vals); vals = vals[order]; cods = cods[order]
    a = np.minimum(np.abs(x), 448.0)
    i = np.clip(np.searchsorted(vals, a), 1, len(vals) - 1)
    lo, hi = vals[i - 1], vals[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & (cods[i] % 2 == 0))
    c = np.where(pick_hi, cods[i], cods[i - 1]).astype(np.uint8)
    return c | np.where(x < 0, 0x80, 0).astype(np.uint8)


def _e4m3_table() -> np.ndarray:
    b = np.arange(256, dtype=np.uint32)
    e = ((b >> 3) & 0xF).astype(np.int32); m = (b & 7).astype(np.float32)
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * np.exp2(e - 7.0)).astype(np.float32)
    v = np.where(b & 0x80, -v, v)
    v[(b & 0x7F) == 0x7F] = np.nan
    return v


def nvfp4_scale2(w: np.ndarray) -> float:
    return (float(np.abs(w).max()) or 1.0) / (6.0 * 448.0)


def quantize_nvfp4(w: np.ndarray, scale2: float = None):
    """float32 [N, K] -> (codes uint8 [N, K] (4-bit), scales e4m3 uint8 [N, K/16], scale2 float).
    Standard recipe: scale2 = amax / (6*448); block scale = e4m3(block_amax / 6 / scale2);
    codes = round-to-nearest E2M1 of w / (block_scale*scale2).
    scale2 given: quantize a slice exactly as it is quantized inside the full matrix (tensor-parallel shards)."""
    n, k = w.shape
    assert k % 16 == 0
    if scale2 is None:
        scale2 = nvfp4_scale2(w)
    blocks = w.reshape(n, k // 16, 16)
    bmax = np.abs(blocks).max(axis=2)
    sc = f32_to_e4m3(bmax / 6.0 / scale2)
    scf = _e4m3_table()[sc].astype(np.float32) * scale2
    scf = np.where(scf == 0, 1.0, scf)
    q = blocks / scf[:, :, None]
    a = np.abs(q)
    # nearest of E2M1 magnitudes, ties to even code
    mids = (E2M1_POS[1:] + E2M1_POS[:-1]) / 2
    idx = np.searchsorted(mids, a, side="left")
    # side="left" maps an exact midpoint to the lower code; round ties to the even code instead
    tie = np.isin(a, mids)
    idx = np.where(tie & (idx % 2 == 1), idx + 1, idx)
    idx = np.minimum(idx, 7).astype(np.uint8)
    codes = idx | np.where(q < 0, 8, 0).astype(np.uint8)
    return codes.reshape(n, k), sc, scale2


def _e2m1_codes(q: np.ndarray) -> np.ndarray:
    """nearest E2M1 code of q (saturating at 6), ties to the even code"""
    a = np.abs(q)
    mids = (E2M1_POS[1:] + E2M1_POS[:-1]) / 2
    idx = np.searchsorted(mids, a, side="left")
    tie = np.isin(a, mids)
    idx = np.where(tie & (idx % 2 == 1), idx + 1, idx)
    idx = np.minimum(idx, 7).astype(np.uint8)
    return idx | np.where(q < 0, 8, 0).astype(np.uint8)


def quantize_nvfp4_mse(w: np.ndarray, scale2: float = None, search=(-2, -1, 0, 1)):
    """quantize_nvfp4 with the e4m3 block scale chosen per 16-block among neighbouring codes of the amax rule
    (offsets `search`) to minimise the block's squared error. Same storage format; decode unchanged."""
    n, k = w.shape
    if scale2 is None:
        scale2 = nvfp4_scale2(w)
    tab = _e4m3_table()
    blocks = w.reshape(n, k // 16, 16).astype(np.float32)
    base = f32_to_e4m3(np.abs(blocks).max(axis=2) / 6.0 / scale2).astype(np.int32)
    vals = np.concatenate([E2M1_POS, -E2M1_POS])
    best_err = best_sc = best_codes = None
    for off in search:
        sc = np.clip(base + off, 0, 0x7E).astype(np.uint8)   # positive finite e4m3 codes (value-ordered)
        scf = tab[sc].astype(np.float32) * np.float32(scale2)
        scf_safe = np.where(scf == 0, 1.0, scf)
        codes = _e2m1_codes(blocks / scf_safe[:, :, None])
        deq = vals[codes] * scf[:, :, None]
        err = ((deq - blocks) ** 2).sum(axis=2)
        if best_err is None:
            best_err, best_sc, best_codes = err, sc, codes
        else:
            m = err < best_err
            best_err = np.where(m, err, best_err)
            best_sc = np.where(m, sc, best_sc)
            best_codes = np.where(m[:, :, None], codes, best_codes)
    return best_codes.reshape(n, k), best_sc.astype(np.uint8), scale2


def nibbles_from_packed(packed: np.ndarray) -> np.ndarray:
    """checkpoint NVFP4 uint8 [N, K/2] (low nibble = even k) -> codes uint8 [N, K]."""
    n, kh = packed.shape
    c = np.empty((n, kh * 2), dtype=np.uint8)
    c[:, 0::2] = packed & 0xF
    c[:, 1::2] = packed >> 4
    return c


def pack_fragment(codes: np.ndarray, scales: np.ndarray):
    """codes [N, K] (values 0..15), scales [N, K/16] e4m3 bytes -> (weights bytes, scale bytes) in tile order."""
    n, k = codes.shape
    assert n % 16 == 0 and k % 64 == 0, (n, k)
    mt, kt = n // 16, k // 64
    # codes -> [mt, 2(rhi), 8(g), kt, 4(j), 2(hi8), 4(t), 2(odd)]
    c = codes.reshape(mt, 2, 8, kt, 4, 2, 4, 2)
    byte = (c[..., 0] | (c[..., 1] << 4)).astype(np.uint8)       # [mt, rhi, g, kt, j, hi8, t]
    # target order: [mt, kt, g, t, j, b] with b = rhi + 2*hi8
    byte = byte.transpose(0, 3, 2, 6, 4, 5, 1)                    # [mt, kt, g, t, j, hi8, rhi]
    w = np.ascontiguousarray(byte).reshape(-1)
    s = scales.reshape(mt, 16, kt, 4).transpose(0, 2, 1, 3)       # [mt, kt, rr, j]
    return w, np.ascontiguousarray(s).reshape(-1)


def pack_native(codes: np.ndarray, scales: np.ndarray):
    """Like pack_fragment, but in the A-fragment layout of the native block-scaled FP4 mma (m16n8k64, kind::mxf4nvf4):
    tile [16 rows][64 k], lane l = 4g + t holds 16 bytes = 4 registers: (row g, k 8t..8t+7), (row g+8, same k),
    (row g, k 32+8t..39+8t), (row g+8, same); low nibble = even k. Scales are unchanged (tile [16 rows][4 blocks]).
    The W4A16 kernels read the same layout with a matching k permutation of the activations."""
    n, k = codes.shape
    assert n % 16 == 0 and k % 64 == 0, (n, k)
    mt, kt = n // 16, k // 64
    c = codes.reshape(mt, 2, 8, kt, 2, 4, 4, 2)                     # [mt, rhi, g, kt, khalf, t, i, odd]
    byte = (c[..., 0] | (c[..., 1] << 4)).astype(np.uint8)          # [mt, rhi, g, kt, khalf, t, i]
    byte = byte.transpose(0, 3, 2, 5, 4, 1, 6)                       # [mt, kt, g, t, khalf, rhi, i]
    w = np.ascontiguousarray(byte).reshape(-1)
    s = scales.reshape(mt, 16, kt, 4).transpose(0, 2, 1, 3)
    return w, np.ascontiguousarray(s).reshape(-1)


def interleave_gate_up(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Rows [gate 8i..8i+7, up 8i..8i+7] per m16 tile, so a thread's C-fragment rows g and g+8 are
    gate row j and up row j -> SwiGLU in the GEMM epilogue."""
    n = gate.shape[0]
    assert n % 8 == 0 and up.shape == gate.shape
    rest = gate.shape[1:]
    return np.stack([gate.reshape(n // 8, 8, *rest), up.reshape(n // 8, 8, *rest)], axis=1).reshape(2 * n, *rest)


def unpack_fragment_dequant(w: np.ndarray, s: np.ndarray, n: int, k: int, scale2: float) -> np.ndarray:
    """Inverse of pack_fragment + dequant, for tests."""
    from_e = _e4m3_table()
    mt, kt = n // 16, k // 64
    byte = w.reshape(mt, kt, 8, 4, 4, 2, 2).transpose(0, 6, 2, 1, 4, 5, 3)   # [mt, rhi, g, kt, j, hi8, t]
    c = np.stack([byte & 0xF, byte >> 4], axis=-1).reshape(n, k)
    vals = np.concatenate([E2M1_POS, -E2M1_POS])[c]
    sc = s.reshape(mt, kt, 16, 4).transpose(0, 2, 1, 3).reshape(n, k // 16)
    return vals * np.repeat(from_e[sc], 16, axis=1) * scale2


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, K = 64, 256
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.02
    codes, sc, s2 = quantize_nvfp4(w)
    pw, ps = pack_fragment(codes, sc)
    back = unpack_fragment_dequant(pw, ps, N, K, s2)
    rel = np.linalg.norm(back - w) / np.linalg.norm(w)
    print(f"roundtrip pack/unpack + quant: rel err {rel:.4f} (NVFP4 RTN on gaussian is ~0.09-0.11)")
    # pack must be a pure permutation: compare against direct dequant of the unpacked codes
    direct = np.concatenate([E2M1_POS, -E2M1_POS])[codes] * np.repeat(_e4m3_table()[sc], 16, axis=1) * s2
    assert np.array_equal(direct, back), "pack_fragment is not a lossless permutation"
    gu = interleave_gate_up(np.arange(16)[:, None] * np.ones((1, 2)), 100 + np.arange(16)[:, None] * np.ones((1, 2)))
    assert list(gu[:16, 0]) == [0, 1, 2, 3, 4, 5, 6, 7, 100, 101, 102, 103, 104, 105, 106, 107]
    print("pack_fragment lossless, interleave ok")
