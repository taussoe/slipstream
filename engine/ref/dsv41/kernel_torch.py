"""Plain-torch ports of DeepSeek-V4.1's tilelang kernels (inference/kernel.py), for a CPU reference forward.

Same interfaces as kernel.py; numerics follow the tilelang kernels: fp32 compute, power-of-two (UE8M0) scales from
ceil(log2(amax / max)), RNE casts to e4m3 / e2m1, the attention sink in the softmax denominator only, and the
probabilities rounded to bf16 before the P.V product. fp4_act_quant is only used in place by model.py, so only that
form is ported. Differences to the GPU kernels are summation order only.
"""
import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def pow2_ceil(v):
    """2^ceil(log2(v)) for v > 0 (fast_round_scale: the exponent, +1 unless the mantissa is zero)"""
    m, e = torch.frexp(v)   # v = m * 2^e, m in [0.5, 1)
    return torch.ldexp(torch.ones_like(v), torch.where(m == 0.5, e - 1, e))


def _blocks(x, bs):
    return x.float().unflatten(-1, (-1, bs))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """Block-wise e4m3 over the last dim. inplace: quant + dequant back into x; else (fp8 values, fp32 scales)"""
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = pow2_ceil(amax / FP8_MAX) if scale_fmt is not None else amax / FP8_MAX
    q = (xb / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    if inplace:
        x.copy_((q.float() * s).flatten(-2).to(x.dtype))
        return x
    return q.flatten(-2), s.squeeze(-1)


def fp4_round(v):
    """RNE onto the e2m1 grid (|v| <= 6); ties go to the even code (its mantissa bit clear)"""
    a = v.abs()
    g = FP4_GRID.to(v.device)
    hi = torch.searchsorted(g, a.contiguous()).clamp(1, 7)
    lo = hi - 1
    dlo, dhi = a - g[lo], g[hi] - a
    pick = torch.where(dlo < dhi, lo, torch.where(dhi < dlo, hi, torch.where(lo % 2 == 0, lo, hi)))
    return torch.copysign(g[pick], v)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    """Block-wise e2m1 with UE8M0 (indexer) or E4M3 (compressed KV) scales, quant + dequant in place"""
    assert inplace, "model.py only uses fp4_act_quant in place"
    xb = _blocks(x, block_size)
    amax = xb.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (amax.clamp_min(6 * 2**-9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        s = pow2_ceil(amax.clamp_min(6 * 2**-126) / FP4_MAX)
    q = fp4_round((xb / s).clamp(-FP4_MAX, FP4_MAX))
    x.copy_((q * s).flatten(-2).to(x.dtype))
    return x


def _expand_w_scale(s, rows, cols, bs_r, bs_c):
    return s.float().repeat_interleave(bs_r, 0)[:rows].repeat_interleave(bs_c, 1)[:, :cols]


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    """C = dequant(A) @ dequant(B)^T; A per (row, K block), B per (N block, K block)"""
    K, N = a.size(-1), b.size(0)
    A = (_blocks(a, block_size) * a_s.float().unsqueeze(-1)).flatten(-2)
    B = b.float() * _expand_w_scale(b_s, N, K, block_size, block_size)
    return (A @ B.T).to(torch.get_default_dtype())


def fp4_dequant(b, b_s):
    """[N, K/2] float4_e2m1fn_x2 (low nibble first) + [N, K/32] UE8M0 -> fp32 [N, K]"""
    u = b.view(torch.uint8)
    v = torch.stack([FP4_TABLE[(u & 0x0F).long()], FP4_TABLE[(u >> 4).long()]], -1).flatten(-2)
    return v * b_s.float().repeat_interleave(32, 1)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    A = (_blocks(a, act_block_size) * a_s.float().unsqueeze(-1)).flatten(-2)
    return (A @ fp4_dequant(b, b_s).T).to(torch.get_default_dtype())


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk=128):
    """q [b, m, h, d], kv [b, n, d] (K = V), attn_sink [h], topk_idxs [b, m, k] (-1: no slot) -> o [b, m, h, d].
    o = sum_j p_j v_j / (sum_j p_j + exp(sink - M)), p_j = exp(s_j - M), M the max over valid scores (-1e30 if none)"""
    b, m, h, d = q.shape
    o = torch.empty_like(q)
    sink = attn_sink.float()
    for bi in range(b):
        for m0 in range(0, m, chunk):
            idx = topk_idxs[bi, m0:m0 + chunk].long()                            # [c, k]
            valid = idx >= 0
            kvg = kv[bi][idx.clamp_min(0)].float() * valid.unsqueeze(-1)       # [c, k, d]
            qc = q[bi, m0:m0 + chunk].float()                                  # [c, h, d]
            s = torch.einsum("chd,ckd->chk", qc, kvg) * softmax_scale
            s = s.masked_fill(~valid.unsqueeze(1), -torch.inf)
            mx = s.amax(-1, keepdim=True).clamp_min(-1e30)
            p = torch.exp(s - mx)
            den = p.sum(-1) + torch.exp(sink - mx.squeeze(-1))
            num = torch.einsum("chk,ckd->chd", p.to(torch.bfloat16).float(), kvg)
            o[bi, m0:m0 + chunk] = (num / den.unsqueeze(-1)).to(o.dtype)
    return o


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """mixes [b, s, (2 + hc) * hc] -> pre [b, s, hc], post [b, s, hc], comb [b, s, hc, hc] (all fp32)"""
    hc = hc_mult
    m, sc, base = mixes.float(), hc_scale.float(), hc_base.float()
    pre = torch.sigmoid(m[..., :hc] * sc[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc:2 * hc] * sc[1] + base[hc:2 * hc])
    comb = (m[..., 2 * hc:] * sc[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb
