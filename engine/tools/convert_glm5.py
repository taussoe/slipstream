"""Convert GLM-5.3-Flash (nvidia NVFP4 checkpoint: NVFP4 experts + dense MLPs, BF16 rest) into slipstream weight files.

Output: <out>/weights.vbin + <out>/index.json (same container as convert_qwen4exp.py; kinds fp4 | bf16 | f32 | u8).
Spec: research/10-glm53-spec.md. Tensor parallelism splits heads / intermediate dims / vocab; everything else is
replicated. Engine-side names (one fused GEMM per shared input):

  per layer  L.hc_attn_fn / L.hc_ffn_fn            bf16 [24, 16384]   mHC mix (replicated)
             L.hc_attn_base / _scale, L.hc_ffn_*   f32
             L.input_layernorm / post_attention_layernorm  f32
  KDA        L.kda.in_all     [q 32h*128 | k | v | b 32 | f_a 128 | g_a 128]  (rank heads; f_a/g_a replicated)
             L.kda.f_b, L.kda.g_b   [rank 4096, 128]
             L.kda.conv f32 [rank 3*4096, 4] (q|k|v channels), L.kda.dt_bias f32 [4096], L.kda.A_log f32 [32],
             L.kda.o_norm f32 [128], L.kda.o_proj [4096, rank 4096] (row-parallel: partial sums)
  MLA        L.mla.x_all      [q_a 1536 | kv_a 512 | idx.wk 128 | idx.weights_proj 32 | idx.gate 128]  (replicated)
             L.mla.q_all      [q_b rank 32h*256 | idx.wq_b 4096]  (K = 1536)
             L.mla.wkT  bf16 [32, 512, 256]  absorbed key   (q~_h = WkT_h q_h)
             L.mla.wv   bf16 [32, 256, 512]  absorbed value (o_h = Wv_h o_lat)
             L.mla.o_proj [4096, rank 8192]; norms / indexer LayerNorm / ape f32
  MLP        L.mlp.router bf16 [288, 4096], L.mlp.bias f32 [288]
             L.mlp.experts.{e}.gate_up (rows gate/up interleaved, rank 1024 each) / .down: native NVFP4, lossless
             L.mlp.shared.gate_up / .down: requantized from BF16 (or MXFP8 / kept, see --fmt)
             L.mlp.experts_input_scale f32 [289, 2] (row 288 = shared: 0)
             dense layers 0-2: L.mlp.dense.gate_up / .down (lossless NVFP4, rank 6144)
  MTP (45)   as a MLA+MoE layer plus mtp.eh_proj [4096, rank 4096 cols] (row-parallel), mtp.enorm/hnorm/head_norm
  top        embed bf16 (replicated), lm_head [rank 77440, 4096], norm f32

--fmt group=fmt[+fmt] chooses the storage of the BF16 groups: fp4 (NVFP4, engine packer), mx8 (MXFP8 originals for
W8A8 tensor cores), bf16 (as stored). Several formats: both are written (decode / prefill paths).

usage: python convert_glm5.py <snapshot> <out_dir> [--tp 2 --rank r] [--layers N] [--fmt kda=fp4+mx8,...]
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import interleave_gate_up, nibbles_from_packed, nvfp4_scale2, pack_fragment, pack_native, quantize_nvfp4, quantize_nvfp4_mse, f32_to_e4m3, _e4m3_table  # noqa: E402

PFX = "model.language_model."
E4M3 = _e4m3_table()
DEFAULT_FMT = {"kda": "fp4+mx8", "kda_lr": "fp4", "mla": "fp4+mx8", "q_all": "fp4+mx8", "shared": "fp4", "lm_head": "fp4",
               "mtp_proj": "fp4", "mtp_experts": "fp4"}


class Writer:
    def __init__(self, out):
        self.f = open(os.path.join(out, "weights.vbin"), "wb")
        self.off = 0
        self.index = {}

    def blob(self, b: bytes) -> int:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad); self.off += pad
        o = self.off
        self.f.write(b); self.off += len(b)
        return o

    def fp4(self, name, codes, scales, scale2, native=False):
        n, k = codes.shape
        if n % 16:
            p = 16 - n % 16
            codes = np.concatenate([codes, np.zeros((p, k), np.uint8)])
            scales = np.concatenate([scales, np.zeros((p, k // 16), np.uint8)])
        w, s = (pack_native if native else pack_fragment)(codes, scales)
        self.index[name] = {"kind": "fp4", "n": int(codes.shape[0]), "n_logical": int(n), "k": int(k),
                            "scale2": float(scale2), "w": self.blob(w.tobytes()), "s": self.blob(s.tobytes())}
        if native:
            self.index[name]["layout"] = "nvf4"

    def raw(self, name, arr: np.ndarray, kind):
        arr = np.ascontiguousarray(arr)
        self.index[name] = {"kind": kind, "shape": list(arr.shape), "off": self.blob(arr.tobytes()), "bytes": int(arr.nbytes)}


def mx8_quant(w):
    """MXFP8 of a float32 [N, K] matrix: per 32 k the smallest power-of-two scale 2^e with amax / 2^e <= 448 (no clipping,
    unlike the OCP rule 2^(floor(log2 amax) - 8)), e4m3 RNE. Same numbers as the reference's fp8_roundtrip (glm5next.py)
    and the engine's activation quantizer (fp8::quant_mx8)."""
    n, k = w.shape
    b = w.reshape(n, k // 32, 32)
    amax = np.abs(b).max(axis=2).astype(np.float64)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-38) / 448.0)), 0).astype(np.int32)
    e = np.where(amax / np.exp2(e) > 448.0, e + 1, e)
    codes = f32_to_e4m3(b / np.exp2(e.astype(np.float32))[:, :, None]).reshape(n, k)
    return codes, (e + 127).astype(np.uint8)


def mx8_tiles(c, sc):
    """MXFP8 codes [N, K] + e8m0 scales [N, K/32] -> mma.m16n8k32 A-fragment tiles (kernels/fp8_gemm.cuh)."""
    N, K = c.shape
    assert N % 16 == 0 and K % 128 == 0, c.shape
    g, t = np.arange(32) // 4, np.arange(32) % 4
    rows = np.stack([g, g + 8, g, g + 8], 1)[:, :, None].repeat(4, 2).reshape(32, 16)
    ks = (np.stack([4 * t, 4 * t, 16 + 4 * t, 16 + 4 * t], 1)[:, :, None] + np.arange(4)).reshape(32, 16)
    tiles = c.reshape(N // 16, 16, K // 32, 32).transpose(0, 2, 1, 3)[:, :, rows, ks]
    return np.ascontiguousarray(tiles).reshape(N, K), np.ascontiguousarray(sc.reshape(N // 16, 16, K // 32).transpose(0, 2, 1)).reshape(N, K // 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("out")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None, help="convert only the first N layers (testing)")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--fmt", default="", help="group=fmt[+fmt],... overrides of " + json.dumps(DEFAULT_FMT))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--fp4-mse", action="store_true", help="requantized NVFP4: per-block scale chosen for minimum squared error")
    ap.add_argument("--experts-bf16", default="", help="BF16 snapshot (zai-org GLM-5.3-Flash-BF16): the routed experts are "
                    "quantized from its BF16 weights (with --fp4-mse: MSE block scales) instead of repacking the NVFP4 ones")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fmt = dict(DEFAULT_FMT)
    for kv in filter(None, a.fmt.split(",")):
        g, f = kv.split("=")
        assert g in fmt, g
        fmt[g] = f
    for g, f in fmt.items():
        assert all(x in ("fp4", "mx8", "bf16") for x in f.split("+")), (g, f)
    ck = Checkpoint(a.snapshot)
    ckb = Checkpoint(a.experts_bf16) if a.experts_bf16 else None
    cfg = json.load(open(f"{a.snapshot}/config.json"))["text_config"]
    nL = a.layers or cfg["num_hidden_layers"]
    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp
    lt = cfg["layer_types"]
    kda_layers = {i for i in range(cfg["num_hidden_layers"]) if lt[i] == "linear_attention"}
    W = Writer(a.out)
    pool = ThreadPoolExecutor(a.threads)
    t0 = time.time()
    H = 64 // tp           # KDA / MLA heads per rank
    IE = cfg["moe_intermediate_size"] // tp
    ID = cfg["intermediate_size"] // tp
    V = cfg["vocab_size"] // tp

    def f32(name):
        t = ck.get(name); dt = ck.index[name][3]
        return bf16_to_f32(t) if dt == "BF16" else t.astype(np.float32)

    def rows(start, n):
        return np.arange(start, start + n)

    def head_rows(hd, base=0, h=None):   # rows of this rank's heads in a [64*hd] head-major output
        return rows(base + rk * (h or H) * hd, (h or H) * hd)

    def write_dense(name, mats, group, native=False):
        """mats: list of float32 [n_i, K] (already TP-sliced) row-stacked into one matrix in the group's formats.
        scale2 (fp4) uses the max over the parts of the full (unsliced) matrices -> identical across ranks."""
        full = np.concatenate([m for m, _ in mats])
        s2 = max(s for _, s in mats)
        for f in fmt[group].split("+"):
            if f == "fp4":
                codes = np.empty(full.shape, np.uint8)
                scs = np.empty((full.shape[0], full.shape[1] // 16), np.uint8)
                ch = 2048

                quant = quantize_nvfp4_mse if a.fp4_mse else quantize_nvfp4

                def q(r):
                    c, s, _ = quant(full[r:r + ch], s2)
                    codes[r:r + ch] = c; scs[r:r + ch] = s
                list(pool.map(q, range(0, full.shape[0], ch)))
                W.fp4(name, codes, scs, s2, native=native)
            elif f == "mx8":
                n = full.shape[0]
                pad = (-n) % 16
                fx = np.concatenate([full, np.zeros((pad, full.shape[1]), np.float32)]) if pad else full
                c, s = mx8_quant(fx)
                c, s = mx8_tiles(c, s)
                W.raw(name + ".mx8", c, "u8")
                W.raw(name + ".mx8s", s, "u8")
            else:
                u = full.view(np.uint32) >> 16          # bf16 originals: exact (inputs are bf16 values)
                W.raw(name + ".bf16", u.astype(np.uint16), "bf16")
        W.index.setdefault(name, {"kind": "group"})["parts"] = [int(m.shape[0]) for m, _ in mats]

    def part(name, r=None, c=None):
        """(float32 slice, nvfp4 scale2 of the full matrix)"""
        full = f32(name)
        s = nvfp4_scale2(full)
        if r is not None:
            full = full[r]
        if c is not None:
            full = full[:, c]
        return np.ascontiguousarray(full), s

    def raw32(name, arr):
        W.raw(name, np.asarray(arr, np.float32), "f32")

    def experts_native(dst, src_g, src_u, src_d, scale_src, I):
        """Lossless repack of NVFP4 gate/up/down (checkpoint) into the engine's native interleaved layout, TP split."""
        g_w, g_s, g_s2 = ck.get(src_g + "weight"), ck.get(src_g + "weight_scale"), float(ck.get(src_g + "weight_scale_2"))
        u_w, u_s, u_s2 = ck.get(src_u + "weight"), ck.get(src_u + "weight_scale"), float(ck.get(src_u + "weight_scale_2"))
        if g_s2 != u_s2:
            raise SystemExit(f"{src_g}: gate/up scale2 differ ({g_s2} vs {u_s2})")
        gc, uc = nibbles_from_packed(g_w), nibbles_from_packed(u_w)
        dc, ds = nibbles_from_packed(ck.get(src_d + "weight")), ck.get(src_d + "weight_scale")
        gc, uc, g_s, u_s = gc[rk * I:(rk + 1) * I], uc[rk * I:(rk + 1) * I], g_s[rk * I:(rk + 1) * I], u_s[rk * I:(rk + 1) * I]
        dc, ds = dc[:, rk * I:(rk + 1) * I], ds[:, rk * I // 16:(rk + 1) * I // 16]
        gu_c = interleave_gate_up(np.ascontiguousarray(gc), np.ascontiguousarray(uc))
        gu_s = interleave_gate_up(np.ascontiguousarray(g_s), np.ascontiguousarray(u_s))
        return (dst, gu_c, gu_s, g_s2, np.ascontiguousarray(dc), np.ascontiguousarray(ds), float(ck.get(src_d + "weight_scale_2")))

    def f32b(name):   # the BF16 snapshot's tensor (routed experts with --experts-bf16)
        return bf16_to_f32(ckb.get(name))

    def experts_requant(dst, src_g, src_u, src_d, I, group, src=None):
        """BF16 gate/up/down (shared experts, MTP experts; routed experts with --experts-bf16) -> NVFP4 native, one
        scale2 for gate+up."""
        assert fmt[group] == "fp4", f"{group}: only fp4 supported for expert-path matrices"
        get = src or f32
        gf, uf, df = get(src_g + "weight"), get(src_u + "weight"), get(src_d + "weight")
        s2gu = max(nvfp4_scale2(gf), nvfp4_scale2(uf))
        gu = interleave_gate_up(gf[rk * I:(rk + 1) * I], uf[rk * I:(rk + 1) * I])
        quant = quantize_nvfp4_mse if a.fp4_mse else quantize_nvfp4
        c, s, _ = quant(gu, s2gu)
        dc, dsc, ds2 = quant(np.ascontiguousarray(df[:, rk * I:(rk + 1) * I]), nvfp4_scale2(df))
        return (dst, c, s, s2gu, dc, dsc, ds2)

    def write_expert(t):
        dst, c, s, s2, dc, ds, ds2 = t
        W.fp4(dst + ".gate_up", c, s, s2, native=True)
        W.fp4(dst + ".down", dc, ds, ds2, native=True)

    def hc(p, o):
        for which in ("attn", "ffn"):
            W.raw(f"{o}hc_{which}_fn", ck.get(f"{p}hc_{which}_fn"), "bf16")
            raw32(f"{o}hc_{which}_base", f32(f"{p}hc_{which}_base"))
            raw32(f"{o}hc_{which}_scale", f32(f"{p}hc_{which}_scale"))

    def mla(a, o):
        ix = a + "indexer."
        write_dense(o + "x_all", [part(a + "q_a_proj.weight"), part(a + "kv_a_proj_with_mqa.weight"),
                                  part(ix + "wk.weight"), part(ix + "weights_proj.weight"),
                                  part(ix + "index_kpool_compress_gate")], "mla")
        write_dense(o + "q_all", [part(a + "q_b_proj.weight", r=head_rows(256)), part(ix + "wq_b.weight")], "q_all")
        kvb = ck.get(a + "kv_b_proj.weight").reshape(64, 512, 512)[rk * H:(rk + 1) * H]   # bf16 bits
        W.raw(o + "wkT", np.ascontiguousarray(kvb[:, :256, :].transpose(0, 2, 1)), "bf16")   # [H, 512, 256]
        W.raw(o + "wv", np.ascontiguousarray(kvb[:, 256:, :]), "bf16")                       # [H, 256, 512]
        write_dense(o + "o_proj", [part(a + "o_proj.weight", c=head_rows(256))], "mla")
        raw32(o + "q_a_norm", f32(a + "q_a_layernorm.weight"))
        raw32(o + "kv_a_norm", f32(a + "kv_a_layernorm.weight"))
        raw32(o + "idx_kn_w", f32(ix + "k_norm.weight"))
        raw32(o + "idx_kn_b", f32(ix + "k_norm.bias"))
        raw32(o + "idx_ape", f32(ix + "index_kpool_compress_ape"))

    def kda(a, o):
        # rank heads of q, k, v (each [8192 = 64h x 128]), beta [64]; f_a / g_a replicated
        write_dense(o + "in_all", [part(a + "q_proj.weight", r=head_rows(128)), part(a + "k_proj.weight", r=head_rows(128)),
                                   part(a + "v_proj.weight", r=head_rows(128)), part(a + "b_proj.weight", r=head_rows(1)),
                                   part(a + "f_a_proj.weight"), part(a + "g_a_proj.weight")], "kda")
        write_dense(o + "f_b", [part(a + "f_b_proj.weight", r=head_rows(128))], "kda_lr")
        write_dense(o + "g_b", [part(a + "g_b_proj.weight", r=head_rows(128))], "kda_lr")
        conv = np.concatenate([f32(a + f"{n}_conv1d.weight")[:, 0, :][head_rows(128)] for n in "qkv"])
        raw32(o + "conv", conv)                                                   # [3 * H*128, 4]
        raw32(o + "dt_bias", f32(a + "dt_bias")[head_rows(128)])
        raw32(o + "A_log", f32(a + "A_log")[head_rows(1)])
        raw32(o + "o_norm", f32(a + "o_norm.weight"))
        write_dense(o + "o_proj", [part(a + "o_proj.weight", c=head_rows(128))], "kda")

    def moe(m, o, L, mtp=False):
        W.raw(o + "router", ck.get(m + "gate.weight"), "bf16")
        raw32(o + "bias", f32(m + "gate.e_score_correction_bias"))
        sh = m + "shared_experts."
        if fmt["shared"] == "fp4":   # expert path (native NVFP4, MoE slot after the routed experts)
            write_expert(experts_requant(o + "shared", sh + "gate_proj.", sh + "up_proj.", sh + "down_proj.", IE, "shared"))
        else:                        # dense path: gate_up = [gate rank rows; up rank rows], down [D, rank cols]
            write_dense(o + "shared_dense.gate_up", [part(sh + "gate_proj.weight", r=rows(rk * IE, IE)),
                                                    part(sh + "up_proj.weight", r=rows(rk * IE, IE))], "shared")
            write_dense(o + "shared_dense.down", [part(sh + "down_proj.weight", c=rows(rk * IE, IE))], "shared")
        n_exp = cfg["n_routed_experts"]
        if mtp:
            jobs = [lambda e=e: experts_requant(o + f"experts.{e}", m + f"experts.{e}.gate_proj.", m + f"experts.{e}.up_proj.",
                                                m + f"experts.{e}.down_proj.", IE, "mtp_experts") for e in range(n_exp)]
        elif ckb:
            jobs = [lambda e=e: experts_requant(o + f"experts.{e}", m + f"experts.{e}.gate_proj.", m + f"experts.{e}.up_proj.",
                                                m + f"experts.{e}.down_proj.", IE, "shared", src=f32b) for e in range(n_exp)]
        else:
            jobs = [lambda e=e: experts_native(o + f"experts.{e}", m + f"experts.{e}.gate_proj.", m + f"experts.{e}.up_proj.",
                                               m + f"experts.{e}.down_proj.", None, IE) for e in range(n_exp)]
        for t in pool.map(lambda j: j(), jobs):
            write_expert(t)
        if not mtp:
            isc = np.zeros((n_exp + 1, 2), np.float32)
            for e in range(n_exp):
                p = m + f"experts.{e}."
                isc[e, 0] = float(np.asarray(ck.get(p + "gate_proj.input_scale")).reshape(-1)[0])
                isc[e, 1] = float(np.asarray(ck.get(p + "down_proj.input_scale")).reshape(-1)[0])
                assert float(np.asarray(ck.get(p + "up_proj.input_scale")).reshape(-1)[0]) == isc[e, 0], p
            raw32(o + "experts_input_scale", isc)

    for L in range(nL):
        p, o = f"{PFX}layers.{L}.", f"L{L}."
        hc(p, o)
        raw32(o + "input_layernorm", f32(p + "input_layernorm.weight"))
        raw32(o + "post_attention_layernorm", f32(p + "post_attention_layernorm.weight"))
        if L in kda_layers:
            kda(p + "self_attn.", o + "kda.")
        else:
            mla(p + "self_attn.", o + "mla.")
        if L < cfg["first_k_dense_replace"]:
            m = p + "mlp."
            write_expert(experts_native(o + "mlp.dense", m + "gate_proj.", m + "up_proj.", m + "down_proj.", None, ID))
            isc = np.array([[float(np.asarray(ck.get(m + "gate_proj.input_scale")).reshape(-1)[0]),
                             float(np.asarray(ck.get(m + "down_proj.input_scale")).reshape(-1)[0])]], np.float32)
            raw32(o + "mlp.dense_input_scale", isc)
        else:
            moe(p + "mlp.", o + "mlp.", L)
        print(f"layer {L}: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)

    if not a.no_mtp and a.layers is None:
        L = cfg["num_hidden_layers"]
        p, o = f"{PFX}layers.{L}.", "mtp."
        raw32(o + "enorm", f32(p + "enorm.weight"))
        raw32(o + "hnorm", f32(p + "hnorm.weight"))
        raw32(o + "head_norm", f32(p + "shared_head.norm.weight"))
        raw32(o + "input_layernorm", f32(p + "input_layernorm.weight"))
        raw32(o + "post_attention_layernorm", f32(p + "post_attention_layernorm.weight"))
        write_dense(o + "eh_proj", [part(p + "eh_proj.weight", c=rows(rk * 8192 // tp, 8192 // tp))], "mtp_proj")
        mla(p + "self_attn.", o + "mla.")
        moe(p + "mlp.", o + "mlp.", L, mtp=True)
        print(f"mtp: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)

    W.raw("embed", ck.get(PFX + "embed_tokens.weight"), "bf16")
    raw32("norm", f32(PFX + "norm.weight"))
    write_dense("lm_head", [part("lm_head.weight", r=rows(rk * V, V))], "lm_head")
    W.f.close()
    json.dump({"model": "glm5_next", "config": cfg, "fmt": fmt, "tp": {"size": tp, "rank": rk}, "layers": nL,
               "tensors": W.index}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"done: {len(W.index)} tensors, {W.off / 1e9:.2f} GB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
