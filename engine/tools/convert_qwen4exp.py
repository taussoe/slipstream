"""Convert a Qwen3.8-Flash-Next checkpoint (the official BF16
checkpoint prequantized by prequant_qwen4exp.py: NVFP4 experts + ngram tables, BF16 rest) into the slipstream weight file.

Output: <out>/weights.vbin (raw, every tensor 256-B aligned) + <out>/index.json:
  {"model": "qwen4_exp", "config": {...text_config...},
   "tensors": {name: {"kind": "fp4", "n": N, "k": K, "scale2": f, "w": off, "s": off}
                     | {"kind": "f32" | "bf16" | "u8" | "i64", "shape": [...], "off": off, "bytes": b}}}

Kinds:
  fp4   engine GEMM format (vpack.py: fragment-native tiles, E2M1 + e4m3/16 + fp32 scale2)
        - routed experts: lossless repack of the checkpoint's NVFP4; gate+up fused & row-interleaved
          as "...experts.{e}.gate_up" (N = 2*640); the shared expert likewise as "...shared_expert.gate_up"
        - dense groups chosen with --requant (default: all): requantized from MXFP8/BF16
  bf16  kept as stored (router, embeddings, lm_head unless requantized)
  f32   small vectors (norms, A_log, dt_bias, convs) converted to fp32 for the elementwise kernels
  u8    n-gram table rows (NVFP4 packed + scales, read per token by row gather)
Rows of fp4 matrices are zero-padded to a multiple of 16 (e.g. in_proj_a/b: 48 -> 64).

Prequantized BF16 source: the MXFP8 prefill copies are quantized from BF16 (no MXFP8 originals), the ngram tables'
per-table power-of-two scale2 are moved onto one global scale2 (exact block-scale exponent shifts), and there are
no expert activation scales (the engine runs the routed experts W4A16 in prefill). --mse: MSE block scales for the
requantized dense matrices.

usage: python convert_qwen4exp.py <snapshot> <out_dir> [--requant proj,shared,gr,lm_head] [--layers N] [--mse]
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from formats import bf16_to_f32, dequant_mxfp8  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import (_e4m3_table, f32_to_e4m3, interleave_gate_up, nibbles_from_packed, nvfp4_scale2, pack_fragment,  # noqa: E402
                   pack_native, quantize_nvfp4, quantize_nvfp4_mse)
from convert_glm5 import mx8_quant  # noqa: E402

PFX = "model.language_model."
GROUPS = {
    "proj": re.compile(r"\.(linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj))\.weight$|^mtp\.fc_(embedding|hidden)\.weight$"),
    "shared": re.compile(r"\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
    "gr": re.compile(r"(_hyper_connection|hyper_connection_mixer)\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$"),
    "lm_head": re.compile(r"^lm_head\.weight$"),
}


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
            self.index[name]["layout"] = "nvf4"   # native block-scaled-mma layout (vpack.pack_native)

    def raw(self, name, arr: np.ndarray, kind):
        self.index[name] = {"kind": kind, "shape": list(arr.shape), "off": self.blob(np.ascontiguousarray(arr).tobytes()),
                            "bytes": int(arr.nbytes)}


def dense_f32(ck, name):
    t = ck.get(name); dt = ck.index[name][3]
    if dt == "BF16":
        return bf16_to_f32(t)
    if dt == "F8_E4M3":
        return dequant_mxfp8(t, ck.get(name[: -len("weight")] + "weight_scale"))
    if dt == "F32":
        return t.astype(np.float32)
    raise ValueError(f"{name}: {dt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("out")
    ap.add_argument("--requant", default="proj,shared,gr,lm_head")
    ap.add_argument("--layers", type=int, default=None, help="convert only the first N layers (testing)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (1 or 2)")
    ap.add_argument("--rank", type=int, default=0, help="tensor-parallel rank of this output")
    ap.add_argument("--mse", action="store_true", help="requantized NVFP4: MSE block scales (default: amax rule)")
    ap.add_argument("--calib", default=None, help="expert-input amax JSON (vrun VE_CALIB_EXPERTS): the W4A4 activation "
                    "scales of the routed experts when the checkpoint has none (input_scale = amax * headroom / (6 * 448))")
    ap.add_argument("--calib-headroom", type=float, default=4.0, help="factor on the calibrated amax (measured on "
                    "Flash-Next: 1, 4 and 16 within noise of each other; 4 keeps larger unseen activations unclipped)")
    a = ap.parse_args()
    quant = quantize_nvfp4_mse if a.mse else quantize_nvfp4
    os.makedirs(a.out, exist_ok=True)
    rq = [GROUPS[g] for g in a.requant.split(",") if g]
    ck = Checkpoint(a.snapshot)
    cfg = json.load(open(f"{a.snapshot}/config.json"))["text_config"]
    nL = a.layers or cfg["num_hidden_layers"]
    W = Writer(a.out)
    t0 = time.time()
    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp

    # ---- tensor-parallel slicing (phase 2): head / intermediate / vocab halves; everything else replicated
    def rng(start, n):
        return np.arange(start, start + n)

    q_half = (cfg["num_attention_heads"] * cfg["head_dim"] * 2) // tp
    kv_half = (cfg["num_key_value_heads"] * cfg["head_dim"]) // tp
    o_half = (cfg["num_attention_heads"] * cfg["head_dim"]) // tp
    gdn_qk = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    gdn_v = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    gdn_qk_h = gdn_qk // tp
    gdn_v_h = gdn_v // tp
    gdn_nv_h = cfg["linear_num_value_heads"] // tp
    sh_half = cfg["shared_expert_intermediate_size"] // tp
    vocab_half = cfg["vocab_size"] // tp

    def tp_rows(name):
        """row indices this rank keeps, or None (all rows)"""
        if tp == 1:
            return None
        if name.endswith("self_attn.q_proj.weight"):
            return rng(q_half * rk, q_half)                  # half of q heads x [256 q | 256 gate]
        if name.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            return rng(kv_half * rk, kv_half)                # kv head rk
        if name.endswith("linear_attn.in_proj_qkv.weight") or name.endswith("linear_attn.conv1d.weight"):
            return np.concatenate([rng(gdn_qk_h * rk, gdn_qk_h), rng(gdn_qk + gdn_qk_h * rk, gdn_qk_h),
                                   rng(2 * gdn_qk + gdn_v_h * rk, gdn_v_h)])
        if name.endswith("linear_attn.in_proj_z.weight"):
            return rng(gdn_v_h * rk, gdn_v_h)                # half of v heads
        if name.endswith(("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.A_log",
                          "linear_attn.dt_bias")):
            return rng(gdn_nv_h * rk, gdn_nv_h)
        if name.endswith(("shared_expert.gate_proj.weight", "shared_expert.up_proj.weight")):
            return rng(sh_half * rk, sh_half)
        if name == "lm_head.weight":
            return rng(vocab_half * rk, vocab_half)
        return None

    def tp_cols(name):
        """input columns this rank keeps (row-parallel matrices: partial sums, all-reduced), or None"""
        if tp == 1:
            return None
        if name.endswith("self_attn.o_proj.weight"):
            return rng(o_half * rk, o_half)
        if name.endswith("linear_attn.out_proj.weight"):
            return rng(gdn_v_h * rk, gdn_v_h)
        if name.endswith("shared_expert.down_proj.weight"):
            return rng(sh_half * rk, sh_half)
        return None

    def sliced(name, arr):
        r, c = tp_rows(name), tp_cols(name)
        if r is not None:
            arr = arr[r]
        if c is not None:
            arr = arr[:, c]
        return np.ascontiguousarray(arr)

    def dense(name, out_name=None):
        out_name = out_name or name
        dt = ck.index[name][3]
        shape = ck.index[name][4]
        if len(shape) == 2 and shape[1] % 64 == 0 and any(r.search(name) for r in rq):
            full = dense_f32(ck, name)   # scale2 of the full matrix: shards are bit-identical slices of tp=1
            codes, sc, s2 = quant(sliced(name, full), nvfp4_scale2(full))
            W.fp4(out_name, codes, sc, s2, native=name.endswith("shared_expert.down_proj.weight"))   # expert table
        elif dt == "BF16" and len(shape) == 2 and (shape[0] >= 512 or name.endswith(".mlp.gate.weight")):
            W.raw(out_name, sliced(name, ck.get(name)), "bf16")   # big matrices stay bf16 (router, embed, lm_head)
        else:
            W.raw(out_name, sliced(name, dense_f32(ck, name).astype(np.float32)), "f32")

    # prequantized BF16 source: one power-of-two scale2 per ngram table -> the largest becomes the global one, every
    # other table's e4m3 block scales shift down by the (integer) exponent difference
    ngram_s2 = {}
    for name in ck.index:
        if re.search(r"ngram_embedding\.shard_\d+\.weight_scale_2$", name):
            ngram_s2[name[: -len("_scale_2")]] = float(np.asarray(ck.get(name)).reshape(-1)[0])
    ngram_global = {}
    for name, s2 in ngram_s2.items():
        g = name[: name.index("ngram_embedding.") + len("ngram_embedding.")] + "weight_scale_2"
        assert g not in ck.index, g
        assert s2 == 2.0 ** round(np.log2(s2)), (name, s2)
        ngram_global[g] = max(ngram_global.get(g, 0.0), s2)
    for g, s2 in ngram_global.items():
        m = re.match(re.escape(PFX) + r"layers\.(\d+)\.", g)
        if not m or int(m.group(1)) < nL:
            W.raw(g, np.array([s2], np.float32), "f32")

    def ngram_scales(name):
        sc = ck.get(name + "_scale")
        if name not in ngram_s2:
            return sc
        g = name[: name.index("ngram_embedding.") + len("ngram_embedding.")] + "weight_scale_2"
        r = ngram_s2[name] / ngram_global[g]
        if r == 1.0:
            return sc
        out = f32_to_e4m3(_e4m3_table()[sc.view(np.uint8)] * np.float32(r))
        exact = (_e4m3_table()[out] == _e4m3_table()[sc.view(np.uint8)] * np.float32(r)).mean()
        print(f"{name}: scale2 x{r:g} folded into the block scales ({100 * exact:.4f} % exact)", flush=True)
        return out

    for name in sorted(ck.index):
        if name.endswith("ngram_embedding.weight_scale_2"):
            m = re.match(re.escape(PFX) + r"layers\.(\d+)\.", name)
            if not m or int(m.group(1)) < nL:
                W.raw(name, ck.get(name).astype(np.float32).reshape(-1), "f32")   # per-table fp32 scale
            continue
        if name.startswith("model.visual") or name.endswith(("weight_scale", "weight_scale_2", "input_scale")):
            continue
        m = re.match(re.escape(PFX) + r"layers\.(\d+)\.", name)
        if m and int(m.group(1)) >= nL:
            continue
        if ".mlp.experts." in name or re.search(r"\.shared_expert\.(gate_proj|up_proj)\.weight$", name):
            continue                                          # handled per layer below (fused gate_up)
        if re.search(r"(hyper_connection|hyper_connection_mixer)\.(input_mix_weight_down|block_inject_weight)\.weight$", name) or \
           re.search(r"\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b)\.weight$", name):
            continue                                          # fused below (one GEMM per shared input)
        if ".ple.ple_embedding.ngram_embedding." in name:
            if name.endswith(".weight") and ck.index[name][3] == "U8":
                W.raw(name, ck.get(name), "u8")
                W.raw(name + "_scale", ngram_scales(name), "u8")
            continue
        if ck.index[name][3] == "I64":
            W.raw(name, ck.get(name), "i64"); continue
        dense(name)

    def fused(out_name, parts):
        # several matrices that read the same input -> one row-stacked NVFP4 matrix, quantized jointly
        fulls = [dense_f32(ck, n) for n in parts]
        s2_full = max(nvfp4_scale2(f) for f in fulls)   # == scale2 of the full row-stacked matrix
        codes, sc, s2 = quant(np.concatenate([sliced(n, f) for n, f in zip(parts, fulls)]), s2_full)
        W.fp4(out_name, codes, sc, s2)
        W.index[out_name]["parts"] = [[n, int(len(tp_rows(n)) if tp_rows(n) is not None else ck.index[n][4][0])] for n in parts]

    def mx8(out_name, parts):
        """Original MXFP8 codes (e4m3) + e8m0 scales (per 32 k) of row-stacked dense matrices, TP-sliced: the
        prefill path computes the checkpoint's own W8A8 scheme on FP8 tensor cores (the decode path keeps NVFP4)."""
        codes, scales = [], []
        for n in parts:
            if ck.index[n][3] != "F8_E4M3":   # BF16 source: our own MXFP8 (same scheme, kernels/fp8_gemm.cuh)
                c, sc = mx8_quant(dense_f32(ck, n))
            else:
                c, sc = ck.get(n), ck.get(n[: -len("weight")] + "weight_scale")
            r, cc = tp_rows(n), tp_cols(n)
            if r is not None:
                c, sc = c[r], sc[r]
            if cc is not None:
                assert cc[0] % 32 == 0 and len(cc) % 32 == 0
                c, sc = c[:, cc], sc[:, cc[0] // 32:(cc[0] + len(cc)) // 32]
            codes.append(np.ascontiguousarray(c)); scales.append(np.ascontiguousarray(sc))
        c, sc = np.concatenate(codes), np.concatenate(scales)
        N, K = c.shape
        assert N % 16 == 0 and K % 128 == 0, (out_name, c.shape)
        # A-fragment tiles of mma.m16n8k32 e4m3 (kernels/fp8_gemm.cuh): tile [16 rows][32 k] -> lane l = 4g + t holds
        # (row g, k 4t..4t+3), (row g+8, same), (row g, k 16+4t..), (row g+8, k 16+4t..)
        g, t = np.arange(32) // 4, np.arange(32) % 4
        rows = np.stack([g, g + 8, g, g + 8], 1)[:, :, None].repeat(4, 2).reshape(32, 16)
        ks = (np.stack([4 * t, 4 * t, 16 + 4 * t, 16 + 4 * t], 1)[:, :, None] + np.arange(4)).reshape(32, 16)
        tiles = c.reshape(N // 16, 16, K // 32, 32).transpose(0, 2, 1, 3)[:, :, rows, ks]   # [N/16][K/32][32][16]
        W.raw(out_name + ".mx8", np.ascontiguousarray(tiles).reshape(N, K), "u8")
        W.raw(out_name + ".mx8s", np.ascontiguousarray(sc.reshape(N // 16, 16, K // 32).transpose(0, 2, 1)).reshape(N, K // 32), "u8")

    def gr_bf16(prefix, has_inject):
        """Original bf16 gated-residual matrices for the prefill tensor-core path (the decode path uses NVFP4):
        down (+ inject) row-stacked and zero-padded to 384 rows, and up."""
        parts = [prefix + "input_mix_weight_down.weight"] + ([prefix + "block_inject_weight.weight"] if has_inject else [])
        for n in parts + [prefix + "input_mix_weight_up.weight"]:
            assert ck.index[n][3] == "BF16", n
        di = np.concatenate([ck.get(n) for n in parts])
        di = np.concatenate([di, np.zeros((384 - di.shape[0], di.shape[1]), di.dtype)])
        W.raw(prefix + "down_inject.bf16", np.ascontiguousarray(di), "bf16")
        W.raw(prefix + "input_mix_weight_up.weight.bf16", ck.get(prefix + "input_mix_weight_up.weight"), "bf16")

    # decoder layers that get fused matrices + repacked experts: the main layers and the MTP layer
    layer_prefixes = [f"{PFX}layers.{L}." for L in range(nL)]
    if "mtp.layers.0.self_attn.q_proj.weight" in ck.index:
        layer_prefixes.append("mtp.layers.0.")
    for lp in layer_prefixes:
        for g in ("attn_hyper_connection.", "mlp_hyper_connection."):
            fused(lp + g + "down_inject", [lp + g + "input_mix_weight_down.weight", lp + g + "block_inject_weight.weight"])
            gr_bf16(lp + g, True)
        if lp + "linear_attn.in_proj_qkv.weight" in ck.index:
            la = lp + "linear_attn."
            fused(la + "in_proj_all", [la + "in_proj_qkv.weight", la + "in_proj_z.weight", la + "in_proj_a.weight",
                                       la + "in_proj_b.weight"])
    for lp in layer_prefixes:   # MXFP8 originals of the dense projections (main layers; MTP stays W4A16)
        if lp.startswith("mtp."):
            continue
        if lp + "linear_attn.in_proj_qkv.weight" in ck.index:
            la = lp + "linear_attn."
            mx8(la + "in_proj_all", [la + "in_proj_qkv.weight", la + "in_proj_z.weight", la + "in_proj_a.weight",
                                     la + "in_proj_b.weight"])
            mx8(la + "out_proj.weight", [la + "out_proj.weight"])
        else:
            sa = lp + "self_attn."
            for nm in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "indexer.index_qk_proj.weight"):
                mx8(sa + nm, [sa + nm])
    for mixer in (PFX + "hyper_connection_mixer.", "mtp.hyper_connection_mixer."):
        if mixer + "input_mix_weight_down.weight" in ck.index:
            fused(mixer + "down_inject", [mixer + "input_mix_weight_down.weight"])
            gr_bf16(mixer, False)

    e_count = cfg["num_experts"]
    calib = json.load(open(a.calib))["amax"] if a.calib else None
    if calib is not None:
        assert len(calib) >= nL and len(calib[0]) == e_count + 1, (len(calib), len(calib[0]))
    for lp in layer_prefixes:
        # shared expert: gate and up quantized jointly after row interleave -> one scale2, same kernel path
        # as routed experts (it becomes MoE slot "S" weighted by sigmoid(shared_expert_gate . x))
        p = lp + "mlp.shared_expert."
        g_full, u_full = dense_f32(ck, p + "gate_proj.weight"), dense_f32(ck, p + "up_proj.weight")
        gu = interleave_gate_up(sliced(p + "gate_proj.weight", g_full), sliced(p + "up_proj.weight", u_full))
        codes, sc, s2 = quant(gu, max(nvfp4_scale2(g_full), nvfp4_scale2(u_full)))
        W.fp4(p + "gate_up", codes, sc, s2, native=True)
        for e in range(e_count):
            p = lp + f"mlp.experts.{e}."
            g_w, g_s, g_s2 = ck.get(p + "gate_proj.weight"), ck.get(p + "gate_proj.weight_scale"), float(ck.get(p + "gate_proj.weight_scale_2"))
            u_w, u_s, u_s2 = ck.get(p + "up_proj.weight"), ck.get(p + "up_proj.weight_scale"), float(ck.get(p + "up_proj.weight_scale_2"))
            if g_s2 != u_s2:   # one scale2 per fused matrix: fold the ratio into up's e4m3 block scales is lossy -> refuse
                raise SystemExit(f"{p}: gate/up scale2 differ ({g_s2} vs {u_s2})")
            gc, uc = nibbles_from_packed(g_w), nibbles_from_packed(u_w)
            dc, ds = nibbles_from_packed(ck.get(p + "down_proj.weight")), ck.get(p + "down_proj.weight_scale")
            if tp > 1:   # lossless split on the FP4 codes: intermediate rows / down's input columns (+ their scales)
                I = gc.shape[0] // tp
                gc, uc, g_s, u_s = gc[rk * I:(rk + 1) * I], uc[rk * I:(rk + 1) * I], g_s[rk * I:(rk + 1) * I], u_s[rk * I:(rk + 1) * I]
                dc, ds = dc[:, rk * I:(rk + 1) * I], ds[:, rk * I // 16:(rk + 1) * I // 16]
            W.fp4(p + "gate_up", interleave_gate_up(np.ascontiguousarray(gc), np.ascontiguousarray(uc)),
                  interleave_gate_up(np.ascontiguousarray(g_s), np.ascontiguousarray(u_s)), g_s2, native=True)
            W.fp4(p + "down", np.ascontiguousarray(dc), np.ascontiguousarray(ds), float(ck.get(p + "down_proj.weight_scale_2")),
                  native=True)
        if not lp.startswith("mtp.") and calib is not None and lp + "mlp.experts.0.gate_proj.input_scale" not in ck.index:
            # own calibration: amax * headroom / (6 * 448) per expert input (the NVFP4 convention: e4m3 x e2m1 range); experts the
            # calibration text never routed to get the layer's largest scale; the shared expert (row e_count) stays 0
            L = int(lp[len(PFX + "layers."):-1])
            am = np.asarray(calib[L], np.float32)[:e_count]
            for c in (0, 1):
                col = am[:, c]
                col[col <= 0] = col.max()
            isc = np.zeros((e_count + 1, 2), np.float32)
            isc[:e_count] = am * a.calib_headroom / (6.0 * 448.0)
            W.raw(lp + "mlp.experts_input_scale", isc, "f32")
        elif not lp.startswith("mtp.") and lp + "mlp.experts.0.gate_proj.input_scale" in ck.index:
            # W4A4 experts: calibrated NVFP4 activation scales (gate_up input, down input)
            isc = np.zeros((e_count + 1, 2), np.float32)   # row e_count = shared expert (MXFP8 in the checkpoint): 0
            for e in range(e_count):
                p = lp + f"mlp.experts.{e}."
                isc[e, 0] = float(ck.get(p + "gate_proj.input_scale"))
                isc[e, 1] = float(ck.get(p + "down_proj.input_scale"))
                assert float(ck.get(p + "up_proj.input_scale")) == isc[e, 0], p
            W.raw(lp + "mlp.experts_input_scale", isc, "f32")
        print(f"{lp}: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)

    W.f.close()
    json.dump({"model": "qwen4_exp", "config": cfg, "requant": a.requant, "mse": a.mse, "calib": bool(a.calib), "tp": {"size": tp, "rank": rk}, "tensors": W.index},
              open(os.path.join(a.out, "index.json"), "w"))
    print(f"done: {len(W.index)} tensors, {W.off / 1e9:.2f} GB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
