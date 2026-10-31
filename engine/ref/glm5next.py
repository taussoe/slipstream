"""slipstream numpy reference for GLM-5.3-Flash (`glm5_next`), batch-1 decode, text only.

Written from research/10-glm53-spec.md (built from the official HF transformers `glm5_next` code,
the checkpoint configs and checkpoint bytes). Section numbers (§) refer to that spec.

Default numerics follow HF's bf16 model (`--fp32` turns every bf16 rounding point off): weights are dequantized
exactly (NVFP4 experts/dense MLPs, BF16 rest) to float32, GEMVs accumulate in fp32 and round their output to bf16
where HF does (§12). Prefill is run as token-by-token decode steps (the KDA recurrence of §5.5, not the chunked
form; same math).

    python glm5next.py --prompt "The capital of Denmark is" --max-new 16
    python glm5next.py --chat --prompt "Hvad er hovedstaden i Danmark?" --max-new 64
    python glm5next.py --ppl data/ppl_passage.txt
    python glm5next.py --prompt "..." --trace out.npz       # every named intermediate of every step

MTP (§9): Model.load_mtp() + Model.mtp_step(); wiring variants are UNVERIFIED, see glm_mtp_eval.py.
"""
import argparse
import glob
import re
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import bf16_to_f32, dequant_nvfp4  # noqa: E402
from qwen4exp import Tok, act_mxfp8, act_nvfp4, log_softmax, nvfp4  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from vpack import E2M1_POS, _e4m3_table, nvfp4_scale2, quantize_nvfp4  # noqa: E402
E4M3_TABLE = _e4m3_table()
from st import Checkpoint  # noqa: E402

DEFAULT_SNAPSHOT = "~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*"
PFX = "model.language_model."
F32 = np.float32

# BF16 weight groups the engine may store in a lower precision (--requant group:fp4|fp8)
REQUANT_GROUPS = {
    "kda": re.compile(r"self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"),           # KDA layers only (see w())
    "kda_lr": re.compile(r"self_attn\.(f_a_proj|f_b_proj|g_a_proj|g_b_proj|b_proj)\.weight$"),
    "mla": re.compile(r"self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|o_proj)\.weight$"),
    "idx": re.compile(r"self_attn\.indexer\.(wq_b\.weight|wk\.weight|weights_proj\.weight|index_kpool_compress_gate)$"),
    "shared": re.compile(r"mlp\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$"),
    "hc": re.compile(r"hc_(attn|ffn)_fn$"),
    "router": re.compile(r"mlp\.gate\.weight$"),
    "mtp_proj": re.compile(r"layers\.45\.eh_proj\.weight$"),
    "lm_head": re.compile(r"^lm_head\.weight$"),
}


# --engine-quant: the converter's fused matrices (convert_glm5.py) share one NVFP4 scale2 = max over their parts
ENGINE_FP4_GROUPS = [
    ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.b_proj.weight",
     "self_attn.f_a_proj.weight", "self_attn.g_a_proj.weight"],                                  # KDA in_all
    ["self_attn.f_b_proj.weight"], ["self_attn.g_b_proj.weight"], ["self_attn.o_proj.weight"],
    ["self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight", "self_attn.indexer.wk.weight",
     "self_attn.indexer.weights_proj.weight", "self_attn.indexer.index_kpool_compress_gate"],    # MLA x_all
    ["self_attn.q_b_proj.weight", "self_attn.indexer.wq_b.weight"],                              # MLA q_all
    ["mlp.shared_experts.gate_proj.weight", "mlp.shared_experts.up_proj.weight"], ["mlp.shared_experts.down_proj.weight"],
    ["eh_proj.weight"], ["lm_head.weight"],
]


def fp4_roundtrip(w, rows=4096, s2=None):
    """NVFP4 with the engine's packer recipe (one per-tensor scale2), dequantized back; chunked over rows."""
    s2 = nvfp4_scale2(w) if s2 is None else s2
    vals = np.concatenate([E2M1_POS, -E2M1_POS])
    out = np.empty_like(w, dtype=F32)
    for r in range(0, w.shape[0], rows):
        codes, sc, _ = quantize_nvfp4(w[r:r + rows], s2)
        out[r:r + rows] = vals[codes] * np.repeat(E4M3_TABLE[sc], 16, axis=1) * F32(s2)
    return out


def mx8_noclip(x):
    """MXFP8 per 32 k: smallest power-of-two scale with amax / 2^e <= 448 (no clipping), e4m3 RNE (= convert_glm5.mx8_quant
    and the engine's fp8::quant_mx8)."""
    from vpack import f32_to_e4m3
    b = np.asarray(x, F32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1).astype(np.float64)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-38) / 448.0)), 0)
    e = np.where(amax / np.exp2(e) > 448.0, e + 1, e)
    sc = np.exp2(e).astype(F32)[:, None]
    return (E4M3_TABLE[f32_to_e4m3(b / sc)] * sc).reshape(np.shape(x)).astype(F32)


def fp8_roundtrip(w, rows=4096):
    """MXFP8 (e4m3, power-of-two scale per 32 k, no clipping), dequantized back; chunked over rows."""
    out = np.empty_like(w, dtype=F32)
    for r in range(0, w.shape[0], rows):
        out[r:r + rows] = mx8_noclip(w[r:r + rows])
    return out


# ---------------------------------------------------------------------------------------------------
# rounding + small ops
def mlx_affine(w_u32, scales_bf16, biases_bf16, bits=4, group=64):
    """MLX affine quantization -> float32 [N, K]: per group of `group` input values w = q * scale + bias, q packed
    32 // bits values per uint32, lowest bits first (mlx.core.quantize, mode "affine")."""
    n = w_u32.shape[0]
    per = 32 // bits
    q = ((w_u32[:, :, None] >> (np.arange(per, dtype=np.uint32) * bits)) & ((1 << bits) - 1)).reshape(n, -1)
    k = q.shape[1]
    s = bf16_to_f32(scales_bf16).astype(F32)
    b = bf16_to_f32(biases_bf16).astype(F32)
    return (q.reshape(n, k // group, group).astype(F32) * s[:, :, None] + b[:, :, None]).reshape(n, k)


def _bf16(x):
    """Round float32 -> nearest-even bf16, returned as float32."""
    a = np.ascontiguousarray(x, dtype=F32)
    u = a.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
    r = np.where(np.isnan(a), u, r)
    return r.view(F32)


bf16 = _bf16


def _ident(x):
    return np.asarray(x, dtype=F32)


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.asarray(x, F32)))).astype(F32)


def silu(x):
    x = np.asarray(x, F32)
    return (x * sigmoid(x)).astype(F32)


class Buf:
    """Append-only growable array along axis 0."""

    def __init__(self, shape):
        self.a = np.zeros((64,) + tuple(shape), F32)
        self.n = 0

    def append(self, row):
        if self.n == len(self.a):
            self.a = np.concatenate([self.a, np.zeros_like(self.a)])
        self.a[self.n] = row
        self.n += 1

    @property
    def v(self):
        return self.a[:self.n]


class State:
    """Per-sequence decode state: KDA (S, conv window), MLA (latent + HF-expanded K/V), indexer (§5.9, §6.6)."""

    def __init__(self, m, layers=None):
        self.pos = 0
        kda = m.kda_layers if layers is None else [L for L in layers if L in m.kda_layers]
        mla = m.mla_layers if layers is None else [L for L in layers if L not in m.kda_layers]
        kda = [L for L in kda if L < m.n_run or L == m.nL]
        mla = [L for L in mla if L < m.n_run or L == m.nL]
        self.S = {L: np.zeros((64, 128, 128), F32) for L in kda}
        self.conv = {L: np.zeros((3 * 8192, 3), F32) for L in kda}            # last 3 pre-conv inputs (bf16 values)
        self.c = {L: Buf((512,)) for L in mla}                                   # post-kv_a_layernorm latent
        self.k = {L: Buf((64, 256)) for L in mla}                                # HF expanded keys (bf16 values)
        self.v = {L: Buf((64, 256)) for L in mla}
        self.ik = {L: Buf((128,)) for L in mla}                                  # indexer keys (LayerNorm'd)
        self.gate = {L: Buf((128,)) for L in mla}                                # pooling logits
        self.kpool = {L: Buf((128,)) for L in mla}                               # pooled keys, one per complete pool

    def truncate(self, n):
        """Roll the attention caches back to the first n positions (MTP drafts). KDA state cannot roll back."""
        assert not self.S
        for d in (self.c, self.k, self.v, self.ik, self.gate):
            for b in d.values():
                b.n = n
        for b in self.kpool.values():
            b.n = n // 4
        self.pos = n


class Model:
    def __init__(self, snapshot=DEFAULT_SNAPSHOT, expert_cache_gb=24.0, fp32=False, act_quant=(), absorbed=False,
                 requant=(), layers=None, engine_quant=False, verbose=True, mlx=None):
        t0 = time.time()
        global bf16
        bf16 = _ident if fp32 else _bf16
        self.act_quant = set(act_quant)            # "experts" / "dense": NVFP4 activations with the ckpt input_scale
        self.route_log = None                      # list: every moe() call appends (layer, top-k ids, weights)
        self.absorbed = absorbed                   # MLA from the cached latent (engine form) instead of HF's expanded K/V
        self.requant = [(g, REQUANT_GROUPS[g], f) for g, f in (r.split(":") for r in requant)]   # group:fp4|fp8
        assert all(f in ("fp4", "fp8") for _, _, f in self.requant), requant
        self.requant_hits = {}
        self.engine_quant = engine_quant          # BF16 parts exactly as convert_glm5.py stores them (default formats)
        self._s2 = {}
        snapshot = sorted(glob.glob(os.path.expanduser(snapshot)))[-1]
        self.snapshot = snapshot
        self.c = c = json.load(open(f"{snapshot}/config.json"))["text_config"]
        self.ck = Checkpoint(snapshot)
        # --mlx: every tensor the MLX checkpoint quantized (weight + scales + biases) comes from it, dequantized
        self.mlx = None
        if mlx:
            ms = sorted(glob.glob(os.path.expanduser(mlx)))[-1]
            self.mlx = Checkpoint(ms)
            q = json.load(open(f"{ms}/config.json")).get("quantization", {})
            self.mlx_bits, self.mlx_group = q.get("bits", 4), q.get("group_size", 64)
            assert q.get("mode", "affine") == "affine", q
        self.D = c["hidden_size"]
        self.nL = c["num_hidden_layers"]
        lt = c["layer_types"]
        self.kda_layers = [i for i in range(self.nL) if lt[i] == "linear_attention"]
        self.mla_layers = [i for i in range(self.nL) if lt[i] != "linear_attention"]
        assert self.mla_layers == list(range(3, 45, 4)), self.mla_layers
        assert c["qk_rope_head_dim"] == 0 and c["index_kpool"] == 4 and c["index_topk"] == 2048
        assert c["hc_mult"] == 4 and c["hc_sinkhorn_iters"] == 20
        self.eps = c["rms_norm_eps"]
        self.hc_eps = c["hc_eps"]
        self.n_dense = c["first_k_dense_replace"]
        self.limit = c["swiglu_limit"]
        self.topk, self.scale_r = c["num_experts_per_tok"], c["routed_scaling_factor"]
        self.lower = c["linear_attn_config"]["gate_lower_bound"]
        self._selfcheck()
        self.dense_bytes = 0
        self.n_run = layers or self.nL                 # debug: run only the first N layers (then final norm + head)
        self.layers = [self.load_layer(i) for i in range(self.n_run)]
        self.final_norm = self.w(PFX + "norm.weight")
        self.lm_head = self.w("lm_head.weight")
        self.dense_bytes += self.lm_head.nbytes
        if verbose:
            print(f"[load] dense weights in {time.time() - t0:.0f}s, {self.dense_bytes / 1e9:.1f} GB fp32", flush=True)
        self.experts = OrderedDict()
        self.expert_cache_bytes = int(expert_cache_gb * 1e9)
        self.expert_bytes_now = 0
        self.expert_hits = self.expert_misses = 0
        self._pool = None
        self.mtp = None

    # ------------------------------------------------------------------ loading
    def _mlx_w(self, name):
        """the MLX checkpoint's dequantized tensor for `name` (None: not quantized there)"""
        if self.mlx is None or not name.endswith(".weight"):
            return None
        p = name[: -len("weight")]
        if name not in self.mlx or p + "scales" not in self.mlx:
            return None
        return mlx_affine(self.mlx.get(name), self.mlx.get(p + "scales"), self.mlx.get(p + "biases"),
                          self.mlx_bits, self.mlx_group)

    def w(self, name):
        out = self._mlx_w(name)
        if out is not None:
            self.dense_bytes += out.nbytes
            return out
        ck = self.ck
        t = ck.get(name)
        dt = ck.index[name][3]
        if dt == "BF16":
            out = bf16_to_f32(t)
        elif dt == "F32":
            out = t.astype(F32)
        elif dt == "U8":                       # NVFP4 (dense MLPs of layers 0-2)
            p = name[: -len("weight")]
            out = nvfp4(t, ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2")))
        else:
            raise ValueError(f"{name}: unexpected dtype {dt}")
        if self.engine_quant and dt == "BF16" and out.ndim == 2:
            pfx, grp = self._engine_group(name)
            if grp is not None:
                s2 = max(self._group_s2(pfx + m) for m in grp)
                out = fp4_roundtrip(out, s2=s2)
        elif dt == "BF16" and out.ndim == 2:
            for g, rx, f in self.requant:
                if not rx.search(name):
                    continue
                if g in ("kda", "mla"):          # q_proj/o_proj names exist in both layer kinds
                    m = re.search(r"layers\.(\d+)\.", name)
                    is_kda = m and int(m.group(1)) in getattr(self, "kda_layers", [])
                    if (g == "kda") != bool(is_kda) or (g == "mla" and "f_a_proj" in name):
                        continue
                out = fp4_roundtrip(out) if f == "fp4" else fp8_roundtrip(out)
                self.requant_hits[g] = self.requant_hits.get(g, 0) + out.size
                break
        self.dense_bytes += out.nbytes
        return out

    def _engine_group(self, name):
        for grp in ENGINE_FP4_GROUPS:
            for mbr in grp:
                if name.endswith(mbr) and (len(name) == len(mbr) or name[-len(mbr) - 1] == "."):
                    return name[: len(name) - len(mbr)], grp
        return None, None

    def _group_s2(self, name):
        if name not in self._s2:
            self._s2[name] = nvfp4_scale2(bf16_to_f32(self.ck.get(name)))
        return self._s2[name]

    def scalar(self, name):
        return float(np.asarray(self.w(name)).reshape(-1)[0])

    def _selfcheck(self):
        ck = self.ck
        p = PFX + "layers.3.mlp.experts.5.gate_proj."
        if ck.index[p + "weight"][3] != "U8":   # BF16 checkpoint: no NVFP4 experts to check
            return
        a = nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2")))
        b = dequant_nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2")))
        assert np.array_equal(a, b), "nvfp4 LUT mismatch"

    def _hc(self, p, which):
        return {"fn": self.w(f"{p}hc_{which}_fn"), "base": self.w(f"{p}hc_{which}_base"),
                "scale": self.w(f"{p}hc_{which}_scale")}

    def _mla(self, a):
        d = {k: self.w(a + k + ".weight") for k in ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa",
                                                     "kv_a_layernorm", "kv_b_proj", "o_proj")}
        ix = a + "indexer."
        d["wq_b"] = self.w(ix + "wq_b.weight")
        d["wk"] = self.w(ix + "wk.weight")
        d["kn_w"] = self.w(ix + "k_norm.weight")
        d["kn_b"] = self.w(ix + "k_norm.bias")
        d["wproj"] = self.w(ix + "weights_proj.weight")
        d["pgate"] = self.w(ix + "index_kpool_compress_gate")
        d["ape"] = self.w(ix + "index_kpool_compress_ape")
        kvb = d["kv_b_proj"].reshape(64, 512, 512)
        d["Wk"], d["Wv"] = kvb[:, :256, :], kvb[:, 256:, :]                     # [64, 256, 512] each
        return d

    def _moe(self, m):
        d = {"router": self.w(m + "gate.weight"), "bias": self.w(m + "gate.e_score_correction_bias"),
             "sg": self.w(m + "shared_experts.gate_proj.weight"), "su": self.w(m + "shared_experts.up_proj.weight"),
             "sd": self.w(m + "shared_experts.down_proj.weight")}
        return d

    def load_layer(self, i):
        p = f"{PFX}layers.{i}."
        d = {"attn_hc": self._hc(p, "attn"), "ffn_hc": self._hc(p, "ffn"),
             "in_norm": self.w(p + "input_layernorm.weight"), "post_norm": self.w(p + "post_attention_layernorm.weight")}
        a = p + "self_attn."
        if i in self.kda_layers:
            k = {n: self.w(a + n + ".weight") for n in ("q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj",
                                                         "g_a_proj", "g_b_proj", "o_norm", "o_proj")}
            k["conv"] = np.concatenate([self.w(a + f"{n}_conv1d.weight")[:, 0, :] for n in "qkv"])  # [24576, 4]
            k["dt_bias"] = self.w(a + "dt_bias")
            k["A_log"] = self.w(a + "A_log")
            d["kda"] = k
        else:
            d["mla"] = self._mla(a)
        m = p + "mlp."
        if i < self.n_dense:
            d["dense"] = {"g": self.w(m + "gate_proj.weight"), "u": self.w(m + "up_proj.weight"),
                          "d": self.w(m + "down_proj.weight"),
                          "isc_gu": self.scalar(m + "gate_proj.input_scale") if m + "gate_proj.input_scale" in self.ck else None,
                          "isc_d": self.scalar(m + "down_proj.input_scale") if m + "down_proj.input_scale" in self.ck else None}
        else:
            d["moe"] = self._moe(m)
        return d

    # ------------------------------------------------------------------ experts (lazy, LRU)
    def _load_expert(self, L, e):
        ck = self.ck
        out, isc = [], []
        bf = L == self.nL                                  # MTP layer: BF16 experts
        for proj in ("gate_proj", "up_proj", "down_proj"):
            p = f"{PFX}layers.{L}.mlp.experts.{e}.{proj}."
            mw = self._mlx_w(p + "weight")
            if mw is not None:
                out.append(mw)
                isc.append(None)
                continue
            if ck.index[p + "weight"][3] == "BF16":   # a BF16 checkpoint (the unquantized reference)
                out.append(bf16_to_f32(ck.get(p + "weight")))
                isc.append(None)
                continue
            if bf:
                wt = bf16_to_f32(ck.get(p + "weight"))
                f = next((f for g, _, f in self.requant if g == "mtp_experts"), None)
                if self.engine_quant:
                    s2 = (max(self._group_s2(p[: -len(proj) - 1] + f".{q}.weight") for q in ("gate_proj", "up_proj"))
                          if proj != "down_proj" else None)
                    wt = fp4_roundtrip(wt, s2=s2)
                elif f:
                    wt = fp4_roundtrip(wt) if f == "fp4" else fp8_roundtrip(wt)
                out.append(wt)
                isc.append(None)
            else:
                out.append(nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2"))))
                isc.append(float(np.asarray(ck.get(p + "input_scale")).reshape(-1)[0]))
        return np.concatenate(out[:2]), out[2], isc[0], isc[2]

    def experts_for(self, L, ids):
        miss = [int(e) for e in ids if (L, int(e)) not in self.experts]
        self.expert_misses += len(miss)
        self.expert_hits += len(ids) - len(miss)
        if miss:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(max_workers=8)
            for e, val in zip(miss, self._pool.map(lambda e: self._load_expert(L, e), miss)):
                self.experts[(L, e)] = val
                self.expert_bytes_now += val[0].nbytes + val[1].nbytes
        res = []
        for e in ids:
            self.experts.move_to_end((L, int(e)))
            res.append(self.experts[(L, int(e))])
        while self.expert_bytes_now > self.expert_cache_bytes and len(self.experts) > len(ids):
            _, (a, b, *_) = self.experts.popitem(last=False)
            self.expert_bytes_now -= a.nbytes + b.nbytes
        return res

    # ------------------------------------------------------------------ ops
    def lin(self, W, x):
        """HF bf16 nn.Linear: fp32 accumulate, output rounded to bf16."""
        return bf16(W @ x)

    def rms(self, x, w):
        """§3.1: stats fp32, normalized -> bf16, times bf16 weight (product rounded to bf16)."""
        x = np.asarray(x, F32)
        y = bf16(x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(self.eps)))
        return bf16(w * y)

    def hc_coeffs(self, P, H):
        """§4.1-4.2."""
        e = F32(self.hc_eps)
        flat = H.reshape(-1).astype(F32)
        flat = flat / np.sqrt(np.mean(flat * flat) + F32(self.eps))
        mix = P["fn"] @ flat
        sc, b = P["scale"], P["base"]
        pre = sigmoid(mix[0:4] * sc[0] + b[0:4]) + e
        post = 2 * sigmoid(mix[4:8] * sc[1] + b[4:8])
        Lg = (mix[8:24] * sc[2] + b[8:24]).reshape(4, 4)
        C = np.exp(Lg - Lg.max(1, keepdims=True))
        C = C / C.sum(1, keepdims=True) + e
        C = C / (C.sum(0, keepdims=True) + e)
        for _ in range(self.c["hc_sinkhorn_iters"] - 1):
            C = C / (C.sum(1, keepdims=True) + e)
            C = C / (C.sum(0, keepdims=True) + e)
        x = bf16((pre[:, None] * H).sum(0))
        return pre.astype(F32), post.astype(F32), C.astype(F32), x

    def hc_write(self, y, R, post, C):
        """§4.3: H[s] = bf16(post)[s]*y + sum_r bf16(C)[r,s] R[r] (bf16 product, bf16 matmul, bf16 add)."""
        return bf16(bf16(bf16(post)[:, None] * y[None, :]) + bf16(bf16(C).T @ R))

    def swiglu(self, g, u):
        g = np.minimum(g, F32(self.limit))
        u = np.clip(u, -F32(self.limit), F32(self.limit))
        return bf16(bf16(silu(g)) * u)

    def dense_mlp(self, P, x):
        if "dense" in self.act_quant:
            x = act_nvfp4(x, P["isc_gu"])
        h = self.swiglu(self.lin(P["g"], x), self.lin(P["u"], x))
        if "dense" in self.act_quant:
            h = act_nvfp4(h, P["isc_d"])
        return self.lin(P["d"], h)

    def moe(self, P, x, L, tr=None):
        """§7.2-7.3."""
        logits = P["router"] @ x                                             # fp32 (x holds bf16 values)
        s = sigmoid(logits)
        choice = s + P["bias"]
        idx = np.argsort(-choice, kind="stable")[: self.topk]
        wts = s[idx]
        wts = wts / (wts.sum() + F32(1e-20)) * F32(self.scale_r)
        if tr is not None:
            tr["router_ids"] = idx.astype(np.int32)
            tr["router_w"] = wts
        if self.route_log is not None:
            self.route_log.append((L, idx.astype(np.int32), wts.astype(np.float32)))
        ex = self.experts_for(L, idx)
        outs = {}
        for e, wk, (gu, dn, isc_gu, isc_d) in zip(idx, wts, ex):
            xe = act_nvfp4(x, isc_gu) if ("experts" in self.act_quant and isc_gu) else x
            o = self.lin(gu, xe)
            h = self.swiglu(o[:2048], o[2048:])
            if "experts" in self.act_quant and isc_d:
                h = act_nvfp4(h, isc_d)
            outs[int(e)] = bf16(self.lin(dn, h) * wk)
        routed = np.zeros_like(x)
        for e in sorted(outs):                                               # HF index_add_ order, bf16 accumulate
            routed = bf16(routed + outs[e])
        sh = self.lin(P["sd"], self.swiglu(self.lin(P["sg"], x), self.lin(P["su"], x)))
        return bf16(routed + sh)

    def kda(self, P, x, st, L, tr=None):
        """§5.2-5.6 (decode recurrence)."""
        mixed = np.concatenate([self.lin(P["q_proj"], x), self.lin(P["k_proj"], x), self.lin(P["v_proj"], x)])
        win = np.concatenate([st.conv[L], mixed[:, None]], 1)               # [24576, 4], col 3 = current
        u = bf16(silu((P["conv"] * win).sum(1)))
        st.conv[L] = win[:, 1:].copy()
        q, k, v = (a.reshape(64, 128) for a in np.split(u, 3))
        gp = self.lin(P["f_b_proj"], self.lin(P["f_a_proj"], x)) + P["dt_bias"]
        g = F32(self.lower) * sigmoid(np.exp(P["A_log"])[:, None] * gp.reshape(64, 128))
        beta = bf16(sigmoid(self.lin(P["b_proj"], x)))
        q = q / np.sqrt((q * q).sum(1, keepdims=True) + F32(1e-6)) * F32(128 ** -0.5)
        k = k / np.sqrt((k * k).sum(1, keepdims=True) + F32(1e-6))
        S = st.S[L] * np.exp(g)[:, :, None]
        m = np.einsum("hij,hi->hj", S, k)
        dlt = (v - m) * beta[:, None]
        S = S + k[:, :, None] * dlt[:, None, :]
        st.S[L] = S.astype(F32)
        o = bf16(np.einsum("hij,hi->hj", S, q))
        z = self.lin(P["g_b_proj"], self.lin(P["g_a_proj"], x)).reshape(64, 128)
        o = o / np.sqrt((o * o).mean(1, keepdims=True) + F32(self.eps))
        o = bf16(P["o_norm"] * o * sigmoid(z))
        if tr is not None:
            tr["kda_g"] = g; tr["kda_beta"] = beta; tr["kda_o"] = o
        return self.lin(P["o_proj"], o.reshape(-1))

    def pool_key(self, P, ik4, gate4):
        """§6.5: per-channel softmax over the 4 tokens of (gate + ape), bf16 weighted sum."""
        l = gate4 + P["ape"]
        e = np.exp(l - l.max(0))
        pi = bf16(e / e.sum(0))
        return bf16(bf16(pi * ik4).sum(0))

    def layernorm(self, x, w, b, eps=1e-6):
        mu = x.mean()
        var = ((x - mu) ** 2).mean()
        return bf16((x - mu) / np.sqrt(var + F32(eps)) * w + b)

    def mla(self, P, x, st, L, tr=None):
        """§6.2-6.4."""
        i = st.pos
        q_res = self.rms(self.lin(P["q_a_proj"], x), P["q_a_layernorm"])
        q = self.lin(P["q_b_proj"], q_res).reshape(64, 256)
        c = self.rms(self.lin(P["kv_a_proj_with_mqa"], x), P["kv_a_layernorm"])
        st.c[L].append(c)
        if not self.absorbed:
            kv = self.lin(P["kv_b_proj"], c).reshape(64, 512)
            st.k[L].append(kv[:, :256]); st.v[L].append(kv[:, 256:])
        # indexer entries (appended before selection)
        st.ik[L].append(self.layernorm(self.lin(P["wk"], x), P["kn_w"], P["kn_b"]))
        st.gate[L].append(self.lin(P["pgate"], x))
        if (i + 1) % 4 == 0:
            st.kpool[L].append(self.pool_key(P, st.ik[L].v[i - 3:i + 1], st.gate[L].v[i - 3:i + 1]))
        nb = (i + 1) // 4
        if nb <= 512:
            toks = np.arange(i + 1)
        else:
            iq = self.lin(P["wq_b"], q_res).reshape(32, 128)
            wgt = self.lin(P["wproj"], x) * F32(32 ** -0.5)
            sc = np.maximum(iq @ st.kpool[L].v[:nb].T * F32(128 ** -0.5), 0)
            I = wgt @ sc
            pools = np.sort(np.argsort(-I, kind="stable")[:512])
            toks = np.concatenate([(4 * pools[:, None] + np.arange(4)[None, :]).reshape(-1), np.arange(4 * nb, i + 1)])
            if tr is not None:
                tr["idx_pools"] = pools.astype(np.int32)
        if self.absorbed:
            C = st.c[L].v[toks]                                              # [T, 512]
            qt = np.einsum("hdk,hd->hk", P["Wk"], q)                         # [64, 512]
            s = (qt @ C.T) / F32(16)
            a = np.exp(s - s.max(1, keepdims=True)); a = a / a.sum(1, keepdims=True)
            o = bf16(np.einsum("hdk,hk->hd", P["Wv"], a @ C))
        else:
            K, V = st.k[L].v[toks], st.v[L].v[toks]                          # [T, 64, 256]
            s = bf16(np.einsum("hd,thd->ht", q, K)) / F32(16)
            a = np.exp(s - s.max(1, keepdims=True)); a = bf16(a / a.sum(1, keepdims=True))
            o = bf16(np.einsum("ht,thd->hd", a, V))
        if tr is not None:
            tr["mla_o"] = o
        return self.lin(P["o_proj"], o.reshape(-1))

    # ------------------------------------------------------------------ forward
    def layer(self, i, d, H, st, T):
        tr = {} if T is not None else None
        R = H
        pre, post, C, x = self.hc_coeffs(d["attn_hc"], H)
        x = self.rms(x, d["in_norm"])
        y = self.kda(d["kda"], x, st, i, tr) if "kda" in d else self.mla(d["mla"], x, st, i, tr)
        H = self.hc_write(y, R, post, C)
        if T is not None:
            T(f"L{i}.attn_in", x); T(f"L{i}.attn_out", y); T(f"L{i}.attn_pre", pre); T(f"L{i}.attn_comb", C)
            T(f"L{i}.H_attn", H)
        R = H
        pre, post, C, x = self.hc_coeffs(d["ffn_hc"], H)
        x = self.rms(x, d["post_norm"])
        y = self.dense_mlp(d["dense"], x) if "dense" in d else self.moe(d["moe"], x, i, tr)
        H = self.hc_write(y, R, post, C)
        if T is not None:
            T(f"L{i}.mlp_in", x); T(f"L{i}.mlp_out", y); T(f"L{i}.H", H)
            for k, v in tr.items():
                T(f"L{i}.{k}", v)
        return H

    def embed(self, t):
        return bf16_to_f32(self.ck.rows(PFX + "embed_tokens.weight", [t])[0])

    def step(self, t, st, tr=None):
        T = (lambda k, v: tr.__setitem__(k, np.array(v))) if tr is not None else None
        H = np.repeat(self.embed(t)[None, :], 4, 0)
        for i, d in enumerate(self.layers):
            H = self.layer(i, d, H, st, T)
        self.last_H = H
        hf = bf16(H.mean(0))
        self.last_hidden = hf                                                # pre-final-norm stream mean
        hn = self.rms(hf, self.final_norm)
        self.last_hidden_normed = hn
        logits = self.lm_head @ hn
        if T is not None:
            T("final_hidden", hn); T("logits", logits)
        st.pos += 1
        return logits

    # ------------------------------------------------------------------ MTP (§9, wiring UNVERIFIED)
    def load_mtp(self):
        L = self.nL
        p = f"{PFX}layers.{L}."
        self.mtp = {"enorm": self.w(p + "enorm.weight"), "hnorm": self.w(p + "hnorm.weight"),
                    "eh": self.w(p + "eh_proj.weight"), "in_norm": self.w(p + "input_layernorm.weight"),
                    "post_norm": self.w(p + "post_attention_layernorm.weight"),
                    "head_norm": self.w(p + "shared_head.norm.weight"),
                    "mla": self._mla(p + "self_attn."), "moe": self._moe(p + "mlp.")}

    def mtp_step(self, t_next, hidden, mst, variant=("pre", "eh", "res")):
        """Draft logits for the token after t_next. hidden: main-model hidden at the previous position.
        variant = (hidden source "pre"|"post" — chosen by the caller, concat order "eh"|"he", "res"|"nores")."""
        P = self.mtp
        L = self.nL
        e = self.rms(self.embed(t_next), P["enorm"])
        h = self.rms(hidden, P["hnorm"])
        cat = np.concatenate([e, h] if variant[1] == "eh" else [h, e])
        u = self.lin(P["eh"], cat)
        a = self.mla(P["mla"], self.rms(u, P["in_norm"]), mst, L)
        u = bf16(u + a) if variant[2] == "res" else a
        f = self.moe(P["moe"], self.rms(u, P["post_norm"]), L)
        u = bf16(u + f) if variant[2] == "res" else f
        mst.pos += 1
        self.mtp_last = u
        return self.lm_head @ self.rms(u, P["head_norm"])


class MTPState(State):
    def __init__(self, m):
        super().__init__(m, layers=[m.nL])


# ---------------------------------------------------------------------------------------------------
class GlmTok(Tok):
    def chat(self, user, think=False, effort=None):
        import jinja2

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        tpl = env.from_string(self.template_src)
        kw = {"reasoning_effort": effort} if effort else {}
        s = tpl.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True,
                       enable_thinking=think, **kw)
        if not think and s.endswith("<think>"):
            s += "</think>"
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--effort", default=None, help="low | high (template default: max)")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--ppl", default=None)
    ap.add_argument("--ppl-ids", action="store_true", help="--ppl: the file holds token ids, not text")
    ap.add_argument("--save-routing", default=None, help="--ppl: save every MoE layer's top-k ids / weights per position (npz)")
    ap.add_argument("--fp32", action="store_true", help="no bf16 rounding points (pure fp32 math)")
    ap.add_argument("--absorbed", action="store_true", help="MLA in absorbed latent form (engine layout)")
    ap.add_argument("--act-quant", action="append", default=[], choices=["experts", "dense"])
    ap.add_argument("--requant", action="append", default=[],
                    help="group:fmt, group in " + ",".join(sorted(REQUANT_GROUPS)) + ",mtp_experts; fmt fp4|fp8")
    ap.add_argument("--save-lp", default=None, help="--ppl: save full log-probs (f16) as the KL reference")
    ap.add_argument("--kl-ref", default=None, help="--ppl: report KL(ref || this) against a --save-lp file")
    ap.add_argument("--max-tokens", type=int, default=None, help="--ppl: only the first N tokens")
    ap.add_argument("--layers", type=int, default=None, help="debug: run only the first N layers")
    ap.add_argument("--engine-quant", action="store_true", help="BF16 parts quantized exactly like convert_glm5.py")
    ap.add_argument("--trace-pos", default=None, help="with --trace: only these positions (comma separated)")
    ap.add_argument("--expert-cache-gb", type=float, default=24.0)
    ap.add_argument("--mlx", default=None, help="MLX affine-quantized snapshot: its quantized tensors replace the base's")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()

    m = Model(a.snapshot, a.expert_cache_gb, fp32=a.fp32, act_quant=a.act_quant, absorbed=a.absorbed, requant=a.requant,
              layers=a.layers, engine_quant=a.engine_quant, mlx=a.mlx)
    if a.requant:
        print(f"[requant] {a.requant}: " + ", ".join(f"{g} {n / 1e9:.2f}G params" for g, n in m.requant_hits.items()), flush=True)
    tok = GlmTok(m.snapshot)
    st = State(m)

    if a.ppl:
        ids = [int(x) for x in open(a.ppl).read().split()] if a.ppl_ids else tok.encode(open(a.ppl).read())
        if a.save_routing:
            m.route_log = []
        if a.max_tokens:
            ids = ids[:a.max_tokens]
        nll, top1, kl, lps = [], [], [], []
        ref = np.load(a.kl_ref)["lp"] if a.kl_ref else None
        t0 = time.time()
        for i, t in enumerate(ids[:-1]):
            lp = log_softmax(m.step(t, st))
            nll.append(-lp[ids[i + 1]])
            top1.append(int(np.argmax(lp)))
            if a.save_lp:
                lps.append(lp.astype(np.float16))
            if ref is not None and i < len(ref):
                r = ref[i].astype(np.float64)
                kl.append(float((np.exp(r) * (r - lp)).sum()))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(ids) - 1} running ppl {math.exp(np.mean(nll)):.3f}"
                      + (f" kl {np.mean(kl):.5f}" if kl else ""), flush=True)
        ppl = math.exp(np.mean(nll))
        res = {"ppl": ppl, "n": len(nll), "requant": a.requant, "act_quant": a.act_quant, "absorbed": a.absorbed,
               "fp32": a.fp32, "nll": [float(v) for v in nll], "top1": top1}
        msg = f"PPL {ppl:.4f} over {len(nll)} tokens"
        if kl:
            rt = np.argmax(ref[:len(kl)], axis=1)
            res.update({"kl_mean": float(np.mean(kl)), "kl_p99": float(np.percentile(kl, 99)),
                        "top1_agree": float(np.mean(rt == np.array(top1[:len(kl)]))), "kl": kl})
            msg += f", KL mean {res['kl_mean']:.5f} p99 {res['kl_p99']:.4f}, top-1 agree {res['top1_agree']:.4f}"
        print(msg + f", requant={a.requant} absorbed={a.absorbed} act_quant={a.act_quant} fp32={a.fp32}, "
              f"{len(ids) / (time.time() - t0):.2f} tok/s")
        if a.save_lp:
            np.savez(a.save_lp, lp=np.stack(lps), ids=np.array(ids))
        if a.save_routing:   # positions x MoE layers (in layer order) x top-k
            layers = sorted({L for L, _, _ in m.route_log})
            n = len(m.route_log) // len(layers)
            np.savez(a.save_routing, layers=np.array(layers), ids=np.array(ids),
                     topk=np.stack([i for _, i, _ in m.route_log]).reshape(n, len(layers), -1),
                     w=np.stack([w for _, _, w in m.route_log]).reshape(n, len(layers), -1))
        if a.json_out:
            json.dump(res, open(a.json_out, "w"))
        return

    if a.ids:
        ids = [int(x) for x in open(a.ids).read().split()]
        text = tok.decode(ids)
    else:
        text = tok.chat(a.prompt, a.think, a.effort) if a.chat else a.prompt
        ids = tok.encode(text)
    print(f"prompt {len(ids)} tokens: {ids[:24]}{' ...' if len(ids) > 24 else ''}", flush=True)
    trace = {} if a.trace else None
    tpos = None if not a.trace_pos else {int(x) for x in a.trace_pos.split(",")}
    t0 = time.time()
    for t in ids[:-1]:
        tr = {} if trace is not None and (tpos is None or st.pos in tpos) else None
        m.step(t, st, tr)
        if tr is not None:
            trace.update({f"s{st.pos - 1}.{k}": v for k, v in tr.items()})
    t1 = time.time()
    out, cur = [], ids[-1]
    for _ in range(a.max_new):
        tr = {} if trace is not None and (tpos is None or st.pos in tpos) else None
        logits = m.step(cur, st, tr)
        if tr is not None:
            trace.update({f"s{st.pos - 1}.{k}": v for k, v in tr.items()})
        cur = int(np.argmax(logits))
        out.append(cur)
        print(f"  [{len(out)}] {cur} {tok.decode([cur])!r}", flush=True)
        if cur in tok.stop:
            break
    t2 = time.time()
    print("=" * 80)
    print(text + tok.decode(out))
    print("=" * 80)
    npre = len(ids) - 1
    print(f"prefill {npre} tok in {t1 - t0:.1f}s; decode {len(out)} tok in {t2 - t1:.1f}s "
          f"({len(out) / max(t2 - t1, 1e-9):.3f} tok/s); expert cache hits {m.expert_hits} misses {m.expert_misses}")
    if a.trace:
        np.savez_compressed(a.trace, prompt_ids=np.array(ids), out_ids=np.array(out), **trace)
    if a.json_out:
        json.dump({"prompt": a.prompt, "prompt_ids": ids, "out_ids": out, "text": tok.decode(out)},
                  open(a.json_out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
