"""slipstream numpy reference for Qwen3.8-Flash-Next (`qwen4_exp`), batch-1 decode.

Written from research/08-qwen4exp-spec.md, the checkpoint's config/tokenizer/template and
checkpoint bytes, with the official HF transformers `qwen4_exp` code as math reference only.

Slow but exact and readable. All math is float32 (weights are dequantized from NVFP4 / MXFP8 / BF16 to
float32 exactly); HF instead rounds many intermediates to bf16, so expect small (~1e-2 relative) drifts
against a bf16 implementation, not against this one.

Section numbers (§) refer to research/08-qwen4exp-spec.md.

    python qwen4exp.py --prompt "The capital of Denmark is" --max-new 32
    python qwen4exp.py --chat --prompt "Hvad er hovedstaden i Danmark?" --max-new 64
    python qwen4exp.py --ppl data/ppl_passage.txt [--ablate gdn_decay_sign|no_norm_offset|no_ple|ple_hash_swap]
    python qwen4exp.py --prompt "..." --trace out.npz         # every named intermediate of every step

MTP draft layer: Model.load_mtp() + Model.mtp_step() (wiring in research/09-qwen4exp-mtp.md; acceptance test in mtp_eval.py).
TODO (not implemented, see spec): vision tower, 3-D mRoPE positions.
"""
import argparse
import re
import glob
import json
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from formats import E2M1, bf16_to_f32, dequant_mxfp8, dequant_nvfp4, e4m3_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from vpack import E2M1_POS, _e4m3_table, f32_to_e4m3, quantize_nvfp4  # noqa: E402
E4M3_TABLE = _e4m3_table()

DEFAULT_SNAPSHOT = "~/vmodels/qwen38fn_pq"   # our NVFP4 prequantization of the official BF16 (tools/prequant_qwen4exp.py)
PFX = "model.language_model."
F32 = np.float32

# ---------------------------------------------------------------------------------------------------
# fast exact dequantizers (lookup tables); checked against formats.py at load time
_E4M3 = e4m3_to_f32(np.arange(256, dtype=np.uint8))                       # [256]
_FP4X2 = np.stack([E2M1[np.arange(256) & 0xF], E2M1[np.arange(256) >> 4]], axis=-1)  # [256, 2] lo, hi


def nvfp4(w_u8, scale_e4m3, scale2):
    """NVFP4 -> float32 [N, K]: low nibble = even k, e4m3 scale per 16 k, fp32 per-tensor scale."""
    n, kh = w_u8.shape
    w = _FP4X2[w_u8].reshape(n, kh * 2 // 16, 16)
    s = _E4M3[scale_e4m3]
    return ((w * s[:, :, None]) * F32(scale2)).reshape(n, kh * 2)


def mxfp8(w_e4m3, scale_e8m0):
    """MXFP8 -> float32 [N, K]: e4m3 elements, 2^(u8-127) scale per 32 k."""
    n, k = w_e4m3.shape
    w = _E4M3[w_e4m3].reshape(n, k // 32, 32)
    s = np.exp2(scale_e8m0.astype(F32) - F32(127.0))
    return (w * s[:, :, None]).reshape(n, k)


# ---------------------------------------------------------------------------------------------------
# small ops (§3.0)
def fp4_roundtrip(w):
    """Quantize a float32 [N, K] matrix to NVFP4 with the engine's packer recipe and dequantize back."""
    codes, sc, s2 = quantize_nvfp4(w)
    vals = np.concatenate([E2M1_POS, -E2M1_POS])[codes]
    return (vals * np.repeat(E4M3_TABLE[sc], 16, axis=1) * np.float32(s2)).astype(F32)


def act_nvfp4(x, s2):
    """Activation quantization of the checkpoint's NVFP4 W4A4 experts: blocks of 16, e4m3 block scale
    (amax / 6 / s2, saturating), static calibrated global scale s2 = input_scale; returns the dequantized values."""
    codes, sc, _ = quantize_nvfp4(np.asarray(x, F32).reshape(1, -1), float(s2))
    vals = np.concatenate([E2M1_POS, -E2M1_POS])[codes]
    return (vals * np.repeat(E4M3_TABLE[sc], 16, axis=1) * F32(s2)).reshape(np.shape(x)).astype(F32)


def act_mxfp8(x):
    """Dynamic MXFP8 activation quantization (OCP MX): blocks of 32, shared scale 2^(floor(log2 amax) - 8),
    e4m3 elements (round to nearest even, saturating)."""
    b = np.asarray(x, F32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    sc = np.where(amax > 0, np.exp2(np.floor(np.log2(np.maximum(amax, F32(1e-38)))) - 8), 1).astype(F32)[:, None]
    return (E4M3_TABLE[f32_to_e4m3(b / sc)] * sc).reshape(np.shape(x)).astype(F32)


def silu(x):
    with np.errstate(over="ignore"):          # exp(-x) -> inf for very negative x gives the correct limit 0
        return x / (F32(1.0) + np.exp(-x))


def sigmoid(x):
    with np.errstate(over="ignore"):
        return F32(1.0) / (F32(1.0) + np.exp(-x))


def softplus(x):
    return np.logaddexp(F32(0.0), x).astype(F32)


def rms(x, eps=1e-6):
    """RMS-normalize over the last axis (no weight)."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + F32(eps))


def rope(x, cos, sin):
    """NeoX rotate_half RoPE on the first 64 dims of the last axis (pairs i <-> i+32); rest passes through."""
    out = x.copy()
    x1, x2 = x[..., :32], x[..., 32:64]
    out[..., :32] = x1 * cos - x2 * sin
    out[..., 32:64] = x2 * cos + x1 * sin
    return out


class Buf:
    """Append-only growable array along axis 0 (KV cache etc.)."""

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


# ---------------------------------------------------------------------------------------------------
class State:
    """Per-sequence decode state (§4)."""

    def __init__(self, m):
        c = m.c
        self.pos = 0
        self.gdn_S = {L: np.zeros((c["linear_num_value_heads"], 128, 128), F32) for L in m.gdn_layers}  # [h, k, v]
        self.gdn_conv = {L: np.zeros((m.conv_dim, m.c["linear_conv_kernel_dim"] - 1), F32) for L in m.gdn_layers}
        self.kv_k = {L: Buf((m.n_kv, m.head_dim)) for L in m.qsa_layers}       # post-norm, post-RoPE
        self.kv_v = {L: Buf((m.n_kv, m.head_dim)) for L in m.qsa_layers}
        self.ik_raw = {L: Buf((m.idx_dim,)) for L in m.qsa_layers}           # pre-norm, pre-RoPE
        self.ik_block = {L: Buf((m.idx_dim,)) for L in m.qsa_layers}         # pooled+normed+roped, per block
        self.ple_conv = np.zeros((9, m.W), F32)                              # last 9 normed gated values
        self.ple_hist = [m.eos_ple, m.eos_ple]                               # previous 2 token ids (oldest first)


class MTPState:
    """Per-sequence state of the MTP draft layer: one QSA layer's KV + indexer caches (key "mtp").
    Draft steps append speculative entries; truncate(n) rolls them back to the first n positions."""

    def __init__(self, m):
        self.pos = 0
        self.kv_k = {"mtp": Buf((m.n_kv, m.head_dim))}
        self.kv_v = {"mtp": Buf((m.n_kv, m.head_dim))}
        self.ik_raw = {"mtp": Buf((m.idx_dim,))}
        self.ik_block = {"mtp": Buf((m.idx_dim,))}
        self.blk = m.blk

    def truncate(self, n):
        for b in (self.kv_k, self.kv_v, self.ik_raw):
            b["mtp"].n = n
        self.ik_block["mtp"].n = n // self.blk          # pooled blocks completed only by rolled-back tokens go too
        self.pos = n


class Model:
    # dense-weight groups that the engine may requantize to NVFP4 (router, norms, convs stay as stored)
    REQUANT_GROUPS = {
        "proj": re.compile(r"\.(linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj))\.weight$"),
        "shared": re.compile(r"\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
        "gr": re.compile(r"_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$|hyper_connection_mixer\.(input_mix_weight_down|input_mix_weight_up)\.weight$"),
        "lm_head": re.compile(r"^lm_head\.weight$"),
    }

    def __init__(self, snapshot=DEFAULT_SNAPSHOT, expert_cache_gb=24.0, ablate=(), verbose=True, requant=(), act_quant=()):
        t0 = time.time()
        self.act_quant = set(act_quant)   # "experts": NVFP4 activations (input_scale); "dense": MXFP8 activations
        self.requant = [self.REQUANT_GROUPS[g] for g in requant]
        self.requant_bytes = 0
        snapshot = sorted(glob.glob(os.path.expanduser(snapshot)))[-1]
        self.snapshot = snapshot
        self.c = c = json.load(open(f"{snapshot}/config.json"))["text_config"]
        self.ck = Checkpoint(snapshot)
        self.ablate = set(ablate)
        self.D = c["hidden_size"]; self.S = c["hc_count"]; self.W = self.D * self.S
        self.nL = c["num_hidden_layers"]
        lt = c["layer_types"]
        self.gdn_layers = [i for i in range(self.nL) if lt[i] == "linear_attention"]
        self.qsa_layers = [i for i in range(self.nL) if lt[i] != "linear_attention"]
        self.ple_layers = [i - 1 for i in c["ple_layer_ids"]]                  # one-indexed in config
        assert self.ple_layers == [1]
        self.n_h, self.n_kv, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.idx_heads, self.idx_dim = c["indexer_n_heads"], c["indexer_head_dim"]
        self.blk = c["indexer_compress_ratio"]; self.blk_topk = c["indexer_budget"] // self.blk
        self.key_dim = c["linear_num_key_heads"] * c["linear_key_head_dim"]
        self.conv_dim = 2 * self.key_dim + c["linear_num_value_heads"] * c["linear_value_head_dim"]
        self.eps = c["rms_norm_eps"]
        self.eos_ple = c["eos_token_id"] if not isinstance(c["eos_token_id"], list) else c["eos_token_id"][0]
        rp = c["rope_parameters"]
        rot = int(self.head_dim * rp["partial_rotary_factor"])
        assert rot == 64
        self.inv_freq = (1.0 / (rp["rope_theta"] ** (np.arange(0, rot, 2, dtype=np.float64) / rot))).astype(F32)
        self._selfcheck()

        L = self.load_layers()
        if verbose:
            print(f"[load] dense weights in {time.time() - t0:.0f}s, {self.dense_bytes / 1e9:.1f} GB fp32", flush=True)
        self.experts = OrderedDict()
        self.expert_cache_bytes = int(expert_cache_gb * 1e9)
        self.expert_bytes_now = 0
        self.expert_hits = self.expert_misses = 0
        self._pool = None
        self.layers = L

    # ------------------------------------------------------------------ loading
    def w(self, name):
        """Dense weight -> float32, decoding BF16 or MXFP8 according to what the checkpoint stores."""
        ck = self.ck
        t = ck.get(name)
        dt = ck.index[name][3]
        if dt == "BF16":
            out = bf16_to_f32(t)
        elif dt == "F8_E4M3":
            out = mxfp8(t, ck.get(name[: -len("weight")] + "weight_scale"))
        elif dt == "F32":
            out = t.astype(F32)
        else:
            raise ValueError(f"{name}: unexpected dtype {dt}")
        if self.requant and out.ndim == 2 and out.shape[1] % 16 == 0 and any(r.search(name) for r in self.requant):
            out = fp4_roundtrip(out)          # what the engine would store: NVFP4 (E2M1 + e4m3/16 + fp32)
            self.requant_bytes += out.size * 9 // 16
        return out

    def _selfcheck(self):
        """Our LUT dequantizers must match the validated formats.py decoders bit for bit."""
        ck = self.ck
        p = PFX + "layers.0.mlp.experts.5.gate_proj."
        a = nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2")))
        b = dequant_nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2")))
        assert np.array_equal(a, b), "nvfp4 LUT mismatch"
        p = PFX + "layers.0.linear_attn.in_proj_a."
        a = mxfp8(ck.get(p + "weight"), ck.get(p + "weight_scale"))
        b = dequant_mxfp8(ck.get(p + "weight"), ck.get(p + "weight_scale"))
        assert np.array_equal(a, b), "mxfp8 LUT mismatch"

    def _gr(self, pfx, combine=True):
        g = {"norm": self.w(pfx + "hc_norm.weight"),
             "down": self.w(pfx + "input_mix_weight_down.weight"),
             "up": self.w(pfx + "input_mix_weight_up.weight")}
        if combine:
            g["inject"] = self.w(pfx + "block_inject_weight.weight")
        return g

    def load_layers(self):
        nb = 0
        layers = []
        for i in range(self.nL):
            p = f"{PFX}layers.{i}."
            d = {"attn_gr": self._gr(p + "attn_hyper_connection."), "mlp_gr": self._gr(p + "mlp_hyper_connection.")}
            if i in self.gdn_layers:
                a = p + "linear_attn."
                d["gdn"] = {k: self.w(a + k + ".weight") for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")}
                d["gdn"]["conv"] = self.w(a + "conv1d.weight")[:, 0, :]             # [10240, 4]
                d["gdn"]["A_log"] = bf16_to_f32(self.ck.get(a + "A_log"))
                d["gdn"]["dt_bias"] = bf16_to_f32(self.ck.get(a + "dt_bias"))
                d["gdn"]["norm"] = self.w(a + "norm.weight")                        # plain w, not 1+w
            else:
                a = p + "self_attn."
                d["qsa"] = {k: self.w(a + k + ".weight") for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
                d["qsa"]["idx_qk"] = self.w(a + "indexer.index_qk_proj.weight")
                d["qsa"]["idx_qn"] = self.w(a + "indexer.q_layernorm.weight")
                d["qsa"]["idx_kn"] = self.w(a + "indexer.k_layernorm.weight")
            m = p + "mlp."
            d["moe"] = {"router": self.w(m + "gate.weight"),
                        "sgate": self.w(m + "shared_expert_gate.weight")[0],
                        "sg": self.w(m + "shared_expert.gate_proj.weight"),
                        "su": self.w(m + "shared_expert.up_proj.weight"),
                        "sd": self.w(m + "shared_expert.down_proj.weight")}
            if self.requant and any(r.search(m + "shared_expert.gate_proj.weight") for r in self.requant):
                # the engine stores the shared expert's gate and up as ONE row-interleaved NVFP4 matrix with a
                # single per-tensor scale (convert_qwen4exp.py); self.w() above round-tripped them separately,
                # so redo it jointly from the original weights to match the engine's numbers exactly
                rq, self.requant = self.requant, []
                g, u = self.w(m + "shared_expert.gate_proj.weight"), self.w(m + "shared_expert.up_proj.weight")
                self.requant = rq
                n = g.shape[0]
                gu = fp4_roundtrip(np.stack([g.reshape(n // 8, 8, -1), u.reshape(n // 8, 8, -1)], axis=1).reshape(2 * n, -1))
                gu = gu.reshape(n // 8, 2, 8, -1)
                d["moe"]["sg"] = gu[:, 0].reshape(n, -1)
                d["moe"]["su"] = gu[:, 1].reshape(n, -1)
            if i in self.ple_layers:
                q = p + "ple."
                e = q + "ple_embedding."
                d["ple"] = {k: self.w(q + k + ".weight") for k in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv")}
                d["ple"]["conv"] = self.w(q + "conv1d.weight")[:, 0, :]            # [10240, 4], dilation 3
                d["ple"]["mult"] = [int(x) for x in self.ck.get(e + "layer_multipliers")]
                d["ple"]["sizes"] = [int(x) for x in self.ck.get(e + "ngram_heads_vocab_sizes")]
                d["ple"]["offs"] = [int(x) for x in self.ck.get(e + "ngram_heads_offsets")]
                d["ple"]["s2"] = float(self.ck.get(e + "ngram_embedding.weight_scale_2").reshape(-1)[0])
                d["ple"]["shard_rows"] = self.ck.index[e + "ngram_embedding.shard_0.weight"][4][0]
                d["ple"]["pfx"] = e + "ngram_embedding."
                self._check_ple(d["ple"])
            for sub in d.values():
                nb += sum(v.nbytes for v in sub.values() if isinstance(v, np.ndarray))
            layers.append(d)
        self.mixer = self._gr(PFX + "hyper_connection_mixer.", combine=False)
        if self.requant:
            self._joint_requant(layers)
        self.lm_head = self.w("lm_head.weight")
        nb += sum(v.nbytes for v in self.mixer.values()) + self.lm_head.nbytes
        self.dense_bytes = nb
        return layers

    def _joint(self, names):
        """Engine storage of several matrices sharing one input: row-stacked, ONE NVFP4 per-tensor scale."""
        rq, self.requant = self.requant, []
        mats = [self.w(n) for n in names]
        self.requant = rq
        out = fp4_roundtrip(np.concatenate(mats))
        res, o = [], 0
        for m in mats:
            res.append(out[o:o + m.shape[0]]); o += m.shape[0]
        return res

    def _joint_requant(self, layers):
        """Mirror convert_qwen4exp.py's fused matrices (GR down+inject, GDN in-projections) so traces compare
        the exact same weights as the engine."""
        gr_on = any(r.search(PFX + "layers.0.attn_hyper_connection.input_mix_weight_down.weight") for r in self.requant)
        proj_on = any(r.search(PFX + "layers.0.linear_attn.in_proj_qkv.weight") for r in self.requant)
        for i, d in enumerate(layers):
            p = f"{PFX}layers.{i}."
            if gr_on:
                for key, g in (("attn_gr", "attn_hyper_connection."), ("mlp_gr", "mlp_hyper_connection.")):
                    d[key]["down"], d[key]["inject"] = self._joint([p + g + "input_mix_weight_down.weight",
                                                                    p + g + "block_inject_weight.weight"])
            if proj_on and "gdn" in d:
                a = p + "linear_attn."
                (d["gdn"]["in_proj_qkv"], d["gdn"]["in_proj_z"], d["gdn"]["in_proj_a"],
                 d["gdn"]["in_proj_b"]) = self._joint([a + k + ".weight" for k in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b")])

    def _check_ple(self, P):
        """Re-derive the n-gram hash constants (HF NGramEmbedding rules) and compare with the checkpoint."""
        mask = (1 << 64) - 1
        def splitmix(v):
            v = (v + 0x9E3779B97F4A7C15) & mask
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & mask
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & mask
            return (v ^ (v >> 31)) & mask
        half = max(1, ((2 ** 63 - 1) // self.c["vocab_size"]) // 2)
        seed = self.c.get("seed", 1234)   # ple_layer_index 0 -> base seed unchanged
        mult = [2 * (splitmix((seed + 0x9E3779B97F4A7C15 * (i + 1)) & mask) % half) + 1 for i in range(3)]
        assert mult == P["mult"], (mult, P["mult"])
        assert P["offs"] == [sum(P["sizes"][:h]) for h in range(16)]

    # ------------------------------------------------------------------ experts (lazy, LRU)
    def _load_expert(self, L, e):
        ck = self.ck
        out, isc = [], []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            p = (f"mtp.layers.0.mlp.experts.{e}.{proj}." if L == "mtp"      # W4A16 NVFP4, same layout
                 else f"{PFX}layers.{L}.mlp.experts.{e}.{proj}.")
            out.append(nvfp4(ck.get(p + "weight"), ck.get(p + "weight_scale"), float(ck.get(p + "weight_scale_2"))))
            isc.append(float(ck.get(p + "input_scale")) if L != "mtp" else None)
        assert L == "mtp" or isc[0] == isc[1], "gate/up input scales differ"
        # gate_up [1280, 2560] (gate rows first, as HF), down [2560, 640], input scales (gate_up, down)
        return np.concatenate(out[:2]), out[2], isc[0], isc[2]

    def experts_for(self, L, ids):
        """Return [(gate_up, down)] for expert ids of layer L; misses are dequantized in parallel threads."""
        miss = [int(e) for e in ids if (L, int(e)) not in self.experts]
        self.expert_misses += len(miss)
        self.expert_hits += len(ids) - len(miss)
        if miss:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(max_workers=10)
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

    # ------------------------------------------------------------------ MTP (research/09-qwen4exp-mtp.md)
    def load_mtp(self):
        """Load the MTP draft layer (prefix `mtp.`): input fusion, one GR-wrapped QSA + MoE layer, own mixer.
        Embedding and lm_head are shared with the main model."""
        p = "mtp.layers.0."
        a = p + "self_attn."
        qsa = {k: self.w(a + k + ".weight") for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")}
        qsa["idx_qk"] = self.w(a + "indexer.index_qk_proj.weight")
        qsa["idx_qn"] = self.w(a + "indexer.q_layernorm.weight")
        qsa["idx_kn"] = self.w(a + "indexer.k_layernorm.weight")
        m = p + "mlp."
        self.mtp = {
            "norm_e": self.w("mtp.pre_fc_norm_embedding.weight"),     # [2560], centered (1+w)
            "norm_h": self.w("mtp.pre_fc_norm_hidden.weight"),        # [10240], centered (1+w)
            "fc_e": self.w("mtp.fc_embedding.weight"),                # [2560, 2560]
            "fc_h": self.w("mtp.fc_hidden.weight"),                   # [2560, 2560], shared by the 4 streams
            "attn_gr": self._gr(p + "attn_hyper_connection."),
            "mlp_gr": self._gr(p + "mlp_hyper_connection."),
            "qsa": qsa,
            "moe": {"router": self.w(m + "gate.weight"),
                    "sgate": self.w(m + "shared_expert_gate.weight")[0],
                    "sg": self.w(m + "shared_expert.gate_proj.weight"),
                    "su": self.w(m + "shared_expert.up_proj.weight"),
                    "sd": self.w(m + "shared_expert.down_proj.weight")},
            "mixer": self._gr("mtp.hyper_connection_mixer.", combine=False),
        }

    def mtp_fuse(self, t_next, hc, variant="grouped"):
        """MTP input fusion. t_next: the token one ahead of the hidden state; hc: [4, 2560] residual streams
        (main model after its last layer, before the final mixer; or the previous MTP step's streams).
        variant 'grouped' (default) = per-stream RMS statistic, measured best (research/09 §3); 'global' = one
        statistic over all 10240 (clearly lower acceptance on our tests);
        'swap' = fc_embedding/fc_hidden exchanged (deliberately wrong; negative control)."""
        M = self.mtp
        fe, fh = (M["fc_h"], M["fc_e"]) if variant == "swap" else (M["fc_e"], M["fc_h"])
        e = bf16_to_f32(self.ck.rows(PFX + "embed_tokens.weight", [int(t_next)])[0])
        E = fe @ (rms(e, self.eps) * (1 + M["norm_e"]))                              # [2560]
        if variant == "grouped":
            hn = self.group_norm(hc, M["norm_h"])                                     # [4, 2560]
        else:
            hn = (rms(hc.reshape(-1), self.eps) * (1 + M["norm_h"])).reshape(self.S, self.D)
        return hn @ fh.T + E[None, :]                                          # [4, 2560]

    def mtp_step(self, t_next, hc, mst, variant="grouped"):
        """One MTP draft step at position mst.pos. Returns (logits [vocab] for position mst.pos+2, the MTP layer's
        output streams [4, 2560] which feed the next chained step together with the drafted token)."""
        M = self.mtp
        h = self.mtp_fuse(t_next, hc, variant)
        x, s = self.gr_read(M["attn_gr"], h)
        h = h + s[:, None] * self.qsa(M["qsa"], x, "mtp", mst, None)[None, :]
        x, s = self.gr_read(M["mlp_gr"], h)
        h = h + s[:, None] * self.moe(M["moe"], x, "mtp", None)[None, :]
        xf, _ = self.gr_read(M["mixer"], h)
        mst.pos += 1
        return self.lm_head @ xf, h

    # ------------------------------------------------------------------ blocks
    def group_norm(self, x, w):
        """Centered grouped RMSNorm on the 4 x 2560 wide stream: per-stream stats, weight (1 + w)."""
        xs = x.reshape(self.S, self.D)
        wn = w.reshape(self.S, self.D)
        off = F32(0.0) if "no_norm_offset" in self.ablate else F32(1.0)
        return rms(xs, self.eps) * (off + wn)

    def gr_read(self, g, h):
        """Gated Residual read (§3.2). h: [4, 2560] un-normalized streams. Returns block input x [2560]
        and (if the module has one) the write gates s [4]."""
        hn = self.group_norm(h, g["norm"])                      # [4, 2560]
        hflat = hn.reshape(-1)
        m = silu((g["down"] @ hflat) / F32(self.S))             # [320]
        G = sigmoid(g["up"] @ m).reshape(self.S, self.D)        # [4, 2560]
        x = (G * hn).mean(axis=0)
        s = F32(2.0) * sigmoid((g["inject"] @ hflat) / F32(self.S)) if "inject" in g else None
        return x, s

    def ple(self, P, h, t, st, tr):
        """PLE n-gram injection (§3.4). Returns the additive term for h [4, 2560]."""
        eos = self.eos_ple
        x1 = st.ple_hist[-1]
        x2 = eos if st.ple_hist[-1] == eos else st.ple_hist[-2]      # n-gram reset at <|endoftext|>
        if "ple_hash_swap" in self.ablate:     # deliberate bug: swap the two history tokens in the hash
            x1, x2 = x2, x1
        M = P["mult"]
        bigram = (t * M[0]) ^ (x1 * M[1])
        trigram = bigram ^ (x2 * M[2])
        rows = [(bigram if hd < 8 else trigram) % P["sizes"][hd] + P["offs"][hd] for hd in range(16)]
        sr = P["shard_rows"]
        emb = np.empty(self.D, F32)
        for hd, r in enumerate(rows):
            shard, local = divmod(r, sr)
            w = self.ck.rows(f"{P['pfx']}shard_{shard}.weight", [local])
            s = self.ck.rows(f"{P['pfx']}shard_{shard}.weight_scale", [local])
            emb[hd * 160:(hd + 1) * 160] = nvfp4(w, s, P["s2"])[0]
        st.ple_hist = [st.ple_hist[-1], t]
        K = self.group_norm(P["key_proj"] @ emb, P["norm_key"])            # [4, 2560]
        V = P["value_proj"] @ emb                                           # [2560]
        Q = self.group_norm(h, P["norm_query"])                             # [4, 2560]
        g = (K * Q).sum(axis=1) / F32(math.sqrt(self.D))
        g = np.sign(g) * np.sqrt(np.maximum(np.abs(g), F32(1e-6)))
        gv = sigmoid(g)[:, None] * V[None, :]                               # [4, 2560]
        n = self.group_norm(gv, P["norm_conv"]).reshape(-1)                 # [10240]
        win = np.concatenate([st.ple_conv, n[None, :]])                     # [10, 10240]: t-9 .. t
        c = silu((win[0::3] * P["conv"].T).sum(axis=0))                     # taps t-9, t-6, t-3, t
        st.ple_conv = win[1:]
        if tr is not None:
            tr["ple_rows"] = np.array(rows, np.int64); tr["ple_emb"] = emb; tr["ple_gate"] = g
        return gv + c.reshape(self.S, self.D)

    def gdn(self, G, x, L, st, tr):
        """Gated DeltaNet decode step (§3.5)."""
        c = self.c
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        x = self.aq(x, L)
        qkv = G["in_proj_qkv"] @ x
        z = (G["in_proj_z"] @ x).reshape(nv, dv)
        b = G["in_proj_b"] @ x
        a = G["in_proj_a"] @ x
        win = np.concatenate([st.gdn_conv[L], qkv[:, None]], axis=1)       # [10240, 4]: t-3 .. t
        u = silu((win * G["conv"]).sum(axis=1))
        st.gdn_conv[L] = win[:, 1:]
        q = u[:self.key_dim].reshape(nk, dk)
        k = u[self.key_dim:2 * self.key_dim].reshape(nk, dk)
        v = u[2 * self.key_dim:].reshape(nv, dv)
        beta = sigmoid(b)
        g = -np.exp(G["A_log"]) * softplus(a + G["dt_bias"])               # [48], <= 0
        if "gdn_decay_sign" in self.ablate:
            g = -g
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + F32(1e-6)) / F32(math.sqrt(dk))
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + F32(1e-6))
        rep = nv // nk
        q = np.repeat(q, rep, axis=0)                                       # v-head h -> qk-head h // 3
        k = np.repeat(k, rep, axis=0)
        S = st.gdn_S[L] * np.exp(g)[:, None, None]                          # [48, dk, dv]
        mem = np.einsum("hij,hi->hj", S, k)
        delta = (v - mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        st.gdn_S[L] = S
        o = np.einsum("hij,hi->hj", S, q)                                   # [48, 128]
        o = rms(o, self.eps) * G["norm"] * sigmoid(z)                       # gated RMSNorm, plain w
        y = G["out_proj"] @ self.aq(o.reshape(-1), L)
        if tr is not None:
            tr["gdn_beta"] = beta; tr["gdn_g"] = g; tr["gdn_core"] = o
        return y

    def qsa(self, A, x, L, st, tr):
        """QSA attention + indexer (§3.6)."""
        p = st.pos
        H, KV, hd = self.n_h, self.n_kv, self.head_dim
        ang = p * self.inv_freq
        cos, sin = np.cos(ang).astype(F32), np.sin(ang).astype(F32)
        x = self.aq(x, L)
        qg = (A["q_proj"] @ x).reshape(H, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:].reshape(-1)                        # per head [256 q | 256 gate]
        k = (A["k_proj"] @ x).reshape(KV, hd)
        v = (A["v_proj"] @ x).reshape(KV, hd)
        q = rope(rms(q, self.eps) * (1 + A["q_norm"]), cos, sin)
        k = rope(rms(k, self.eps) * (1 + A["k_norm"]), cos, sin)
        st.kv_k[L].append(k); st.kv_v[L].append(v)

        # indexer
        ih, idim, B = self.idx_heads, self.idx_dim, self.blk
        iq = A["idx_qk"] @ x
        iqh = rope(rms(iq[:ih * idim].reshape(ih, idim), self.eps) * (1 + A["idx_qn"]), cos, sin)
        st.ik_raw[L].append(iq[ih * idim:])
        n_vis = p + 1
        nb = n_vis // B
        if n_vis % B == 0:                     # a block just completed: pool, norm, RoPE at block start
            b0 = n_vis - B
            pooled = st.ik_raw[L].v[b0:n_vis].mean(axis=0)
            ab = b0 * self.inv_freq
            kb = rope(rms(pooled, self.eps) * (1 + A["idx_kn"]), np.cos(ab).astype(F32), np.sin(ab).astype(F32))
            st.ik_block[L].append(kb)
        if nb > 0:
            score = np.maximum(iqh @ st.ik_block[L].v.T, 0).sum(axis=0) / F32(math.sqrt(idim))   # [nb]
            ksel = min(self.blk_topk, nb)
            if ksel == nb:
                sel = np.arange(nb)
            else:
                sel = np.sort(np.argpartition(-score, ksel - 1)[:ksel])
            toks = np.concatenate([(sel[:, None] * B + np.arange(B)).reshape(-1), np.arange(nb * B, n_vis)])
        else:
            score = np.zeros(0, F32)
            toks = np.arange(n_vis)
        Kt, Vt = st.kv_k[L].v[toks], st.kv_v[L].v[toks]                     # [T, 2, 256]
        o = np.empty((H, hd), F32)
        grp = H // KV
        for g in range(KV):
            qs = q[g * grp:(g + 1) * grp]                                     # [12, 256]
            sc = (qs @ Kt[:, g].T) / F32(math.sqrt(hd))                       # [12, T]
            sc = np.exp(sc - sc.max(axis=1, keepdims=True))
            a = sc / sc.sum(axis=1, keepdims=True)
            o[g * grp:(g + 1) * grp] = a @ Vt[:, g]
        o = o.reshape(-1) * sigmoid(gate)
        y = A["o_proj"] @ self.aq(o, L)
        if tr is not None:
            tr["qsa_q"] = q; tr["qsa_k"] = k; tr["qsa_v"] = v; tr["idx_score"] = score
            tr["n_attended"] = np.array(len(toks))
        return y

    def aq(self, x, L):
        """MXFP8 activation quantization of the dense projections (checkpoint scheme), main layers only."""
        return act_mxfp8(x) if "dense" in self.act_quant and L != "mtp" else x

    def moe(self, M, x, L, tr):
        """Sparse MoE: softmax router over 512, top-10 renormalized, + sigmoid-gated shared expert (§3.7)."""
        logits = M["router"] @ x
        P = np.exp(logits - logits.max()); P /= P.sum()
        k = self.c["num_experts_per_tok"]
        ids = np.argsort(-P, kind="stable")[:k]
        wts = P[ids] / P[ids].sum()
        I = self.c["moe_intermediate_size"]
        routed = np.zeros(self.D, F32)
        a4 = "experts" in self.act_quant and L != "mtp"
        for (gu, dn, is_gu, is_dn), wt in zip(self.experts_for(L, ids), wts):
            hgu = gu @ (act_nvfp4(x, is_gu) if a4 else x)
            hh = silu(hgu[:I]) * hgu[I:]
            routed += wt * (dn @ (act_nvfp4(hh, is_dn) if a4 else hh))
        xs = self.aq(x, L)
        hs = silu(M["sg"] @ xs) * (M["su"] @ xs)
        shared = sigmoid(M["sgate"] @ x) * (M["sd"] @ self.aq(hs, L))
        if tr is not None:
            tr["router_ids"] = ids.astype(np.int32); tr["router_w"] = wts.astype(F32)
            tr["moe_routed"] = routed; tr["moe_shared"] = shared
        return routed + shared

    # ------------------------------------------------------------------ one decode step
    def step(self, t, st, trace=None):
        """Feed token id `t` at position st.pos; returns logits [vocab] (float32) for position st.pos+1.
        If `trace` is a dict, named intermediates are stored as trace['L{i}.<name>'] etc."""
        t = int(t)
        def T(name, arr):
            if trace is not None:
                trace[name] = np.array(arr, copy=True)
        e = bf16_to_f32(self.ck.rows(PFX + "embed_tokens.weight", [t])[0])
        h = np.tile(e, (self.S, 1))                                         # [4, 2560]
        T("embed", e)
        for L, d in enumerate(self.layers):
            tr = {} if trace is not None else None
            if "ple" in d and "no_ple" not in self.ablate:
                h = h + self.ple(d["ple"], h, t, st, tr)
                T(f"L{L}.h_after_ple", h)
            x, s = self.gr_read(d["attn_gr"], h)
            T(f"L{L}.attn_in", x); T(f"L{L}.attn_inject", s)
            y = self.gdn(d["gdn"], x, L, st, tr) if "gdn" in d else self.qsa(d["qsa"], x, L, st, tr)
            T(f"L{L}.attn_out", y)
            h = h + s[:, None] * y[None, :]
            T(f"L{L}.h_after_attn", h)
            x, s = self.gr_read(d["mlp_gr"], h)
            T(f"L{L}.mlp_in", x); T(f"L{L}.mlp_inject", s)
            y = self.moe(d["moe"], x, L, tr)
            T(f"L{L}.mlp_out", y)
            h = h + s[:, None] * y[None, :]
            T(f"L{L}.h_after_mlp", h)
            if tr:
                for k2, v2 in tr.items():
                    T(f"L{L}.{k2}", v2)
        self.last_hc = h                                                    # pre-mixer streams: the MTP input
        xf, _ = self.gr_read(self.mixer, h)
        T("final_hidden", xf)
        logits = self.lm_head @ xf
        T("logits", logits)
        st.pos += 1
        return logits


# ---------------------------------------------------------------------------------------------------
class Tok:
    """Tokenizer (HF `tokenizers`, tokenization only) + chat template (jinja2) from the checkpoint."""

    def __init__(self, snapshot):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(f"{snapshot}/tokenizer.json")
        self.template_src = open(f"{snapshot}/chat_template.jinja").read()
        gc = json.load(open(f"{snapshot}/generation_config.json"))
        self.stop = set(gc["eos_token_id"])

    def encode(self, s):
        return self.tk.encode(s, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tk.decode(list(ids), skip_special_tokens=False)

    def chat(self, user, think=False):
        import jinja2
        def raise_exception(msg):
            raise jinja2.TemplateError(msg)
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        tpl = env.from_string(self.template_src)
        return tpl.render(messages=[{"role": "user", "content": user}], add_generation_prompt=True,
                          enable_thinking=think)


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--ids", default=None, help="file with whitespace-separated prompt token ids (instead of --prompt)")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--chat", action="store_true", help="wrap prompt in the checkpoint chat template (no thinking)")
    ap.add_argument("--think", action="store_true", help="with --chat: enable thinking")
    ap.add_argument("--trace", default=None, help="dump all named intermediates of every step (prefill and decode), keyed s{pos}.<name>, to this .npz")
    ap.add_argument("--router-out", default=None, help="save per-step per-layer router top-10 ids to .npy")
    ap.add_argument("--ppl", default=None, help="text file: report perplexity instead of generating")
    ap.add_argument("--ablate", action="append", default=[], help="deliberate bug: no_norm_offset | gdn_decay_sign | no_ple | ple_hash_swap")
    ap.add_argument("--expert-cache-gb", type=float, default=24.0)
    ap.add_argument("--requant", action="append", default=[], choices=sorted(Model.REQUANT_GROUPS),
                    help="round-trip these dense-weight groups through NVFP4 (engine storage format)")
    ap.add_argument("--json-out", default=None, help="write generated ids/text and timings to this json")
    ap.add_argument("--act-quant", action="append", default=[], choices=["experts", "dense"],
                    help="quantize activations like the checkpoint scheme: experts = NVFP4 (input_scale), dense = MXFP8")
    a = ap.parse_args()

    m = Model(a.snapshot, a.expert_cache_gb, a.ablate, requant=a.requant, act_quant=a.act_quant)
    if a.requant:
        print(f"[requant] {a.requant}: {m.requant_bytes / 1e9:.2f} GB as NVFP4", flush=True)
    tok = Tok(m.snapshot)
    st = State(m)

    if a.ppl:
        ids = tok.encode(open(a.ppl).read())
        nll, top1 = [], []
        t0 = time.time()
        for i, t in enumerate(ids[:-1]):
            lp = log_softmax(m.step(t, st))
            nll.append(-lp[ids[i + 1]])
            top1.append(int(np.argmax(lp)))
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(ids) - 1} running ppl {math.exp(np.mean(nll)):.3f}", flush=True)
        dt = time.time() - t0
        ppl = math.exp(np.mean(nll))
        print(f"PPL {ppl:.4f} over {len(nll)} predicted tokens ({len(ids)} tokens), ablate={a.ablate}, "
              f"requant={a.requant}, act_quant={a.act_quant}, "
              f"{len(ids) / dt:.2f} tok/s")
        if a.json_out:
            json.dump({"ppl": ppl, "n": len(nll), "ablate": a.ablate, "requant": a.requant, "act_quant": a.act_quant,
                       "tok_s": len(ids) / dt, "nll": [float(v) for v in nll], "top1": top1}, open(a.json_out, "w"))
        return

    if a.ids:
        ids = [int(x) for x in open(a.ids).read().split()]
        text = tok.decode(ids)
    else:
        text = tok.chat(a.prompt, a.think) if a.chat else a.prompt
        ids = tok.encode(text)
    trace = {} if a.trace else None
    router = []
    t0 = time.time()
    for t in ids[:-1]:                                           # prefill = token-by-token decode steps
        tr = {} if trace is not None else None
        m.step(t, st, tr)
        if trace is not None:
            for k, v in tr.items():
                trace[f"s{st.pos - 1}.{k}"] = v
    t1 = time.time()
    out = []
    cur = ids[-1]
    for i in range(a.max_new):
        tr = {}
        logits = m.step(cur, st, tr)
        router.append(np.stack([tr[f"L{L}.router_ids"] for L in range(m.nL)]))
        if trace is not None:
            for k, v in tr.items():
                trace[f"s{st.pos - 1}.{k}"] = v
        cur = int(np.argmax(logits))
        out.append(cur)
        if cur in tok.stop:
            break
    t2 = time.time()
    print("=" * 80)
    print(text + tok.decode(out))
    print("=" * 80)
    npre = len(ids) - 1
    print(f"prefill {npre} tok in {t1 - t0:.1f}s ({npre / max(t1 - t0, 1e-9):.2f} tok/s); "
          f"decode {len(out)} tok in {t2 - t1:.1f}s ({len(out) / (t2 - t1):.2f} tok/s); "
          f"expert cache hits {m.expert_hits} misses {m.expert_misses}")
    R = np.stack(router)                                         # [steps, 48, 10]
    if len(R) > 1:
        ov = np.array([[len(set(R[s, L]) & set(R[s + 1, L])) / 10 for L in range(m.nL)] for s in range(len(R) - 1)])
        print(f"router top-10 overlap between consecutive generated tokens: mean {ov.mean():.3f} "
              f"(first 12 layers {ov[:, :12].mean():.3f}, last 12 {ov[:, -12:].mean():.3f})")
    if a.router_out:
        np.save(a.router_out, R)
    if a.trace:
        np.savez_compressed(a.trace, prompt_ids=np.array(ids), out_ids=np.array(out), **trace)
        print(f"trace -> {a.trace} ({len(trace)} arrays)")
    if a.json_out:
        json.dump({"prompt": a.prompt, "chat": a.chat, "prompt_ids": ids, "out_ids": out, "text": tok.decode(out),
                   "prefill_tok_s": npre / max(t1 - t0, 1e-9), "decode_tok_s": len(out) / (t2 - t1)},
                  open(a.json_out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
