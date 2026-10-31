"""Convert a Qwen3.5-family dense checkpoint (model_type `qwen3_5`, e.g. Qwen3.8-27B, official BF16) into the slipstream
weight file, quantizing every linear layer to NVFP4 ourselves (research/22).

Output: <out>/weights.vbin + <out>/index.json (same container as convert_qwen4exp.py):
  {"model": "qwen3_5", "config": {...text_config...}, "tp": {"size": tp, "rank": r}, "tensors": {...}}

Tensors (P = "model.language_model."):
  P embed_tokens.weight                 bf16 [vocab][D] (replicated; rows are gathered)
  lm_head.weight                        fp4, vocab rows split over the ranks
  P norm.weight, *_layernorm.weight     f32
  GDN layers  linear_attn.in_proj_all   fp4: [qkv | z | a | b] row-stacked (one GEMM per input), heads split over ranks
              linear_attn.out_proj      fp4, input columns split (row-parallel: partial sums, all-reduced)
              conv1d / A_log / dt_bias  f32, channels / heads split; norm.weight f32 [head_v_dim]
  attention   self_attn.q_proj          fp4: per head [q | gate], heads split; k_proj / v_proj kv heads split
              self_attn.o_proj          fp4, input columns split; q_norm / k_norm f32 [head_dim]
  MLP         mlp.gate_up               fp4: [gate | up] of this rank's intermediate half, row-stacked
              mlp.down_proj             fp4, input columns split
  MTP         mtp.fc.weight             fp4 [D][2D] (replicated), mtp.layers.0.* as a main attention layer,
              mtp.pre_fc_norm_embedding / pre_fc_norm_hidden / norm f32
Every slice is quantized with the scale2 of its full matrix, so tp=2 shards equal the tp=1 rows they cover.
Prefill copies (default; --no-mx8: none): every layer matrix (and mtp.fc) also as MXFP8 (<name>.mx8 codes in
mma.m16n8k32 fragment tiles + <name>.mx8s e8m0 scales per 32 k), for the W8A8 prefill GEMM on FP8 tensor cores.

usage: python convert_qwen35.py <snapshot> <out_dir> [--tp 2 --rank r] [--layers N] [--rtn]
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
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import nvfp4_scale2, pack_fragment, quantize_nvfp4, quantize_nvfp4_mse  # noqa: E402
from convert_glm5 import mx8_quant, mx8_tiles  # noqa: E402

PFX = "model.language_model."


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

    def fp4(self, name, codes, scales, scale2):
        n, k = codes.shape
        if n % 16:
            p = 16 - n % 16
            codes = np.concatenate([codes, np.zeros((p, k), np.uint8)])
            scales = np.concatenate([scales, np.zeros((p, k // 16), np.uint8)])
        w, s = pack_fragment(codes, scales)
        self.index[name] = {"kind": "fp4", "n": int(codes.shape[0]), "n_logical": int(n), "k": int(k),
                            "scale2": float(scale2), "w": self.blob(w.tobytes()), "s": self.blob(s.tobytes())}

    def raw(self, name, arr: np.ndarray, kind):
        self.index[name] = {"kind": kind, "shape": list(arr.shape), "off": self.blob(np.ascontiguousarray(arr).tobytes()),
                            "bytes": int(arr.nbytes)}


def f32(ck, name):
    t = ck.get(name); dt = ck.index[name][3]
    if dt == "BF16":
        return bf16_to_f32(t)
    if dt in ("F32", "F16"):
        return t.astype(np.float32)
    raise ValueError(f"{name}: {dt} (expected an unquantized BF16 checkpoint)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot"); ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=None, help="convert only the first N layers (testing)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (1 or 2)")
    ap.add_argument("--rank", type=int, default=0, help="tensor-parallel rank of this output")
    ap.add_argument("--rtn", action="store_true", help="plain round-to-nearest block scales (default: MSE search)")
    ap.add_argument("--no-mx8", action="store_true", help="no MXFP8 prefill copies")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ck = Checkpoint(a.snapshot)
    full_cfg = json.load(open(f"{a.snapshot}/config.json"))
    cfg = full_cfg.get("text_config", full_cfg)
    assert cfg.get("model_type", "qwen3_5_text").startswith("qwen3_5"), cfg.get("model_type")
    nL = a.layers or cfg["num_hidden_layers"]
    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp
    quant = quantize_nvfp4 if a.rtn else quantize_nvfp4_mse

    # dimensions from the config (nothing below assumes a particular model size)
    D, V, I = cfg["hidden_size"], cfg["vocab_size"], cfg["intermediate_size"]
    nk, nv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    hk, hv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    for what, n in (("linear k heads", nk), ("linear v heads", nv), ("q heads", nh), ("kv heads", nkv), ("intermediate", I // 16),
                    ("vocab", V // 16)):
        assert n % tp == 0, f"{what} {n} not divisible by tp={tp}"
    assert cfg.get("attn_output_gate", True), "attention without output gate: not supported"

    def rng(start, n):
        return np.arange(start, start + n)

    def tp_rows(name):
        """row indices this rank keeps, or None (all rows)"""
        if tp == 1:
            return None
        if name.endswith("self_attn.q_proj.weight"):
            return rng(nh // tp * 2 * hd * rk, nh // tp * 2 * hd)          # this rank's q heads x [q | gate]
        if name.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            return rng(nkv // tp * hd * rk, nkv // tp * hd)
        if name.endswith(("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight")):
            qk, vv = nk // tp * hk, nv // tp * hv
            return np.concatenate([rng(qk * rk, qk), rng(nk * hk + qk * rk, qk), rng(2 * nk * hk + vv * rk, vv)])
        if name.endswith("linear_attn.in_proj_z.weight"):
            return rng(nv // tp * hv * rk, nv // tp * hv)
        if name.endswith(("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.A_log",
                          "linear_attn.dt_bias")):
            return rng(nv // tp * rk, nv // tp)
        if name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
            return rng(I // tp * rk, I // tp)
        if name == "lm_head.weight":
            return rng(V // tp * rk, V // tp)
        return None

    def tp_cols(name):
        """input columns this rank keeps (row-parallel matrices), or None"""
        if tp == 1:
            return None
        if name.endswith("self_attn.o_proj.weight"):
            return rng(nh // tp * hd * rk, nh // tp * hd)
        if name.endswith("linear_attn.out_proj.weight"):
            return rng(nv // tp * hv * rk, nv // tp * hv)
        if name.endswith("mlp.down_proj.weight"):
            return rng(I // tp * rk, I // tp)
        return None

    def sliced(name, arr):
        r, c = tp_rows(name), tp_cols(name)
        if r is not None:
            arr = arr[r]
        if c is not None:
            arr = arr[:, c]
        return np.ascontiguousarray(arr)

    W = Writer(a.out)
    t0 = time.time()

    def fp4(out_name, parts, mx8=False):
        """row-stacked NVFP4 matrix of this rank's slices of `parts` (each quantized with its full matrix' scale2:
        the max over the parts, so a fused matrix shares one scale2); mx8: also its MXFP8 prefill copy"""
        fulls = [f32(ck, n) for n in parts]
        s2 = max(nvfp4_scale2(f) for f in fulls)
        mat = np.concatenate([sliced(n, f) for n, f in zip(parts, fulls)])
        codes, sc, s2 = quant(mat, s2)
        W.fp4(out_name, codes, sc, s2)
        if mx8 and not a.no_mx8:
            assert mat.shape[0] % 16 == 0 and mat.shape[1] % 128 == 0, (out_name, mat.shape)
            t, ts = mx8_tiles(*mx8_quant(mat))
            W.raw(out_name + ".mx8", t, "u8")
            W.raw(out_name + ".mx8s", ts, "u8")

    def vec(name, out_name=None):
        W.raw(out_name or name, sliced(name, f32(ck, name)).astype(np.float32), "f32")

    W.raw(PFX + "embed_tokens.weight", ck.get(PFX + "embed_tokens.weight"), "bf16")
    fp4("lm_head.weight", ["lm_head.weight"])
    vec(PFX + "norm.weight")
    print(f"embed / lm_head: {time.time() - t0:.0f}s", flush=True)

    def layer(lp):
        vec(lp + "input_layernorm.weight"); vec(lp + "post_attention_layernorm.weight")
        if lp + "linear_attn.in_proj_qkv.weight" in ck:
            la = lp + "linear_attn."
            fp4(la + "in_proj_all", [la + "in_proj_qkv.weight", la + "in_proj_z.weight", la + "in_proj_a.weight",
                                     la + "in_proj_b.weight"], True)
            fp4(la + "out_proj.weight", [la + "out_proj.weight"], True)
            cw = sliced(la + "conv1d.weight", f32(ck, la + "conv1d.weight"))   # [conv][1][k] -> [conv][k]
            W.raw(la + "conv1d.weight", cw.reshape(cw.shape[0], -1), "f32")
            for n in ("A_log", "dt_bias", "norm.weight"):
                vec(la + n)
        else:
            sa = lp + "self_attn."
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                fp4(sa + n + ".weight", [sa + n + ".weight"], True)
            vec(sa + "q_norm.weight"); vec(sa + "k_norm.weight")
        fp4(lp + "mlp.gate_up", [lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight"], True)
        fp4(lp + "mlp.down_proj.weight", [lp + "mlp.down_proj.weight"], True)

    for L in range(nL):
        layer(f"{PFX}layers.{L}.")
        print(f"layer {L}: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)
    has_mtp = "mtp.fc.weight" in ck
    if has_mtp:
        layer("mtp.layers.0.")
        fp4("mtp.fc.weight", ["mtp.fc.weight"], True)
        for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            vec(f"mtp.{n}.weight")
        print(f"mtp: {time.time() - t0:.0f}s", flush=True)

    W.f.close()
    cfg = dict(cfg)
    cfg["num_hidden_layers_converted"] = nL
    json.dump({"model": "qwen3_5", "config": cfg, "quant": "nvfp4-rtn" if a.rtn else "nvfp4-mse", "mtp": has_mtp,
               "tp": {"size": tp, "rank": rk}, "tensors": W.index}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"done: {len(W.index)} tensors, {W.off / 1e9:.2f} GB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
