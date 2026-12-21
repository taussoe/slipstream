"""Convert Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-NVFP4 or BF16) into Slipstream weights.

Output: <out>/weights.vbin + <out>/index.json:
  {"model": "muse_glimmer", "config": {...text_config...}, "tp": {"size": tp, "rank": r}, "tensors": {...}}

For the official ModelOpt NVFP4 checkpoint (`Muse-Glimmer-1.5-30B-NVFP4`), all linear weights are repacked
**losslessly** directly from ModelOpt NVFP4 (uint8 packed E2M1 + e4m3 scales + shared fp32 scale2) into
Slipstream's mma.m16n8k16 fragment tile layout — zero requantization error!
  - `self_attn.qkvg_proj`: row-stacked [q_proj | k_proj | v_proj | gate_proj] (shared scale2 verified)
  - `self_attn.o_proj.weight`: column-split in TP2
  - `mlp.gate_up`: row-stacked [gate_proj | up_proj] (shared scale2 verified)
  - `mlp.down_proj.weight`: column-split in TP2
  - `embed_tokens.weight`: dequantized to BF16 [vocab, D] (raw unnormed; main model applies weightless RMSNorm,
    DFlash2 reads raw unnormed embeddings directly)
  - `lm_head.weight`: lossless NVFP4, vocab rows split over ranks
  - All norms: F32 [D] (input/post_attention/pre_feedforward/post_feedforward are centered 1+w; final norm is plain w)
  - Optional MXFP8 prefill copies (<name>.mx8 + <name>.mx8s, default ON; pass --no-mx8 to omit)

usage: python engine/tools/convert_glimmer.py <snapshot> <out_dir> [--tp 1 --rank 0] [--layers N] [--no-mx8]
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from formats import bf16_to_f32, dequant_nvfp4  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import nibbles_from_packed, nvfp4_scale2, pack_fragment, quantize_nvfp4, quantize_nvfp4_mse  # noqa: E402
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
            self.f.write(b"\0" * pad)
            self.off += pad
        o = self.off
        self.f.write(b)
        self.off += len(b)
        return o

    def fp4(self, name, codes, scales, scale2):
        n, k = codes.shape
        if n % 16:
            p = 16 - n % 16
            codes = np.concatenate([codes, np.zeros((p, k), np.uint8)])
            scales = np.concatenate([scales, np.zeros((p, k // 16), np.uint8)])
        w, s = pack_fragment(codes, scales)
        self.index[name] = {
            "kind": "fp4",
            "n": int(codes.shape[0]),
            "n_logical": int(n),
            "k": int(k),
            "scale2": float(scale2),
            "w": self.blob(w.tobytes()),
            "s": self.blob(s.tobytes()),
        }

    def raw(self, name, arr: np.ndarray, kind):
        arr = np.ascontiguousarray(arr)
        self.index[name] = {
            "kind": kind,
            "shape": list(arr.shape),
            "off": self.blob(arr.tobytes()),
            "bytes": int(arr.nbytes),
        }


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 stored as uint16."""
    u = x.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u >> 16) & 1
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> 16).astype(np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=None, help="convert only first N layers (testing)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (1 or 2)")
    ap.add_argument("--rank", type=int, default=0, help="tensor-parallel rank")
    ap.add_argument("--no-mx8", action="store_true", help="skip MXFP8 prefill copies (saves ~26 GB)")
    ap.add_argument("--rtn", action="store_true", help="BF16 checkpoint: use RTN instead of MSE block scales")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    snap_matches = sorted(glob.glob(os.path.expanduser(a.snapshot)))
    assert snap_matches, f"snapshot not found: {a.snapshot}"
    snap = snap_matches[-1]
    os.makedirs(a.out, exist_ok=True)

    ck = Checkpoint(snap)
    full_cfg = json.load(open(f"{snap}/config.json"))
    cfg = full_cfg.get("text_config", full_cfg)
    assert cfg.get("model_type") == "muse_glimmer_text", cfg.get("model_type")
    nL = a.layers or cfg["num_hidden_layers"]
    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp

    D = cfg["hidden_size"]
    V = cfg["vocab_size"]
    I = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    for what, n in (("q heads", nh), ("kv heads", nkv), ("intermediate", I // 64), ("vocab", V // 16)):
        assert n % tp == 0, f"{what} {n} not divisible by tp={tp}"

    def is_nvfp4(name):
        return ck.index[name][3] == "U8"

    def vec_f32(name):
        t = ck.get(name)
        dt = ck.index[name][3]
        return bf16_to_f32(t) if dt == "BF16" else t.astype(np.float32)

    def tp_row_slice(name):
        if tp == 1:
            return None
        if name.endswith(("self_attn.q_proj.weight", "self_attn.gate_proj.weight")):
            s = nh // tp * hd
            return slice(s * rk, s * (rk + 1))
        if name.endswith(("self_attn.k_proj.weight", "self_attn.v_proj.weight")):
            s = nkv // tp * hd
            return slice(s * rk, s * (rk + 1))
        if name.endswith(("mlp.gate_proj.weight", "mlp.up_proj.weight")):
            s = I // tp
            return slice(s * rk, s * (rk + 1))
        if name == "lm_head.weight":
            s = V // tp
            return slice(s * rk, s * (rk + 1))
        return None

    def tp_col_slice(name):
        if tp == 1:
            return None
        if name.endswith("self_attn.o_proj.weight"):
            s = nh // tp * hd
            return slice(s * rk, s * (rk + 1))
        if name.endswith("mlp.down_proj.weight"):
            s = I // tp
            return slice(s * rk, s * (rk + 1))
        return None

    def prep_fp4_and_mx8(parts, want_mx8):
        """Returns (codes, scales, scale2, mx8_t_or_None, mx8_s_or_None) for stacked parts."""
        if all(is_nvfp4(n) for n in parts):
            s2s = [float(ck.get(n + "_scale_2").reshape(())) for n in parts]
            same_s2 = all(abs(s - s2s[0]) <= 1e-12 * max(1.0, abs(s2s[0])) for s in s2s)
            if same_s2:
                codes_list, sc_list = [], []
                for n in parts:
                    rs, cs = tp_row_slice(n), tp_col_slice(n)
                    w = ck.get(n)
                    sc = ck.get(n + "_scale")
                    if rs is not None:
                        w = w[rs]
                        sc = sc[rs]
                    if cs is not None:
                        assert cs.start % 16 == 0 and cs.stop % 16 == 0
                        w = w[:, cs.start // 2 : cs.stop // 2]
                        sc = sc[:, cs.start // 16 : cs.stop // 16]
                    codes_list.append(nibbles_from_packed(np.ascontiguousarray(w)))
                    sc_list.append(np.ascontiguousarray(sc))
                codes = np.concatenate(codes_list, axis=0)
                scales = np.concatenate(sc_list, axis=0)
                s2 = s2s[0]
                if want_mx8 and not a.no_mx8:
                    # Reconstruct dequantized fp32 for MXFP8 prefill copy
                    from formats import E2M1, e4m3_to_f32
                    mat = E2M1[codes] * np.repeat(e4m3_to_f32(scales), 16, axis=1) * np.float32(s2)
                    t, ts = mx8_tiles(*mx8_quant(mat))
                    return codes, scales, s2, t, ts
                return codes, scales, s2, None, None
            # Different scale2 across fused parts: dequantize and requantize cleanly
            mats = []
            for n in parts:
                rs, cs = tp_row_slice(n), tp_col_slice(n)
                w, sc, s2i = ck.get(n), ck.get(n + "_scale"), float(ck.get(n + "_scale_2").reshape(()))
                m = dequant_nvfp4(w, sc, s2i)
                if rs is not None:
                    m = m[rs]
                if cs is not None:
                    m = m[:, cs]
                mats.append(np.ascontiguousarray(m))
            mat = np.concatenate(mats, axis=0)
            codes, scales, s2 = quantize_nvfp4(mat)
            if want_mx8 and not a.no_mx8:
                t, ts = mx8_tiles(*mx8_quant(mat))
                return codes, scales, s2, t, ts
            return codes, scales, s2, None, None
        else:
            quant = quantize_nvfp4 if a.rtn else quantize_nvfp4_mse
            fulls = [vec_f32(n) for n in parts]
            s2 = max(nvfp4_scale2(f) for f in fulls)
            sliced = []
            for n, f in zip(parts, fulls):
                rs, cs = tp_row_slice(n), tp_col_slice(n)
                if rs is not None:
                    f = f[rs]
                if cs is not None:
                    f = f[:, cs]
                sliced.append(np.ascontiguousarray(f))
            mat = np.concatenate(sliced, axis=0)
            codes, scales, s2 = quant(mat, s2)
            if want_mx8 and not a.no_mx8:
                t, ts = mx8_tiles(*mx8_quant(mat))
                return codes, scales, s2, t, ts
            return codes, scales, s2, None, None

    W = Writer(a.out)
    t0 = time.time()

    # 1. Embeddings -> BF16 [V, D] (raw unnormed! main model does weightless RMSNorm, DFlash2 reads raw)
    emb_name = PFX + "embed_tokens.weight"
    if is_nvfp4(emb_name):
        ew = ck.get(emb_name)
        es = ck.get(emb_name + "_scale")
        es2 = float(ck.get(emb_name + "_scale_2").reshape(()))
        # Dequantize in row chunks to keep peak RAM low
        emb_bf16 = np.empty((V, D), dtype=np.uint16)
        chunk = 16384
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            emb_bf16[r0:r1] = f32_to_bf16_u16(dequant_nvfp4(ew[r0:r1], es[r0:r1], es2))
        W.raw(emb_name, emb_bf16, "bf16")
        del emb_bf16
    else:
        W.raw(emb_name, ck.get(emb_name), "bf16")

    # 2. lm_head -> NVFP4 (vocab rows split across TP)
    c, s, s2, _, _ = prep_fp4_and_mx8(["lm_head.weight"], False)
    W.fp4("lm_head.weight", c, s, s2)
    W.raw(PFX + "norm.weight", vec_f32(PFX + "norm.weight"), "f32")
    print(f"embed / lm_head: {time.time() - t0:.1f}s", flush=True)

    # 3. 52 Decoder layers
    pool = ThreadPoolExecutor(a.threads)

    def convert_layer_jobs(l):
        lp = f"{PFX}layers.{l}."
        sa = lp + "self_attn."
        norms = [
            (lp + n, vec_f32(lp + n))
            for n in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            )
        ]
        jobs = [
            (sa + "qkvg_proj", [sa + "q_proj.weight", sa + "k_proj.weight", sa + "v_proj.weight", sa + "gate_proj.weight"]),
            (sa + "o_proj.weight", [sa + "o_proj.weight"]),
            (lp + "mlp.gate_up", [lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight"]),
            (lp + "mlp.down_proj.weight", [lp + "mlp.down_proj.weight"]),
        ]
        futs = [(name, pool.submit(prep_fp4_and_mx8, parts, True)) for name, parts in jobs]
        return norms, [(name, fut.result()) for name, fut in futs]

    for l in range(nL):
        norms, mats = convert_layer_jobs(l)
        for name, arr in norms:
            W.raw(name, arr, "f32")
        for name, (codes, sc, s2, mt, ms) in mats:
            W.fp4(name, codes, sc, s2)
            if mt is not None:
                W.raw(name + ".mx8", mt, "u8")
                W.raw(name + ".mx8s", ms, "u8")
        if (l + 1) % 13 == 0 or l == 0 or l == nL - 1:
            print(f"layer {l + 1}/{nL}: {W.off / 1e9:.2f} GB ({time.time() - t0:.1f}s)", flush=True)

    pool.shutdown()
    W.f.close()

    out_cfg = dict(cfg)
    if a.layers:
        out_cfg["num_hidden_layers_converted"] = nL
    meta = {
        "model": "muse_glimmer",
        "config": out_cfg,
        "tp": {"size": tp, "rank": rk},
        "tensors": W.index,
    }
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done: {a.out}/weights.vbin ({W.off / 1e9:.2f} GB, {len(W.index)} tensors, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
