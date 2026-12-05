"""Convert thinkingmachines/Inkling-2-Mini (model_type `inkling2_loop`) into a Slipstream VBin container.

Lossless repack of the official checkpoint:
  - NVFP4 experts (layers 0..19): exact repack into native Blackwell mma.m16n8k64 A-fragment tiles (`pack_native`),
    with w13 deinterleaved from checkpoint [g0, u0, g1, u1, ...] into Slipstream's [gate 8i..+7, up 8i..+7] per m16 tile.
  - MXFP8 experts (layers 20..23): exact repack into native Blackwell mma.m16n8k32 A-fragment tiles (`mx8_tiles`),
    with the same w13 gate/up m16-tile interleaving.
  - Dense projections (attention, unembed, loop controller down): kept in native BF16 (packed to lossless scaled f16
    MMA fragments on GPU at model load time).
  - Small / precision-sensitive tensors (norms, attn_res queries, message queries, sconv weights, L2 clip scales,
    relative position proj, sink proj, router weights/bias, loop controller forget/gain): FP32.
  - All sconv weights (both static Conv1d and dynamic static_w) are stored in uniform backward-lag order [C, 4]
    where tap 0 = current token (lag 0), tap 1 = t-1, tap 2 = t-2, tap 3 = t-3.

Usage:
  python convert_inkling2.py <hf_snapshot_dir> <out_dir> [--layers N]
"""
import argparse
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from formats import bf16_to_f32  # noqa: E402
from vpack import interleave_gate_up, nibbles_from_packed, pack_native  # noqa: E402
from convert_glm5 import mx8_tiles  # noqa: E402

_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "F8_E4M3": np.uint8,
    "F8_E8M0": np.uint8,
    "U8": np.uint8,
    "I8": np.int8,
    "I32": np.int32,
    "U32": np.uint32,
    "I64": np.int64,
    "U16": np.uint16,
    "I16": np.int16,
}


class SafetensorsReader:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        self.index = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            self.index[k] = (8 + n + b, e - b, v["dtype"], tuple(v["shape"]))

    def __contains__(self, k: str) -> bool:
        return k in self.index

    def get(self, k: str) -> np.ndarray:
        off, nbytes, dt, shape = self.index[k]
        with open(self.path, "rb") as f:
            f.seek(off)
            buf = f.read(nbytes)
        return np.frombuffer(buf, dtype=_NP[dt]).reshape(shape)

    def f32(self, k: str) -> np.ndarray:
        arr = self.get(k)
        dt = self.index[k][2]
        if dt == "BF16":
            return bf16_to_f32(arr)
        if dt in ("F32", "F16"):
            return arr.astype(np.float32)
        raise ValueError(f"{k}: unexpected dtype {dt} for f32")

    def bf16(self, k: str) -> np.ndarray:
        arr = self.get(k)
        dt = self.index[k][2]
        if dt == "BF16":
            return np.ascontiguousarray(arr)
        if dt == "F32":
            # round to nearest even bf16
            u = arr.astype(np.float32).view(np.uint32)
            rounding = ((u >> 16) & 1) + 0x7FFF
            return np.ascontiguousarray(((u + rounding) >> 16).astype(np.uint16))
        raise ValueError(f"{k}: unexpected dtype {dt} for bf16")


class Writer:
    def __init__(self, out: str):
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

    def raw(self, name: str, arr: np.ndarray, kind: str):
        arr = np.ascontiguousarray(arr)
        self.index[name] = {
            "kind": kind,
            "shape": list(arr.shape),
            "off": self.blob(arr.tobytes()),
            "bytes": int(arr.nbytes),
        }

    def close(self):
        self.f.close()


def _repack_nvfp4_expert_w13(packed_e: np.ndarray, scale_e: np.ndarray):
    # packed_e: uint8 [2*I, D/2], scale_e: uint8 [2*I, D/16]
    # Checkpoint stores w13 row-interleaved [g0, u0, g1, u1, ...] (see transformers Interleave(dim=1))
    codes = nibbles_from_packed(packed_e)  # [2*I, D]
    gate_c, up_c = codes[0::2], codes[1::2]
    gate_s, up_s = scale_e[0::2], scale_e[1::2]
    ic = interleave_gate_up(gate_c, up_c)
    isc = interleave_gate_up(gate_s, up_s)
    return pack_native(ic, isc)


def _repack_nvfp4_expert_w2(packed_e: np.ndarray, scale_e: np.ndarray):
    codes = nibbles_from_packed(packed_e)  # [D, I]
    return pack_native(codes, scale_e)


def _repack_mx8_expert_w13(w_e: np.ndarray, s_e: np.ndarray):
    gate_w, up_w = w_e[0::2], w_e[1::2]
    gate_s, up_s = s_e[0::2], s_e[1::2]
    iw = interleave_gate_up(gate_w, up_w)
    isc = interleave_gate_up(gate_s, up_s)
    return mx8_tiles(iw, isc)


def _repack_mx8_expert_w2(w_e: np.ndarray, s_e: np.ndarray):
    return mx8_tiles(w_e, s_e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", help="HF snapshot directory for thinkingmachines/Inkling-2-Mini")
    ap.add_argument("out", help="Output VBin directory")
    ap.add_argument("--layers", type=int, default=None, help="Convert only first N physical layers (debug)")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    full_cfg = json.load(open(os.path.join(args.snapshot, "config.json")))
    cfg = dict(full_cfg["text_config"])
    assert full_cfg["model_type"] == "inkling2_loop", full_cfg["model_type"]

    st_path = os.path.join(args.snapshot, "model-00001-of-00001.safetensors")
    ck = SafetensorsReader(st_path)

    D = cfg["hidden_size"]
    nL = args.layers or cfg["num_hidden_layers"]
    nH = cfg["num_attention_heads"]
    nKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]
    d_rel = cfg["d_rel"]
    rel_ext = cfg["rel_extent"]
    nE = cfg["n_routed_experts"]
    I = cfg["intermediate_size"]
    Kconv = cfg["sconv_kernel_size"]
    local_set = set(cfg["local_layer_ids"])
    lc = cfg["loop_config"]
    core_start, core_end = lc["core_start"], lc["core_end"]
    unpadded_vocab = cfg["unpadded_vocab_size"]
    padded_vocab = (unpadded_vocab + 63) // 64 * 64

    W = Writer(args.out)
    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=args.threads)

    # Top-level tensors
    W.raw("embed.weight", ck.bf16("model.llm.embed.weight"), "bf16")
    W.raw("embed_norm.weight", ck.f32("model.llm.embed_norm.weight"), "f32")
    W.raw("norm.weight", ck.f32("model.llm.norm.weight"), "f32")
    W.raw("attn_res.output_query", ck.f32("model.llm.attn_res.output_query").reshape(D), "f32")

    unembed = ck.bf16("model.llm.unembed.weight")[:unpadded_vocab]
    if padded_vocab > unpadded_vocab:
        pad = np.zeros((padded_vocab - unpadded_vocab, D), dtype=np.uint16)
        unembed = np.concatenate([unembed, pad], axis=0)
    W.raw("unembed.weight", unembed, "bf16")

    # Cross-pass message queries: merge [q, mlp] and [k, v] -> [n_loop, 4, D] in [q, k, v, mlp] order
    n_loop = core_end - core_start
    q_mlp = ck.f32("model.llm.middle_cycle_cross_pass_queries").reshape(n_loop, 2, D)
    kv_q = ck.f32("model.llm.middle_cycle_cross_pass_kv_queries").reshape(n_loop, 2, D)
    msg_q = np.concatenate([q_mlp[:, 0:1, :], kv_q, q_mlp[:, 1:2, :]], axis=1)
    assert msg_q.shape == (n_loop, 4, D), msg_q.shape
    W.raw("msg_queries", msg_q, "f32")
    print(f"top-level tensors: {time.time() - t0:.1f}s ({W.off / 1e9:.2f} GB)", flush=True)

    for l in range(nL):
        src = f"model.llm.layers.{l}."
        dst = f"L.{l}."
        is_swa = l in local_set
        is_loop = core_start <= l < core_end

        # Attention residual queries (attn_queries.{l-1} -> layer l for l > 0!)
        if l > 0:
            aq = ck.f32(f"model.llm.attn_res.attn_queries.{l - 1}")
            expected_aq = (D,) if is_swa else (3, D)
            if aq.shape == (1, D) and is_swa:
                aq = aq.reshape(D)
            assert aq.shape == expected_aq, (l, aq.shape, expected_aq)
            W.raw(dst + "attn_query", aq, "f32")
        mq = ck.f32(f"model.llm.attn_res.mlp_queries.{l}").reshape(D)
        W.raw(dst + "mlp_query", mq, "f32")

        # Layer norms
        if is_swa:
            W.raw(dst + "attn_norm", ck.f32(src + "attn_norm.weight"), "f32")
        else:
            W.raw(dst + "q_input_norm", ck.f32(src + "q_input_norm.weight"), "f32")
            W.raw(dst + "k_input_norm", ck.f32(src + "k_input_norm.weight"), "f32")
            W.raw(dst + "v_input_norm", ck.f32(src + "v_input_norm.weight"), "f32")
        W.raw(dst + "mlp_norm", ck.f32(src + "mlp_norm.weight"), "f32")

        # Dense attention projections (BF16; fused [wq_du | gate_attn | wr_du])
        wq = ck.bf16(src + "attn.wq_du.weight")
        wg = ck.bf16(src + "attn.gate_attn.weight")
        wr = ck.bf16(src + "attn.wr_du.weight")
        assert wq.shape == (nH * HD, D) and wg.shape == (nH * HD, D) and wr.shape == (nH * d_rel, D)
        W.raw(dst + "qgr.weight", np.concatenate([wq, wg, wr], axis=0), "bf16")
        W.raw(dst + "wk.weight", ck.bf16(src + "attn.wk_dv.weight"), "bf16")
        W.raw(dst + "wv.weight", ck.bf16(src + "attn.wv_dv.weight"), "bf16")
        W.raw(dst + "wo.weight", ck.bf16(src + "attn.wo_ud.weight"), "bf16")

        # Small FP32 attention params
        q_sc = ck.f32(src + "attn.q_l2_clip.scale").reshape(nH, HD)
        r_sc = ck.f32(src + "attn.rel_l2_clip.scale").reshape(nH, d_rel)
        r_proj = ck.f32(src + "attn.rel_logits_proj.proj")
        assert r_proj.shape == (d_rel, rel_ext), (l, r_proj.shape)
        sink_w = ck.f32(src + "attn.attn_sink_proj.weight")
        assert sink_w.shape == (nH, D), (l, sink_w.shape)
        W.raw(dst + "q_l2_scale", q_sc, "f32")
        W.raw(dst + "rel_l2_scale", r_sc, "f32")
        W.raw(dst + "rel_proj", r_proj, "f32")
        W.raw(dst + "sink_proj", sink_w, "f32")

        # Convolutions: ALL stored in lag order [C, 4] (tap 0 = current, tap 3 = t-3)
        a_conv = ck.f32(src + "attn_sconv.weight").reshape(D, Kconv)[:, ::-1]
        m_conv = ck.f32(src + "mlp_sconv.weight").reshape(D, Kconv)[:, ::-1]
        W.raw(dst + "attn_sconv", a_conv, "f32")
        W.raw(dst + "mlp_sconv", m_conv, "f32")
        if is_swa:
            kc = ck.f32(src + "attn.k_sconv.weight").reshape(nKV * HD, Kconv)[:, ::-1]
            vc = ck.f32(src + "attn.v_sconv.weight").reshape(nKV * HD, Kconv)[:, ::-1]
            W.raw(dst + "k_sconv", kc, "f32")
            W.raw(dst + "v_sconv", vc, "f32")
        else:
            # Dynamic short conv: static_w is already [Kconv, nKV*HD] in lag order (0 = current)
            ks = ck.f32(src + "attn.k_sconv.static_w")
            vs = ck.f32(src + "attn.v_sconv.static_w")
            assert ks.shape == (Kconv, nKV * HD) and vs.shape == (Kconv, nKV * HD), (ks.shape, vs.shape)
            kp = ck.f32(src + "attn.k_sconv.weight_proj")
            vp = ck.f32(src + "attn.v_sconv.weight_proj")
            assert kp.shape == (nKV * Kconv, D) and vp.shape == (nKV * Kconv, D), (kp.shape, vp.shape)
            W.raw(dst + "k_sconv_static", ks.T, "f32")
            W.raw(dst + "k_sconv_proj", kp, "f32")
            W.raw(dst + "v_sconv_static", vs.T, "f32")
            W.raw(dst + "v_sconv_proj", vp, "f32")

        # Loop controllers (layers 6..17)
        if is_loop:
            for c in ("attn", "k", "v", "mlp"):
                cp = src + f"controllers.{c}."
                W.raw(dst + f"ctrl.{c}.down", ck.bf16(cp + "down_weight"), "bf16")
                W.raw(dst + f"ctrl.{c}.forget", ck.f32(cp + "forget_weight"), "f32")
                W.raw(dst + f"ctrl.{c}.gain", ck.f32(cp + "gain_weight"), "f32")

        # MoE router (FP32)
        W.raw(dst + "router.weight", ck.f32(src + "mlp.gate.weight"), "f32")
        W.raw(dst + "router.bias", ck.f32(src + "mlp.gate.bias"), "f32")

        # MoE experts: NVFP4 (if amax present) or MXFP8
        if src + "mlp.experts.w13_weight_amax" in ck:
            w13 = ck.get(src + "mlp.experts.w13_weight")  # uint8 [E, 2*I, D/2]
            s13 = ck.get(src + "mlp.experts.w13_weight_scale")  # uint8 (e4m3) [E, 2*I, D/16]
            amax13 = ck.f32(src + "mlp.experts.w13_weight_amax").reshape(-1)
            den13 = ck.f32(src + "mlp.experts.w13_weight_outer_scale_denominator").reshape(-1)
            s2_13 = (amax13 / den13).astype(np.float32)
            if s2_13.size == 1:
                s2_13 = np.full(nE, s2_13[0], dtype=np.float32)

            res13 = list(pool.map(lambda e: _repack_nvfp4_expert_w13(w13[e], s13[e]), range(nE)))
            W.raw(dst + "exp.w13.w", np.stack([r[0] for r in res13], axis=0), "u8")
            W.raw(dst + "exp.w13.s", np.stack([r[1] for r in res13], axis=0), "u8")
            W.raw(dst + "exp.w13.s2", s2_13, "f32")

            w2 = ck.get(src + "mlp.experts.w2_weight")  # uint8 [E, D, I/2]
            s2 = ck.get(src + "mlp.experts.w2_weight_scale")  # uint8 (e4m3) [E, D, I/16]
            amax2 = ck.f32(src + "mlp.experts.w2_weight_amax").reshape(-1)
            den2 = ck.f32(src + "mlp.experts.w2_weight_outer_scale_denominator").reshape(-1)
            s2_2 = (amax2 / den2).astype(np.float32)
            if s2_2.size == 1:
                s2_2 = np.full(nE, s2_2[0], dtype=np.float32)

            res2 = list(pool.map(lambda e: _repack_nvfp4_expert_w2(w2[e], s2[e]), range(nE)))
            W.raw(dst + "exp.w2.w", np.stack([r[0] for r in res2], axis=0), "u8")
            W.raw(dst + "exp.w2.s", np.stack([r[1] for r in res2], axis=0), "u8")
            W.raw(dst + "exp.w2.s2", s2_2, "f32")
            efmt = "nvfp4"
        else:
            w13 = ck.get(src + "mlp.experts.w13_weight")  # uint8 (e4m3) [E, 2*I, D]
            s13 = ck.get(src + "mlp.experts.w13_weight_scale")  # uint8 (ue8m0) [E, 2*I, D/32]
            res13 = list(pool.map(lambda e: _repack_mx8_expert_w13(w13[e], s13[e]), range(nE)))
            W.raw(dst + "exp8.w13.w", np.stack([r[0] for r in res13], axis=0), "u8")
            W.raw(dst + "exp8.w13.s", np.stack([r[1] for r in res13], axis=0), "u8")

            w2 = ck.get(src + "mlp.experts.w2_weight")  # uint8 (e4m3) [E, D, I]
            s2 = ck.get(src + "mlp.experts.w2_weight_scale")  # uint8 (ue8m0) [E, D, I/32]
            res2 = list(pool.map(lambda e: _repack_mx8_expert_w2(w2[e], s2[e]), range(nE)))
            W.raw(dst + "exp8.w2.w", np.stack([r[0] for r in res2], axis=0), "u8")
            W.raw(dst + "exp8.w2.s", np.stack([r[1] for r in res2], axis=0), "u8")
            efmt = "mxfp8"

        print(f"layer {l:2d} ({'SWA ' if is_swa else 'FULL'}, {efmt:5s}): {time.time() - t0:5.1f}s, {W.off / 1e9:5.2f} GB", flush=True)

    # Optional MTP 8-token block drafter (mtp.safetensors, 3 dense layers + Markov RNN head)
    mtp_path = os.path.join(args.snapshot, "mtp.safetensors")
    has_mtp = os.path.isfile(mtp_path) and args.layers is None
    if has_mtp:
        mck = SafetensorsReader(mtp_path)
        mtp_cfg = full_cfg.get("mtp_config", {})
        mL = mtp_cfg.get("num_hidden_layers", 3)
        fw = mck.f32("fuse_weight")  # [4, 4]: rows 0..2 for MTP layers, row 3 for markov_head
        fw_shift = fw - fw.max(axis=-1, keepdims=True)
        alpha = np.exp(fw_shift)
        alpha = (alpha / alpha.sum(axis=-1, keepdims=True)).astype(np.float32)
        W.raw("mtp.fuse_alpha", alpha, "f32")
        W.raw("mtp.mask_embed", mck.f32("mask_embed").reshape(D), "f32")
        W.raw("mtp.norm", mck.f32("norm.weight").reshape(D), "f32")
        W.raw("mtp.markov.dflare_norm", mck.f32("markov_head.dflare_norm.weight").reshape(D), "f32")
        W.raw("mtp.markov.w1", mck.bf16("markov_head.markov_w1.weight")[:unpadded_vocab], "bf16")
        W.raw("mtp.markov.rnn_proj.w", mck.bf16("markov_head.rnn_proj.weight"), "bf16")
        W.raw("mtp.markov.rnn_proj.b", mck.f32("markov_head.rnn_proj.bias"), "f32")
        # Fold markov_w2 = unembed @ hidden_out.weight ([PADDED_VOCAB, 256]) and bias = unembed @ hidden_out.bias
        ho_w = mck.f32("markov_head.hidden_out.weight")  # [2304, 256]
        ho_b = mck.f32("markov_head.hidden_out.bias")    # [2304]
        w2_bf16 = np.empty((padded_vocab, ho_w.shape[1]), dtype=np.uint16)
        w2_bias = np.empty((padded_vocab,), dtype=np.float32)
        for r0 in range(0, padded_vocab, 16384):
            r1 = min(r0 + 16384, padded_vocab)
            uh = bf16_to_f32(unembed[r0:r1])
            mw = (uh @ ho_w).astype(np.float32)
            u32 = mw.view(np.uint32)
            w2_bf16[r0:r1] = ((u32 + (((u32 >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16)
            w2_bias[r0:r1] = (uh @ ho_b).astype(np.float32)
        W.raw("mtp.markov.w2.w", w2_bf16, "bf16")
        W.raw("mtp.markov.w2.b", w2_bias, "f32")
        for ml in range(mL):
            ms = f"layers.{ml}."
            md = f"mtp.L.{ml}."
            W.raw(md + "dflare_norm", mck.f32(ms + "dflare_norm.weight"), "f32")
            W.raw(md + "in_norm", mck.f32(ms + "input_layernorm.weight"), "f32")
            W.raw(md + "post_norm", mck.f32(ms + "post_attention_layernorm.weight"), "f32")
            W.raw(md + "q_norm", mck.f32(ms + "self_attn.q_norm.weight"), "f32")
            W.raw(md + "k_norm", mck.f32(ms + "self_attn.k_norm.weight"), "f32")
            W.raw(md + "k_norm_ctx", mck.f32(ms + "self_attn.k_norm_ctx.weight"), "f32")
            mq = mck.bf16(ms + "self_attn.q_proj.weight")
            mk = mck.bf16(ms + "self_attn.k_proj.weight")
            mv = mck.bf16(ms + "self_attn.v_proj.weight")
            W.raw(md + "qkv.weight", np.concatenate([mq, mk, mv], axis=0), "bf16")
            mkc = mck.bf16(ms + "self_attn.k_proj_ctx.weight")
            mvc = mck.bf16(ms + "self_attn.v_proj_ctx.weight")
            W.raw(md + "kv_ctx.weight", np.concatenate([mkc, mvc], axis=0), "bf16")
            W.raw(md + "o.weight", mck.bf16(ms + "self_attn.o_proj.weight"), "bf16")
            mg = mck.bf16(ms + "mlp.gate_proj.weight")
            mu = mck.bf16(ms + "mlp.up_proj.weight")
            W.raw(md + "gate_up.weight", np.concatenate([mg, mu], axis=0), "bf16")
            W.raw(md + "down.weight", mck.bf16(ms + "mlp.down_proj.weight"), "bf16")
        print(f"mtp ({mL} layers + markov rnn_hidden): {time.time() - t0:5.1f}s, {W.off / 1e9:5.2f} GB", flush=True)

    W.close()
    pool.shutdown()

    cfg["num_hidden_layers_converted"] = nL
    cfg["padded_vocab_size"] = padded_vocab
    index_obj = {
        "model": "inkling2_loop",
        "config": cfg,
        "mtp_config": full_cfg.get("mtp_config", {}),
        "has_mtp": has_mtp,
        "quant": "native-nvfp4-mxfp8-bf16",
        "tp": {"size": 1, "rank": 0},
        "tensors": W.index,
    }
    with open(os.path.join(args.out, "index.json"), "w") as f:
        json.dump(index_obj, f, indent=2)
    print(f"DONE: {len(W.index)} tensors, {W.off / 1e9:.2f} GB in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
