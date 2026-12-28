#!/usr/bin/env python3
"""Exact NumPy reference implementation for Mistral Large 5 / NemoChonk (Nano-95B & Flash-422B).

Runs directly on the official HF checkpoint (params.json + consolidated*.safetensors)
to generate exact reference hidden states, top-5 logits, and MTP predictions for verifying
the C++/CUDA Slipstream engine to machine precision.

Usage:
    python3 engine/ref/nemochonk_ref.py <hf_dir> --tokens 1,3,1000,4 [--blocks N] [--mtp]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from convert_nemochonk import mxfp8_from_qscale, parse_pattern  # noqa: E402
from formats import E2M1, bf16_to_f32, dequant_mxfp8  # noqa: E402
from st import Checkpoint  # noqa: E402


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rms_norm(x, w, eps):
    x32 = x.astype(np.float32)
    var = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 / np.sqrt(var + eps)) * w.astype(np.float32)


def layer_norm(x, w, b, eps):
    x32 = x.astype(np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.mean((x32 - mean) ** 2, axis=-1, keepdims=True)
    return ((x32 - mean) / np.sqrt(var + eps)) * w.astype(np.float32) + b.astype(np.float32)


def clamped_relu2(x, clamp_scale=16.0):
    c = clamp_scale * np.tanh(x.astype(np.float32) / clamp_scale)
    r = np.maximum(0.0, c)
    return r * r


def dequant_mx4(packed_u8, scales_u8):
    n, kh = packed_u8.shape
    lo = E2M1[packed_u8 & 0xF]
    hi = E2M1[packed_u8 >> 4]
    w = np.empty((n, kh * 2), dtype=np.float32)
    w[:, 0::2] = lo
    w[:, 1::2] = hi
    s = np.exp2(scales_u8.astype(np.float32) - 127.0)
    return w * np.repeat(s, 32, axis=1)


def wide_read(streams, read_logit, w_norm, eps):
    """streams: [T, S, D], read_logit: [S] -> RMSNorm(sum_s sigmoid(read_logit[s]) * streams[:, s, :])"""
    fac = sigmoid(read_logit.astype(np.float32))  # [S]
    mix = np.tensordot(streams.astype(np.float32), fac, axes=([1], [0]))  # [T, D]
    return rms_norm(mix, w_norm, eps)


def wide_write(streams, update, write_logit, ret_logit, max_forget):
    """streams: [T, S, D], update: [T, D] -> updated streams [T, S, D]"""
    w = 2.0 * sigmoid(write_logit.astype(np.float32))[None, :, None]
    ret = (1.0 - max_forget * sigmoid(-ret_logit.astype(np.float32)))[None, :, None]
    return streams.astype(np.float32) * ret + update.astype(np.float32)[:, None, :] * w


def run_gdp(x, ck, A, cfg, norm_eps):
    """Exact Gated DeltaProduct (num_householder=3, causal conv1d k=4 + silu, norm_before_gate=False)."""
    T, D = x.shape
    H = int(cfg["n_v_heads"])
    DK = int(cfg["qk_head_dim"])
    DV = int(cfg["v_head_dim"])
    K_conv = int(cfg["conv_kernel_size"])
    N_hh = int(cfg["num_householder"])
    lb = cfg["decay"].get("lower_bound", None)

    def get_f32(name):
        t = ck.get(name)
        return bf16_to_f32(t) if ck.index[name][3] == "BF16" else t.astype(np.float32)

    q = x @ get_f32(A + "wq.weight").T
    k = x @ get_f32(A + "wk.weight").T
    v = x @ get_f32(A + "wv.weight").T
    gate = x @ get_f32(A + "wo_gate.weight").T
    decay_raw = x @ get_f32(A + "w_decay.weight").T
    beta_raw = x @ get_f32(A + "w_beta.weight").T

    # Causal depthwise conv1d + silu on q, k, v
    def conv1d_silu(arr, w_name):
        w = get_f32(w_name).reshape(-1, K_conv)  # [C, 4]
        C = arr.shape[1]
        pad = np.zeros((K_conv - 1, C), dtype=np.float32)
        padded = np.concatenate([pad, arr], axis=0)
        out = np.zeros_like(arr, dtype=np.float32)
        for j in range(K_conv):
            out += padded[j:j + T] * w[:, j][None, :]
        return silu(out)

    q = conv1d_silu(q, A + "q_conv1d.weight").reshape(T, H, DK)
    k = conv1d_silu(k, A + "k_conv1d.weight").reshape(T, H, N_hh, DK)
    v = conv1d_silu(v, A + "v_conv1d.weight").reshape(T, H, N_hh, DV)

    # L2 normalize q and k along head_dim (eps=1e-6 as FLA)
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)

    a_log = get_f32(A + "decay.A_log")
    dt_bias = get_f32(A + "decay.dt_bias")
    g = -np.exp(a_log)[None, :] * softplus(decay_raw + dt_bias[None, :])
    if lb is not None:
        g = np.maximum(g, float(lb))
    beta = sigmoid(beta_raw).reshape(T, H, N_hh)

    # Recurrent GDP state S: [H, DK, DV]
    S = np.zeros((H, DK, DV), dtype=np.float32)
    out = np.zeros((T, H, DV), dtype=np.float32)
    q_scale = DK ** -0.5
    for t in range(T):
        dec = np.exp(g[t])[:, None, None]  # [H, 1, 1]
        S *= dec
        for hh in range(N_hh):
            kt = k[t, :, hh, :]  # [H, DK]
            vt = v[t, :, hh, :]  # [H, DV]
            bt = beta[t, :, hh][:, None]  # [H, 1]
            mem = np.einsum("hkv,hk->hv", S, kt)
            delta = (vt - mem) * bt
            S += np.einsum("hk,hv->hkv", kt, delta)
        out[t] = np.einsum("hkv,hk->hv", S, q[t] * q_scale)

    # RMSNormGated(norm_before_gate=False, activation="silu", group_size=64)
    gate_h = gate.reshape(T, H, DV)
    o_norm_w = get_f32(A + "o_norm.weight").reshape(H, DV)
    gated = out * silu(gate_h)
    var = np.mean(gated * gated, axis=-1, keepdims=True)
    normed = (gated / np.sqrt(var + norm_eps)) * o_norm_w[None, :, :]
    normed = normed.reshape(T, H * DV)
    return normed @ get_f32(A + "wo.weight").T


def load_linear_f32(ck, prefix):
    w_u16 = ck.get(prefix + ".weight")
    qs_name = prefix + ".qscale_weight"
    if qs_name in ck:
        c, s = mxfp8_from_qscale(w_u16, ck.get(qs_name))
        return dequant_mxfp8(c, s)
    return bf16_to_f32(w_u16)


def run_dsa(x, ck, A, H_dsa, HD_dsa, dsa_cfg):
    """Exact DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256)."""
    T, D = x.shape
    wq = load_linear_f32(ck, A + "wq")
    wk = load_linear_f32(ck, A + "wk")
    wv = load_linear_f32(ck, A + "wv")
    wo = load_linear_f32(ck, A + "wo")

    q = (x @ wq.T).reshape(T, H_dsa, HD_dsa)
    k = (x @ wk.T).reshape(T, HD_dsa)
    v = (x @ wv.T).reshape(T, HD_dsa)

    # Indexer (only matters when T > topk; compute exact topk anyway for verification)
    I = A + "indexer."
    idx_heads = int(dsa_cfg["n_heads"])
    idx_hd = int(dsa_cfg["head_dim"])
    idx_eps = float(dsa_cfg["norm_eps"])
    topk = int(dsa_cfg["topk"])

    def get_f32(name):
        t = ck.get(name)
        return bf16_to_f32(t) if ck.index[name][3] == "BF16" else t.astype(np.float32)

    q_in = layer_norm(x, get_f32(I + "q_input_norm.weight"), get_f32(I + "q_input_norm.bias"), idx_eps)
    iq = (q_in @ load_linear_f32(ck, I + "wq_b").T).reshape(T, idx_heads, idx_hd)
    ik = layer_norm(x @ get_f32(I + "wk.weight").T, get_f32(I + "k_norm.weight"), get_f32(I + "k_norm.bias"), idx_eps)
    iw = (x @ get_f32(I + "weights_proj.weight").T) * (idx_hd ** -0.5 * idx_heads ** -0.5)  # [T, idx_heads]

    # Causal attention over selected topk
    scale = HD_dsa ** -0.5
    out = np.zeros((T, H_dsa, HD_dsa), dtype=np.float32)
    for t in range(T):
        if t + 1 <= topk:
            sel = np.arange(t + 1)
        else:
            # Indexer scores: sum_h iw[t, h] * relu(iq[t, h] . ik[:t+1])
            dots = np.maximum(0.0, iq[t] @ ik[:t + 1].T)  # [idx_heads, t+1]
            isc = iw[t] @ dots  # [t+1]
            sel = np.argpartition(-isc, topk)[:topk]
        scores = (q[t] @ k[sel].T) * scale  # [H_dsa, len(sel)]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out[t] = probs @ v[sel]
    return out.reshape(T, H_dsa * HD_dsa) @ wo.T


def run_moe(ffn_x, sc_x, ck, fp, moe_cfg, norm_eps, clamp_scale):
    """Exact Shortcut Latent MoE + Shared Expert."""
    T, D = ffn_x.shape
    TOPK = int(moe_cfg["num_experts_per_tok"])
    routed_scale = float(moe_cfg["routed_scale"])
    bias_space = moe_cfg["router_bias_space"]

    def get_f32(name):
        t = ck.get(name)
        return bf16_to_f32(t) if ck.index[name][3] == "BF16" else t.astype(np.float32)

    # Router
    logits = sc_x @ get_f32(fp + "gate.weight").T  # [T, 512]
    bias = get_f32(fp + "router_biases")
    scores = sigmoid(logits)
    keys = (logits + bias[None, :]) if bias_space == "logit" else (scores + bias[None, :])
    topk_ids = np.argsort(-keys, axis=-1, kind="stable")[:, :TOPK]
    topk_w = np.take_along_axis(scores, topk_ids, axis=-1)
    topk_w = topk_w / np.sum(topk_w, axis=-1, keepdims=True) * routed_scale

    # Latent down -> routed experts -> norm -> up
    z = sc_x @ get_f32(fp + "routed_expert_down_proj.weight").T  # [T, LAT]
    routed = np.zeros_like(z, dtype=np.float32)
    unique_e = sorted(set(topk_ids.reshape(-1).tolist()))
    for e in unique_e:
        w1 = dequant_mx4(ck.get(f"{fp}experts.{e}.w1.weight"), ck.get(f"{fp}experts.{e}.w1.weight_scale"))
        w2 = dequant_mx4(ck.get(f"{fp}experts.{e}.w2.weight"), ck.get(f"{fp}experts.{e}.w2.weight_scale"))
        for t in range(T):
            for k in range(TOPK):
                if topk_ids[t, k] == e:
                    h = clamped_relu2(z[t] @ w1.T, clamp_scale)
                    routed[t] += topk_w[t, k] * (h @ w2.T)
    routed = rms_norm(routed, get_f32(fp + "routed_expert_norm.weight"), norm_eps)
    routed_out = routed @ get_f32(fp + "routed_expert_up_proj.weight").T

    # Shared expert
    sw1 = load_linear_f32(ck, fp + "shared_experts.w1")
    sw2 = load_linear_f32(ck, fp + "shared_experts.w2")
    shared_out = clamped_relu2(ffn_x @ sw1.T, clamp_scale) @ sw2.T
    return routed_out + shared_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("--tokens", default="1,3,1000,4", help="Comma-separated token IDs")
    ap.add_argument("--blocks", type=int, default=None)
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()

    toks = [int(x) for x in a.tokens.split(",") if x.strip()]
    params = json.load(open(os.path.join(a.snapshot, "params.json")))
    blocks = parse_pattern(params["hybrid_layer_pattern"])
    n_blocks = a.blocks or len(blocks)
    ck = Checkpoint(a.snapshot)

    def get_f32(name):
        t = ck.get(name)
        return bf16_to_f32(t) if ck.index[name][3] == "BF16" else t.astype(np.float32)

    emb_key = "tok_embeddings.weight" if "tok_embeddings.weight" in ck else "mm_embeddings.tok_embeddings.weight"
    x0 = bf16_to_f32(ck.rows(emb_key, toks))  # [T, D]
    num_streams = int(params["residual"]["wide_residual"]["num_residuals"])
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    norm_eps = float(params["norm_eps"])
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    H_dsa, HD_dsa = int(params["n_heads"]), int(params["head_dim"])

    streams = np.repeat(x0[:, None, :], num_streams, axis=1)  # [T, 3, D]
    print(f"tokens={toks}, n_blocks={n_blocks}, embed norm={np.linalg.norm(x0[-1]):.4f}", flush=True)

    for b_idx in range(n_blocks):
        blk = blocks[b_idx]
        mp = f"layers.{blk['mixer_sub']}."
        fp = f"layers.{blk['mixer_sub']}." if blk["ffn"] == "moe" else (f"layers.{blk['ffn_sub']}." if blk["ffn_sub"] is not None else None)

        # Shortcut MoE read BEFORE attention write
        sc_x = None
        if blk["ffn"] == "moe":
            sc_x = wide_read(streams, get_f32(fp + "shortcut_moe_reader.read_logit"),
                             get_f32(fp + "shortcut_moe_pre_norm.weight"), norm_eps)

        # Mixer read + forward + write
        attn_in = wide_read(streams, get_f32(mp + "attention_connection.reader.read_logit"),
                            get_f32(mp + "attention_norm.weight"), norm_eps)
        if blk["mixer"] == "gdp":
            attn_out = run_gdp(attn_in, ck, mp + "attention.", params["gdp"], norm_eps)
        else:
            attn_out = run_dsa(attn_in, ck, mp + "attention.", H_dsa, HD_dsa, params["dsa"])
        streams = wide_write(streams, attn_out,
                             get_f32(mp + "attention_connection.writer.write_logit"),
                             get_f32(mp + "attention_connection.writer.discount.retention_logit"),
                             max_forget)

        # FFN / MoE read + forward + write
        if blk["ffn"] != "none":
            ffn_in = wide_read(streams, get_f32(fp + "ffn_connection.reader.read_logit"),
                               get_f32(fp + "ffn_norm.weight"), norm_eps)
            if blk["ffn"] == "dense":
                pfx = fp + "ffn.ffn." if (fp + "ffn.ffn.w1.weight") in ck else fp + "feed_forward."
                w1 = load_linear_f32(ck, pfx + "w1")
                w2 = load_linear_f32(ck, pfx + "w2")
                ffn_out = clamped_relu2(ffn_in @ w1.T, clamp_scale) @ w2.T
            else:
                ffn_out = run_moe(ffn_in, sc_x, ck, fp, params["moe"], norm_eps, clamp_scale)
            streams = wide_write(streams, ffn_out,
                                 get_f32(fp + "ffn_connection.writer.write_logit"),
                                 get_f32(fp + "ffn_connection.writer.discount.retention_logit"),
                                 max_forget)

        if a.trace or b_idx in (0, 1, 2, 3, 4, n_blocks - 1):
            print(f"  block {b_idx:2d} ({blk['mixer']}+{blk['ffn']}): "
                  f"s0_norm={np.linalg.norm(streams[-1, 0]):.4f} s1_norm={np.linalg.norm(streams[-1, 1]):.4f} "
                  f"s2_norm={np.linalg.norm(streams[-1, 2]):.4f}", flush=True)

    # Final readout + norm + lm_head (last token)
    h_final = wide_read(streams[-1:], get_f32("wide_residual_readout.read_logit"),
                        get_f32("norm.weight"), norm_eps)[0]
    print(f"final hidden norm={np.linalg.norm(h_final):.4f} head[:6]={h_final[:6].round(4)}", flush=True)
    # Chunked output matmul to keep memory small
    V = int(params["vocab_size"])
    logits = np.empty(V, dtype=np.float32)
    f_path, off, _, _, _ = ck.index["output.weight"]
    row_bytes = int(params["dim"]) * 2
    with open(f_path, "rb") as fh:
        fh.seek(off)
        chunk = 16384
        for v0 in range(0, V, chunk):
            vc = min(chunk, V - v0)
            w_u16 = np.frombuffer(fh.read(vc * row_bytes), dtype=np.uint16).reshape(vc, int(params["dim"]))
            logits[v0:v0 + vc] = bf16_to_f32(w_u16) @ h_final
    top5 = np.argsort(-logits)[:10]
    print("top-10:", " ".join(f"{int(i)}:{logits[i]:.4f}" for i in top5), flush=True)


if __name__ == "__main__":
    main()
