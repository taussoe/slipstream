#!/usr/bin/env python3
"""Convert Mistral Large 5 / NemoChonk (Nano-95B & Flash-422B) into Slipstream weight files.

Supports both TP1 and TP2 (--tp 1|2 --rank 0|1) for:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview  (40 blocks, dim=3072, 24 GDP heads, 16 DSA heads)
  - mistralai/NemoChonk-Flash-422B-A24B-Preview (52 blocks, dim=5632, 40 GDP heads, 32 DSA heads)

Weight formats:
  - Routed experts (512 per MoE block + MTP): lossless native MXFP4 packed into fragment-native
    16x64 Blackwell tiles (.mx4 codes uint8, .mx4s UE8M0 scales uint8 per 32 k).
  - Dense / DSA / Shared / MTP linears: lossless MXFP8 (using checkpoint qscale_weight when present,
    or per-32 UE8M0 dynamic quantization for Flash-422B BF16 dense layers).
  - GDP linears (wqkv_gate, wo): BF16 by default (matching checkpoint) or MXFP8 with --mxfp8-gdp.
  - Small / sensitive linears (embed, head, gate, down_proj, up_proj, w_decay_beta, idx.wk,
    idx.wproj): BF16 (exact).
  - Also generates HuggingFace-compatible tokenizer.json, tokenizer_config.json, and
    chat_template.jinja from tekken.json so vserve.py / xgrammar / slipstream-server work natively.

Usage:
    python3 convert_nemochonk.py <hf_dir> <out_dir> [--tp 1|2] [--rank 0|1] [--mxfp8-gdp] [--no-mtp]
"""
import argparse
import base64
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
from convert_glm5 import Writer, mx8_quant, mx8_tiles  # noqa: E402
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import f32_to_e4m3, nibbles_from_packed  # noqa: E402


# ---- Pattern parsing (matches vLLM layer_pattern.py) ----
def parse_pattern(pattern: str):
    """Returns list of blocks: dict(mixer='gdp'|'dsa', ffn='none'|'dense'|'moe', mixer_sub=int, ffn_sub=int|None)."""
    blocks = []
    for idx, ch in enumerate(pattern):
        if ch in ("M", "*"):
            blocks.append({
                "mixer": "gdp" if ch == "M" else "dsa",
                "ffn": "none",
                "mixer_sub": idx,
                "ffn_sub": None,
            })
        elif ch in ("-", "E"):
            assert blocks and blocks[-1]["ffn"] == "none", (idx, ch)
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_sub"] = idx
        else:
            raise ValueError(f"Unknown pattern char {ch!r} at {idx}")
    return blocks


# ---- Fragment-native MXFP4 tile packing (16x64 tiles: 512 B codes + 32 B UE8M0 scales) ----
def mx4_tiles(packed_u8: np.ndarray, scales_u8: np.ndarray):
    """Pack checkpoint MXFP4 [N, K/2] uint8 + [N, K/32] UE8M0 uint8 into mma.m16n8k16 fragment tiles.

    Codes tile layout matches vpack.pack_fragment (512 B per 16x64 tile).
    Scales tile layout: [mt, kt, 16, 2] -> 32 B per 16x64 tile (row rr has 2 UE8M0 scales: k0..31, k32..63).
    """
    n, kh = packed_u8.shape
    k = kh * 2
    assert n % 16 == 0 and k % 64 == 0, (n, k)
    assert scales_u8.shape == (n, k // 32), (scales_u8.shape, (n, k // 32))
    codes = nibbles_from_packed(packed_u8)
    mt, kt = n // 16, k // 64
    c = codes.reshape(mt, 2, 8, kt, 4, 2, 4, 2)
    byte = (c[..., 0] | (c[..., 1] << 4)).astype(np.uint8)
    byte = byte.transpose(0, 3, 2, 6, 4, 5, 1)  # [mt, kt, g, t, j, hi8, rhi]
    w = np.ascontiguousarray(byte).reshape(-1)
    s = np.ascontiguousarray(scales_u8.reshape(mt, 16, kt, 2).transpose(0, 2, 1, 3)).reshape(-1)
    return w, s


# ---- Hadamard-64 3.25-bpw Optimal Lloyd-Max Gaussian tile packing (16x64 tiles: 384 B codes + 32 B fp16 scales) ----
_E2M1_F32 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_C8_F32 = np.array([-2.1519927, -1.3439093, -0.7560053, -0.2450942,
                     0.2450942,  0.7560053,  1.3439093,  2.1519927], dtype=np.float32)
_C8_BOUNDS = 0.5 * (_C8_F32[:-1] + _C8_F32[1:])


def _make_h64():
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(6):
        H = np.block([[H, H], [H, -H]])
    return H / np.float32(8.0)


_H64 = _make_h64()


def h3_tiles(packed_mx4_u8: np.ndarray, scales_u8: np.ndarray):
    """Dequant MXFP4 -> Hadamard-64 along K -> 2-pass optimal 3-bit Lloyd-Max + fp16 scale -> 16x64 fragment tiles."""
    n, kh = packed_mx4_u8.shape
    k = kh * 2
    assert n % 16 == 0 and k % 64 == 0, (n, k)
    mt, kt = n // 16, k // 64
    # Dequant MXFP4 -> f32 [n, k]
    w = np.empty((n, k), dtype=np.float32)
    w[:, 0::2] = _E2M1_F32[packed_mx4_u8 & 0xF]
    w[:, 1::2] = _E2M1_F32[packed_mx4_u8 >> 4]
    w *= np.repeat(np.exp2(scales_u8.astype(np.float32) - 127.0), 32, axis=1)

    # Rotate each 64-block by H_64 (symmetric: H_64^T == H_64)
    wr = w.reshape(n, kt, 64) @ _H64
    rms = np.sqrt(np.mean(wr * wr, axis=-1, keepdims=True) + 1e-12)
    idx = np.searchsorted(_C8_BOUNDS, wr / rms).astype(np.uint8)
    q = _C8_F32[idx]
    sc = (np.sum(wr * q, axis=-1) / (np.sum(q * q, axis=-1) + 1e-12)).astype(np.float16)
    sc32 = sc.astype(np.float32)
    idx = np.searchsorted(_C8_BOUNDS, wr / np.maximum(sc32[:, :, None], 1e-12)).astype(np.uint8)
    q = _C8_F32[idx]
    sc = (np.sum(wr * q, axis=-1) / (np.sum(q * q, axis=-1) + 1e-12)).astype(np.float16)

    # Pack codes [n, k] into fragment order [mt, kt, 32(lane), 32(p)] -> 3 uint32 per lane
    c = idx.reshape(mt, 2, 8, kt, 4, 2, 4, 2)
    c = c.transpose(0, 3, 2, 6, 4, 5, 1, 7).reshape(mt, kt, 32, 32).astype(np.uint32)
    w0 = np.zeros((mt, kt, 32), dtype=np.uint32)
    w1 = np.zeros((mt, kt, 32), dtype=np.uint32)
    w2 = np.zeros((mt, kt, 32), dtype=np.uint32)
    for p in range(10):
        w0 |= c[..., p] << (3 * p)
    w0 |= (c[..., 10] & 0x3) << 30
    w1 |= (c[..., 10] >> 2)
    for p in range(11, 21):
        w1 |= c[..., p] << (3 * p - 32)
    w1 |= (c[..., 21] & 0x1) << 31
    w2 |= (c[..., 21] >> 1)
    for p in range(22, 32):
        w2 |= c[..., p] << (3 * p - 64)
    w_packed = np.stack([w0, w1, w2], axis=-1)  # [mt, kt, 32, 3] uint32 -> 384 B/tile
    s_packed = np.ascontiguousarray(sc.reshape(mt, 16, kt).transpose(0, 2, 1))  # [mt, kt, 16] fp16 -> 32 B/tile
    return np.ascontiguousarray(w_packed).view(np.uint8).reshape(-1), s_packed.view(np.uint8).reshape(-1)


def mxfp8_from_qscale(w_bf16_u16: np.ndarray, qscale_f32: np.ndarray):
    """Convert checkpoint BF16 weight + FP32 power-of-two qscale_weight -> (codes uint8 [N,K], scales uint8 [N,K/32])."""
    w = bf16_to_f32(w_bf16_u16)
    sc = qscale_f32.astype(np.float32)
    n, k = w.shape
    m, kn = sc.shape
    assert n % m == 0 and k % kn == 0, (w.shape, sc.shape)
    bm, bn = n // m, k // kn
    scaled = (w.reshape(m, bm, kn, bn) / sc.reshape(m, 1, kn, 1)).reshape(n, k)
    codes = f32_to_e4m3(np.clip(scaled, -448.0, 448.0))
    bits = np.ascontiguousarray(sc).view(np.uint32)
    exp = ((bits >> 23) & 0xFF).astype(np.uint8)
    # Broadcast scale to [N, K/32]
    if bm > 1:
        exp = np.repeat(exp, bm, axis=0)
    if bn > 32:
        exp = np.repeat(exp, bn // 32, axis=1)
    elif bn < 32:
        raise ValueError(f"Unsupported qscale block_in={bn}")
    return codes, np.ascontiguousarray(exp)


# ---- Tekken v15 -> HuggingFace tokenizer.json + chat_template.jinja ----
def _gpt2_bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def convert_tekken_to_hf(tekken_path: str, out_dir: str):
    """Convert Mistral tekken.json into HF tokenizer.json + tokenizer_config.json + chat_template.jinja."""
    tk = json.load(open(tekken_path, "r", encoding="utf-8"))
    cfg = tk["config"]
    n_spec = int(cfg["default_num_special_tokens"])
    pattern = cfg["pattern"]
    b2u = _gpt2_bytes_to_unicode()

    def bytes_to_str(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    # 1. Special tokens: IDs 0 .. n_spec-1
    spec_by_rank = {int(st["rank"]): st for st in tk["special_tokens"]}
    vocab = {}
    added_tokens = []
    for i in range(n_spec):
        st = spec_by_rank.get(i, {"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True})
        tok_str = st["token_str"]
        vocab[tok_str] = i
        added_tokens.append({
            "id": i,
            "content": tok_str,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": bool(st.get("is_control", True)),
        })

    # 2. Byte BPE tokens: IDs n_spec .. n_spec + len(vocab) - 1
    # Reconstruct exact TikToken/Tekken merge priority list from rank order.
    raw_vocab = tk["vocab"]
    byte_to_rank = {}
    rank_to_bytes = {}
    for entry in raw_vocab:
        r = int(entry["rank"])
        b = base64.b64decode(entry["token_bytes"])
        byte_to_rank[b] = r
        rank_to_bytes[r] = b
        vocab[bytes_to_str(b)] = r + n_spec

    merges = []
    # Reconstruct merges in ascending rank order for all multi-byte tokens (rank >= 256)
    for r in range(len(raw_vocab)):
        b = rank_to_bytes[r]
        if len(b) <= 1:
            continue
        # BPE-merge single bytes using only tokens with rank < r until 2 parts remain
        parts = [bytes([x]) for x in b]
        while len(parts) > 2:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                mr = byte_to_rank.get(merged)
                if mr is not None and mr < r and (best_rank is None or mr < best_rank):
                    best_rank = mr
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        if len(parts) == 2:
            merges.append([bytes_to_str(parts[0]), bytes_to_str(parts[1])])

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok_json, f)

    tok_cfg = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "eos_token_id": 2,
        "bos_token_id": 1,
        "model_max_length": 1048576,
    }
    with open(os.path.join(out_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tok_cfg, f, indent=2)

    write_nemochonk_chat_assets(out_dir)
    print(f"  converted tekken.json -> tokenizer.json ({len(vocab)} tokens, {len(merges)} merges)", flush=True)


# Official Mistral Tekken v15 (InstructTokenizerV15) chat template:
#   <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
#   [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]
#   [INST]...[/INST][THINK]...[/THINK]...([TOOL_CALLS]name[ARGS]{...})*</s>[TOOL_RESULTS]...[/TOOL_RESULTS]
# Notes vs earlier Tekken versions:
#   - [AVAILABLE_TOOLS] and [MODEL_SETTINGS] are emitted once, immediately before the first [INST] (after [SYSTEM_PROMPT]).
#   - V13/V15 dropped [CALL_ID] from tool calls and tool results.
#   - Prompt ends at [/INST] or [/TOOL_RESULTS]; the model emits [THINK]...[/THINK] natively per [MODEL_SETTINGS].
TEKKEN_V15_CHAT_TEMPLATE = (
    "{%- macro render_content(c) -%}"
    "{%- if c is string -%}{{- c -}}"
    "{%- elif c is iterable and c is not mapping -%}"
    "{%- for item in c -%}"
    "{%- if item is string -%}{{- item -}}"
    "{%- elif item is mapping -%}"
    "{%- if item.get('type') == 'thinking' and item.get('thinking') is not none -%}"
    "{{- '[THINK]' + item['thinking'] + '[/THINK]' -}}"
    "{%- elif item.get('text') is not none -%}"
    "{{- item['text'] -}}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- elif c is not none -%}{{- c | tojson -}}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "{{- '<s>' -}}"
    "{%- set eff = reasoning_effort if (reasoning_effort is defined and reasoning_effort) else ('low' if (enable_thinking is defined and not enable_thinking) else none) -%}"
    "{%- macro emit_tools_settings() -%}"
    "{%- if tools is defined and tools -%}"
    "{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' -}}"
    "{%- endif -%}"
    "{%- if eff -%}"
    "{{- '[MODEL_SETTINGS]' + ({'reasoning_effort': eff} | tojson) + '[/MODEL_SETTINGS]' -}}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "{%- set state = namespace(first_user=false, sys_buf=[]) -%}"
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'system' -%}"
    "{%- set _ = state.sys_buf.append(render_content(m.get('content', ''))) -%}"
    "{%- else -%}"
    "{%- if state.sys_buf -%}"
    "{{- '[SYSTEM_PROMPT]' + (state.sys_buf | join('\\n\\n')) + '[/SYSTEM_PROMPT]' -}}"
    "{%- set state.sys_buf = [] -%}"
    "{%- endif -%}"
    "{%- if m['role'] == 'user' -%}"
    "{%- if not state.first_user -%}"
    "{{- emit_tools_settings() -}}"
    "{%- set state.first_user = true -%}"
    "{%- endif -%}"
    "{{- '[INST]' -}}{{- render_content(m.get('content', '')) -}}{{- '[/INST]' -}}"
    "{%- elif m['role'] == 'assistant' -%}"
    "{%- if m.get('reasoning_content') -%}"
    "{{- '[THINK]' + m['reasoning_content'] + '[/THINK]' -}}"
    "{%- endif -%}"
    "{%- if m.get('content') -%}{{- render_content(m['content']) -}}{%- endif -%}"
    "{%- if m.get('tool_calls') -%}"
    "{%- for tc in m['tool_calls'] -%}"
    "{%- set fn = tc.get('function', tc) -%}"
    "{%- set args = fn.get('arguments', {}) -%}"
    "{{- '[TOOL_CALLS]' + fn['name'] + '[ARGS]' + (args if args is string else (args | tojson)) -}}"
    "{%- endfor -%}"
    "{%- endif -%}"
    "{%- if not (loop.last and not add_generation_prompt and m.get('prefix')) -%}"
    "{{- '</s>' -}}"
    "{%- endif -%}"
    "{%- elif m['role'] == 'tool' -%}"
    "{{- '[TOOL_RESULTS]' -}}{{- render_content(m.get('content', '')) -}}{{- '[/TOOL_RESULTS]' -}}"
    "{%- endif -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if state.sys_buf -%}"
    "{{- '[SYSTEM_PROMPT]' + (state.sys_buf | join('\\n\\n')) + '[/SYSTEM_PROMPT]' -}}"
    "{%- endif -%}"
    "{%- if not state.first_user -%}"
    "{{- emit_tools_settings() -}}"
    "{%- endif -%}"
)

# Official Mistral sampling defaults for NemoChonk (Nano-95B / Flash-422B)
NEMOCHONK_GENERATION_CONFIG = {
    "bos_token_id": 1,
    "eos_token_id": 2,
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
}


def write_nemochonk_chat_assets(out_dir):
    with open(os.path.join(out_dir, "chat_template.jinja"), "w", encoding="utf-8") as f:
        f.write(TEKKEN_V15_CHAT_TEMPLATE)
    with open(os.path.join(out_dir, "generation_config.json"), "w", encoding="utf-8") as f:
        json.dump(NEMOCHONK_GENERATION_CONFIG, f, indent=2)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", nargs="?", help="HF checkpoint dir with params.json + consolidated*.safetensors")
    ap.add_argument("out", nargs="?", help="Output directory for weights.vbin + index.json + tokenizer")
    ap.add_argument("--refresh-templates", nargs="+", metavar="MODEL_DIR",
                    help="Update chat_template.jinja + generation_config.json in existing converted NemoChonk dir(s) without reconverting weights")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--mxfp8-gdp", action="store_true", help="Quantize BF16 GDP wqkv_gate/wo to MXFP8 for faster decode")
    ap.add_argument("--mxfp8-head", action="store_true", help="Quantize BF16 lm_head to MXFP8 for 2x faster decode & MTP")
    ap.add_argument("--experts-h3", default="", help="Pack routed experts in Hadamard-64 3.25-bpw: 'all' or 'mid:K' (keep first K + last K MoE blocks + MTP in lossless MXFP4)")
    ap.add_argument("--no-mtp", action="store_true", help="Skip MTP weights")
    ap.add_argument("--no-experts", action="store_true", help="Skip routed experts (for external EXL3 overlay)")
    ap.add_argument("--blocks", type=int, default=None, help="Convert only first N blocks (debug)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    if a.refresh_templates:
        for d in a.refresh_templates:
            d = os.path.expanduser(d)
            if not os.path.isdir(d):
                raise SystemExit(f"Not a directory: {d}")
            write_nemochonk_chat_assets(d)
            print(f"  refreshed chat_template.jinja + generation_config.json in {d}", flush=True)
        return
    if not a.snapshot or not a.out:
        ap.error("snapshot and out are required unless --refresh-templates is given")

    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp
    os.makedirs(a.out, exist_ok=True)

    params = json.load(open(os.path.join(a.snapshot, "params.json")))
    blocks = parse_pattern(params["hybrid_layer_pattern"])
    n_blocks = a.blocks or len(blocks)
    ck = Checkpoint(a.snapshot)
    W = Writer(a.out)
    t0 = time.time()

    D = int(params["dim"])
    V = int(params["vocab_size"])
    V_loc = V // tp
    H_dsa = int(params["n_heads"])
    H_dsa_loc = H_dsa // tp
    HD_dsa = int(params["head_dim"])
    H_kv = int(params["n_kv_heads"])
    assert H_kv == 1, f"Expected MQA n_kv_heads=1, got {H_kv}"
    F_dense = int(params["hidden_dim"])
    F_dense_loc = F_dense // tp

    gdp = params["gdp"]
    H_qk = int(gdp["n_qk_heads"])
    H_v = int(gdp["n_v_heads"])
    assert H_qk == H_v and H_v % tp == 0
    H_gdp_loc = H_v // tp
    DK_gdp = int(gdp["qk_head_dim"])  # 128
    DV_gdp = int(gdp["v_head_dim"])   # 64
    K_conv = int(gdp["conv_kernel_size"])  # 4
    N_hh = int(gdp["num_householder"])     # 3
    decay_lb = gdp["decay"].get("lower_bound", None)

    dsa = params["dsa"]
    idx_topk = int(dsa["topk"])
    idx_heads = int(dsa["n_heads"])
    idx_hd = int(dsa["head_dim"])
    idx_eps = float(dsa["norm_eps"])

    moe = params["moe"]
    NE = int(moe["num_experts"])
    TOPK = int(moe["num_experts_per_tok"])
    routed_scale = float(moe["routed_scale"])
    F_moe = int(moe["expert_hidden_dim"])
    assert F_moe % tp == 0
    F_moe_loc = F_moe // tp
    LAT = int(moe["expert_latent_dim"])
    bias_space = moe["router_bias_space"]  # "score" (Nano) or "logit" (Flash)
    clamp_scale = float(params["squared_relu_tanh_clamp_scale"])
    norm_eps = float(params["norm_eps"])
    num_streams = int(params["residual"]["wide_residual"]["num_residuals"])
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    residual_fp32 = bool(params.get("residual_in_fp32", False))

    mtp_cfg = params.get("mtp") or {}
    has_mtp = (not a.no_mtp) and bool(mtp_cfg.get("n_layers", 0)) and ("mtp_linear.weight" in ck)
    mtp_shortcut = bool(mtp_cfg.get("shortcut_moe", False))
    mtp_depth = int(mtp_cfg.get("depth", 3))
    mtp_dsa = mtp_cfg.get("dsa") or dsa
    mtp_idx_heads = int(mtp_dsa["n_heads"])

    def get_f32(name: str) -> np.ndarray:
        t = ck.get(name)
        dt = ck.index[name][3]
        return bf16_to_f32(t) if dt == "BF16" else t.astype(np.float32)

    def raw_f32(name: str, arr: np.ndarray):
        W.raw(name, np.ascontiguousarray(np.asarray(arr, np.float32)), "f32")

    def raw_bf16(name: str, arr_u16: np.ndarray):
        W.raw(name, np.ascontiguousarray(arr_u16.astype(np.uint16)), "bf16")

    def write_mx8_from_parts(name: str, codes: np.ndarray, sc: np.ndarray):
        n, k = codes.shape
        pad = (-n) % 16
        if pad:
            codes = np.concatenate([codes, np.zeros((pad, k), np.uint8)], axis=0)
            sc = np.concatenate([sc, np.full((pad, k // 32), 127, np.uint8)], axis=0)
        c, s = mx8_tiles(np.ascontiguousarray(codes), np.ascontiguousarray(sc))
        W.raw(name + ".mx8", c, "u8")
        W.raw(name + ".mx8s", s, "u8")
        W.index[name] = {"kind": "group", "n": int(codes.shape[0]), "n_logical": int(n), "k": int(k)}

    def load_as_mx8(src_prefix: str, r=None, c=None):
        """Load src_prefix.weight (+ optional .qscale_weight) and return (codes u8, scales u8)."""
        w_u16 = ck.get(src_prefix + ".weight")
        qs_name = src_prefix + ".qscale_weight"
        if qs_name in ck:
            codes, sc = mxfp8_from_qscale(w_u16, ck.get(qs_name))
        else:
            codes, sc = mx8_quant(bf16_to_f32(w_u16))
        if r is not None:
            codes, sc = codes[r], sc[r]
        if c is not None:
            assert c.start % 32 == 0 and c.stop % 32 == 0
            codes, sc = codes[:, c], sc[:, c.start // 32:c.stop // 32]
        return codes, sc

    def write_mx8(name: str, src_prefix: str, r=None, c=None):
        codes, sc = load_as_mx8(src_prefix, r=r, c=c)
        write_mx8_from_parts(name, codes, sc)

    def write_mx4_experts(out_prefix: str, src_prefix: str, pool: ThreadPoolExecutor, use_h3: bool = False):
        """Pack 512 routed experts for this TP rank into contiguous arrays (native MXFP4 or Hadamard-64 3.25-bpw H3)."""
        r_sl = slice(rk * F_moe_loc, (rk + 1) * F_moe_loc)
        c_sl_b = slice(rk * F_moe_loc // 2, (rk + 1) * F_moe_loc // 2)
        c_sl_s = slice(rk * F_moe_loc // 32, (rk + 1) * F_moe_loc // 32)
        packer = h3_tiles if use_h3 else mx4_tiles

        def pack_one(e: int):
            p = f"{src_prefix}experts.{e}."
            w1_p = ck.get(p + "w1.weight")[r_sl]
            w1_s = ck.get(p + "w1.weight_scale")[r_sl]
            w1_c, w1_sc = packer(w1_p, w1_s)
            w2_p = ck.get(p + "w2.weight")[:, c_sl_b]
            w2_s = ck.get(p + "w2.weight_scale")[:, c_sl_s]
            w2_c, w2_sc = packer(w2_p, w2_s)
            return e, w1_c, w1_sc, w2_c, w2_sc

        w1_cb = (F_moe_loc * LAT * 3 // 8) if use_h3 else (F_moe_loc * LAT // 2)
        w1_sb = (F_moe_loc * LAT // 32)  # both MXFP4 (1B/32) and H3 (2B/64 = 1B/32) have exact same scale bytes!
        w2_cb = (LAT * F_moe_loc * 3 // 8) if use_h3 else (LAT * F_moe_loc // 2)
        w2_sb = (LAT * F_moe_loc // 32)
        w1_c_all = np.empty((NE, w1_cb), dtype=np.uint8)
        w1_s_all = np.empty((NE, w1_sb), dtype=np.uint8)
        w2_c_all = np.empty((NE, w2_cb), dtype=np.uint8)
        w2_s_all = np.empty((NE, w2_sb), dtype=np.uint8)
        for e, w1c, w1s, w2c, w2s in pool.map(pack_one, range(NE)):
            w1_c_all[e] = w1c
            w1_s_all[e] = w1s
            w2_c_all[e] = w2c
            w2_s_all[e] = w2s
        ext = "h3" if use_h3 else "mx4"
        W.raw(f"{out_prefix}w1.{ext}", w1_c_all, "u8")
        W.raw(f"{out_prefix}w1.{ext}s", w1_s_all, "u8")
        W.raw(f"{out_prefix}w2.{ext}", w2_c_all, "u8")
        W.raw(f"{out_prefix}w2.{ext}s", w2_s_all, "u8")

    # ---- Top-level tensors ----
    emb_key = "tok_embeddings.weight" if "tok_embeddings.weight" in ck else "mm_embeddings.tok_embeddings.weight"
    raw_bf16("embed", ck.get(emb_key))
    head_u16 = ck.get("output.weight")[rk * V_loc:(rk + 1) * V_loc]
    if a.mxfp8_head:
        c_h, s_h = mx8_quant(bf16_to_f32(head_u16))
        write_mx8_from_parts("head", c_h, s_h)
    else:
        raw_bf16("head", head_u16)
    raw_f32("norm", get_f32("norm.weight"))
    raw_f32("readout", get_f32("wide_residual_readout.read_logit"))
    print(f"top-level done in {time.time() - t0:.1f}s", flush=True)

    pool = ThreadPoolExecutor(a.threads)

    # Determine which MoE blocks use Hadamard-64 3.25-bpw (h3) vs lossless MXFP4
    moe_block_indices = [i for i in range(n_blocks) if blocks[i]["ffn"] == "moe"]
    h3_blocks = set()
    mtp_use_h3 = False
    if a.experts_h3 == "all":
        h3_blocks = set(moe_block_indices)
        mtp_use_h3 = True
    elif a.experts_h3.startswith("mid:"):
        keep_ends = int(a.experts_h3.split(":")[1])
        h3_blocks = set(moe_block_indices[keep_ends:len(moe_block_indices) - keep_ends])
        mtp_use_h3 = False
    elif a.experts_h3:
        raise ValueError(f"Unsupported --experts-h3={a.experts_h3!r}")

    # ---- Decoder blocks ----
    for b_idx in range(n_blocks):
        blk = blocks[b_idx]
        m_sub = blk["mixer_sub"]
        f_sub = blk["ffn_sub"]
        mp = f"layers.{m_sub}."
        # Notice: for MoE blocks, checkpoint stores FFN/MoE weights under layers.{m_sub}.* (fused!),
        # whereas for dense FFN blocks (-), checkpoint stores FFN weights under layers.{f_sub}.*.
        fp = f"layers.{m_sub}." if blk["ffn"] == "moe" else (f"layers.{f_sub}." if f_sub is not None else None)
        ob = f"B{b_idx}."

        # Mixer wide residual + input norm
        raw_f32(ob + "attn_r", get_f32(mp + "attention_connection.reader.read_logit"))
        raw_f32(ob + "attn_w", get_f32(mp + "attention_connection.writer.write_logit"))
        raw_f32(ob + "attn_ret", get_f32(mp + "attention_connection.writer.discount.retention_logit"))
        raw_f32(ob + "attn_norm", get_f32(mp + "attention_norm.weight"))

        A = mp + "attention."
        if blk["mixer"] == "gdp":
            # Shard heads [rk*H_gdp_loc : (rk+1)*H_gdp_loc]
            h0, h1 = rk * H_gdp_loc, (rk + 1) * H_gdp_loc
            wq = ck.get(A + "wq.weight")[h0 * DK_gdp:h1 * DK_gdp]
            wk = ck.get(A + "wk.weight")[h0 * N_hh * DK_gdp:h1 * N_hh * DK_gdp]
            wv = ck.get(A + "wv.weight")[h0 * N_hh * DV_gdp:h1 * N_hh * DV_gdp]
            wg = ck.get(A + "wo_gate.weight")[h0 * DV_gdp:h1 * DV_gdp]
            wqkvg = np.concatenate([wq, wk, wv, wg], axis=0)
            wo = ck.get(A + "wo.weight")[:, h0 * DV_gdp:h1 * DV_gdp]
            if a.mxfp8_gdp:
                c_q, s_q = mx8_quant(bf16_to_f32(wqkvg))
                write_mx8_from_parts(ob + "gdp.wqkvg", c_q, s_q)
                c_o, s_o = mx8_quant(bf16_to_f32(wo))
                write_mx8_from_parts(ob + "gdp.wo", c_o, s_o)
            else:
                raw_bf16(ob + "gdp.wqkvg", wqkvg)
                raw_bf16(ob + "gdp.wo", wo)
            wd = ck.get(A + "w_decay.weight")[h0:h1]
            wb = ck.get(A + "w_beta.weight")[h0 * N_hh:h1 * N_hh]
            raw_bf16(ob + "gdp.wdb", np.concatenate([wd, wb], axis=0))
            qc = get_f32(A + "q_conv1d.weight")[h0 * DK_gdp:h1 * DK_gdp].reshape(-1, K_conv)
            kc = get_f32(A + "k_conv1d.weight")[h0 * N_hh * DK_gdp:h1 * N_hh * DK_gdp].reshape(-1, K_conv)
            vc = get_f32(A + "v_conv1d.weight")[h0 * N_hh * DV_gdp:h1 * N_hh * DV_gdp].reshape(-1, K_conv)
            raw_f32(ob + "gdp.conv", np.concatenate([qc, kc, vc], axis=0))
            raw_f32(ob + "gdp.A_log", get_f32(A + "decay.A_log")[h0:h1])
            raw_f32(ob + "gdp.dt_bias", get_f32(A + "decay.dt_bias")[h0:h1])
            raw_f32(ob + "gdp.o_norm", get_f32(A + "o_norm.weight")[h0 * DV_gdp:h1 * DV_gdp])
        else:
            # DSA Sparse MQA (NoPE, n_kv_heads=1)
            q_sl = slice(rk * H_dsa_loc * HD_dsa, (rk + 1) * H_dsa_loc * HD_dsa)
            cq, sq = load_as_mx8(A + "wq", r=q_sl)
            ck_, sk_ = load_as_mx8(A + "wk")  # replicated MQA KV head
            cv, sv = load_as_mx8(A + "wv")    # replicated MQA KV head
            write_mx8_from_parts(ob + "dsa.wqkv", np.concatenate([cq, ck_, cv], axis=0), np.concatenate([sq, sk_, sv], axis=0))
            write_mx8(ob + "dsa.wo", A + "wo", c=q_sl)
            I = A + "indexer."
            raw_f32(ob + "dsa.idx_qn_w", get_f32(I + "q_input_norm.weight"))
            raw_f32(ob + "dsa.idx_qn_b", get_f32(I + "q_input_norm.bias"))
            write_mx8(ob + "dsa.idx_wqb", I + "wq_b")
            raw_bf16(ob + "dsa.idx_wk", ck.get(I + "wk.weight"))
            raw_bf16(ob + "dsa.idx_wproj", ck.get(I + "weights_proj.weight"))
            raw_f32(ob + "dsa.idx_kn_w", get_f32(I + "k_norm.weight"))
            raw_f32(ob + "dsa.idx_kn_b", get_f32(I + "k_norm.bias"))

        # FFN / MoE
        if blk["ffn"] != "none":
            raw_f32(ob + "ffn_r", get_f32(fp + "ffn_connection.reader.read_logit"))
            raw_f32(ob + "ffn_w", get_f32(fp + "ffn_connection.writer.write_logit"))
            raw_f32(ob + "ffn_ret", get_f32(fp + "ffn_connection.writer.discount.retention_logit"))
            raw_f32(ob + "ffn_norm", get_f32(fp + "ffn_norm.weight"))

        if blk["ffn"] == "dense":
            f_sl = slice(rk * F_dense_loc, (rk + 1) * F_dense_loc)
            pfx = fp + "ffn.ffn." if (fp + "ffn.ffn.w1.weight") in ck else fp + "feed_forward."
            write_mx8(ob + "dense.w1", pfx + "w1", r=f_sl)
            write_mx8(ob + "dense.w2", pfx + "w2", c=f_sl)
        elif blk["ffn"] == "moe":
            raw_f32(ob + "sc_r", get_f32(fp + "shortcut_moe_reader.read_logit"))
            raw_f32(ob + "sc_norm", get_f32(fp + "shortcut_moe_pre_norm.weight"))
            raw_bf16(ob + "moe.gate", ck.get(fp + "gate.weight"))
            raw_f32(ob + "moe.bias", get_f32(fp + "router_biases"))
            raw_bf16(ob + "moe.down", ck.get(fp + "routed_expert_down_proj.weight"))
            raw_f32(ob + "moe.rnorm", get_f32(fp + "routed_expert_norm.weight"))
            raw_bf16(ob + "moe.up", ck.get(fp + "routed_expert_up_proj.weight"))
            s_sl = slice(rk * F_moe_loc, (rk + 1) * F_moe_loc)
            write_mx8(ob + "moe.sh_w1", fp + "shared_experts.w1", r=s_sl)
            write_mx8(ob + "moe.sh_w2", fp + "shared_experts.w2", c=s_sl)
            if not a.no_experts:
                write_mx4_experts(ob + "moe.", fp, pool, use_h3=(b_idx in h3_blocks))

        if (b_idx + 1) % 5 == 0 or b_idx + 1 == n_blocks:
            print(f"  block {b_idx + 1:2d}/{n_blocks} ({blk['mixer']}+{blk['ffn']}): "
                  f"{time.time() - t0:.1f}s, {W.off / 2**30:.2f} GiB", flush=True)

    # ---- MTP Layer (single-stream DSA + MoE) ----
    if has_mtp:
        raw_f32("mtp.norm_e", get_f32("mtp_norm_e.weight"))
        raw_f32("mtp.norm_h", get_f32("mtp_norm_h.weight"))
        raw_f32("mtp.norm", get_f32("mtp_norm.weight"))
        # mtp_linear: [D, 2*D], row-parallel across TP (col-split [0..D) on r0, [D..2D) on r1)
        m_c_sl = slice(rk * (2 * D // tp), (rk + 1) * (2 * D // tp))
        write_mx8("mtp.linear", "mtp_linear", c=m_c_sl)
        mp = "mtp_layers.0."
        raw_f32("mtp.attn_norm", get_f32(mp + "attention_norm.weight"))
        raw_f32("mtp.ffn_norm", get_f32(mp + "ffn_norm.weight"))
        A = mp + "attention."
        q_sl = slice(rk * H_dsa_loc * HD_dsa, (rk + 1) * H_dsa_loc * HD_dsa)
        cq, sq = load_as_mx8(A + "wq", r=q_sl)
        ck_, sk_ = load_as_mx8(A + "wk")
        cv, sv = load_as_mx8(A + "wv")
        write_mx8_from_parts("mtp.dsa.wqkv", np.concatenate([cq, ck_, cv], axis=0), np.concatenate([sq, sk_, sv], axis=0))
        write_mx8("mtp.dsa.wo", A + "wo", c=q_sl)
        I = A + "indexer."
        raw_f32("mtp.dsa.idx_qn_w", get_f32(I + "q_input_norm.weight"))
        raw_f32("mtp.dsa.idx_qn_b", get_f32(I + "q_input_norm.bias"))
        write_mx8("mtp.dsa.idx_wqb", I + "wq_b")
        raw_bf16("mtp.dsa.idx_wk", ck.get(I + "wk.weight"))
        raw_bf16("mtp.dsa.idx_wproj", ck.get(I + "weights_proj.weight"))
        raw_f32("mtp.dsa.idx_kn_w", get_f32(I + "k_norm.weight"))
        raw_f32("mtp.dsa.idx_kn_b", get_f32(I + "k_norm.bias"))
        if mtp_shortcut:
            raw_f32("mtp.sc_norm", get_f32(mp + "shortcut_moe_pre_norm.weight"))
        raw_bf16("mtp.moe.gate", ck.get(mp + "gate.weight"))
        raw_f32("mtp.moe.bias", get_f32(mp + "router_biases"))
        raw_bf16("mtp.moe.down", ck.get(mp + "routed_expert_down_proj.weight"))
        raw_f32("mtp.moe.rnorm", get_f32(mp + "routed_expert_norm.weight"))
        raw_bf16("mtp.moe.up", ck.get(mp + "routed_expert_up_proj.weight"))
        s_sl = slice(rk * F_moe_loc, (rk + 1) * F_moe_loc)
        write_mx8("mtp.moe.sh_w1", mp + "shared_experts.w1", r=s_sl)
        write_mx8("mtp.moe.sh_w2", mp + "shared_experts.w2", c=s_sl)
        if not a.no_experts:
            write_mx4_experts("mtp.moe.", mp, pool, use_h3=mtp_use_h3)
        print(f"  MTP packed: {time.time() - t0:.1f}s, {W.off / 2**30:.2f} GiB", flush=True)

    pool.shutdown()
    W.f.close()

    # ---- Write index.json ----
    index_doc = {
        "model": "nemochonk",
        "tp": tp,
        "rank": rk,
        "dim": D,
        "n_blocks": n_blocks,
        "head_dim": HD_dsa,
        "hidden_dim": F_dense,
        "n_heads": H_dsa,
        "n_kv_heads": H_kv,
        "vocab_size": V,
        "norm_eps": norm_eps,
        "max_pos": int(params.get("max_position_embeddings", 1048576)),
        "num_streams": num_streams,
        "max_forget": max_forget,
        "clamp_scale": clamp_scale,
        "residual_in_fp32": residual_fp32,
        "gdp_mxfp8": bool(a.mxfp8_gdp),
        "head_mxfp8": bool(a.mxfp8_head),
        "gdp": {
            "n_qk_heads": H_qk,
            "n_v_heads": H_v,
            "qk_head_dim": DK_gdp,
            "v_head_dim": DV_gdp,
            "conv_kernel": K_conv,
            "num_householder": N_hh,
            "decay_lower_bound": decay_lb,
        },
        "dsa": {
            "topk": idx_topk,
            "n_heads": idx_heads,
            "head_dim": idx_hd,
            "norm_eps": idx_eps,
            "fp8_kv_cache": bool(dsa.get("fp8_kv_cache", True)),
        },
        "moe": {
            "num_experts": NE,
            "topk": TOPK,
            "routed_scale": routed_scale,
            "inter": F_moe,
            "latent": LAT,
            "bias_space": bias_space,
            "has_mx4": not a.no_experts,
        },
        "mtp": {
            "has_mtp": has_mtp,
            "depth": mtp_depth,
            "shortcut_moe": mtp_shortcut,
            "dsa_n_heads": mtp_idx_heads,
            "moe_fmt": "h3" if mtp_use_h3 else "mx4",
        },
        "blocks": [{"mixer": b["mixer"], "ffn": b["ffn"],
                    "moe_fmt": ("h3" if i in h3_blocks else "mx4") if b["ffn"] == "moe" else "none"}
                   for i, b in enumerate(blocks[:n_blocks])],
        "tensors": W.index,
    }
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index_doc, f)

    # Convert tekken.json -> HF tokenizer.json on rank 0
    tekken_path = os.path.join(a.snapshot, "tekken.json")
    if rk == 0 and os.path.exists(tekken_path):
        convert_tekken_to_hf(tekken_path, a.out)

    print(f"DONE {a.out}: {W.off / 2**30:.2f} GiB in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
