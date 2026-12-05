"""Standalone PyTorch GPU ground-truth reference for thinkingmachines/Inkling-2-Mini.

Loads model-00001-of-00001.safetensors directly (exact NVFP4 & MXFP8 dequantization matching
transformers' Inkling2LoopDequantizeExperts), runs exact Inkling2LoopTextModel + lm_head + softcap,
dumps per-layer trace tensors + final logits, and runs greedy decode steps so our native CUDA engine
can be verified bit-by-bit / layer-by-layer against ground truth.

Usage:
  python inkling2_ref.py <hf_snapshot_dir> --tokens 123,456,789 [--gen 8] [--dump /tmp/ref_trace]
"""
import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def load_safetensors_raw(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        b, e = v["data_offsets"]
        meta[k] = (8 + n + b, e - b, v["dtype"], tuple(v["shape"]))
    return path, meta


class RawCheckpoint:
    def __init__(self, path: str, device="cuda"):
        self.path, self.meta = load_safetensors_raw(path)
        self.device = device
        self.f = open(self.path, "rb")
        self.e2m1 = E2M1_TABLE.to(device)
        b = torch.arange(256, device=device)
        self.byte_to_e2m1 = torch.stack((self.e2m1[b & 0xF], self.e2m1[b >> 4]), dim=-1)  # [256, 2]

    def __contains__(self, k):
        return k in self.meta

    def raw(self, k: str) -> torch.Tensor:
        off, nbytes, dt, shape = self.meta[k]
        self.f.seek(off)
        buf = bytearray(self.f.read(nbytes))
        if dt == "BF16":
            t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shape)
        elif dt == "F32":
            t = torch.frombuffer(buf, dtype=torch.float32).reshape(shape)
        elif dt == "F16":
            t = torch.frombuffer(buf, dtype=torch.float16).reshape(shape)
        elif dt == "F8_E4M3":
            t = torch.frombuffer(buf, dtype=torch.float8_e4m3fn).reshape(shape)
        elif dt in ("U8", "F8_E8M0"):
            t = torch.frombuffer(buf, dtype=torch.uint8).reshape(shape)
        else:
            raise ValueError(f"{k}: unsupported dtype {dt}")
        return t.to(self.device)

    def f32(self, k: str) -> torch.Tensor:
        return self.raw(k).float()

    def bf16(self, k: str) -> torch.Tensor:
        return self.raw(k).to(torch.bfloat16)

    def dequant_expert_nvfp4(self, w_u8, sc_f8, amax, denom, idx):
        # w_u8: [E, R, C/2] uint8, sc_f8: [E, R, C/16] float8_e4m3fn
        codes = w_u8[idx].long()  # [R, C/2]
        sc = sc_f8[idx].float()  # [R, C/16]
        vals = self.byte_to_e2m1[codes].reshape(sc.shape[0], sc.shape[1], 16)
        a = amax[idx].float() if amax.numel() > 1 else amax.reshape(()).float()
        d = denom[idx].float() if denom.numel() > 1 else denom.reshape(()).float()
        fac = a / d
        return (vals * sc.unsqueeze(-1) * fac).reshape(sc.shape[0], -1)

    def dequant_expert_mxfp8(self, w_f8, sc_u8, idx):
        # w_f8: [E, R, C] float8_e4m3fn, sc_u8: [E, R, C/32] uint8 (ue8m0)
        sc = sc_u8[idx].float()  # [R, C/32]
        vals = w_f8[idx].float().reshape(sc.shape[0], sc.shape[1], 32)
        return (vals * torch.exp2(sc - 127.0).unsqueeze(-1)).reshape(sc.shape[0], -1)


def rms_unweighted(x: torch.Tensor, eps=1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps=1e-6) -> torch.Tensor:
    return rms_unweighted(x, eps) * w.float()


def l2_clip(x: torch.Tensor, thresh: float) -> torch.Tensor:
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (thresh / (n + 1e-6)).clamp(max=1.0)


def log_scale(x: torch.Tensor, pos: torch.Tensor, floor=8192, alpha=0.1) -> torch.Tensor:
    tau = 1.0 + alpha * torch.log(((pos.float() + 1.0) / floor).clamp(min=1.0))
    return x.float() * tau[:, None, None]


def attn_res_mix(blocks: list[torch.Tensor], cur: torch.Tensor, query: torch.Tensor, eps=1e-6):
    # blocks: list of [T, D], cur: [T, D], query: [Q, D] or [D]
    stacked = torch.stack(blocks + [cur], dim=1).float()  # [T, M, D]
    stacked = rms_unweighted(stacked, eps)  # [T, M, D]
    q = query.float()
    if q.ndim == 1:
        q = q.unsqueeze(0)
    # scores: [T, Q, M]
    scores = torch.einsum("qd,tmd->tqm", q, stacked) * (stacked.shape[-1] ** -0.5)
    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("tqm,tmd->tqd", probs, stacked)  # [T, Q, D]
    return out


def message_gate(x: torch.Tensor, msg: torch.Tensor, w_down, w_forget, w_gain, eps=1e-6):
    xf, mf = x.float(), msg.float()
    cat = torch.cat([rms_unweighted(xf, eps), rms_unweighted(mf, eps)], dim=-1)
    z = F.linear(cat.to(w_down.dtype), w_down).float()
    fg = torch.tanh(F.linear(z, w_forget.float()))
    gg = torch.tanh(F.linear(z, w_gain.float()))
    return (1.0 - fg) * xf + gg * mf


def softcapped_swiglu(g: torch.Tensor, u: torch.Tensor, gcap=4.0, ucap=25.0):
    gf, uf = g.float(), u.float()
    return (gcap * torch.tanh(gf / gcap)) * torch.sigmoid(gf) * (ucap * torch.tanh(uf / ucap))


class Inkling2Ref:
    def __init__(self, snapshot: str, device="cuda"):
        self.cfg = json.load(open(os.path.join(snapshot, "config.json")))["text_config"]
        self.device = device
        self.ck = RawCheckpoint(os.path.join(snapshot, "model-00001-of-00001.safetensors"), device)
        self.D = self.cfg["hidden_size"]
        self.L = self.cfg["num_hidden_layers"]
        self.nH = self.cfg["num_attention_heads"]
        self.nKV = self.cfg["num_key_value_heads"]
        self.HD = self.cfg["head_dim"]
        self.d_rel = self.cfg["d_rel"]
        self.rel_ext = self.cfg["rel_extent"]
        self.swa = self.cfg["sliding_window_size"]
        self.local_set = set(self.cfg["local_layer_ids"])
        self.eps = self.cfg["rms_norm_eps"]
        self.qk_clip = self.cfg["qk_l2_clip_threshold"]
        self.rel_clip = self.cfg["rel_l2_clip_threshold"]
        self.route_scale = self.cfg["route_scale"]
        self.top_k = self.cfg["num_experts_per_tok"]
        self.unpadded_vocab = self.cfg["unpadded_vocab_size"]
        self.logit_cap = self.cfg["final_logit_softcapping"]
        lc = self.cfg["loop_config"]
        self.core_start, self.core_end, self.num_passes = lc["core_start"], lc["core_end"], lc["num_passes"]
        self.block_size = self.cfg["n_layers_per_attn_res_block"]
        self._load_all()

    def _load_all(self):
        t0 = time.time()
        ck = self.ck
        self.embed = ck.bf16("model.llm.embed.weight")
        self.embed_norm = ck.f32("model.llm.embed_norm.weight")
        self.norm = ck.f32("model.llm.norm.weight")
        self.unembed = ck.bf16("model.llm.unembed.weight")[: self.unpadded_vocab]
        self.output_query = ck.f32("model.llm.attn_res.output_query").reshape(self.D)
        n_loop = self.core_end - self.core_start
        q_mlp = ck.f32("model.llm.middle_cycle_cross_pass_queries").reshape(n_loop, 2, self.D)
        kv_q = ck.f32("model.llm.middle_cycle_cross_pass_kv_queries").reshape(n_loop, 2, self.D)
        self.msg_queries = torch.cat([q_mlp[:, 0:1], kv_q, q_mlp[:, 1:2]], dim=1)  # [12, 4, D]

        self.layers = []
        for l in range(self.L):
            p = f"model.llm.layers.{l}."
            is_swa = l in self.local_set
            is_loop = self.core_start <= l < self.core_end
            d = {"is_swa": is_swa, "is_loop": is_loop, "is_boundary": (l % self.block_size == 0)}
            if l > 0:
                d["attn_query"] = ck.f32(f"model.llm.attn_res.attn_queries.{l - 1}")
            d["mlp_query"] = ck.f32(f"model.llm.attn_res.mlp_queries.{l}").reshape(self.D)
            if is_swa:
                d["attn_norm"] = ck.f32(p + "attn_norm.weight")
            else:
                d["q_norm"] = ck.f32(p + "q_input_norm.weight")
                d["k_norm"] = ck.f32(p + "k_input_norm.weight")
                d["v_norm"] = ck.f32(p + "v_input_norm.weight")
            d["mlp_norm"] = ck.f32(p + "mlp_norm.weight")
            d["wq"] = ck.bf16(p + "attn.wq_du.weight")
            d["wk"] = ck.bf16(p + "attn.wk_dv.weight")
            d["wv"] = ck.bf16(p + "attn.wv_dv.weight")
            d["wo"] = ck.bf16(p + "attn.wo_ud.weight")
            d["wgate"] = ck.bf16(p + "attn.gate_attn.weight")
            d["wr"] = ck.bf16(p + "attn.wr_du.weight")
            d["q_l2_scale"] = ck.f32(p + "attn.q_l2_clip.scale").reshape(self.nH, self.HD)
            d["rel_l2_scale"] = ck.f32(p + "attn.rel_l2_clip.scale").reshape(self.nH, self.d_rel)
            d["rel_proj"] = ck.f32(p + "attn.rel_logits_proj.proj")
            d["sink_proj"] = ck.bf16(p + "attn.attn_sink_proj.weight")
            d["attn_sconv"] = ck.f32(p + "attn_sconv.weight").reshape(self.D, 4)  # Conv1d order [t-3..t]
            d["mlp_sconv"] = ck.f32(p + "mlp_sconv.weight").reshape(self.D, 4)
            if is_swa:
                d["k_sconv"] = ck.f32(p + "attn.k_sconv.weight").reshape(self.nKV * self.HD, 4)
                d["v_sconv"] = ck.f32(p + "attn.v_sconv.weight").reshape(self.nKV * self.HD, 4)
            else:
                d["k_static"] = ck.f32(p + "attn.k_sconv.static_w")  # [4, C] lag order (0=t)
                d["k_proj"] = ck.bf16(p + "attn.k_sconv.weight_proj")
                d["v_static"] = ck.f32(p + "attn.v_sconv.static_w")
                d["v_proj"] = ck.bf16(p + "attn.v_sconv.weight_proj")
            if is_loop:
                d["ctrl"] = {}
                for c in ("attn", "k", "v", "mlp"):
                    cp = p + f"controllers.{c}."
                    d["ctrl"][c] = (ck.bf16(cp + "down_weight"), ck.f32(cp + "forget_weight"), ck.f32(cp + "gain_weight"))
            d["router_w"] = ck.f32(p + "mlp.gate.weight")
            d["router_b"] = ck.f32(p + "mlp.gate.bias")
            if p + "mlp.experts.w13_weight_amax" in ck:
                d["exp_fmt"] = "nvfp4"
                d["w13"] = ck.raw(p + "mlp.experts.w13_weight")
                d["s13"] = ck.raw(p + "mlp.experts.w13_weight_scale")
                d["a13"] = ck.f32(p + "mlp.experts.w13_weight_amax")
                d["d13"] = ck.f32(p + "mlp.experts.w13_weight_outer_scale_denominator")
                d["w2"] = ck.raw(p + "mlp.experts.w2_weight")
                d["s2"] = ck.raw(p + "mlp.experts.w2_weight_scale")
                d["a2"] = ck.f32(p + "mlp.experts.w2_weight_amax")
                d["d2"] = ck.f32(p + "mlp.experts.w2_weight_outer_scale_denominator")
            else:
                d["exp_fmt"] = "mxfp8"
                d["w13"] = ck.raw(p + "mlp.experts.w13_weight")
                d["s13"] = ck.raw(p + "mlp.experts.w13_weight_scale")
                d["w2"] = ck.raw(p + "mlp.experts.w2_weight")
                d["s2"] = ck.raw(p + "mlp.experts.w2_weight_scale")
            self.layers.append(d)
        print(f"Loaded reference weights on {self.device} in {time.time() - t0:.1f}s", flush=True)

    def _sconv_static(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [T, C], w: [C, 4] in Conv1d order [t-3, t-2, t-1, t]
        xf = x.float()
        T, C = xf.shape
        xp = F.pad(xf.T.unsqueeze(0), (3, 0))  # [1, C, T+3]
        y = F.conv1d(xp, w.unsqueeze(1), groups=C).squeeze(0).T  # [T, C]
        return (y + xf) / math.sqrt(5.0)

    def _sconv_dynamic(self, x: torch.Tensor, dyn_in: torch.Tensor, static_w: torch.Tensor, w_proj: torch.Tensor) -> torch.Tensor:
        # x: [T, nKV*HD], dyn_in: [T, D] bf16, static_w: [4, nKV*HD] (lag 0=t), w_proj: [nKV*4, D]
        T, C = x.shape
        xf = x.float()
        dw = F.linear(dyn_in.to(w_proj.dtype), w_proj).float().reshape(T, self.nKV, 1, 4)
        w = static_w.float().T.reshape(1, self.nKV, self.HD, 4) + dw  # [T, nKV, HD, 4]
        xp = F.pad(xf.T, (3, 0))  # [C, T+3]
        win = xp.unfold(-1, 4, 1).flip(-1).permute(1, 0, 2).reshape(T, self.nKV, self.HD, 4)
        y = (win * w).sum(-1).reshape(T, C)
        return (y + xf) / math.sqrt(9.0)

    def _moe(self, x: torch.Tensor, d: dict) -> torch.Tensor:
        T, D = x.shape
        xf = x.float()
        logits = F.linear(xf, d["router_w"])  # [T, 128]
        scores = torch.sigmoid(logits)
        topk_idx = torch.topk(scores + d["router_b"], self.top_k, dim=-1, sorted=False).indices  # [T, 8]
        topk_w = scores.gather(1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale

        out = torch.zeros((T, D), dtype=torch.float32, device=self.device)
        xb = x.to(torch.bfloat16)
        uniq = topk_idx.unique().tolist()
        for e in uniq:
            if d["exp_fmt"] == "nvfp4":
                w13_e = self.ck.dequant_expert_nvfp4(d["w13"], d["s13"], d["a13"], d["d13"], e)
                w2_e = self.ck.dequant_expert_nvfp4(d["w2"], d["s2"], d["a2"], d["d2"], e)
            else:
                w13_e = self.ck.dequant_expert_mxfp8(d["w13"], d["s13"], e)
                w2_e = self.ck.dequant_expert_mxfp8(d["w2"], d["s2"], e)
            # deinterleave w13_e: even rows = gate, odd rows = up
            wg_e = w13_e[0::2].to(torch.bfloat16)
            wu_e = w13_e[1::2].to(torch.bfloat16)
            w2_b = w2_e.to(torch.bfloat16)
            toks, ks = torch.where(topk_idx == e)
            xs = xb[toks]
            g = F.linear(xs, wg_e)
            u = F.linear(xs, wu_e)
            h = softcapped_swiglu(g, u).to(torch.bfloat16)
            y = F.linear(h, w2_b).float() * topk_w[toks, ks].unsqueeze(-1)
            out.index_add_(0, toks, y)
        return out

    def _run_layer(self, l: int, cur: torch.Tensor, blocks: list[torch.Tensor], pos: torch.Tensor, messages=None):
        d = self.layers[l]
        is_swa = d["is_swa"]
        T = cur.shape[0]
        block_res = cur

        if l == 0:
            q_in = k_in = v_in = cur
        elif is_swa:
            q_in = k_in = v_in = attn_res_mix(blocks, cur, d["attn_query"], self.eps)[:, 0, :]
        else:
            qkv = attn_res_mix(blocks, cur, d["attn_query"], self.eps)
            q_in, k_in, v_in = qkv[:, 0, :], qkv[:, 1, :], qkv[:, 2, :]

        if messages is not None:
            q_in = message_gate(q_in, messages[:, 0, :], *d["ctrl"]["attn"], self.eps)
            k_in = message_gate(k_in, messages[:, 1, :], *d["ctrl"]["k"], self.eps)
            v_in = message_gate(v_in, messages[:, 2, :], *d["ctrl"]["v"], self.eps)

        if is_swa:
            qn = rms_norm(q_in, d["attn_norm"], self.eps).to(torch.bfloat16)
            kn = qn if messages is None else rms_norm(k_in, d["attn_norm"], self.eps).to(torch.bfloat16)
            vn = qn if messages is None else rms_norm(v_in, d["attn_norm"], self.eps).to(torch.bfloat16)
        else:
            qn = rms_norm(q_in, d["q_norm"], self.eps).to(torch.bfloat16)
            kn = rms_norm(k_in, d["k_norm"], self.eps).to(torch.bfloat16)
            vn = rms_norm(v_in, d["v_norm"], self.eps).to(torch.bfloat16)

        # Q, K, V
        q = F.linear(qn, d["wq"]).reshape(T, self.nH, self.HD)
        q = l2_clip(q.float() * d["q_l2_scale"], self.qk_clip)
        if not is_swa:
            q = log_scale(q, pos)
        q = q.to(torch.bfloat16).float()

        k_raw = F.linear(kn, d["wk"])
        v_raw = F.linear(vn, d["wv"])
        if is_swa:
            k_c = self._sconv_static(k_raw, d["k_sconv"])
            v_c = self._sconv_static(v_raw, d["v_sconv"])
        else:
            k_c = self._sconv_dynamic(k_raw, kn, d["k_static"], d["k_proj"])
            v_c = self._sconv_dynamic(v_raw, vn, d["v_static"], d["v_proj"])
        k = l2_clip(k_c.reshape(T, self.nKV, self.HD), self.qk_clip).to(torch.bfloat16).float()
        v = rms_unweighted(v_c.reshape(T, self.nKV, self.HD), self.eps).to(torch.bfloat16).float()

        # Relative position bias
        r = F.linear(qn, d["wr"]).reshape(T, self.nH, self.d_rel)
        r = l2_clip(r.float() * d["rel_l2_scale"], self.rel_clip)
        if not is_swa:
            r = log_scale(r, pos)
        rel_logits = torch.matmul(r.to(torch.bfloat16).float(), d["rel_proj"])  # [T, nH, 1024]

        # Attention with sinks
        dist = pos[:, None] - pos[None, :]  # [T, T]
        mask = dist < 0
        if is_swa:
            mask = mask | (dist >= self.swa)
        k_rep = k.repeat_interleave(self.nH // self.nKV, dim=1)  # [T, nH, HD]
        v_rep = v.repeat_interleave(self.nH // self.nKV, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k_rep) * (self.HD ** -0.5)  # [nH, T, T]
        g_idx = dist.clamp(0, self.rel_ext - 1)[None, :, :].expand(self.nH, T, T)
        pb = rel_logits.permute(1, 0, 2).gather(-1, g_idx)
        pb = pb.masked_fill((dist < 0) | (dist >= self.rel_ext), 0.0)
        scores = scores + pb
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        sinks = F.linear(qn, d["sink_proj"]).float().T.unsqueeze(-1)  # [nH, T, 1]
        probs = F.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1].to(torch.bfloat16).float()
        ao = torch.einsum("hqk,khd->qhd", probs, v_rep).reshape(T, self.nH * self.HD)
        gate = torch.sigmoid(F.linear(qn, d["wgate"]).float())
        ao = F.linear((ao * gate).to(torch.bfloat16), d["wo"])
        ao = self._sconv_static(ao, d["attn_sconv"])

        local_blocks = list(blocks)
        if d["is_boundary"]:
            local_blocks.append(block_res)
            res = ao.float()
        else:
            res = block_res.float() + ao.float()

        m_in = attn_res_mix(local_blocks, res, d["mlp_query"], self.eps)[:, 0, :]
        if messages is not None:
            m_in = message_gate(m_in, messages[:, 3, :], *d["ctrl"]["mlp"], self.eps)
        mn = rms_norm(m_in, d["mlp_norm"], self.eps)
        mo = self._moe(mn, d)
        mo = self._sconv_static(mo, d["mlp_sconv"])
        return (res + mo.float()).to(torch.bfloat16)

    @torch.no_grad()
    def forward(self, tokens: list[int], dump_dir: str | None = None):
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        T = len(tokens)
        pos = torch.arange(T, device=self.device)
        cur = rms_norm(self.embed[ids], self.embed_norm, self.eps).to(torch.bfloat16)
        blocks: list[torch.Tensor] = []

        def save(name, t):
            if dump_dir:
                np.save(os.path.join(dump_dir, f"{name}.npy"), t[-1].float().cpu().numpy())

        save("embed", cur)
        visit = 0
        for l in range(self.core_start):
            cur = self._run_layer(l, cur, blocks, pos)
            if l % self.block_size == 0:
                blocks.append(rms_norm(self.embed[ids], self.embed_norm, self.eps).to(torch.bfloat16) if l == 0 else prev_cur)
            save(f"v{visit:02d}_L{l:02d}", cur)
            prev_cur = cur
            visit += 1

        # Fix: exact block_states append uses the layer's INPUT cur! Let's rewrite loop cleanly:
        raise RuntimeError("unreachable")

    @torch.no_grad()
    def run(self, tokens: list[int], dump_dir: str | None = None):
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        T = len(tokens)
        pos = torch.arange(T, device=self.device)
        cur = rms_norm(self.embed[ids], self.embed_norm, self.eps).to(torch.bfloat16)
        blocks: list[torch.Tensor] = []

        def save(name, t):
            if dump_dir:
                np.save(os.path.join(dump_dir, f"{name}.npy"), t[-1].float().cpu().numpy())

        save("embed", cur)
        visit = 0
        for l in range(self.core_start):
            inp = cur
            cur = self._run_layer(l, inp, blocks, pos)
            if l % self.block_size == 0:
                blocks.append(inp)
            save(f"v{visit:02d}_L{l:02d}", cur)
            visit += 1

        pre_cur, pre_blocks = cur, list(blocks)
        n_pre = len(pre_blocks)

        # Pass 0
        for l in range(self.core_start, self.core_end):
            inp = cur
            cur = self._run_layer(l, inp, blocks, pos)
            if l % self.block_size == 0:
                blocks.append(inp)
            save(f"v{visit:02d}_L{l:02d}_p0", cur)
            visit += 1

        # Passes 1..num_passes-1
        for p in range(1, self.num_passes):
            prev_blocks = blocks[n_pre + 1 :]
            prev_cur = cur
            cur, blocks = pre_cur, list(pre_blocks)
            for li, l in enumerate(range(self.core_start, self.core_end)):
                msgs = attn_res_mix(prev_blocks, prev_cur, self.msg_queries[li], self.eps)  # [T, 4, D]
                inp = cur
                cur = self._run_layer(l, inp, blocks, pos, messages=msgs)
                if l % self.block_size == 0:
                    blocks.append(inp)
                save(f"v{visit:02d}_L{l:02d}_p{p}", cur)
                visit += 1

        # Post-loop layers
        for l in range(self.core_end, self.L):
            inp = cur
            cur = self._run_layer(l, inp, blocks, pos)
            if l % self.block_size == 0:
                blocks.append(inp)
            save(f"v{visit:02d}_L{l:02d}", cur)
            visit += 1

        fin = attn_res_mix(blocks, cur, self.output_query, self.eps)[:, 0, :]
        fin = rms_norm(fin, self.norm, self.eps).to(torch.bfloat16)
        save("final_norm", fin)
        logits = F.linear(fin, self.unembed).float()
        logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
        save("logits", logits)
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("--tokens", default="200001,200005,9906,11,200008")
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    toks = [int(x) for x in args.tokens.split(",") if x.strip()]
    m = Inkling2Ref(args.snapshot)
    logits = m.run(toks, dump_dir=args.dump or None)
    last = logits[-1]
    vals, idxs = torch.topk(last, 5)
    print("Prefill last-row top-5:", [(int(i), round(float(v), 4)) for v, i in zip(vals, idxs)], flush=True)
    seq = list(toks)
    for step in range(args.gen):
        nxt = int(torch.argmax(logits[-1]))
        seq.append(nxt)
        print(f"gen[{step}] -> {nxt} (logit={float(logits[-1, nxt]):.4f})", flush=True)
        if step + 1 < args.gen:
            logits = m.run(seq)
    print("Full sequence:", seq)


if __name__ == "__main__":
    main()
