#!/usr/bin/env python3
"""research/21: DSpark (DeepSeek-V4.1's block drafter, the checkpoint's mtp.0-2) fine-tuned on our target's own
next-token distribution, on one 24 GB GPU.

The stages follow ref/dsv41/model.py (DSparkBlock / DSparkAttention / forward_spec / forward_head) as a batched,
differentiable forward over many block anchors at once. An anchor p of a sequence s is a draft as the engine makes it:
the window holds the drafter context rows of positions p-128 .. p-1 (main_norm(main_proj(mh))), the block is
[s[p], noise x 4] at positions p .. p+4, and block row i (Markov bias from s[p+i], teacher-forced) predicts s[p+i+1]:
the target's distribution at row p+i, softmax(head . hd[p+i]) with the bf16 head (dsrun VE_DS_FEAT_DUMP).

Trained: LoRA (rank --rank) on every dense projection (wq_a, wq_b, wkv, wo_a per group, wo_b, the shared expert,
main_proj); in full the norms, the mHC parameters, attention sinks, the routers' weights and the confidence head.
Frozen: the routed experts (the original MXFP4, dequantised per use and recomputed in the backward), the target's
embedding / head, the Markov head. Loss: KL(target || drafter) per block row (+ --ce x cross-entropy on the target's
argmax; --prefix-w: row i weighted by the previous rows' p_target(pick)) + --conf x BCE of the confidence head
against the target's probability of the drafter's pick. --qat: the dense projections run through the FP8 weights the
export writes (W + s B A requantized with the checkpoint's block scales; straight-through gradients): the FP8 export
kept ~45 % of a plain LoRA delta (in its direction) and added noise of ~80 % of its size.

    dsv41_dspark_train.py eval  <orig_dir> <data_dir> [--ckpt <dir>] [--anchors 4096]
    dsv41_dspark_train.py train <orig_dir> <data_dir> <out_dir> [--steps 3000] [--batch 512] [--lr 2e-4]
    dsv41_dspark_train.py export <orig_dir> <ckpt_dir> <out.safetensors>   merged mtp.* dense tensors, FP8 as the checkpoint

data_dir: {train,heldout}.ids + .meta.jsonl (tools/dsv41_dspark_ids.py) and {train,heldout}.mh / .hd (dsrun
VE_DS_FEAT_DUMP over those ids; .idx checked against the ids). eval prints, over held-out anchors, the leading drafts
equal to the target's argmax (greedy acceptance), the expected accepted drafts when the target samples at T = 1
(cumulative product of p_target(draft)), and the KL; per domain.
"""
import argparse
import glob
import json
import math
import os
import random
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

D, HC, BLK, WIN = 5120, 4, 5, 128
NH, HD, RD, QR, OR, G = 64, 512, 64, 1280, 1024, 8
INTER, NE, TOPK, V, MR = 2304, 128, 3, 129280, 256
EPS, HC_EPS, LIM, ROUTE_SCALE = 1e-20, 1e-6, 10.0, 1.5
NOISE, TAPS = 128799, 3
DEV = os.environ.get("DSP_DEV", "cuda")   # export also on the CPU (while a training holds the GPU)

ST_DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn,
         "F8_E8M0": torch.float8_e8m0fnu, "I8": torch.int8, "U8": torch.uint8, "F4": torch.uint8}


class ST:
    """safetensors tensors of a dir by name (memory-mapped; read on get)"""

    def __init__(self, d):
        self.t = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            mm = np.memmap(f, np.uint8, "r")
            for k, v in hdr.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[k] = (mm, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])

    def __contains__(self, k):
        return k in self.t

    def get(self, k, dev=DEV):
        mm, a, b, dt, shape = self.t[k]
        raw = torch.from_numpy(np.array(mm[a:b]))
        if dt == "F4":   # two e2m1 per byte: [N, K / 2] bytes
            return raw.reshape(shape[0], -1).to(dev)
        return raw.view(ST_DT[dt]).reshape(shape).to(dev)


def deq8(w, s):
    """FP8 [N, K] with UE8M0 scales per (bn x bk) block -> fp32"""
    N, K = w.shape
    bn, bk = -(-N // s.shape[0]), -(-K // s.shape[1])
    return w.float() * s.float().repeat_interleave(bn, 0)[:N].repeat_interleave(bk, 1)[:, :K]


FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def deq4(u, s):
    """MXFP4 [N, K / 2] bytes (low nibble first) + UE8M0 [N, K / 32] -> bf16 [N, K]"""
    t = FP4.to(u.device)
    u = u.view(torch.uint8)
    v = torch.stack([t[(u & 15).long()], t[(u >> 4).long()]], -1).flatten(-2)
    return (v * s.float().repeat_interleave(32, 1)).to(torch.bfloat16)


def quant8(w, b=32, s0=None):
    """fp32 [N, K] -> FP8 e4m3 + UE8M0 scale per b x b block (power-of-two ceil); s0: the checkpoint's scales, kept
    wherever the block still fits them (an unchanged matrix comes back bit for bit: the checkpoint's own scales are
    not always the smallest that fit)"""
    N, K = w.shape
    wp = F.pad(w, (0, -K % b, 0, -N % b))
    blk = wp.unflatten(0, (-1, b)).unflatten(-1, (-1, b))
    amax = blk.abs().amax((1, 3), keepdim=True).clamp_min(1e-30)
    m, e = torch.frexp(amax / 448.0)
    sc = torch.ldexp(torch.ones_like(amax), torch.where(m == 0.5, e - 1, e))
    if s0 is not None:
        sc = torch.maximum(sc, s0.float().to(sc.device)[:, None, :, None])
    q = (blk / sc).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.flatten(2, 3).flatten(0, 1)[:N, :K].contiguous(), sc.squeeze(3).squeeze(1).to(torch.float8_e8m0fnu)


def rms(x, w):
    xf = x.float()
    return (w.float() * xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)).to(x.dtype)


def freqs(n, dim=RD, theta=10000.0):
    f = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    a = torch.outer(torch.arange(n, dtype=torch.float32), f)
    return torch.polar(torch.ones_like(a), a)


def rope(x, fc, inverse=False):
    """x [..., RD] rotated by fc (broadcast to [..., RD/2]; not in place)"""
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)).contiguous())
    return torch.view_as_real(xc * (fc.conj() if inverse else fc)).flatten(-2).to(x.dtype)


def sinkhorn(m, sc, base, it=20):
    pre = torch.sigmoid(m[..., :HC] * sc[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(m[..., HC:2 * HC] * sc[1] + base[HC:2 * HC])
    comb = (m[..., 2 * HC:] * sc[2] + base[2 * HC:]).unflatten(-1, (HC, HC)).softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(it - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


QAT = False   # --qat: the forward through the FP8 weights the export writes (straight-through gradients)


class Lora(torch.nn.Module):
    """y = x W^T + s (x A^T) B^T; W frozen bf16 [N, K] (G groups: [G, N, K], x [..., G, K]); s0: the checkpoint's
    UE8M0 block scales of W (QAT)"""

    def __init__(self, w, r, alpha, s0=None):
        super().__init__()
        self.register_buffer("w", w.to(torch.bfloat16), persistent=False)
        self.s0 = s0
        self.r, self.s = r, alpha / max(r, 1)
        lead, (N, K) = w.shape[:-2], w.shape[-2:]
        if r:
            self.A = torch.nn.Parameter(torch.randn(*lead, r, K, device=w.device) / math.sqrt(K))
            self.B = torch.nn.Parameter(torch.zeros(*lead, N, r, device=w.device))

    def qweight(self):
        """the merged weight as the export writes it (FP8, the checkpoint's block scales where they fit: export's
        quant8), the gradient straight through to A and B"""
        w = self.merged()
        w2 = w.reshape(-1, w.shape[-1])
        with torch.no_grad():
            q, sc = quant8(w2, s0=self.s0)
            N, K = w2.shape
            wq = q.float() * sc.float().repeat_interleave(32, 0)[:N].repeat_interleave(32, 1)[:, :K]
        return (w2 + (wq - w2).detach()).view(w.shape).to(torch.bfloat16)

    def forward(self, x):
        if QAT and self.r and self.s0 is not None:
            w = self.qweight()
            return torch.einsum("...gk,gnk->...gn", x, w) if w.ndim == 3 else x @ w.T
        if self.w.ndim == 3:
            y = torch.einsum("...gk,gnk->...gn", x, self.w)
            if self.r:
                y = y + self.s * torch.einsum("...gr,gnr->...gn", torch.einsum("...gk,grk->...gr", x.float(), self.A),
                                              self.B).to(y.dtype)
            return y
        y = x @ self.w.T
        if self.r:
            y = y + (self.s * ((x.float() @ self.A.T) @ self.B.T)).to(y.dtype)
        return y

    def merged(self):
        w = self.w.float()
        if self.r:
            w = w + self.s * (self.B @ self.A)
        return w


class Experts:
    """one stage's routed experts, MXFP4 on the device; forward per expert recomputed (dequantised) in the backward"""

    def __init__(self, st, s):
        self.w = []
        for e in range(NE):
            p = f"mtp.{s}.ffn.experts.{e}"
            self.w.append(tuple((st.get(f"{p}.{m}.weight"), st.get(f"{p}.{m}.scale")) for m in ("w1", "w3", "w2")))

    def run(self, e, x):
        def f(x):
            (a, sa), (b, sb), (c, sc) = self.w[e]
            g = (x @ deq4(a, sa).T).float()
            u = (x @ deq4(b, sb).T).float()
            u, g = u.clamp(-LIM, LIM), g.clamp(max=LIM)
            return (F.silu(g) * u).to(x.dtype) @ deq4(c, sc).T
        return checkpoint(f, x, use_reentrant=False) if torch.is_grad_enabled() else f(x)


class Stage(torch.nn.Module):
    def __init__(self, st, s, r, alpha):
        super().__init__()
        p = f"mtp.{s}."
        g = lambda n: st.get(p + n)   # noqa: E731
        w8 = lambda n: deq8(g(n + ".weight"), g(n + ".scale")) if p + n + ".scale" in st else g(n + ".weight").float()  # noqa: E731
        s8 = lambda n: g(n + ".scale").float() if p + n + ".scale" in st else None  # noqa: E731
        lo = lambda n, rr=r, al=alpha, view=None: Lora(w8(n) if view is None else w8(n).view(*view), rr, al, s8(n))  # noqa: E731
        P = torch.nn.Parameter
        self.s = s
        self.attn_sink = P(g("attn.attn_sink").float())
        self.q_norm, self.kv_norm = P(g("attn.q_norm.weight").float()), P(g("attn.kv_norm.weight").float())
        self.attn_norm, self.ffn_norm = P(g("attn_norm.weight").float()), P(g("ffn_norm.weight").float())
        self.wq_a, self.wq_b = lo("attn.wq_a"), lo("attn.wq_b")
        self.wkv = lo("attn.wkv")
        self.wo_a = lo("attn.wo_a", r // 2, alpha / 2, (G, OR, NH * HD // G))
        self.wo_b = lo("attn.wo_b")
        self.sh = torch.nn.ModuleList(lo(f"ffn.shared_experts.{m}") for m in ("w1", "w3", "w2"))
        self.gate_w = P(g("ffn.gate.weight").float())
        self.register_buffer("gate_b", g("ffn.gate.bias").float(), persistent=False)
        for k in ("attn", "ffn"):
            setattr(self, f"hc_{k}_fn", P(g(f"hc_{k}_fn").float()))
            setattr(self, f"hc_{k}_base", P(g(f"hc_{k}_base").float()))
            setattr(self, f"hc_{k}_scale", P(g(f"hc_{k}_scale").float()))
        if s == 0:
            self.main_proj = lo("main_proj")
            self.main_norm = P(g("main_norm.weight").float())
        self.experts = Experts(st, s)

    def mixes(self, h, k):
        x = h.flatten(-2).float()
        m = (x @ getattr(self, f"hc_{k}_fn").T) * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
        return sinkhorn(m, getattr(self, f"hc_{k}_scale"), getattr(self, f"hc_{k}_base"))

    @staticmethod
    def pre(h, mix):
        return torch.einsum("abj,abjd->abd", mix, h.float()).to(h.dtype)

    @staticmethod
    def post(y, res, post, comb):   # out[k] = post[k] y + sum_j comb[j, k] res[j]
        return (post.unsqueeze(-1) * y.unsqueeze(-2).float() +
                torch.einsum("abjk,abjd->abkd", comb, res.float())).to(y.dtype)

    def attention(self, x, ctx_kv, ctx_ok, fc_blk):
        """x [A, B, D] block rows; ctx_kv [A, WIN, HD] (rope applied), ctx_ok [A, WIN] bool; fc_blk [A, B, RD/2]"""
        A, B, _ = x.shape
        qr = rms(self.wq_a(x), self.q_norm)
        q = self.wq_b(qr).unflatten(-1, (NH, HD))
        q = torch.cat([q[..., :-RD], rope(q[..., -RD:], fc_blk.unsqueeze(-2))], -1)
        kv = rms(self.wkv(x), self.kv_norm)
        kv = torch.cat([kv[..., :-RD], rope(kv[..., -RD:], fc_blk)], -1)
        K = torch.cat([ctx_kv, kv], 1)                                         # [A, WIN + B, HD]
        ok = torch.cat([ctx_ok, ctx_ok.new_ones(A, B)], 1)
        s = torch.einsum("abhd,akd->abhk", q.float(), K.float()) * HD ** -0.5
        s = s.masked_fill(~ok[:, None, None, :], -torch.inf)
        mx = s.amax(-1, keepdim=True).detach()
        p = torch.exp(s - mx)
        den = p.sum(-1) + torch.exp(self.attn_sink - mx.squeeze(-1))
        o = torch.einsum("abhk,akd->abhd", p.to(torch.bfloat16).float(), K.float()) / den.unsqueeze(-1)
        o = o.to(torch.bfloat16)
        o = torch.cat([o[..., :-RD], rope(o[..., -RD:], fc_blk.unsqueeze(-2), True)], -1)
        o = self.wo_a(o.reshape(A, B, G, -1))                                  # [A, B, G, OR]
        return self.wo_b(o.flatten(-2))

    def moe(self, x):
        sh = x.shape
        x = x.reshape(-1, D)
        sc = F.softplus(x.float() @ self.gate_w.T).sqrt()
        idx = (sc + self.gate_b).topk(TOPK, -1)[1]
        w = sc.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        y = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in torch.unique(idx).tolist():
            rows, slot = torch.where(idx == e)
            y = y.index_add(0, rows, self.experts.run(e, x[rows]).float() * w[rows, slot, None])
        g, u = self.sh[0](x).float(), self.sh[1](x).float()
        u, g = u.clamp(-LIM, LIM), g.clamp(max=LIM)
        y = y + self.sh[2]((F.silu(g) * u).to(x.dtype)).float()
        return y.to(x.dtype).view(sh)

    def ctx_kv(self, main_x, fc_rows):
        kv = rms(self.wkv(main_x), self.kv_norm)
        return torch.cat([kv[..., :-RD], rope(kv[..., -RD:], fc_rows)], -1)

    def forward(self, h, pre_mix, ctx_kv, ctx_ok, fc_blk):
        a_pre, a_post, a_comb = self.mixes(h, "attn")
        y = self.attention(rms(self.pre(h, pre_mix), self.attn_norm), ctx_kv, ctx_ok, fc_blk)
        h = self.post(y, h, a_post, a_comb)
        f_pre, f_post, f_comb = self.mixes(h, "ffn")
        y = self.moe(rms(self.pre(h, a_pre), self.ffn_norm))
        return self.post(y, h, f_post, f_comb), f_pre


class DSpark(torch.nn.Module):
    def __init__(self, st, r=64, alpha=64):
        super().__init__()
        self.stages = torch.nn.ModuleList(Stage(st, s, r, alpha) for s in range(3))
        self.register_buffer("embed", st.get("embed.weight").to(torch.bfloat16), persistent=False)
        # the heads in fp32 (bf16 values; TF32 GEMMs): fp32 logits as the engine's
        self.register_buffer("head", st.get("head.weight").float(), persistent=False)
        self.register_buffer("mk_embed", st.get("mtp.2.markov_head.embed.weight").to(torch.bfloat16), persistent=False)
        self.register_buffer("mk_head", st.get("mtp.2.markov_head.head.weight").float(), persistent=False)
        self.norm = torch.nn.Parameter(st.get("mtp.2.norm.weight").float())
        self.conf = torch.nn.Parameter(st.get("mtp.2.confidence_head.proj.weight").float())
        self.register_buffer("fc", freqs(1 << 17).to(DEV), persistent=False)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, mh, rows_pos, anchors, toks):
        """mh [T, 3D] bf16 context rows at positions rows_pos [T] (consecutive); anchors [A] (indices into the rows:
        the block starts at row anchors[a], the window is rows anchors-128 .. anchors-1); toks [A, B] = s[p .. p+4].
        Returns the block rows' final hidden x [A, B, D] (pre-norm) and the Markov embeddings [A, B, MR]."""
        st0 = self.stages[0]
        main_x = rms(st0.main_proj(mh), st0.main_norm)                          # [T, D]
        fc_rows = self.fc[rows_pos]
        A = anchors.shape[0]
        wi = anchors[:, None] - WIN + torch.arange(WIN, device=DEV)[None]        # [A, WIN]
        ok = wi >= 0
        wi = wi.clamp_min(0)
        fc_blk = self.fc[rows_pos[anchors][:, None] + torch.arange(BLK, device=DEV)[None]]
        ids = torch.full((A, BLK), NOISE, dtype=torch.long, device=DEV)
        ids[:, 0] = toks[:, 0]
        h = self.embed[ids].unsqueeze(2).expand(A, BLK, HC, D).contiguous()
        pre_mix = torch.zeros(A, BLK, HC, device=DEV)
        pre_mix[..., 0] = 1
        for stg in self.stages:
            kv = stg.ctx_kv(main_x, fc_rows)                                    # [T, HD]
            if torch.is_grad_enabled():   # each stage recomputed in the backward: only its inputs are kept
                h, pre_mix = checkpoint(stg, h, pre_mix, kv[wi], ok, fc_blk, use_reentrant=False)
            else:
                h, pre_mix = stg(h, pre_mix, kv[wi], ok, fc_blk)
        return Stage.pre(h, pre_mix), self.mk_embed[toks]

    def head_out(self, x, mke):
        """logits fp32 [n, V] (the Markov bias added) and the confidence logits [n] of rows x [n, D], mke [n, MR]"""
        lg = rms(x, self.norm).float() @ self.head.T + mke.float() @ self.mk_head.T
        cf = torch.cat([x.float(), mke.float()], -1) @ self.conf.T
        return lg, cf.squeeze(-1)


def row_stats(model, x, mke, hd, conf_w, ce_w=0.0, prefix_w=False):
    """per block row: KL(target || drafter), the drafter's pick equal to the target's argmax, p_target(pick); the loss
    (KL + ce_w x CE(the target's argmax) + conf_w x BCE(confidence, p_target(pick))) for the backward. prefix_w: the
    KL / CE of block row i weighted by prod_{j < i} p_target(pick_j) (a draft only counts when the ones before it were
    kept; x holds whole blocks)"""
    lg, cf = model.head_out(x, mke)
    with torch.no_grad():
        tl = hd.float() @ model.head.T
        tlp = tl.log_softmax(-1)
    lp = lg.log_softmax(-1)
    kl = (tlp.exp() * (tlp - lp)).sum(-1)
    pick = lg.argmax(-1)
    pt = tlp.gather(1, pick[:, None]).squeeze(1).exp()
    top = tl.argmax(-1)
    eq = (pick == top).float()
    bce = F.binary_cross_entropy_with_logits(cf, pt.detach(), reduction="none")
    main = kl
    if ce_w:
        main = main - ce_w * lp.gather(1, top[:, None]).squeeze(1)
    if prefix_w:
        w = pt.detach().view(-1, BLK)
        w = torch.cat([torch.ones_like(w[:, :1]), torch.cumprod(w[:, :-1], 1)], 1).reshape(-1)
        main = main * w
    return kl, eq, pt, torch.sigmoid(cf.detach()), main + conf_w * bce


def spec_stats(model, x, mke, hd):
    """per block row at sampling temperatures 0.7 / 1 (eval only): p_T(the drafter's argmax) -- what an accepted draft
    costs now (greedy drafts kept when they equal the target's sample) -- and sum_x min(p_T, q_T), a sampled draft's
    acceptance under speculative (rejection) sampling with the drafter's own distribution q_T"""
    lg, _ = model.head_out(x, mke)
    tl = hd.float() @ model.head.T
    pick = lg.argmax(-1)
    out = []
    for T in (0.7, 1.0):
        p, q = (tl / T).softmax(-1), (lg.float() / T).softmax(-1)
        out += [p.gather(1, pick[:, None]).squeeze(1), torch.minimum(p, q).sum(-1)]
    return out


class Data:
    """sequences of a part (train / heldout): ids, prompt lengths, rows of the .mh / .hd feature files"""

    def __init__(self, d, part):
        self.ids = [list(map(int, l.split())) for l in open(os.path.join(d, part + ".ids"))]
        self.meta = [json.loads(l) for l in open(os.path.join(d, part + ".meta.jsonl"))]
        lens = [int(l) for l in open(os.path.join(d, part + ".idx"))]
        assert lens == [len(s) for s in self.ids][:len(lens)], "feature dump does not match the ids"
        self.ids, self.meta = self.ids[:len(lens)], self.meta[:len(lens)]
        self.off = np.concatenate([[0], np.cumsum(lens)])
        n = int(self.off[-1])
        self.mh = np.memmap(os.path.join(d, part + ".mh"), np.uint16, "r", shape=(n, TAPS * D))
        self.hd = np.memmap(os.path.join(d, part + ".hd"), np.float16, "r", shape=(n, D))
        # anchors: the reply's positions (the first generated token on) with a full block of teacher rows
        self.anchors = [(i, p) for i, (s, m) in enumerate(zip(self.ids, self.meta))
                        for p in range(m["prompt"], len(s) - BLK + 1)]

    def batch(self, items):
        """items: (seq, p) anchors, sorted -> per sequence one span of rows; tensors on the device"""
        out = []
        by = {}
        for i, p in items:
            by.setdefault(i, []).append(p)
        for i, ps in by.items():
            ps = sorted(ps)
            r0, r1 = max(0, ps[0] - WIN), ps[-1] + BLK
            o = int(self.off[i])
            mh = torch.from_numpy(np.array(self.mh[o + r0:o + r1])).view(torch.bfloat16).to(DEV)
            pa = torch.tensor(ps, device=DEV)
            hd = torch.from_numpy(np.array(self.hd[o + r0:o + r1])).to(DEV)
            s = torch.tensor(self.ids[i][r0:r1], device=DEV)
            rel = pa - r0
            blk = rel[:, None] + torch.arange(BLK, device=DEV)[None]
            out.append(dict(seq=i, mh=mh, pos=torch.arange(r0, r1, device=DEV), anchors=rel, toks=s[blk], hd=hd[blk]))
        return out


SPEC_KEYS = ("pa07", "ov07", "pa1", "ov1")


def run(model, parts, conf_w, train, ce_w=0.0, prefix_w=False):
    """forward (+ backward) over a batch; per-row stats [n, 5] tensors (kl, eq, pt, conf) and the row count"""
    acc = {k: [] for k in ("kl", "eq", "pt", "cf", "seq") + (() if train else SPEC_KEYS)}
    n_rows = sum(int(b["anchors"].shape[0]) for b in parts) * BLK
    for b in parts:
        x, mke = model(b["mh"], b["pos"], b["anchors"], b["toks"])
        A = x.shape[0]
        x, mke, hd = x.reshape(-1, D), mke.reshape(-1, MR), b["hd"].reshape(-1, D)
        ch, total = 102 * BLK, 0   # whole blocks per chunk (prefix_w)
        for c in range(0, x.shape[0], ch):
            if train:
                kl, eq, pt, cf, loss = checkpoint(row_stats, model, x[c:c + ch], mke[c:c + ch], hd[c:c + ch], conf_w,
                                                  ce_w, prefix_w, use_reentrant=False)
                total = total + loss.sum() / n_rows
            else:
                kl, eq, pt, cf, _ = row_stats(model, x[c:c + ch], mke[c:c + ch], hd[c:c + ch], conf_w)
                for k, v in zip(SPEC_KEYS, spec_stats(model, x[c:c + ch], mke[c:c + ch], hd[c:c + ch])):
                    acc[k].append(v.float())
            for k, v in (("kl", kl), ("eq", eq), ("pt", pt), ("cf", cf)):
                acc[k].append(v.detach().float())
        if train:
            total.backward()
        acc["seq"] += [b["seq"]] * A
    return {k: (torch.cat(v).view(-1, BLK).cpu() if k != "seq" else v) for k, v in acc.items()}


def summarize(stats, meta=None):
    eq, pt = stats["eq"], stats["pt"]
    lead = torch.cumprod(eq, 1).sum(1)                  # greedy: leading drafts equal to the target's argmax
    expt = torch.cumprod(pt, 1).sum(1)                  # sampling at T = 1: expected accepted drafts
    out = {"anchors": len(lead), "greedy": round(lead.mean().item(), 3), "sampled": round(expt.mean().item(), 3),
           "kl": round(stats["kl"].mean().item(), 4), "kl_pos": [round(v, 3) for v in stats["kl"].mean(0).tolist()],
           "eq_pos": [round(v, 3) for v in eq.mean(0).tolist()],
           "conf_err": round((stats["cf"] - pt).abs().mean().item(), 3)}
    # expected accepted drafts of 5 when sampling (teacher-forced estimate): greedy drafts kept when equal to the
    # target's sample (now) against speculative sampling of drafts from the drafter's distribution
    sp = {k: torch.cumprod(stats[k], 1).sum(1) for k in SPEC_KEYS if k in stats}
    for k, v in sp.items():
        out[k] = round(v.mean().item(), 3)
    if meta is not None:
        dom = {}
        for j, s in enumerate(stats["seq"]):
            k = meta[s]["domain"] + "/" + meta[s]["lang"]
            dom.setdefault(k, []).append(j)
        out["by_domain"] = {k: (len(v), round(lead[v].mean().item(), 2), round(expt[v].mean().item(), 2))
                                + tuple(round(sp[n][v].mean().item(), 2) for n in SPEC_KEYS if n in sp)
                            for k, v in sorted(dom.items()) if len(v) >= 50}
    return out


def evaluate(model, data, n, seed=0, conf_w=0.0, bs=256):
    rng = random.Random(seed)
    items = rng.sample(data.anchors, min(n, len(data.anchors)))
    allst = None
    model.eval()
    with torch.no_grad():
        for c in range(0, len(items), bs):
            st = run(model, data.batch(items[c:c + bs]), conf_w, False)
            allst = st if allst is None else {k: (torch.cat([allst[k], st[k]]) if k != "seq" else allst[k] + st[k])
                                              for k in st}
    return summarize(allst, data.meta)


def load(orig, ckpt=None, r=64, alpha=64):
    st = ST(orig)
    t0 = time.time()
    model = DSpark(st, r, alpha)
    if ckpt:
        sd = torch.load(os.path.join(ckpt, "trainable.pt"), map_location=DEV)
        missing = model.load_state_dict(sd, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
    print(f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB, "
          f"{sum(p.numel() for p in model.trainable()) / 1e6:.1f}M trainable", flush=True)
    return model


def cmd_eval(a):
    model = load(a.orig, a.ckpt, a.rank, a.alpha)
    print(json.dumps(evaluate(model, Data(a.data, a.part), a.anchors)), flush=True)


def cmd_check(a):
    """the engine's block drafts (dsrun VE_DS_DRAFT_DUMP: <prefix>.mh, <prefix>.drafts) against this forward's: each
    cut's block from the window of rows < p, the Markov chain on its own picks (as at inference)"""
    model = load(a.orig, a.ckpt, a.rank, a.alpha)
    mh = torch.from_numpy(np.fromfile(a.data + ".mh", np.uint16).reshape(-1, TAPS * D)).view(torch.bfloat16).to(DEV)
    cuts = [[float(x) for x in l.split()] for l in open(a.data + ".drafts") if l.strip()]
    agree = first = 0
    with torch.no_grad():
        for c in cuts:
            p, tok = int(c[0]), int(c[1])
            ours, ocf = [int(x) for x in c[2:2 + BLK]], c[2 + BLK:2 + 2 * BLK]
            r0 = max(0, p - WIN)
            rows = torch.cat([mh[r0:p], mh.new_zeros(BLK, TAPS * D)])   # rows >= p are not read (the window is < p)
            x, _ = model(rows, torch.arange(r0, p + BLK, device=DEV), torch.tensor([p - r0], device=DEV),
                         torch.tensor([[tok] * BLK], device=DEV))
            prev, picks, cfs = tok, [], []
            for i in range(BLK):
                lg, cf = model.head_out(x[0, i:i + 1], model.mk_embed[torch.tensor([prev], device=DEV)])
                prev = int(lg.argmax(-1))
                picks.append(prev); cfs.append(torch.sigmoid(cf).item())
            k = 0
            while k < BLK and picks[k] == ours[k]:
                k += 1
            agree += k; first += picks[0] == ours[0]
            print(f"p {p:5d}: torch {picks} engine {ours} agree {k}; conf {' '.join(f'{v:.3f}' for v in cfs)} / "
                  f"{' '.join(f'{v:.3f}' for v in ocf)}", flush=True)
    print(f"leading drafts equal: {agree} of {BLK * len(cuts)}; first equal {first} of {len(cuts)}")


def cmd_train(a):
    model = load(a.orig, a.ckpt, a.rank, a.alpha)
    tr, ho = Data(a.data, "train"), Data(a.data, "heldout")
    print(f"train {len(tr.ids)} sequences, {len(tr.anchors)} anchors; heldout {len(ho.ids)}, {len(ho.anchors)}",
          flush=True)
    os.makedirs(a.out, exist_ok=True)
    lora = [p for n, p in model.named_parameters() if n.endswith((".A", ".B"))]
    full = [p for n, p in model.named_parameters() if not n.endswith((".A", ".B"))]
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": full, "lr": a.lr * a.full_lr}],
                            betas=(0.9, 0.98), weight_decay=0.0)
    base = evaluate(model, ho, a.eval_anchors)
    print("step 0 heldout", json.dumps(base), flush=True)
    best = base[a.select]
    rng = random.Random(a.seed)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr_f = min(1.0, step / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps))))
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = (a.lr if gi == 0 else a.lr * a.full_lr) * lr_f
        model.train()
        # anchors from a few sequences per step: spans of nearby anchors share their context rows
        items = []
        while len(items) < a.batch:
            i, p = rng.choice(tr.anchors)
            span = [(i, q) for q in range(p, min(p + a.span, len(tr.ids[i]) - BLK + 1))]
            items += rng.sample(span, min(len(span), a.batch // a.seqs, a.batch - len(items)))
        st = run(model, tr.batch(items), a.conf, True, a.ce, a.prefix_w)
        torch.nn.utils.clip_grad_norm_(model.trainable(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % a.log == 0:
            sm = summarize(st)
            print(f"step {step}: kl {sm['kl']:.4f} greedy {sm['greedy']:.3f} sampled {sm['sampled']:.3f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} {(time.time() - t0) / step:.2f} s/step "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, ho, a.eval_anchors)
            print(f"step {step} heldout", json.dumps(ev), flush=True)
            sd = {n: p.detach() for n, p in model.named_parameters()}
            torch.save(sd, os.path.join(a.out, "trainable.last.pt"))
            torch.save(sd, os.path.join(a.out, f"trainable.s{step}.pt"))     # best by greedy may be another step
            if ev[a.select] > best:
                best = ev[a.select]
                torch.save(sd, os.path.join(a.out, "trainable.pt"))
                json.dump({"step": step, "heldout": ev, "base": base, "args": vars(a)},
                          open(os.path.join(a.out, "best.json"), "w"), indent=1)
    print(f"TRAIN_DONE best {a.select} {best:.3f} (base {base[a.select]:.3f})", flush=True)


def cmd_export(a):
    """merged dense tensors of the three stages as the checkpoint stores them (FP8 + UE8M0 32 x 32 / fp32 / bf16)"""
    st = ST(a.orig)
    model = load(a.orig, a.ckpt, a.rank, a.alpha)
    out = {}
    for s, stg in enumerate(model.stages):
        p = f"mtp.{s}."
        lin = {"attn.wq_a": stg.wq_a, "attn.wq_b": stg.wq_b, "attn.wkv": stg.wkv, "attn.wo_b": stg.wo_b,
               "ffn.shared_experts.w1": stg.sh[0], "ffn.shared_experts.w3": stg.sh[1], "ffn.shared_experts.w2": stg.sh[2],
               "attn.wo_a": stg.wo_a}
        if s == 0:
            lin["main_proj"] = stg.main_proj
        for n, m in lin.items():
            w = m.merged()
            if n == "attn.wo_a":
                w = w.reshape(G * OR, -1)
            q, sc = quant8(w, s0=st.get(p + n + ".scale"))
            ref = st.t[p + n + ".scale"][4]
            assert list(sc.shape) == ref, (n, sc.shape, ref)
            out[p + n + ".weight"], out[p + n + ".scale"] = q.cpu(), sc.cpu()
        for n, v in (("attn.attn_sink", stg.attn_sink), ("attn.q_norm.weight", stg.q_norm), ("attn.kv_norm.weight", stg.kv_norm),
                     ("attn_norm.weight", stg.attn_norm), ("ffn_norm.weight", stg.ffn_norm), ("ffn.gate.weight", stg.gate_w),
                     ("hc_attn_fn", stg.hc_attn_fn), ("hc_attn_base", stg.hc_attn_base), ("hc_attn_scale", stg.hc_attn_scale),
                     ("hc_ffn_fn", stg.hc_ffn_fn), ("hc_ffn_base", stg.hc_ffn_base), ("hc_ffn_scale", stg.hc_ffn_scale)) + \
                (((("main_norm.weight", stg.main_norm),) if s == 0 else ())):
            out[p + n] = v.detach().to(ST_DT[st.t[p + n][3]]).cpu()
    out["mtp.2.norm.weight"] = model.norm.detach().to(ST_DT[st.t["mtp.2.norm.weight"][3]]).cpu()
    out["mtp.2.confidence_head.proj.weight"] = model.conf.detach().to(
        ST_DT[st.t["mtp.2.confidence_head.proj.weight"][3]]).cpu()
    from safetensors.torch import save_file
    save_file(out, a.out_file)
    print(f"{len(out)} tensors -> {a.out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "train", "export", "check"])
    ap.add_argument("orig")
    ap.add_argument("data", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=64)
    ap.add_argument("--anchors", type=int, default=4096)
    ap.add_argument("--part", default="heldout", help="eval: the part to evaluate")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seqs", type=int, default=4, help="sequences per step (anchors come in spans)")
    ap.add_argument("--span", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--full-lr", type=float, default=0.05, help="lr factor of the fully trained parameters")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--ce", type=float, default=0.0, help="weight of a cross-entropy on the target's argmax")
    ap.add_argument("--prefix-w", action="store_true", help="weight block rows by the previous drafts' p_target")
    ap.add_argument("--select", default="sampled", choices=["sampled", "greedy"], help="best checkpoint by")
    ap.add_argument("--qat", action="store_true", help="train / eval through the exported FP8 weights")
    ap.add_argument("--log", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-anchors", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    global QAT
    QAT = a.qat
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.cmd == "eval":
        a.data = a.data
        cmd_eval(a)
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "train":
        cmd_train(a)
    else:
        a.ckpt, a.out_file = a.data, a.out
        cmd_export(a)


if __name__ == "__main__":
    main()
