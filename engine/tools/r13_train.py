#!/usr/bin/env python3
"""research/13: train our own block drafter for GLM-5.3-Flash in the DFlash2 layout (research/14 spec), from scratch.

The result loads unchanged in the engine (VE_DFLASH=<out>, VE_DFLASH_TARGET=<BF16 snapshot>): same tensor names and
shapes, no lm_head (the engine takes the target's). Never initialised from DFlash2's weights (CC BY-NC-ND).

Data (research/13 plan, steps 1-2):
  <ids>   r13_ids.py output: one sequence per line (prompt + reply ids), with <ids>.meta.jsonl (prompt length)
  <taps>  grun --multi <ids> --gen 1 --no-draft with VE_TAP_DUMP=<taps>: taps.f8 [rows][5][4096] fp8 e4m3,
          taps.sc [rows][5] f32 scales, taps.pos (pos0, R) per step. Steps with pos0 0 start a sequence; sequences are
          matched to the id lines by length in order (the warm-up prompt and calibration steps match none;
          a sequence may run up to 16 rows past its line).

Training (the DFlash recipe; DFlash2's own details are unpublished):
  - a segment of --seg positions in a reply; --anchors anchor positions in it. Block b = [t_a, MASK x (B-1)] at
    positions a..a+B-1; rows 1..B-1 predict the target's tokens there (its own sampled reply).
  - context: the projected taps of positions < a within the window (q - p <= 2047), as K/V of every layer.
  - loss: CE per row, weight exp(-(i-1) / gamma); the selector: CE over the 16 candidates of each row on the true
    token (teacher-forced predecessor), on detached drafter outputs (a pure re-ranker).
  - held-out: per-row top-1 accuracy, and the mean accepted length of the selector walk against the reply's tokens.

    r13_train.py <bf16_snapshot> <ids> <taps> <out> [--heldout-ids .. --heldout-taps ..] [--steps N] ...
    r13_train.py --selftest   # tiny shapes on random data (CPU ok)
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

NTAP, TAPS, MASK, WIN = 5, [5, 14, 24, 33, 42], 154856, 2047
FLEX = None   # --flex: torch.compile'd flex_attention (block-sparse mask) instead of SDPA's dense-mask math path


# ---------------------------------------------------------------------------------------------------------- model
def rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, pos, theta=10000.0):
    """x [..., n, heads, hd], pos [n]: NeoX rotate-half (dims j, j + hd/2)."""
    hd = x.shape[-1]
    inv = theta ** (-torch.arange(0, hd // 2, device=x.device, dtype=torch.float32) * 2 / hd)
    ang = pos.float()[:, None] * inv[None]
    cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = x[..., : hd // 2].float(), x[..., hd // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


class Conv(torch.nn.Module):
    """Two-tap grouped dynamic conv along the block-row axis (spec 3.4): base [side, tap, D] + projection [1024, D]."""

    def __init__(s, D, groups):
        super().__init__()
        s.D, s.G = D, groups
        base = torch.zeros(2, 2, D)
        base[:, 0] = 1.0
        s.base_kernel = torch.nn.Parameter(base)
        s.kernel_projection = torch.nn.Linear(D, 4 * groups, bias=False)
        torch.nn.init.zeros_(s.kernel_projection.weight)

    def kdyn(s, u):
        return s.kernel_projection(u)

    def forward(s, y, kd, side, B):
        """y [nb*B, D]; kd [nb*B, 4G] laid out [side 2][tap 2][group]"""
        k = kd.view(-1, 2, 2, s.G)[:, side].repeat_interleave(s.D // s.G, -1)   # [rows, tap, D]
        c0 = s.base_kernel[side, 0] + k[:, 0]
        c1 = s.base_kernel[side, 1] + k[:, 1]
        yb = y.view(-1, B, s.D)
        prev = torch.cat([torch.zeros_like(yb[:, :1]), yb[:, :-1]], 1).view_as(y)
        return (c0.float() * y.float() + c1.float() * prev.float()).to(y.dtype)


class Layer(torch.nn.Module):
    def __init__(s, D, H, HKV, HD, Fm, G):
        super().__init__()
        s.H, s.HKV, s.HD = H, HKV, HD
        s.input_layernorm = torch.nn.Parameter(torch.ones(D))
        s.post_attention_layernorm = torch.nn.Parameter(torch.ones(D))
        s.q_norm = torch.nn.Parameter(torch.ones(HD))
        s.k_norm = torch.nn.Parameter(torch.ones(HD))
        s.q_proj = torch.nn.Linear(D, H * HD, bias=False)
        s.k_proj = torch.nn.Linear(D, HKV * HD, bias=False)
        s.v_proj = torch.nn.Linear(D, HKV * HD, bias=False)
        s.o_proj = torch.nn.Linear(H * HD, D, bias=False)
        s.gate_proj = torch.nn.Linear(D, Fm, bias=False)
        s.up_proj = torch.nn.Linear(D, Fm, bias=False)
        s.down_proj = torch.nn.Linear(Fm, D, bias=False)
        s.attention_conv = Conv(D, G)
        s.mlp_conv = Conv(D, G)

    def ctx_kv(s, c, pos):
        k = rope(rms(s.k_proj(c).view(len(c), s.HKV, s.HD), s.k_norm), pos)
        return k, s.v_proj(c).view(len(c), s.HKV, s.HD)

    def forward(s, x, pos, kc, vc, mask, B):
        n = len(x)
        u = rms(x, s.input_layernorm)
        kd = s.attention_conv.kdyn(u)
        u2 = s.attention_conv(u, kd, 0, B)
        q = rope(rms(s.q_proj(u2).view(n, s.H, s.HD), s.q_norm), pos)
        k = rope(rms(s.k_proj(u2).view(n, s.HKV, s.HD), s.k_norm), pos)
        v = s.v_proj(u2).view(n, s.HKV, s.HD)
        K = torch.cat([kc, k], 0).transpose(0, 1)   # [HKV, keys, HD]
        V = torch.cat([vc, v], 0).transpose(0, 1)
        if FLEX is not None and not isinstance(mask, torch.Tensor):
            a = FLEX(q.transpose(0, 1)[None], K[None], V[None], block_mask=mask, enable_gqa=True)
        else:
            a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], K[None], V[None], attn_mask=mask[None, None],
                                               enable_gqa=True)
        a = a[0].transpose(0, 1).reshape(n, -1)
        x = x + s.attention_conv(s.o_proj(a), kd, 1, B)
        u = rms(x, s.post_attention_layernorm)
        kd = s.mlp_conv.kdyn(u)
        u2 = s.mlp_conv(u, kd, 0, B)
        m = s.down_proj(F.silu(s.gate_proj(u2)) * s.up_proj(u2))
        return x + s.mlp_conv(m, kd, 1, B)


class Drafter(torch.nn.Module):
    def __init__(s, D=4096, H=32, HKV=8, HD=128, Fm=12288, NL=5, V=154880, rank=256):
        super().__init__()
        s.D = D
        s.layers = torch.nn.ModuleList([Layer(D, H, HKV, HD, Fm, D // 16) for _ in range(NL)])
        s.fc = torch.nn.Linear(NTAP * D, D, bias=False)
        s.hidden_norm = torch.nn.Parameter(torch.ones(D))
        s.norm = torch.nn.Parameter(torch.ones(D))
        s.hidden_projection = torch.nn.Linear(D, rank, bias=False)
        s.predecessor_codebook = torch.nn.Parameter(torch.randn(V, rank) * 0.02)
        s.successor_codebook = torch.nn.Parameter(torch.randn(V, rank) * 0.02)
        kps = {id(L.attention_conv.kernel_projection) for L in s.layers} | {id(L.mlp_conv.kernel_projection) for L in s.layers}
        for mod in s.modules():   # the conv projections stay zero: the convs start as the identity
            if isinstance(mod, torch.nn.Linear) and id(mod) not in kps:
                torch.nn.init.normal_(mod.weight, std=0.02)

    def forward(s, feats, cpos, ids, bpos, mask, B, embed):
        """feats [nc, 5D] context taps at positions cpos; ids / bpos [nb*B] block rows; mask [nb*B, nc + nb*B]"""
        c = rms(s.fc(feats), s.hidden_norm)
        x = F.embedding(ids, embed)
        for L in s.layers:
            kc, vc = L.ctx_kv(c, cpos)
            x = L(x, bpos, kc, vc, mask, B)
        return rms(x, s.norm)

    def state(s):
        """the DFlash2 checkpoint's tensor names"""
        out = {}
        for l, L in enumerate(s.layers):
            p = f"layers.{l}."
            out[p + "input_layernorm.weight"] = L.input_layernorm
            out[p + "post_attention_layernorm.weight"] = L.post_attention_layernorm
            out[p + "self_attn.q_norm.weight"] = L.q_norm
            out[p + "self_attn.k_norm.weight"] = L.k_norm
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out[p + f"self_attn.{n}.weight"] = getattr(L, n).weight
            for n in ("gate_proj", "up_proj", "down_proj"):
                out[p + f"mlp.{n}.weight"] = getattr(L, n).weight
            for n in ("attention_conv", "mlp_conv"):
                out[p + f"{n}.base_kernel"] = getattr(L, n).base_kernel
                out[p + f"{n}.kernel_projection.weight"] = getattr(L, n).kernel_projection.weight
        out["fc.weight"] = s.fc.weight
        out["hidden_norm.weight"] = s.hidden_norm
        out["norm.weight"] = s.norm
        out["candidate_selector.hidden_projection.weight"] = s.hidden_projection.weight
        out["candidate_selector.predecessor_codebook"] = s.predecessor_codebook
        out["candidate_selector.successor_codebook"] = s.successor_codebook
        return out


def selector_scores(m, h, U, cand, prev):
    """S(prev, c) = U[c] + sum_j A[prev, j] hp[j] Bc[cand_c, j] per row: h [n, D], U / cand [n, 16], prev [n]"""
    hp = m.hidden_projection(h).float()
    A = m.predecessor_codebook[prev].float()
    Bc = m.successor_codebook[cand].float()
    return U + torch.einsum("nr,nkr->nk", A * hp, Bc)


# ----------------------------------------------------------------------------------------------------------- data
class TapSet:
    """the id lines of r13_ids.py matched to a VE_TAP_DUMP dump"""

    def __init__(s, ids_path, taps_dir, D):
        s.D = D
        lines = [list(map(int, l.split())) for l in open(ids_path) if l.strip()]
        meta = [json.loads(l) for l in open(ids_path[: -len(".ids")] + ".meta.jsonl")]
        pos = np.fromfile(os.path.join(taps_dir, "taps.pos"), dtype=np.int32).reshape(-1, 2)
        seqs, row = [], 0   # (first row, length) of each run of steps from pos0 0
        for p0, R in pos:
            if p0 == 0:
                seqs.append([row, 0])
            if seqs and p0 == seqs[-1][1]:
                seqs[-1][1] += R
            row += R
        s.rows = row
        s.q = np.memmap(os.path.join(taps_dir, "taps.f8"), dtype=np.uint8, mode="r", shape=(row, NTAP, D))
        s.sc = np.fromfile(os.path.join(taps_dir, "taps.sc"), dtype=np.float32).reshape(row, NTAP)
        hf = os.path.join(taps_dir, "hfin.f16")   # the target's final-normed hidden per row (teacher distribution)
        s.hf = np.memmap(hf, dtype=np.float16, mode="r", shape=(row, D)) if os.path.exists(hf) else None
        s.items, j = [], 0   # (ids, prompt length, first tap row)
        for r0, n in seqs:
            if j < len(lines) and 0 <= n - len(lines[j]) <= 16:   # (+ a decode step, if one ran)
                s.items.append((lines[j], meta[j]["prompt"], r0))
                j += 1
        print(f"tapset {ids_path}: {len(lines)} lines, {len(seqs)} dumped sequences, {len(s.items)} matched, "
              f"{sum(len(i[0]) for i in s.items) / 1e6:.2f}M tokens, teacher hidden {'yes' if s.hf is not None else 'no'}")

    def hfin(s, i, pos, dev):
        """the target's final-normed hidden at positions pos (any shape) of sequence i, bf16"""
        _, _, r0 = s.items[i]
        p = pos.cpu().numpy()
        h = torch.from_numpy(np.ascontiguousarray(s.hf[r0 + p.reshape(-1)])).to(dev)
        return h.view(*p.shape, s.D).to(torch.bfloat16)

    def feats(s, i, a, b, dev):
        _, _, r0 = s.items[i]
        q = torch.from_numpy(np.ascontiguousarray(s.q[r0 + a: r0 + b])).to(dev)
        sc = torch.from_numpy(s.sc[r0 + a: r0 + b]).to(dev)
        f = q.view(torch.float8_e4m3fn).float() * sc[..., None]
        return f.view(b - a, NTAP * s.D).to(torch.bfloat16)


def make_batch(ts, i, B, seg, anchors, dev, rng):
    """a segment of sequence i's reply with up to `anchors` anchors: context rows, block rows, mask, targets"""
    ids, plen, _ = ts.items[i]
    L = len(ids)
    lo, hi = max(plen, 1), L - B   # anchor a: t_a known, targets a+1 .. a+B-1 inside the sequence
    if hi <= lo:
        return None
    s0 = rng.randrange(lo, hi)
    s1 = min(hi, s0 + seg)
    an = sorted(rng.sample(range(s0, s1), min(anchors, s1 - s0)))
    c0 = max(0, an[0] - WIN)
    c1 = an[-1]   # context positions c0 .. c1-1
    feats = ts.feats(i, c0, c1, dev)
    cpos = torch.arange(c0, c1, device=dev)
    nb, nc = len(an), c1 - c0
    a_t = torch.tensor(an, device=dev)
    bpos = (a_t[:, None] + torch.arange(B, device=dev)[None]).reshape(-1)
    idt = torch.tensor(ids, device=dev)
    bids = torch.full((nb, B), MASK, device=dev)
    bids[:, 0] = idt[a_t]
    tgt = idt[bpos.view(nb, B)[:, 1:]]   # [nb, B-1]
    qa = a_t.repeat_interleave(B)
    ctx_ok = (cpos[None] < qa[:, None]) & (bpos[:, None] - cpos[None] <= WIN)
    blk = torch.arange(nb, device=dev).repeat_interleave(B)
    if FLEX is not None and dev.type == "cuda":
        from torch.nn.attention.flex_attention import create_block_mask

        def mod(b, h, q, kv):
            kc, kb = kv.clamp(max=nc - 1), (kv - nc).clamp(min=0)
            ctx = (cpos[kc] < qa[q]) & (bpos[q] - cpos[kc] <= WIN)
            return torch.where(kv < nc, ctx, blk[q] == blk[kb])
        mask = create_block_mask(mod, None, None, nb * B, nc + nb * B, device=dev)
    else:
        mask = torch.cat([ctx_ok, blk[:, None] == blk[None]], 1)
    # teacher: the target's hidden at a+i-1 gives its distribution for the token at a+i (row i)
    th = ts.hfin(i, bpos.view(nb, B)[:, :-1], dev) if getattr(ts, "hf", None) is not None else None
    return feats, cpos, bids.reshape(-1), bpos, mask, tgt, bids[:, 0], th


# ------------------------------------------------------------------------------------------------------- training
def losses(m, batch, B, embed, lm_head, gamma, topk=16, ce_w=1.0, kl_w=0.0):
    """per row: ce_w x CE on the sampled token + kl_w x KL(teacher || drafter) when the batch has the teacher hidden"""
    feats, cpos, bids, bpos, mask, tgt, anchor, th = batch
    nb = len(tgt)
    h = m(feats, cpos, bids, bpos, mask, B, embed).view(nb, B, -1)[:, 1:]   # [nb, B-1, D]
    logits = (h @ lm_head.T).float()   # [nb, B-1, V]
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view(nb, B - 1)
    per = ce_w * ce
    kl, t_top1 = None, float("nan")
    if th is not None and kl_w > 0:
        with torch.no_grad():
            tl = F.log_softmax((th @ lm_head.T).float(), -1)
            t_top1 = (tl.argmax(-1) == tgt).float().mean().item()   # alignment check: high (~0.6-0.8), not ~0
        kl = (tl.exp() * (tl - F.log_softmax(logits, -1))).sum(-1)   # [nb, B-1]
        del tl
        per = per + kl_w * kl
    w = torch.exp(-torch.arange(B - 1, device=h.device) / gamma)
    loss_d = (per * w).sum(1).mean() / w.sum()
    # selector on detached outputs: teacher-forced predecessor (anchor, then the true tokens)
    U, cand = logits.detach().topk(topk, -1)
    prev = torch.cat([anchor[:, None], tgt[:, :-1]], 1)
    S = selector_scores(m, h.detach().reshape(-1, h.shape[-1]), U.reshape(-1, topk), cand.reshape(-1, topk),
                        prev.reshape(-1))
    hit = cand.reshape(-1, topk) == tgt.reshape(-1, 1)
    has = hit.any(1)
    loss_s = F.cross_entropy(S[has], hit[has].float().argmax(1)) if has.any() else S.sum() * 0
    with torch.no_grad():
        top1 = (logits.argmax(-1) == tgt).float().mean(0)   # [B-1]
        # the selector walk (greedy) from the anchor, accepted length against the true tokens
        p, acc, alive = anchor, torch.zeros(nb, device=h.device), torch.ones(nb, dtype=torch.bool, device=h.device)
        for e in range(B - 1):
            Se = selector_scores(m, h[:, e], U[:, e], cand[:, e], p)
            d = cand[:, e].gather(1, Se.argmax(1, keepdim=True))[:, 0]
            alive &= d == tgt[:, e]
            acc += alive.float()
            p = d
    return loss_d, loss_s, top1, acc.mean(), (kl.mean().item() if kl is not None else float("nan"), t_top1)


def evaluate(m, ts, B, embed, lm_head, gamma, dev, args, n=64):
    rng = random.Random(1234)
    m.eval()
    t1, ac, k, kls, tts = 0, 0, 0, 0.0, 0.0
    # grad stays on: under no_grad inductor lowers the compiled flex_attention to its inference template, which has no
    # valid choice on GB10 (NoValidChoicesError, night 4); with grad on, eval reuses the training graphs
    with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
        for _ in range(n):
            b = make_batch(ts, rng.randrange(len(ts.items)), B, args.seg, args.anchors, dev, rng)
            if b is None:
                continue
            _, _, top1, acc, (kl, tt) = losses(m, b, B, embed, lm_head, gamma, kl_w=1.0)
            t1, ac, k, kls, tts = t1 + top1, ac + acc, k + 1, kls + kl, tts + tt
    m.train()
    if tts == tts:
        print(f"  (teacher top-1 = sampled token: {tts / max(k, 1):.3f})")
    return (t1 / max(k, 1)).tolist(), float(ac / max(k, 1)), kls / max(k, 1)


def save(m, out, B, step):
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    save_file({k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in m.state().items()},
              os.path.join(out, "model.safetensors"))
    cfg = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": m.D, "num_hidden_layers": 5,
           "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288,
           "vocab_size": 154880, "rms_norm_eps": 1e-5, "sliding_window": WIN + 1, "is_causal": False,
           "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
           "dflash_config": {"block_size": B, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": MASK,
                             "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": TAPS},
           "slipstream": {"trained_by": "engine/tools/r13_train.py", "step": step,
                       "note": "own weights, trained from scratch on GLM-5.3-Flash (MIT) outputs"}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)


def load_target(snap, dev):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        with safe_open(os.path.join(snap, idx[name]), "pt", device="cpu") as f:
            out[name] = f.get_tensor(name).to(torch.bfloat16).to(dev)
    return out["model.language_model.embed_tokens.weight"], out["lm_head.weight"]


def selftest():
    torch.manual_seed(0)
    D, V, B = 64, 512, 8
    m = Drafter(D=D, H=4, HKV=2, HD=16, Fm=128, NL=2, V=V, rank=8)
    embed, lm_head = torch.randn(V, D) * 0.1, torch.randn(V, D) * 0.1
    global MASK
    MASK = V - 1

    class Fake:
        items = [(list(np.random.randint(0, V - 1, 300)), 40, 0)]

        hf = True

        def feats(self, i, a, b, dev):
            return torch.randn(b - a, NTAP * D)

        def hfin(self, i, pos, dev):
            return torch.randn(*pos.shape, D)
    rng = random.Random(0)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for it in range(3):
        b = make_batch(Fake(), 0, B, 64, 16, torch.device("cpu"), rng)
        ld, ls, top1, acc, (kl, _) = losses(m, b, B, embed, lm_head, 4.0, topk=4, ce_w=0.1, kl_w=1.0)
        assert kl == kl and kl >= 0
        (ld + ls).backward()
        opt.step()
        opt.zero_grad()
        print(f"selftest {it}: loss {ld.item():.3f} sel {ls.item():.3f} top1 {top1.mean().item():.3f} acc {acc.item():.2f}")
    feats, cpos, bids, bpos, mask, tgt, _, _ = b
    assert mask.shape == (len(bids), len(cpos) + len(bids)) and tgt.shape[1] == B - 1
    assert not mask[0, len(cpos):][B:].any() and mask[0, len(cpos):][:B].all()   # block 0 sees only its own rows
    print("selftest ok;", len(m.state()), "tensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", nargs="?")
    ap.add_argument("ids", nargs="?")
    ap.add_argument("taps", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--heldout-ids")
    ap.add_argument("--heldout-taps")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--seg", type=int, default=2048, help="positions per segment (anchors drawn from them)")
    ap.add_argument("--anchors", type=int, default=256, help="blocks per step")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=0, help="a time budget instead: the cosine runs over wall time")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--gamma", type=float, default=4.0, help="row weight exp(-(i-1)/gamma)")
    ap.add_argument("--ce", type=float, default=1.0, help="weight of CE on the sampled token")
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL to the target's distribution (needs hfin.f16)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", help="start from these weights (ours)")
    ap.add_argument("--eval-only", help="only evaluate these weights on the held-out set (e.g. DFlash2 as the baseline "
                                        "to beat, and a check that this forward matches the spec; never trained on)")
    ap.add_argument("--flex", action="store_true", help="flex_attention (compiled) for the block / context mask")
    ap.add_argument("--compile", action="store_true", help="torch.compile each drafter layer (fuses the norms / RoPE / convs)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--profile", action="store_true", help="10 warm-up steps, then 5 profiled ones: a kernel table")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    dev = torch.device("cuda")
    if a.flex:
        global FLEX
        from torch.nn.attention.flex_attention import flex_attention
        FLEX = torch.compile(flex_attention, dynamic=True)
    embed, lm_head = load_target(a.snapshot, dev)
    lm_head.requires_grad_(False)
    embed.requires_grad_(False)
    m = Drafter().to(dev)
    if a.resume or a.eval_only:
        from safetensors.torch import load_file
        sd = load_file(os.path.join(a.resume or a.eval_only, "model.safetensors"))
        with torch.no_grad():
            for k, p in m.state().items():
                p.copy_(sd[k])
    if a.compile:
        for L in m.layers:
            L.compile(dynamic=True)
    print(f"drafter {sum(p.numel() for p in m.parameters()) / 1e9:.3f}B parameters")
    ho = TapSet(a.heldout_ids, a.heldout_taps, m.D) if a.heldout_ids else None
    if a.eval_only:
        t1, acc_h, kl_h = evaluate(m, ho, a.block, embed, lm_head, a.gamma, dev, a, n=256)
        print(f"EVAL {a.eval_only}: heldout accept {acc_h:.3f} kl {kl_h:.3f} top1 {' '.join(f'{x:.3f}' for x in t1)}")
        return
    ts = TapSet(a.ids, a.taps, m.D)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    rng = random.Random(0)
    # sequences weighted by reply length (anchors are reply positions)
    wts = [max(0, len(i[0]) - i[1] - a.block) for i in ts.items]
    t0, run = time.time(), [0.0, 0.0, 0.0, 0.0]
    if a.profile:
        a.steps, a.eval_every = 15, 10**9
        prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
        tm = {"data": 0.0, "fwd": 0.0, "bwd": 0.0, "opt": 0.0}

        def tick(k, t):
            torch.cuda.synchronize()
            if step > 10:
                tm[k] += time.time() - t
            return time.time()
    step, last, best = 0, False, -1.0
    while not last:
        step += 1
        frac = (time.time() - t0) / (a.minutes * 60) if a.minutes else step / a.steps
        last = frac >= 1.0
        lr = a.lr * min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        if a.profile and step == 11:
            prof.start()
        tq = time.time()
        b = None
        while b is None:
            b = make_batch(ts, rng.choices(range(len(ts.items)), wts)[0], a.block, a.seg, a.anchors, dev, rng)
        if a.profile:
            tq = tick("data", tq)
        with torch.autocast("cuda", torch.bfloat16):
            ld, ls, top1, acc, (kl, _) = losses(m, b, a.block, embed, lm_head, a.gamma, ce_w=a.ce, kl_w=a.kl)
        if a.profile:
            tq = tick("fwd", tq)
        (ld + ls).backward()
        if a.profile:
            tq = tick("bwd", tq)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if a.profile:
            tq = tick("opt", tq)
        opt.zero_grad(set_to_none=True)
        if a.profile:
            print(f"profile step {step}: {time.time() - t0:.2f} s total, {len(b[5])} blocks, {len(b[1])} context rows", flush=True)
            if last:
                prof.stop()
                print("per step (last 5):", {k: round(v / 5, 3) for k, v in tm.items()})
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25))
                return
        run = [0.98 * r + 0.02 * v for r, v in zip(run, (ld.item(), ls.item(), acc.item(), kl if kl == kl else 0.0))]
        if step % 50 == 0:
            print(f"step {step} loss {run[0]:.3f} sel {run[1]:.3f} kl {run[3]:.3f} acc {run[2]:.2f} top1 "
                  f"{' '.join(f'{x:.2f}' for x in top1.tolist())} lr {lr:.2e} "
                  f"{(time.time() - t0) / step:.2f} s/step", flush=True)
        if step % a.eval_every == 0 or last or step == 1:   # step 1: a broken eval shows in minutes, not hours
            save(m, os.path.join(a.out, "last"), a.block, step)
            if ho:   # <out> itself holds the best held-out accept so far (VE_DFLASH=<out>)
                try:
                    t1, acc_h, kl_h = evaluate(m, ho, a.block, embed, lm_head, a.gamma, dev, a)
                except Exception as e:   # training goes on, saving <out>/last only
                    print(f"EVAL failed at step {step}, no more held-out evals: {e!r:.300}", flush=True)
                    ho = None
                    continue
                if acc_h > best:
                    best = acc_h
                    save(m, a.out, a.block, step)
                print(f"EVAL step {step} heldout accept {acc_h:.3f} kl {kl_h:.3f} (best {best:.3f}) top1 "
                      f"{' '.join(f'{x:.3f}' for x in t1)}", flush=True)


if __name__ == "__main__":
    main()
