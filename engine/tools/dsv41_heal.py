#!/usr/bin/env python3
"""+0 B post-quantization forward-KL & activation-weighted healing for DeepSeek-V4.1-Flash-1214 EXL3 overlays.

Optimizes ONLY the native per-channel scales (`suh`, `svh`) of frozen EXL3 trellis matrices:
  * `head4` (LM head r0 & r1 + Markov drafter head): exact forward-KL divergence
        KL(softmax(X @ W_bf16^T) || softmax(X @ W_exl3(suh, svh)^T))
    on held-out real pre-head hidden states (`hcal/L40.hd.x16`).
  * `dq4` (all 40 dense attention + shared expert layers L0..39): activation-weighted output loss
        ||X @ W_exl3(suh, svh)^T - X @ W_fp8^T||_F^2 / ||X @ W_fp8^T||_F^2
    on held-out real layer activations (`dcal/L<L>.*.x16`).

Guarantees:
  * +0 B footprint (zero extra disk, zero extra VRAM, zero extra latency).
  * Strict hold-out validation guard evaluated in stored FP16 scale precision: scales are updated
    ONLY if held-out validation loss strictly improves.
  * Bit-exact `--revert`: saves original `suh`/`svh` scales into `<file>.pre_heal.bak` before any edit.
"""
import argparse
import glob
import json
import math
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exl3_ref  # noqa: E402

D, NH, HD, NG, OL, QL, IH, IHD, INTER, TP = 5120, 64, 512, 8, 1024, 1280, 32, 128, 2304, 2


class Shards:
    def __init__(self, d):
        self.index = {}
        for f in sorted(glob.glob(f"{d}/*.safetensors")):
            with open(f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                hdr = json.loads(h.read(n))
            for name, t in hdr.items():
                if name != "__metadata__":
                    b, e = t["data_offsets"]
                    self.index[name] = (f, 8 + n + b, e - b, t["dtype"], t["shape"])

    def raw(self, name):
        f, off, nb, dt, shape = self.index[name]
        with open(f, "rb") as h:
            h.seek(off)
            return np.frombuffer(h.read(nb), np.uint8), shape, dt

    def fp8(self, name, dev):
        u, shape, _ = self.raw(name + ".weight")
        w = torch.from_numpy(u.copy()).to(dev).view(torch.float8_e4m3fn).reshape(shape).float()
        su, sshape, _ = self.raw(name + ".scale")
        s = torch.from_numpy(su.copy()).to(dev).reshape(sshape).float()
        s = torch.exp2(s - 127.0).repeat_interleave(32, 0)[:shape[0]].repeat_interleave(32, 1)[:, :shape[1]]
        return w * s

    def bf16(self, name, dev):
        u, shape, dt = self.raw(name)
        assert dt == "BF16", f"{name}: expected BF16, got {dt}"
        u16 = np.frombuffer(u.tobytes(), np.uint16).reshape(shape)
        return torch.from_numpy(u16.astype(np.uint32) << 16).view(torch.float32).to(dev)


class GpuExl3Decoder:
    """Fast GPU vectorized decoder for EXL3 mcg tiles (matches exl3_ref.reconstruct bit-for-bit)."""

    def __init__(self, dev="cuda"):
        self.dev = dev
        lut_np = exl3_ref.codebook(np.arange(65536, dtype=np.uint32), "mcg").astype(np.float32)
        self.lut = torch.from_numpy(lut_np).to(dev)
        tc = exl3_ref.tc_order()
        inv_tc = np.argsort(tc).astype(np.int64)
        self.inv_tc = torch.from_numpy(inv_tc).to(dev)
        h = np.ones((1, 1), dtype=np.float32)
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        self.H128 = torch.from_numpy(h / math.sqrt(128.0)).to(dev)
        self._g_cache = {}

    def _gather_tables(self, bits_x2):
        if bits_x2 not in self._g_cache:
            R = 128 * bits_x2
            ends = exl3_ref.bit_ends(bits_x2)
            # For each position p in 0..255, find the starting bit s0 = (ends[p] - 16) % R
            s0 = (ends - 16) % R
            w_idx = (s0 >> 5).astype(np.int64)
            w_nxt = ((w_idx + 1) % (4 * bits_x2)).astype(np.int64)
            shift = (48 - (s0 & 31)).astype(np.int64)   # shift in 64-bit (w0<<32 | w1) so bits [s0..s0+15] sit in low 16 bits
            self._g_cache[bits_x2] = (
                torch.from_numpy(w_idx).to(self.dev),
                torch.from_numpy(w_nxt).to(self.dev),
                torch.from_numpy(shift).to(self.dev),
            )
        return self._g_cache[bits_x2]

    @torch.no_grad()
    def reconstruct_M(self, trellis_cpu):
        """Decode trellis [kt, nt, nw] int16 -> M = H_K @ Q @ H_N of shape [K, N] float32 on GPU.
        Chunked along N-tiles so huge matrices (e.g. LM head 5120 x 64640) use < 2 GB peak scratch."""
        kt, nt, nw = trellis_cpu.shape
        bits_x2 = nw // 8
        w_idx, w_nxt, shift = self._gather_tables(bits_x2)
        K, N = kt * 16, nt * 16
        M = torch.empty((K, N), dtype=torch.float32, device=self.dev)
        # Process in chunks of 512 N-tiles (8192 columns, multiple of 128)
        chunk_nt = 512
        for n0 in range(0, nt, chunk_nt):
            n1 = min(nt, n0 + chunk_nt)
            tr = trellis_cpu[:, n0:n1, :].to(self.dev)
            u16 = tr.to(torch.int64) & 0xFFFF
            w32 = u16[..., 0::2] | (u16[..., 1::2] << 16)                     # [kt, cn, tw] unsigned in int64
            # Extract 16-bit states for all 256 positions via 64-bit pair shift
            w0 = w32[:, :, w_idx]
            w1 = w32[:, :, w_nxt]
            pair64 = (w0 << 32) | w1
            st = ((pair64 >> shift.view(1, 1, 256)) & 0xFFFF).to(torch.int64)
            vals = self.lut[st]                                                # [kt, cn, 256]
            tile = vals[:, :, self.inv_tc].reshape(kt, n1 - n0, 16, 16)
            Q = tile.permute(0, 2, 1, 3).reshape(K, (n1 - n0) * 16)
            # Apply left & right Hadamard-128: M = H_K @ Q @ H_N
            Q = (self.H128 @ Q.reshape(K // 128, 128, -1)).reshape(K, -1)
            Q = (Q.reshape(K, -1, 128) @ self.H128).reshape(K, -1)
            M[:, n0 * 16:n1 * 16] = Q
            del tr, u16, w32, w0, w1, pair64, st, vals, tile, Q
        return M


def backup_scales(sf_path, tensors):
    bak = sf_path + ".pre_heal.bak"
    if os.path.exists(bak):
        return bak
    orig = {k: v.clone() for k, v in tensors.items() if k.endswith(".suh") or k.endswith(".svh")}
    save_file(orig, bak)
    return bak


def heal_head_kl(M, su0, sv0, W_ref, X_tr, X_val, steps=150, lr=1e-3, batch_size=512, clamp_ratio=1.5):
    """Exact forward-KL healing for LM head in FP32 precision (avoids BF16 ULP floor < 0.0003 MSE).
    Evaluates strict hold-out validation KL, relative MSE, and top-1 agreement in FP16 scale precision."""
    dev = M.device
    su0 = su0.to(dev).float()
    sv0 = sv0.to(dev).float()
    max_log = math.log(clamp_ratio)

    @torch.no_grad()
    def eval_val(su_f, sv_f):
        su_h = su_f.half().float()
        sv_h = sv_f.half().float()
        kl_sum, mse_num, mse_den, top1_ok, tot = 0.0, 0.0, 0.0, 0, 0
        for i in range(0, X_val.shape[0], 512):
            xb = X_val[i:i + 512]
            lt = xb @ W_ref.T
            ls = ((xb * su_h[None, :]) @ M) * sv_h[None, :]
            pt = F.softmax(lt, dim=-1)
            kl = (pt * (F.log_softmax(lt, dim=-1) - F.log_softmax(ls, dim=-1))).sum(dim=-1).sum().item()
            kl_sum += kl
            mse_num += (ls - lt).pow(2).sum().item()
            mse_den += lt.pow(2).sum().item()
            top1_ok += (ls.argmax(dim=-1) == lt.argmax(dim=-1)).sum().item()
            tot += xb.shape[0]
        return {
            "kl": kl_sum / max(1, tot),
            "mse": mse_num / max(1e-12, mse_den),
            "top1": top1_ok / max(1, tot),
        }

    before = eval_val(su0, sv0)
    best = dict(before)
    best_su = su0.half().clone()
    best_sv = sv0.half().clone()

    log_du = torch.zeros_like(su0, requires_grad=True)
    log_dv = torch.zeros_like(sv0, requires_grad=True)
    opt = torch.optim.AdamW([log_du, log_dv], lr=lr, weight_decay=0.0)
    n_tr = X_tr.shape[0]

    for step in range(steps):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randint(0, n_tr, (min(batch_size, n_tr),), device=dev)
        xb = X_tr[idx]
        with torch.no_grad():
            lt = xb @ W_ref.T
            pt = F.softmax(lt, dim=-1)
            log_pt = F.log_softmax(lt, dim=-1)
        opt.zero_grad()
        su = su0 * torch.exp(log_du.clamp(-max_log, max_log))
        sv = sv0 * torch.exp(log_dv.clamp(-max_log, max_log))
        ls = ((xb * su[None, :]) @ M) * sv[None, :]
        kl_loss = (pt * (log_pt - F.log_softmax(ls, dim=-1))).sum(dim=-1).mean()
        mse_loss = (ls - lt).pow(2).mean() / lt.pow(2).mean().clamp(min=1e-12)
        loss = kl_loss + 0.1 * mse_loss
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_du.clamp_(-max_log, max_log)
            log_dv.clamp_(-max_log, max_log)
            if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
                cand_su = su0 * torch.exp(log_du)
                cand_sv = sv0 * torch.exp(log_dv)
                cur = eval_val(cand_su, cand_sv)
                if cur["kl"] < best["kl"]:
                    best = cur
                    best_su = cand_su.half().clone()
                    best_sv = cand_sv.half().clone()

    improved = best["kl"] < before["kl"]
    return {
        "suh": best_su.cpu(),
        "svh": best_sv.cpu(),
        "before": before,
        "after": best,
        "improved": improved,
        "kl_gain_pct": (before["kl"] - best["kl"]) / max(1e-12, before["kl"]) * 100.0,
    }


def heal_dense_mse(M, su0, sv0, W_ref, X_tr, X_val, steps=60, lr=1e-2, clamp_ratio=1.5):
    """Fast alternating closed-form + AdamW scale healing for dense attention / shared-expert projections.
    Evaluated strictly in stored FP16 scale precision on held-out calibration rows."""
    dev = M.device
    M_bf = M.to(torch.bfloat16)
    W_bf = W_ref.to(torch.bfloat16)
    su0 = su0.to(dev).float()
    sv0 = sv0.to(dev).float()
    max_log = math.log(clamp_ratio)

    with torch.no_grad():
        Xv = X_val.to(torch.bfloat16)
        Yv = (Xv @ W_bf.T).float()
        yv_den = Yv.pow(2).sum().clamp(min=1e-12)

        def eval_val(su_f, sv_f):
            yq = (((Xv * su_f.half().to(torch.bfloat16)[None, :]) @ M_bf) * sv_f.half().to(torch.bfloat16)[None, :]).float()
            return float((yq - Yv).pow(2).sum() / yv_den)

        val_before = eval_val(su0, sv0)
        best_val = val_before
        best_su = su0.half().clone()
        best_sv = sv0.half().clone()

        # Round 1: exact closed-form svh update on training slice (instant, deterministic)
        Xt = X_tr.to(torch.bfloat16)
        Yt = (Xt @ W_bf.T).float()
        Zt = ((Xt * su0.to(torch.bfloat16)[None, :]) @ M_bf).float()
        num = (Zt * Yt).sum(dim=0)
        den = Zt.pow(2).sum(dim=0).clamp(min=1e-12)
        sv_cf = (num / den).clamp(sv0 / clamp_ratio, sv0 * clamp_ratio)
        # Keep sign safety when sv0 is negative
        lo = torch.minimum(sv0 / clamp_ratio, sv0 * clamp_ratio)
        hi = torch.maximum(sv0 / clamp_ratio, sv0 * clamp_ratio)
        sv_cf = torch.clamp(num / den, lo, hi)
        v_cf = eval_val(su0, sv_cf)
        if v_cf < best_val:
            best_val = v_cf
            best_sv = sv_cf.half().clone()
            sv_init = sv_cf.clone()
        else:
            sv_init = sv0.clone()
        del Zt

    # Round 2: joint AdamW refinement of (su, sv) on mini-batches
    log_du = torch.zeros_like(su0, requires_grad=True)
    log_dv = torch.zeros_like(sv_init, requires_grad=True)
    opt = torch.optim.AdamW([log_du, log_dv], lr=lr, weight_decay=1e-4)
    n_tr = X_tr.shape[0]
    bs = min(1024, n_tr)
    for step in range(steps):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        idx = torch.randint(0, n_tr, (bs,), device=dev) if n_tr > bs else slice(None)
        xb = Xt[idx]
        yb = Yt[idx]
        opt.zero_grad()
        su = (su0 * torch.exp(log_du.clamp(-max_log, max_log))).to(torch.bfloat16)
        sv = (sv_init * torch.exp(log_dv.clamp(-max_log, max_log))).to(torch.bfloat16)
        yq = (((xb * su[None, :]) @ M_bf) * sv[None, :]).float()
        loss = (yq - yb).pow(2).mean() / yb.pow(2).mean().clamp(min=1e-12)
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_du.clamp_(-max_log, max_log)
            log_dv.clamp_(-max_log, max_log)
            if (step + 1) % max(1, steps // 5) == 0 or step == steps - 1:
                csu = su0 * torch.exp(log_du)
                csv = sv_init * torch.exp(log_dv)
                v = eval_val(csu, csv)
                if v < best_val:
                    best_val = v
                    best_su = csu.half().clone()
                    best_sv = csv.half().clone()

    return {
        "suh": best_su.cpu(),
        "svh": best_sv.cpu(),
        "val_before": val_before,
        "val_after": best_val,
        "improved": best_val < val_before,
        "gain_pct": (val_before - best_val) / max(1e-12, val_before) * 100.0,
    }


def heal_head(orig_dir, hcal_path, head_dir, steps=150, lr=1e-3, dev="cuda"):
    sf_path = os.path.join(head_dir, "head.safetensors")
    tensors = load_file(sf_path)
    backup_scales(sf_path, tensors)
    sh = Shards(orig_dir)
    dec = GpuExl3Decoder(dev)

    W = sh.bf16("head.weight", "cpu")
    V, dim = W.shape
    Vr = V // TP
    X = torch.from_numpy(np.fromfile(hcal_path, np.float16).reshape(-1, dim).astype(np.float32))
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
    X_val = X[perm[:4096]].to(dev)
    X_tr = X[perm[4096:]].to(dev)

    report = {}
    changed = False
    for r in range(TP):
        t0 = time.time()
        pfx = f"head.r{r}."
        M = dec.reconstruct_M(tensors[pfx + "trellis"])
        Wr = W[r * Vr:(r + 1) * Vr].to(dev)
        res = heal_head_kl(M, tensors[pfx + "suh"], tensors[pfx + "svh"], Wr, X_tr, X_val, steps=steps, lr=lr)
        if res["improved"]:
            tensors[pfx + "suh"] = res["suh"].contiguous()
            tensors[pfx + "svh"] = res["svh"].contiguous()
            changed = True
        report[f"r{r}"] = {
            "before": res["before"],
            "after": res["after"],
            "improved": res["improved"],
            "kl_gain_pct": round(res["kl_gain_pct"], 2),
            "secs": round(time.time() - t0, 1),
        }
        print(f"[head4 r{r}] KL {res['before']['kl']:.6f} -> {res['after']['kl']:.6f} "
              f"({res['kl_gain_pct']:+.1f}%), MSE {res['before']['mse']:.6f} -> {res['after']['mse']:.6f}, "
              f"top1 {res['before']['top1']*100:.2f}% -> {res['after']['top1']*100:.2f}% ({time.time()-t0:.1f}s)",
              flush=True)
        del M, Wr
        torch.cuda.empty_cache()

    if changed:
        tmp = sf_path + ".heal.tmp"
        save_file(tensors, tmp)
        os.replace(tmp, sf_path)
    with open(os.path.join(head_dir, "head_heal_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def heal_dense_layers(orig_dir, dcal_dir, dq4_dir, layers, steps=50, lr=1e-2, dev="cuda"):
    sh = Shards(orig_dir)
    cfg = json.load(open(os.path.join(orig_dir, "inference", "config.json")))
    idx_src = set(cfg["index_source_layers"])
    dec = GpuExl3Decoder(dev)

    nh = NH // TP * HD
    kh = NG * OL // TP
    ih = INTER // TP

    summary = {"layers": {}, "total_healed": 0, "total_matrices": 0, "mean_gain_pct": 0.0}
    all_gains = []

    for L in layers:
        sf_path = os.path.join(dq4_dir, f"layer_{L}.safetensors")
        if not os.path.exists(sf_path):
            continue
        t0 = time.time()
        tensors = load_file(sf_path)
        backup_scales(sf_path, tensors)
        A, S = f"layers.{L}.attn.", f"layers.{L}.ffn.shared_experts."

        def load_x(name, k):
            arr = np.fromfile(f"{dcal_dir}/L{L}.{name}.x16", np.float16).reshape(-1, k)
            X = torch.from_numpy(arr.astype(np.float32))
            n = X.shape[0]
            nv = max(512, min(2048, n // 5))
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(L + 17))
            return X[perm[nv:]].to(dev), X[perm[:nv]].to(dev)

        l_gains = []
        l_healed = 0
        l_total = 0
        changed = False

        def do_one(pfx, W_ref, X_tr, X_val, copy_to_pfx=None):
            nonlocal l_healed, l_total, changed
            l_total += 1
            M = dec.reconstruct_M(tensors[pfx + "trellis"])
            res = heal_dense_mse(M, tensors[pfx + "suh"], tensors[pfx + "svh"], W_ref, X_tr, X_val, steps=steps, lr=lr)
            if res["improved"]:
                tensors[pfx + "suh"] = res["suh"].contiguous()
                tensors[pfx + "svh"] = res["svh"].contiguous()
                if copy_to_pfx:
                    tensors[copy_to_pfx + "suh"] = res["suh"].contiguous().clone()
                    tensors[copy_to_pfx + "svh"] = res["svh"].contiguous().clone()
                l_healed += 1
                l_gains.append(res["gain_pct"])
                all_gains.append(res["gain_pct"])
                changed = True
            del M

        # 1. Replicated attention inputs (keep r0 == r1 bit-identical!)
        Xtr, Xv = load_x("ax", D)
        do_one(f"L{L}.attn.wq_a.r0.", sh.fp8(A + "wq_a", dev), Xtr, Xv, copy_to_pfx=f"L{L}.attn.wq_a.r1.")
        do_one(f"L{L}.attn.wkv.r0.", sh.fp8(A + "wkv", dev), Xtr, Xv, copy_to_pfx=f"L{L}.attn.wkv.r1.")
        del Xtr, Xv

        # 2. wq_b (output-sliced per rank) + optional idx_wq_b (replicated)
        Xtr, Xv = load_x("aq", QL)
        W_qb = sh.fp8(A + "wq_b", dev)
        for r in range(TP):
            do_one(f"L{L}.attn.wq_b.r{r}.", W_qb[r * nh:(r + 1) * nh], Xtr, Xv)
        del W_qb
        if L in idx_src and f"L{L}.attn.idx_wq_b.r0.trellis" in tensors:
            do_one(f"L{L}.attn.idx_wq_b.r0.", sh.fp8(A + "indexer.wq_b", dev), Xtr, Xv, copy_to_pfx=f"L{L}.attn.idx_wq_b.r1.")
        del Xtr, Xv

        # 3. wo_a (8 independent head groups)
        W_oa = sh.fp8(A + "wo_a", dev)
        for g in range(NG):
            Xtr, Xv = load_x(f"ag{g}", NH * HD // NG)
            r = g // (NG // TP)
            gl = g % (NG // TP)
            do_one(f"L{L}.attn.wo_a.g{gl}.r{r}.", W_oa[g * OL:(g + 1) * OL], Xtr, Xv)
            del Xtr, Xv
        del W_oa

        # 4. wo_b (input-sliced per rank)
        W_ob = sh.fp8(A + "wo_b", dev)
        for r in range(TP):
            Xtr, Xv = load_x(f"ah.r{r}", kh)
            do_one(f"L{L}.attn.wo_b.r{r}.", W_ob[:, r * kh:(r + 1) * kh].contiguous(), Xtr, Xv)
            del Xtr, Xv
        del W_ob

        # 5. shared expert w1, w3 (output-sliced) & w2 (input-sliced)
        Xtr, Xv = load_x("fx", D)
        for m in ("w1", "w3"):
            Wm = sh.fp8(S + m, dev)
            for r in range(TP):
                do_one(f"L{L}.ffn.shared.{m}.r{r}.", Wm[r * ih:(r + 1) * ih], Xtr, Xv)
            del Wm
        del Xtr, Xv

        W_w2 = sh.fp8(S + "w2", dev)
        for r in range(TP):
            Xtr, Xv = load_x(f"sm.r{r}", ih)
            do_one(f"L{L}.ffn.shared.w2.r{r}.", W_w2[:, r * ih:(r + 1) * ih].contiguous(), Xtr, Xv)
            del Xtr, Xv
        del W_w2

        if changed:
            tmp = sf_path + ".heal.tmp"
            save_file(tensors, tmp)
            os.replace(tmp, sf_path)

        mg = float(np.mean(l_gains)) if l_gains else 0.0
        summary["layers"][str(L)] = {"healed": l_healed, "total": l_total, "mean_gain_pct": round(mg, 2),
                                     "secs": round(time.time() - t0, 1)}
        summary["total_healed"] += l_healed
        summary["total_matrices"] += l_total
        print(f"[dx3 L{L:02d}] healed {l_healed}/{l_total} matrices, mean val-MSE gain {mg:+.1f}% ({time.time()-t0:.1f}s)",
              flush=True)
        torch.cuda.empty_cache()

    summary["mean_gain_pct"] = round(float(np.mean(all_gains)), 2) if all_gains else 0.0
    with open(os.path.join(dq4_dir, "dq4_heal_report.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def revert_all(dirs):
    n = 0
    for d in dirs:
        for bak in sorted(glob.glob(os.path.join(d, "*.pre_heal.bak"))):
            sf = bak[:-len(".pre_heal.bak")]
            if not os.path.exists(sf):
                continue
            t = load_file(sf)
            t.update(load_file(bak))
            tmp = sf + ".rev.tmp"
            save_file(t, tmp)
            os.replace(tmp, sf)
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="+0 B forward-KL & activation healing for DeepSeek-V4.1-Flash-1214")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_h = sub.add_parser("heal")
    p_h.add_argument("--orig", default=os.path.expanduser("~/dsv41/orig1214"))
    p_h.add_argument("--work", default=os.path.expanduser("~/dsv41/1214"))
    p_h.add_argument("--part", choices=["head", "dense", "all"], default="all")
    p_h.add_argument("--layers", default="0-39")
    p_h.add_argument("--head-steps", type=int, default=80)
    p_h.add_argument("--dense-steps", type=int, default=50)

    p_r = sub.add_parser("revert")
    p_r.add_argument("--work", default=os.path.expanduser("~/dsv41/1214"))

    a = ap.parse_args(argv)
    if a.cmd == "revert":
        n = revert_all([os.path.join(a.work, "head4"), os.path.join(a.work, "dq4")])
        print(f"Reverted {n} safetensors file(s) to bit-exact pre-heal scales.")
        return 0

    if a.part in ("head", "all"):
        heal_head(a.orig, os.path.join(a.work, "hcal", "L40.hd.x16"), os.path.join(a.work, "head4"), steps=a.head_steps)
    if a.part in ("dense", "all"):
        if "-" in a.layers:
            lo, hi = map(int, a.layers.split("-"))
            ls = list(range(lo, hi + 1))
        else:
            ls = [int(x) for x in a.layers.split(",") if x.strip()]
        heal_dense_layers(a.orig, os.path.join(a.work, "dcal"), os.path.join(a.work, "dq4"), ls, steps=a.dense_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
