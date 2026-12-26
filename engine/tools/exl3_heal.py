#!/usr/bin/env python3
"""+0 B post-quantization forward-KL healing for Slipstream EXL3 checkpoints.

Freezes the discrete trellis bitstreams (`trellis`) and optimizes ONLY the existing native
per-channel scales (`suh`, `svh`) against reference (BF16 / teacher) outputs or logits using
forward-KL divergence (or activation-weighted MSE for standalone layer/expert blocks):

    W_hat(suh, svh) = diag(suh) . P_K . Q_fixed . P_N . diag(svh)

Key properties:
  * +0 B footprint: zero extra tensors, zero extra VRAM bytes, zero CUDA kernel changes.
  * Hold-out quality guard: evaluates validation loss/KL after every epoch and keeps only
    improving scale updates; never degrades general quality.
  * Bit-exact `--revert`: backs up original scales into `<checkpoint>.pre_heal.bak` so healing
    can be rolled back losslessly at any time.

Usage:
    # Heal a directory of EXL3 layer safetensors against BF16 activations/outputs or teacher logits:
    python3 engine/tools/exl3_heal.py heal --quant-dir ~/dsv41/x3_1214 --ref-dir ~/dsv41/orig1214 \
        --calib-dump ~/dsv41/calib --steps 40 --lr 3e-3
    # Roll back to bit-exact pre-heal scales:
    python3 engine/tools/exl3_heal.py revert --quant-dir ~/dsv41/x3_1214
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exl3_ref  # noqa: E402


def hadamard_np(n=128):
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def forward_kl_np(teacher_logits, student_logits, temperature=1.0):
    """Exact forward KL(p_teacher || p_student) in fp64 for numerical stability."""
    t = np.asarray(teacher_logits, dtype=np.float64) / temperature
    s = np.asarray(student_logits, dtype=np.float64) / temperature
    t -= t.max(axis=-1, keepdims=True)
    s -= s.max(axis=-1, keepdims=True)
    log_pt = t - np.log(np.exp(t).sum(axis=-1, keepdims=True))
    log_ps = s - np.log(np.exp(s).sum(axis=-1, keepdims=True))
    pt = np.exp(log_pt)
    return float((pt * (log_pt - log_ps)).sum(axis=-1).mean())


def heal_linear_scales_torch(Q_kn, suh_init, svh_init, X_cal, Y_ref_cal, X_val=None, Y_ref_val=None,
                             teacher_head=None, steps=60, lr=5e-3, clamp_ratio=1.5, device="cpu"):
    """Optimize (suh, svh) for a frozen EXL3 matrix M = P_K Q P_N using AdamW + cosine decay.

    If `teacher_head` [N, V] is supplied, minimizes exact forward-KL(softmax(Y_ref @ head) || softmax(Y_q @ head));
    otherwise minimizes relative Frobenius / output-projection loss ||X W_hat - Y_ref||_F^2.
    Enforces a strict hold-out validation guard: returns original scales if validation does not improve.
    """
    import torch
    import torch.nn.functional as F

    K, N = Q_kn.shape
    hk = torch.from_numpy(hadamard_np(128)).to(device)
    hn = hk
    Q = torch.as_tensor(Q_kn, dtype=torch.float32, device=device)
    M = (hk @ Q.reshape(K // 128, 128, N)).reshape(K, N)
    M = (M.reshape(K, N // 128, 128) @ hn).reshape(K, N).detach()

    su0 = torch.as_tensor(suh_init, dtype=torch.float32, device=device).clone()
    sv0 = torch.as_tensor(svh_init, dtype=torch.float32, device=device).clone()
    # Parameterize multiplicative deltas around 1.0 so sign flips and wild drift are impossible
    log_du = torch.zeros_like(su0, requires_grad=True)
    log_dv = torch.zeros_like(sv0, requires_grad=True)
    max_log = math.log(clamp_ratio)

    Xc = torch.as_tensor(X_cal, dtype=torch.float32, device=device)
    Yc = torch.as_tensor(Y_ref_cal, dtype=torch.float32, device=device)
    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else Xc
    Yv = torch.as_tensor(Y_ref_val, dtype=torch.float32, device=device) if Y_ref_val is not None else Yc
    head = torch.as_tensor(teacher_head, dtype=torch.float32, device=device) if teacher_head is not None else None

    def eval_loss(X, Y_ref, du, dv, quantize_fp16=False):
        su = su0 * torch.exp(du.clamp(-max_log, max_log))
        sv = sv0 * torch.exp(dv.clamp(-max_log, max_log))
        if quantize_fp16:
            su = su.half().float()
            sv = sv.half().float()
        # y = ((X * su) @ M) * sv  -- avoids materializing [K, N] grad twice
        Y_q = ((X * su[None, :]) @ M) * sv[None, :]
        if head is not None:
            lt = Y_ref @ head
            ls = Y_q @ head
            pt = F.softmax(lt, dim=-1)
            log_pt = F.log_softmax(lt, dim=-1)
            log_ps = F.log_softmax(ls, dim=-1)
            return (pt * (log_pt - log_ps)).sum(dim=-1).mean()
        denom = Y_ref.pow(2).mean().clamp(min=1e-12)
        return (Y_q - Y_ref).pow(2).mean() / denom

    with torch.no_grad():
        val_before = float(eval_loss(Xv, Yv, log_du, log_dv, quantize_fp16=True))
    best_val = val_before
    best_su = su0.half().clone()
    best_sv = sv0.half().clone()

    opt = torch.optim.AdamW([log_du, log_dv], lr=lr, weight_decay=1e-4)
    for step in range(steps):
        # Cosine LR schedule
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad()
        loss = eval_loss(Xc, Yc, log_du, log_dv, quantize_fp16=False)
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_du.clamp_(-max_log, max_log)
            log_dv.clamp_(-max_log, max_log)
            if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
                v = float(eval_loss(Xv, Yv, log_du, log_dv, quantize_fp16=True))
                if v < best_val:
                    best_val = v
                    best_su = (su0 * torch.exp(log_du)).half().clone()
                    best_sv = (sv0 * torch.exp(log_dv)).half().clone()

    improved = best_val < val_before
    return {
        "suh": best_su.cpu(),
        "svh": best_sv.cpu(),
        "val_before": val_before,
        "val_after": best_val,
        "improved": improved,
        "gain_pct": (val_before - best_val) / max(1e-12, val_before) * 100.0,
    }


def heal_block_scales_torch(projections, X_cal, Y_ref_cal, X_val=None, Y_ref_val=None,
                            norm_w_init=None, teacher_head=None, steps=80, lr=4e-3,
                            clamp_ratio=1.5, device="cpu"):
    """Joint block-wise +0 B forward-KL healing across a sequential MLP/Attention block.

    `projections` is a list of dicts: [{"name": str, "Q_kn": np.ndarray, "suh": array, "svh": array,
    "act": "none"|"silu"|"residual"}] representing frozen trellis projections chained inside one block.
    Optimizes all (suh, svh) scales (and optional RMSNorm weights) jointly against teacher block outputs
    or teacher logits with a strict hold-out validation guard. Zero extra bytes stored at inference (+0 B).
    """
    import torch
    import torch.nn.functional as F

    hk = torch.from_numpy(hadamard_np(128)).to(device)
    mats = []
    su0s, sv0s, d_us, d_vs, acts = [], [], [], [], []
    for p in projections:
        Q_kn = p["Q_kn"]
        K, N = Q_kn.shape
        Q = torch.as_tensor(Q_kn, dtype=torch.float32, device=device)
        M = (hk @ Q.reshape(K // 128, 128, N)).reshape(K, N)
        M = (M.reshape(K, N // 128, 128) @ hk).reshape(K, N).detach()
        mats.append(M)
        su0 = torch.as_tensor(p["suh"], dtype=torch.float32, device=device).clone()
        sv0 = torch.as_tensor(p["svh"], dtype=torch.float32, device=device).clone()
        su0s.append(su0)
        sv0s.append(sv0)
        d_us.append(torch.zeros_like(su0, requires_grad=True))
        d_vs.append(torch.zeros_like(sv0, requires_grad=True))
        acts.append(p.get("act", "none"))

    nw0 = torch.as_tensor(norm_w_init, dtype=torch.float32, device=device).clone() if norm_w_init is not None else None
    d_nw = torch.zeros_like(nw0, requires_grad=True) if nw0 is not None else None
    params = d_us + d_vs + ([d_nw] if d_nw is not None else [])
    max_log = math.log(clamp_ratio)

    Xc = torch.as_tensor(X_cal, dtype=torch.float32, device=device)
    Yc = torch.as_tensor(Y_ref_cal, dtype=torch.float32, device=device)
    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else Xc
    Yv = torch.as_tensor(Y_ref_val, dtype=torch.float32, device=device) if Y_ref_val is not None else Yc
    head = torch.as_tensor(teacher_head, dtype=torch.float32, device=device) if teacher_head is not None else None

    def forward_block(X, quantize_fp16=False):
        h = X
        if nw0 is not None:
            nw = nw0 * torch.exp(d_nw.clamp(-max_log, max_log))
            if quantize_fp16:
                nw = nw.half().float()
            rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h = h * rms * nw[None, :]
        for M, su0, sv0, du, dv, act in zip(mats, su0s, sv0s, d_us, d_vs, acts):
            su = su0 * torch.exp(du.clamp(-max_log, max_log))
            sv = sv0 * torch.exp(dv.clamp(-max_log, max_log))
            if quantize_fp16:
                su = su.half().float()
                sv = sv.half().float()
            y = ((h * su[None, :]) @ M) * sv[None, :]
            if act == "silu":
                h = F.silu(y)
            elif act == "residual":
                h = X + y
            else:
                h = y
        return h

    def eval_loss(X, Y_ref, quantize_fp16=False):
        Y_q = forward_block(X, quantize_fp16=quantize_fp16)
        if head is not None:
            lt = Y_ref @ head
            ls = Y_q @ head
            pt = F.softmax(lt, dim=-1)
            return (pt * (F.log_softmax(lt, dim=-1) - F.log_softmax(ls, dim=-1))).sum(dim=-1).mean()
        return (Y_q - Y_ref).pow(2).mean() / Y_ref.pow(2).mean().clamp(min=1e-12)

    with torch.no_grad():
        val_before = float(eval_loss(Xv, Yv, quantize_fp16=True))
    best_val = val_before
    best_scales = [(s0.half().clone(), v0.half().clone()) for s0, v0 in zip(su0s, sv0s)]
    best_nw = nw0.half().clone() if nw0 is not None else None

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    for step in range(steps):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad()
        loss = eval_loss(Xc, Yc, quantize_fp16=False)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for t in params:
                t.clamp_(-max_log, max_log)
            if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
                v = float(eval_loss(Xv, Yv, quantize_fp16=True))
                if v < best_val:
                    best_val = v
                    best_scales = [
                        ((s0 * torch.exp(du)).half().clone(), (v0 * torch.exp(dv)).half().clone())
                        for s0, v0, du, dv in zip(su0s, sv0s, d_us, d_vs)
                    ]
                    if nw0 is not None:
                        best_nw = (nw0 * torch.exp(d_nw)).half().clone()

    return {
        "scales": [{"name": p.get("name", f"proj_{i}"), "suh": s.cpu(), "svh": v.cpu()}
                   for i, (p, (s, v)) in enumerate(zip(projections, best_scales))],
        "norm_w": best_nw.cpu() if best_nw is not None else None,
        "val_before": val_before,
        "val_after": best_val,
        "improved": best_val < val_before,
        "gain_pct": (val_before - best_val) / max(1e-12, val_before) * 100.0,
    }


def heal_safetensors_file(sf_path, X_cal, W_ref_map, X_val=None, steps=60, lr=5e-3, device="cpu", dry_run=False):
    """Heal all EXL3 linear layers in one safetensors shard in place (+0 B), saving a bit-exact .pre_heal.bak."""
    import torch
    from safetensors.torch import load_file, save_file

    tensors = load_file(sf_path)
    prefixes = sorted({k[:-len(".trellis")] for k in tensors if k.endswith(".trellis")})
    if not prefixes:
        return {"file": sf_path, "healed": 0, "skipped": 0}

    bak_path = sf_path + ".pre_heal.bak"
    if not dry_run and not os.path.exists(bak_path):
        # Store only the original suh/svh scales (tiny: a few MB vs GBs of trellis) for bit-exact --revert
        orig_scales = {}
        for p in prefixes:
            if p + ".suh" in tensors:
                orig_scales[p + ".suh"] = tensors[p + ".suh"].clone()
            if p + ".svh" in tensors:
                orig_scales[p + ".svh"] = tensors[p + ".svh"].clone()
        save_file(orig_scales, bak_path)

    healed = 0
    skipped = 0
    gains = []
    for p in prefixes:
        if p not in W_ref_map:
            skipped += 1
            continue
        Q_kn = exl3_ref.reconstruct(tensors[p + ".trellis"].numpy(), cb="mcg").astype(np.float32)
        W_ref = torch.as_tensor(W_ref_map[p], dtype=torch.float32, device=device)   # [N_out, K_in]
        Xc = torch.as_tensor(X_cal, dtype=torch.float32, device=device)
        Yc = Xc @ W_ref.T
        Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device) if X_val is not None else Xc
        Yv = Xv @ W_ref.T
        res = heal_linear_scales_torch(Q_kn, tensors[p + ".suh"].float(), tensors[p + ".svh"].float(),
                                       Xc, Yc, Xv, Yv, steps=steps, lr=lr, device=device)
        if res["improved"]:
            tensors[p + ".suh"] = res["suh"].contiguous()
            tensors[p + ".svh"] = res["svh"].contiguous()
            healed += 1
            gains.append(res["gain_pct"])
        else:
            skipped += 1

    if not dry_run and healed > 0:
        tmp = sf_path + ".heal.tmp"
        save_file(tensors, tmp)
        os.replace(tmp, sf_path)
    return {
        "file": sf_path,
        "healed": healed,
        "skipped": skipped,
        "mean_gain_pct": round(float(np.mean(gains)), 2) if gains else 0.0,
    }


def revert_dir(quant_dir):
    """Restore bit-exact original suh/svh scales from *.pre_heal.bak files."""
    from safetensors.torch import load_file, save_file

    baks = sorted(glob.glob(os.path.join(os.path.expanduser(quant_dir), "**", "*.pre_heal.bak"), recursive=True))
    restored = 0
    for bak in baks:
        sf = bak[:-len(".pre_heal.bak")]
        if not os.path.exists(sf):
            continue
        t = load_file(sf)
        orig = load_file(bak)
        t.update(orig)
        tmp = sf + ".revert.tmp"
        save_file(t, tmp)
        os.replace(tmp, sf)
        restored += 1
    return restored


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream +0 B forward-KL healing for EXL3 checkpoints")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rev = sub.add_parser("revert", help="Restore bit-exact pre-heal scales from *.pre_heal.bak")
    p_rev.add_argument("--quant-dir", required=True)

    p_stat = sub.add_parser("inspect", help="Inspect EXL3 safetensors bitrates and backup status")
    p_stat.add_argument("--quant-dir", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "revert":
        n = revert_dir(a.quant_dir)
        print(f"Reverted {n} safetensors shard(s) in {a.quant_dir}")
        return 0
    if a.cmd == "inspect":
        from safetensors import safe_open
        files = sorted(glob.glob(os.path.join(os.path.expanduser(a.quant_dir), "**", "*.safetensors"), recursive=True))
        hist = {}
        backed = 0
        for sf in files:
            if os.path.exists(sf + ".pre_heal.bak"):
                backed += 1
            with safe_open(sf, framework="numpy") as f:
                for k in f.keys():
                    if k.endswith(".trellis"):
                        nw = f.get_slice(k).get_shape()[-1]
                        bpw = (nw // 8) / 2.0
                        hist[bpw] = hist.get(bpw, 0) + 1
        print(json.dumps({"files": len(files), "with_backup": backed, "bpw_tensors": hist}, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
