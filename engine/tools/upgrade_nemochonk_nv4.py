#!/usr/bin/env python3
"""Upgrade converted NemoChonk weights in-place (or to a new dir) for peak GB10 bandwidth:
  - gdp.wqkvg, moe.sh_w1, moe.sh_w2, dense.w1, dense.w2: MXFP8 -> MSE-optimal NVFP4 (4.5 bpw, ~20.5 dB SNR)
  - moe.down: BF16 -> MXFP8 (1.03 B/w)
  - moe.up:   BF16 -> MXFP8 (and TP2-sharded along LAT/2 when tp==2, halving VRAM + DRAM reads!)
  - All other tensors (DSA, gdp.wo, head, embed, MoE experts, norms) copied verbatim with zero re-quantization.
"""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vpack import _e4m3_table, f32_to_e4m3, pack_fragment, quantize_nvfp4_mse

ALIGN = 4096
_E4M3_TAB = _e4m3_table()


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def unpack_mx8_to_f32(w_bytes: np.ndarray, s_bytes: np.ndarray, n: int, k: int) -> np.ndarray:
    """Inverse of fp8::pack + dequant: returns float32 [n, k]."""
    mt, kt = n // 16, k // 32
    # fp8::pack layout: w[tile, lane=g*4+t, e=0..3, b=0..3]
    # e=0: (g, 4t..4t+3), e=1: (g+8, 4t..4t+3), e=2: (g, 16+4t..), e=3: (g+8, 16+4t..)
    w = w_bytes.reshape(mt, kt, 8, 4, 2, 2, 4)  # [mt, kt, g, t, khalf, rhi, b]
    # Wait: e = khalf * 2 + rhi (0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)) -> axis4=khalf, axis5=rhi!
    codes = w.transpose(0, 5, 2, 1, 4, 3, 6).reshape(n, k)
    s = s_bytes.reshape(mt, kt, 16).transpose(0, 2, 1).reshape(n, kt)
    # UE8M0 scale: exp2(s - 127), s==0 or 255 -> 0
    sf = np.where((s > 0) & (s < 255), np.exp2(s.astype(np.float32) - 127.0), 0.0).astype(np.float32)
    return _E4M3_TAB[codes] * np.repeat(sf, 32, axis=1)


def pack_mx8_from_f32(w_f32: np.ndarray):
    """Quantize float32 [N, K] -> OCP MXFP8 packed tiles (w_u8, s_u8) matching fp8::pack."""
    n, k = w_f32.shape
    assert n % 16 == 0 and k % 32 == 0, (n, k)
    kt = k // 32
    blk = w_f32.reshape(n, kt, 32)
    amax = np.max(np.abs(blk), axis=2)
    s_raw = amax / 448.0
    bits = s_raw.astype(np.float32).view(np.uint32)
    bits_ceil = (bits + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)
    eb = np.where(s_raw > 0.0, np.clip((bits_ceil >> 23).astype(np.int32), 1, 254), 127).astype(np.uint8)
    inv = np.where(s_raw > 0.0, np.exp2(127.0 - eb.astype(np.float32)), 1.0).astype(np.float32)
    scaled = np.clip(blk * inv[:, :, None], -448.0, 448.0).reshape(n, k)
    codes = f32_to_e4m3(scaled)

    mt = n // 16
    c = codes.reshape(mt, 2, 8, kt, 2, 4, 4)  # [mt, rhi, g, kt, khalf, t, b]
    w_p = np.ascontiguousarray(c.transpose(0, 3, 2, 5, 4, 1, 6)).reshape(-1)
    s_p = np.ascontiguousarray(eb.reshape(mt, 16, kt).transpose(0, 2, 1)).reshape(-1)
    return w_p, s_p


def is_nv4_target(base: str, all_proj: bool = False, include_head: bool = False) -> bool:
    sufs = [".gdp.wqkvg", ".moe.sh_w1", ".moe.sh_w2", ".dense.w1", ".dense.w2"]
    if all_proj:
        sufs += [".gdp.wo", ".dsa.wqkv", ".dsa.wo"]
    for suf in sufs:
        if base.endswith(suf):
            return True
    if include_head and base == "head":
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("dst_dir")
    ap.add_argument("--no-mse", action="store_true", help="Fast RTN NVFP4 instead of MSE search")
    ap.add_argument("--all-proj", action="store_true", help="Also convert gdp.wo, dsa.wqkv/wo, moe.down/up to MSE-NVFP4")
    ap.add_argument("--keep-down-up-bf16", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.dst_dir, exist_ok=True)
    idx = json.load(open(os.path.join(args.src_dir, "index.json")))
    tp = int(idx["tp"])
    rank = int(idx["rank"])
    src_vbin = os.path.join(args.src_dir, "weights.vbin")
    dst_vbin = os.path.join(args.dst_dir, "weights.vbin")

    # Copy tokenizer / config sidecars
    for fn in os.listdir(args.src_dir):
        if fn in ("weights.vbin", "index.json"):
            continue
        sp = os.path.join(args.src_dir, fn)
        dp = os.path.join(args.dst_dir, fn)
        if os.path.isfile(sp):
            shutil.copy2(sp, dp)

    tensors = idx["tensors"]
    # Identify base names of MX8 pairs that will become NVFP4
    nv4_bases = set()
    for name in tensors:
        if name.endswith(".mx8"):
            base = name[:-4]
            if is_nv4_target(base, all_proj=args.all_proj):
                nv4_bases.add(base)

    # Identify moe.down and moe.up BF16 (or MX8) tensors to upgrade to MXFP8 (or NVFP4 with --all-proj)
    bf16_targets = set()
    if not args.keep_down_up_bf16:
        for name, info in tensors.items():
            if info.get("kind") == "bf16" and (name.endswith(".moe.down") or name.endswith(".moe.up")):
                bf16_targets.add(name)
            elif args.all_proj and name.endswith(".mx8"):
                base = name[:-4]
                if base.endswith(".moe.down") or base.endswith(".moe.up"):
                    nv4_bases.add(base)

    print(f"Upgrading {args.src_dir} -> {args.dst_dir} (tp={tp}, rank={rank}, all_proj={args.all_proj}): "
          f"{len(nv4_bases)} MX8->NVFP4, {len(bf16_targets)} BF16->{'NVFP4' if args.all_proj else 'MX8'}")

    # Pre-verify unpack_mx8_to_f32 round-trip on synthetic data
    rng = np.random.default_rng(0)
    test_w = rng.standard_normal((32, 128)).astype(np.float32) * 0.1
    tw, ts = pack_mx8_from_f32(test_w)
    back = unpack_mx8_to_f32(tw, ts, 32, 128)
    rel = np.linalg.norm(back - test_w) / np.linalg.norm(test_w)
    assert rel < 0.04, f"MX8 pack/unpack sanity failed: {rel}"

    # Read source vbin via mmap for fast parallel conversion
    src_mm = np.memmap(src_vbin, dtype=np.uint8, mode="r")

    new_tensors = {}
    out_f = open(dst_vbin, "wb")
    cur_off = 0

    def write_aligned(buf: bytes) -> int:
        nonlocal cur_off
        pad = (ALIGN - (cur_off % ALIGN)) % ALIGN
        if pad:
            out_f.write(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        out_f.write(buf)
        cur_off += len(buf)
        return off

    # 1. Convert NVFP4 targets in parallel batches
    def convert_one_nv4(base):
        ti = tensors[base + ".mx8"]
        si = tensors[base + ".mx8s"]
        n, k = int(ti["shape"][0]), int(ti["shape"][1])
        wb = src_mm[ti["off"]:ti["off"] + ti["bytes"]]
        sb = src_mm[si["off"]:si["off"] + si["bytes"]]
        wf = unpack_mx8_to_f32(wb, sb, n, k)
        if args.no_mse:
            from vpack import quantize_nvfp4
            codes, sc, s2 = quantize_nvfp4(wf)
        else:
            codes, sc, s2 = quantize_nvfp4_mse(wf)
        pw, ps = pack_fragment(codes, sc)
        return base, n, k, float(s2), pw.tobytes(), ps.tobytes()

    def convert_one_bf16(name):
        info = tensors[name]
        n, k = int(info["shape"][0]), int(info["shape"][1])
        raw = src_mm[info["off"]:info["off"] + info["bytes"]].view(np.uint16).reshape(n, k)
        wf = bf16_to_f32(raw)
        if tp == 2 and name.endswith(".moe.up"):
            # Column-shard moe.up along LAT/2 so each rank only stores & reads its own half!
            kh = k // 2
            wf = np.ascontiguousarray(wf[:, rank * kh:(rank + 1) * kh])
            k = kh
        if args.all_proj:
            if args.no_mse:
                from vpack import quantize_nvfp4
                codes, sc, s2 = quantize_nvfp4(wf)
            else:
                codes, sc, s2 = quantize_nvfp4_mse(wf)
            pw, ps = pack_fragment(codes, sc)
            return name, "fp4", n, k, float(s2), pw.tobytes(), ps.tobytes()
        wp, sp = pack_mx8_from_f32(wf)
        return name, "mx8", n, k, 0.0, wp.tobytes(), sp.tobytes()

    # Build a single source-offset-ordered schedule so small tensors stay interleaved with large expert slabs
    # (prevents 1 GiB Arena chunk-tail fragmentation -> saves 3+ GB of KV headroom!)
    skip = set(bf16_targets)
    for b in nv4_bases:
        skip.add(b + ".mx8")
        skip.add(b + ".mx8s")
        skip.add(b)

    schedule = []
    for base in nv4_bases:
        schedule.append((int(tensors[base + ".mx8"]["off"]), "nv4", base, None))
    for name in bf16_targets:
        schedule.append((int(tensors[name]["off"]), "bf16", name, None))
    for name, info in tensors.items():
        if name in skip:
            continue
        if info.get("kind") in ("group", "mx8"):
            new_tensors[name] = info
            continue
        schedule.append((int(info.get("off", info.get("w", 0))), "copy", name, info))
    schedule.sort(key=lambda x: x[0])

    # Convert in parallel batches while writing in strict source-offset order
    nv4_results = {}
    bf16_results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        nv4_list = sorted(nv4_bases)
        for base, n, k, s2, pw, ps in ex.map(convert_one_nv4, nv4_list):
            nv4_results[base] = (n, k, s2, pw, ps)
        bf16_list = sorted(bf16_targets)
        for name, kind, n, k, s2, b1, b2 in ex.map(convert_one_bf16, bf16_list):
            bf16_results[name] = (kind, n, k, s2, b1, b2)

    for _, mode, name, info in schedule:
        if mode == "nv4":
            n, k, s2, pw, ps = nv4_results.pop(name)
            w_off = write_aligned(pw)
            s_off = write_aligned(ps)
            new_tensors[name] = {
                "kind": "fp4", "n": n, "n_logical": n, "k": k,
                "scale2": s2, "w": w_off, "s": s_off,
            }
        elif mode == "bf16":
            kind, n, k, s2, b1, b2 = bf16_results.pop(name)
            w_off = write_aligned(b1)
            s_off = write_aligned(b2)
            if kind == "fp4":
                new_tensors[name] = {
                    "kind": "fp4", "n": n, "n_logical": n, "k": k,
                    "scale2": s2, "w": w_off, "s": s_off,
                }
            else:
                new_tensors[name + ".mx8"] = {"kind": "u8", "shape": [n, k], "off": w_off, "bytes": len(b1)}
                new_tensors[name + ".mx8s"] = {"kind": "u8", "shape": [n, k // 32], "off": s_off, "bytes": len(b2)}
        else:
            if info.get("kind") == "fp4":
                wb = int(info["n"]) * int(info["k"]) // 2
                sb = int(info["n"]) * int(info["k"]) // 16
                w_off = write_aligned(bytes(src_mm[info["w"]:info["w"] + wb]))
                s_off = write_aligned(bytes(src_mm[info["s"]:info["s"] + sb]))
                ent = dict(info)
                ent["w"] = w_off
                ent["s"] = s_off
                new_tensors[name] = ent
            else:
                off = int(info["off"])
                nb = int(info["bytes"])
                new_off = write_aligned(bytes(src_mm[off:off + nb]))
                ent = dict(info)
                ent["off"] = new_off
                new_tensors[name] = ent

    out_f.close()
    new_idx = dict(idx)
    new_idx["tensors"] = new_tensors
    with open(os.path.join(args.dst_dir, "index.json"), "w") as f:
        json.dump(new_idx, f, indent=2)

    src_gb = os.path.getsize(src_vbin) / 1e9
    dst_gb = os.path.getsize(dst_vbin) / 1e9
    print(f"Done in {time.time() - t0:.1f}s: {src_gb:.2f} GB -> {dst_gb:.2f} GB (saved {src_gb - dst_gb:.2f} GB)")


if __name__ == "__main__":
    main()
