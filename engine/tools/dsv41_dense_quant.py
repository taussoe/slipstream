"""EXL3 copies of DeepSeek-V4.1-Flash's dense projections for decode (research/21): the attention projections (wq_a,
wkv, wq_b, wo_a, wo_b, the indexer's wq_b) and the shared expert (w1, w3, w2) at K bits (mcg codebook, tools/
exl3_quant.py), each with its own input Hessian. Prefill keeps the MXFP8 originals (as GLM-5.3-Flash: 8-bit prefill,
4-bit decode); the Engram wkv (exact fp8 table rows in), the compressor / indexer bf16 matrices and the router stay.

Source: the original FP8 tensors (e4m3 codes, UE8M0 per 32 x 32 block), dequantized exactly. Calibration: tools/dsrun
with VE_CALIB_DENSE on both ranks (rank 1's files copied next to rank 0's): per layer L<L>.ax / .fx (attention / FFN
input [n][5120]), .aq ([n][1280]: wq_b and the indexer's wq_b), .ag<g> (wo_a group g's input [n][4096]), .ah.r<k>
(wo_b's input on rank k [n][4096]: its K half), .sm.r<k> (shared w2's input on rank k [n][1152]).

Splits as convert_dsv41.py's MXFP8 ones: wq_b and shared w1 / w3 by output rows (quantized whole, sliced on 128-row
Hadamard blocks: trellis tile columns + svh), wo_a per group (block-diagonal: one matrix each), wo_b and shared w2 by
input columns (one matrix per rank, its own Hessian).

    python dsv41_dense_quant.py <orig_dir> <dcal_dir> <out_dir> <layers: 0,1 | a-b> [bits=4]
    python dsv41_dense_quant.py <orig_dir> - <out_dir> mtp [bits=4]

mtp: the DSpark drafter's stages (mtp.<s>.: wq_a, wq_b, wo_a, wo_b, shared w1 / w3 / w2) without a Hessian (as
dsv41_mtp_quant.py's experts: no calibration data for the drafter, its error only moves the acceptance rate) into
<out>/mtp_dense.safetensors as "D<s>.<name>.r<k>.*" (wkv and main_proj stay MXFP8: the prompt's absorb needs them).

Out: <out>/layer_<L>.safetensors, per matrix and rank "L<L>.<name>.r<k>.{trellis,suh,svh,mcg}" (replicated matrices
under both ranks), and layer_<L>.json: each matrix's output error on the calibration rows (|X (W_hat - W)^T|^2 /
|X W^T|^2). Run in the pytorch image with exllamav3_ext (as dsv41_quant_run.sh).
"""
import glob
import json
import os
import struct
import sys
import time

import numpy as np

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
            return np.frombuffer(h.read(nb), np.uint8), shape


def parse_layers(ls):
    if "-" in ls:
        a, b = map(int, ls.split("-"))
        return list(range(a, b + 1))
    return [int(x) for x in ls.split(",")]


def main():
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exl3_quant as xq
    orig, dcal, out = sys.argv[1], sys.argv[2], sys.argv[3]
    mtp = sys.argv[4] == "mtp"
    layers = [] if mtp else parse_layers(sys.argv[4])
    bits = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    dev = "cuda"
    os.makedirs(out, exist_ok=True)
    sh = Shards(orig)
    cfg = json.load(open(os.path.join(orig, "inference", "config.json")))
    idx_src = set(cfg["index_source_layers"])

    def fp8(name):   # [N, K] fp32: e4m3 codes x 2^(e - 127) per 32 x 32 block
        u, shape = sh.raw(name + ".weight")
        w = torch.from_numpy(u.copy()).to(dev).view(torch.float8_e4m3fn).reshape(shape).float()
        su, sshape = sh.raw(name + ".scale")
        s = torch.from_numpy(su.copy()).to(dev).reshape(sshape).float()
        s = torch.exp2(s - 127.0).repeat_interleave(32, 0)[:shape[0]].repeat_interleave(32, 1)[:, :shape[1]]
        return w * s

    def rows(name, k):
        return torch.from_numpy(np.fromfile(f"{dcal}/L{L}.{name}.x16", np.float16).reshape(-1, k)).to(dev).float()

    def hessian(X):
        H = torch.zeros(X.shape[1], X.shape[1], device=dev)
        for i in range(0, X.shape[0], 8192):
            H += X[i:i + 8192].T @ X[i:i + 8192]
        return H / X.shape[0]

    if mtp:
        tensors, err = {}, {}
        both = [0, 1]
        nh, ih, kh = NH // TP * HD, INTER // TP, NG * OL // TP
        eye = {}
        t0 = time.time()

        def put(nm, r, tens, sl=None):
            for k, v in tens.items():
                if sl is not None and k in ("trellis", "svh"):   # this rank's output rows
                    v = v[:, sl[0] // 16:sl[1] // 16] if k == "trellis" else v[sl[0]:sl[1]]
                tensors[f"{nm}.r{r}.{k}"] = v.contiguous().clone()

        n_stage = len({k.split(".")[1] for k in sh.index if k.startswith("mtp.") and ".attn.wq_a." in k})
        for st in range(n_stage):
            A, S, P = f"mtp.{st}.attn.", f"mtp.{st}.ffn.shared_experts.", f"D{st}."
            mats = []   # (W, [(name, rank, slice or None)])
            mats.append((fp8(A + "wq_a"), [(P + "attn.wq_a", r, None) for r in both]))
            mats.append((fp8(A + "wq_b"), [(P + "attn.wq_b", r, (r * nh, (r + 1) * nh)) for r in both]))
            wo_a = fp8(A + "wo_a")
            for g in range(NG):
                mats.append((wo_a[g * OL:(g + 1) * OL].contiguous(), [(P + f"attn.wo_a.g{g % (NG // TP)}", g // (NG // TP), None)]))
            wo_b = fp8(A + "wo_b")
            for r in both:
                mats.append((wo_b[:, r * kh:(r + 1) * kh].contiguous(), [(P + "attn.wo_b", r, None)]))
            for m in ("w1", "w3"):
                mats.append((fp8(S + m), [(P + f"ffn.shared.{m}", r, (r * ih, (r + 1) * ih)) for r in both]))
            w2 = fp8(S + "w2")
            for r in both:
                mats.append((w2[:, r * ih:(r + 1) * ih].contiguous(), [(P + "ffn.shared.w2", r, None)]))
            for j, (W, ents) in enumerate(mats):
                K = W.shape[1]
                if K not in eye:
                    eye[K] = torch.eye(K, device=dev)
                (tens, Wh), = xq.quantize_many([W], eye[K], [(50 + st) * 1000 + j], bits=bits)
                e = float(((Wh - W) ** 2).sum() / (W ** 2).sum())
                for nm, r, sl in ents:
                    err[f"{nm}.r{r}"] = e
                    put(nm, r, tens, sl)
            print(f"stage {st}: {len(mats)} matrices, {time.time() - t0:.0f} s", flush=True)
            torch.cuda.empty_cache()
        json.dump(err, open(f"{out}/mtp_dense.json", "w"), indent=0)
        save_file(tensors, f"{out}/mtp_dense.safetensors.tmp")
        os.replace(f"{out}/mtp_dense.safetensors.tmp", f"{out}/mtp_dense.safetensors")
        print(f"ALL_DONE mtp dense: {len(tensors)} tensors, weight error mean {np.mean(list(err.values())):.5f}", flush=True)
        return
    for L in layers:
        fo = f"{out}/layer_{L}.safetensors"
        if os.path.exists(fo):
            print(f"layer {L}: done before", flush=True)
            continue
        t0 = time.time()
        A, S = f"layers.{L}.attn.", f"layers.{L}.ffn.shared_experts."
        tensors, err = {}, {}
        seed = [L * 100]

        def quant(names, Ws, X, H=None):
            """one Hessian (X's) for all Ws (same shape); names: per W the (name, rank) entries it goes to (an N slice:
            (name, rank, row0, row1))"""
            H = hessian(X) if H is None else H
            seeds = [seed[0] + j for j in range(len(Ws))]
            seed[0] += len(Ws)
            res = xq.quantize_many(Ws, H, seeds, bits=bits)
            Xs = X[:4096]
            for W, (tens, Wh), entries in zip(Ws, res, names):
                ref = Xs @ W.T
                e = float(((Xs @ Wh.T - ref) ** 2).sum() / (ref ** 2).sum())
                for ent in entries:
                    nm, r = ent[0], ent[1]
                    err[f"{nm}.r{r}"] = e
                    for k, v in tens.items():
                        if len(ent) > 2 and k in ("trellis", "svh"):   # this rank's output rows
                            a, b = ent[2], ent[3]
                            v = v[:, a // 16:b // 16] if k == "trellis" else v[a:b]
                        tensors[f"L{L}.{nm}.r{r}.{k}"] = v.contiguous().clone()   # replicated: own storage
            return H

        both = [0, 1]
        Xa = rows("ax", D)
        Ha = quant([[("attn.wq_a", r) for r in both]], [fp8(A + "wq_a")], Xa)
        quant([[("attn.wkv", r) for r in both]], [fp8(A + "wkv")], Xa, Ha)
        del Xa, Ha
        Xq = rows("aq", QL)
        nh = NH // TP * HD
        Hq = quant([[("attn.wq_b", r, r * nh, (r + 1) * nh) for r in both]], [fp8(A + "wq_b")], Xq)
        if L in idx_src:
            quant([[("attn.idx_wq_b", r) for r in both]], [fp8(A + "indexer.wq_b")], Xq, Hq)
        del Xq, Hq
        wo_a = fp8(A + "wo_a")   # [NG * OL, NH * HD / NG]: group g's rows read group g's heads
        for g in range(NG):
            quant([[(f"attn.wo_a.g{g % (NG // TP)}", g // (NG // TP))]], [wo_a[g * OL:(g + 1) * OL]], rows(f"ag{g}", NH * HD // NG))
        del wo_a
        wo_b = fp8(A + "wo_b")   # [D, NG * OL]: rank r's K half
        kh = NG * OL // TP
        for r in both:
            quant([[("attn.wo_b", r)]], [wo_b[:, r * kh:(r + 1) * kh].contiguous()], rows(f"ah.r{r}", kh))
        del wo_b
        ih = INTER // TP
        Xf = rows("fx", D)
        quant([[(f"ffn.shared.{m}", r, r * ih, (r + 1) * ih) for r in both] for m in ("w1", "w3")],
              [fp8(S + "w1"), fp8(S + "w3")], Xf)
        del Xf
        w2 = fp8(S + "w2")
        for r in both:
            quant([[("ffn.shared.w2", r)]], [w2[:, r * ih:(r + 1) * ih].contiguous()], rows(f"sm.r{r}", ih))
        del w2
        json.dump(err, open(f"{out}/layer_{L}.json", "w"), indent=0)
        save_file(tensors, fo + ".tmp")
        os.replace(fo + ".tmp", fo)
        worst = max(err, key=err.get)
        print(f"layer {L}: {len(tensors)} tensors in {time.time() - t0:.0f} s; error mean {np.mean(list(err.values())):.5f}, "
              f"worst {worst} {err[worst]:.5f}", flush=True)
        torch.cuda.empty_cache()
    print(f"ALL_DONE dense {','.join(map(str, layers))}", flush=True)


if __name__ == "__main__":
    main()
