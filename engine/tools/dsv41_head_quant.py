"""EXL3 copies of DeepSeek-V4.1-Flash's output head [vocab, 5120] for decode (research/21): one matrix per rank (its
vocabulary half, as convert_dsv41.py splits the bf16 head), K bits (mcg codebook, tools/exl3_quant.py), the Hessian of
the head's input (tools/dsrun VE_CALIB_DENSE with VE_CALIB_ONLY=hd: L<n_layers>.hd.x16, f16 [n][5120]). The engine
takes it for the decode steps of the dense EXL3 profile (VE_DS_DX3) and for the DSpark drafter's head (its error only
moves the acceptance rate there).

    python dsv41_head_quant.py <head.safetensors | orig_dir> <hd.x16 | none> <out_dir> [bits=4] [tensor=head.weight] [name=head]

Out: <out>/<name>.safetensors, "<name>.r<k>.{trellis,suh,svh,mcg}" (the dense_x3 overlay names), and <name>.json: per
rank the output error on held-out calibration rows (|X (W_hat - W)^T|^2 / |X W^T|^2) and the top-1 agreement of the
quantized half's logits with the original's. hd none: no calibration (identity Hessian, random check rows); hd
tensor:<name>: that table's rows are the inputs, e.g. the DSpark drafter's Markov head (tensor mtp.2.markov_head.head.weight
[vocab, 256], name mk_head) reads rows of mtp.2.markov_head.embed.weight. Run in the pytorch image with exllamav3_ext.
"""
import glob
import json
import os
import struct
import sys
import time

import numpy as np

TP = 2


def load_head(src, tensor="head.weight"):   # [V, K] bf16 -> fp32 torch (cpu)
    import torch
    files = [src] if src.endswith(".safetensors") else sorted(glob.glob(f"{src}/*.safetensors"))
    for f in files:
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            hdr = json.loads(h.read(n))
            if tensor not in hdr:
                continue
            t = hdr[tensor]
            assert t["dtype"] == "BF16", t
            b, e = t["data_offsets"]
            h.seek(8 + n + b)
            u = np.frombuffer(h.read(e - b), np.uint16).reshape(t["shape"])
            return torch.from_numpy(u.astype(np.uint32) << 16).view(torch.float32)
    raise SystemExit(f"no {tensor} in {src}")


def main():
    import torch
    from safetensors.torch import save_file
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exl3_quant as xq
    src, hd, out = sys.argv[1], sys.argv[2], sys.argv[3]
    bits = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    tensor = sys.argv[5] if len(sys.argv) > 5 else "head.weight"
    name = sys.argv[6] if len(sys.argv) > 6 else "head"
    dev = "cuda"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    W = load_head(src, tensor)
    V, D = W.shape
    assert V % (TP * 128) == 0 and D % 128 == 0
    if hd == "none":
        X = torch.randn(20000, D, generator=torch.Generator().manual_seed(1))
    elif hd.startswith("tensor:"):   # the input rows are a table's rows (the Markov head reads Markov embeddings)
        X = load_head(src, hd[7:])
    else:
        X = torch.from_numpy(np.fromfile(hd, np.float16).reshape(-1, D).astype(np.float32))
    perm = torch.randperm(X.shape[0], generator=torch.Generator().manual_seed(0))
    Xc, Xe = X[perm[4096:]].to(dev), X[perm[:4096]].to(dev)   # Hessian rows, held-out check rows
    if hd == "none":
        H = torch.eye(D, device=dev)
    else:
        H = torch.zeros(D, D, device=dev)
        for i in range(0, Xc.shape[0], 8192):
            H += Xc[i:i + 8192].T @ Xc[i:i + 8192]
        H /= Xc.shape[0]
    print(f"{tensor} [{V}, {D}], {X.shape[0]} calibration rows; {time.time() - t0:.0f} s", flush=True)
    del Xc
    tensors, info = {}, {}
    Vr = V // TP
    for r in range(TP):
        Wr = W[r * Vr:(r + 1) * Vr].to(dev)
        (tens, Wh), = xq.quantize_many([Wr], H, [9000 + r], bits=bits)
        ref = Xe @ Wr.T
        q = Xe @ Wh.T
        info[f"r{r}"] = {"error": float(((q - ref) ** 2).sum() / (ref ** 2).sum()),
                         "top1": float((q.argmax(1) == ref.argmax(1)).float().mean())}
        for k, v in tens.items():
            tensors[f"{name}.r{r}.{k}"] = v.contiguous().clone()
        print(f"rank {r}: {info[f'r{r}']}, {time.time() - t0:.0f} s", flush=True)
        del Wr, Wh, ref, q
        torch.cuda.empty_cache()
    json.dump(info, open(f"{out}/{name}.json", "w"), indent=1)
    save_file(tensors, f"{out}/{name}.safetensors.tmp")
    os.replace(f"{out}/{name}.safetensors.tmp", f"{out}/{name}.safetensors")
    print(f"ALL_DONE {name} K{bits}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
