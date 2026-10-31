"""Isolated sub-block check: the reference's attention / MoE of layer L run on the engine's own inputs (dsrun with
VE_DS_TRACE: ax_L<L>.f16 / fx_L<L>.f16 inputs, ay / fy outputs, sequence 0), so an error shows in the sub-block that
makes it rather than everything after it. Source layers only for attention (a layer reading another layer's compressed
KV needs that layer run first: --chain runs the attention of every layer from the last KV source up to L).

    python dsv41_sub.py <trace_dir> <S> --layers 0,1,2 [--ffn]
"""
import argparse
import os

import numpy as np
import torch

import dsv41_ref as R
M = R.M


def load(path, S, dt):
    a = np.fromfile(path, dt)
    return torch.from_numpy(a.astype(np.float32)).reshape(-1, 5120)[:S]


def rel(e, r):
    return ((e - r).pow(2).mean() / r.pow(2).mean()).sqrt().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace"); ap.add_argument("S", type=int)
    ap.add_argument("--layers", default="0,1,2")
    ap.add_argument("--ffn", action="store_true")
    ap.add_argument("--orig", default="~/dsv41/orig")
    ap.add_argument("--experts", default="chip.local:~/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/model")
    a = ap.parse_args()
    torch.set_num_threads(16)
    torch.set_default_dtype(torch.bfloat16)
    import json
    od = os.path.expanduser(a.orig)
    cfg = json.load(open(os.path.join(od, "inference", "config.json")))
    args = M.ModelArgs(**{k: v for k, v in cfg.items() if k in M.ModelArgs.__dataclass_fields__})
    args.max_batch_size, args.max_seq_len = 1, 128
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn
    remotes = {}
    orig = R.Store(od, remotes)
    experts = R.Experts(R.Store(a.experts, remotes), False) if a.ffn else None
    for L in [int(x) for x in a.layers.split(",")]:
        blk = R.build_block(L, args, None, orig, experts, None)
        with torch.inference_mode():
            x = load(os.path.join(a.trace, f"ax_L{L}.f16"), a.S, np.float16).bfloat16()[None]
            y = blk.attn(x, 0).float()[0]
            e = load(os.path.join(a.trace, f"ay_L{L}.f32"), a.S, np.float32)
            cos = torch.nn.functional.cosine_similarity(e, y, dim=1)
            print(f"layer {L} attention: rel err {rel(e, y):.4f}, row cos min {cos.min():.5f}")
            if a.ffn:
                xf = load(os.path.join(a.trace, f"fx_L{L}.f16"), a.S, np.float16).bfloat16()[None]
                yf = blk.ffn(xf).float()[0]
                ef = load(os.path.join(a.trace, f"fy_L{L}.f32"), a.S, np.float32)
                cos = torch.nn.functional.cosine_similarity(ef, yf, dim=1)
                print(f"layer {L} MoE:       rel err {rel(ef, yf):.4f}, row cos min {cos.min():.5f}")


if __name__ == "__main__":
    main()
