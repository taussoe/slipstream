"""E4M3 inside the trellis search (research/17, measure A.1): tile error of GLM-5.3-Flash expert weights after
incoherence processing (as tools/exl3_quant.py, no LDLQ), K4 and K3, for
  f16    : the search and the values in fp16 (decode today)
  post   : the same states, values rounded to e4m3 afterwards (what the FP8 prefill GEMM reads today)
  search : the codebook values rounded to e4m3 inside the search (prefill and decode would read the same values)
Run in an image with torch + nvcc:   python exl3_f8_test.py <bf16_snapshot> [tiles per matrix]
"""
import math
import sys
import time

import torch

import exl3_quant as xq
import fmt_compare as fc

dev = "cuda"
xq.BACKEND = "ours"
bf = fc.Reader(sys.argv[1])
NT = int(sys.argv[2]) if len(sys.argv) > 2 else 512


def regularized(W, seed):
    """W [N_out, K_in] -> the rotated, scaled matrix W_r [K, N] whose tiles the trellis codes (incoherence processing
    of exl3_quant.quantize, global scale left at 1: the search below picks it per variant)"""
    g_ = torch.Generator(device="cpu").manual_seed(seed)
    W = W.T.contiguous().float()
    K, N = W.shape
    su = (torch.randint(0, 2, (K,), generator=g_) * 2 - 1).float().to(dev)
    sv = (torch.randint(0, 2, (N,), generator=g_) * 2 - 1).float().to(dev)
    h = xq.hadamard(128, dev)
    sig = W.pow(2).mean(0).sqrt()
    v = sv * sig / sig.mean()
    Wr = (W / v).reshape(K, N // 128, 128) @ h
    Wr = Wr.reshape(K, N)
    rho = Wr.pow(2).mean(1).sqrt()
    Wr = Wr / (su * rho / (-xq.CB_SCALE))[:, None]
    return (h @ Wr.reshape(K // 128, 128, N)).reshape(K, N)


def e4m3(x):
    return x.to(torch.float8_e4m3fn).float()


tiles = []
for L, e in ((3, 5), (20, 100), (40, 250)):
    for m in ("gate", "up", "down"):
        W = bf.get(f"model.language_model.layers.{L}.mlp.experts.{e}.{m}_proj.weight").to(dev).float()
        t = xq.to_tiles(regularized(W, L * 1000 + e))
        tiles.append(t[torch.randperm(t.shape[0], generator=torch.Generator().manual_seed(e))[:NT].to(dev)])
tiles = torch.cat(tiles)
print(f"{tiles.shape[0]} tiles", flush=True)
for bits in (4, 3):
    res = {}
    for g in (0.9, 1.0, 1.1):   # the global scale matters for the fp8 grid: report the best per variant
        x = tiles * g
        t0 = time.time()
        st, q = xq.trellis_quant(x, bits, False)
        ms = float((x ** 2).mean())
        f16 = float(((q - x) ** 2).mean()) / ms
        post = float(((e4m3(q) - x) ** 2).mean()) / ms
        st8, q8 = xq.trellis_quant(x, bits, True)
        search = float(((q8 - x) ** 2).mean()) / ms
        for k, v in (("f16", f16), ("post", post), ("search", search)):
            res[k] = min(res.get(k, math.inf), v)
        print(f"K{bits} g {g}: rel MSE f16 {f16:.5f}, post-rounded {post:.5f} ({post / f16 - 1:+.1%}), "
              f"in-search {search:.5f} ({search / f16 - 1:+.1%})  [{time.time() - t0:.0f} s]", flush=True)
    print(f"K{bits} best: f16 {res['f16']:.5f}, post {res['post']:.5f} ({res['post'] / res['f16'] - 1:+.1%}), "
          f"search {res['search']:.5f} ({res['search'] / res['f16'] - 1:+.1%})", flush=True)
