"""Checks of tools/exl3_quant.py (run in an image with torch + nvcc + exllamav3_ext):
1. our packed trellis decodes (exllamav3 ext.reconstruct and tools/exl3_ref) to exactly the values the Viterbi chose;
2. the full reconstruction diag(suh) Had Q Had diag(svh) equals the quantizer's W_hat;
3. error level on a Gaussian matrix (identity Hessian) and with a random correlated Hessian (LDLQ must lower the
   H-weighted error vs no feedback)."""
import time

import numpy as np
import torch

import exl3_quant as xq
import exl3_ref
import exllamav3_ext as ext

dev = "cuda"
import sys
xq.BACKEND = sys.argv[1] if len(sys.argv) > 1 else "exl3lib"
print("backend", xq.BACKEND)
torch.manual_seed(0)
N, K = 512, 1024
W = torch.randn(N, K, device=dev)
t0 = time.time()
tens, Wh = xq.quantize(W, None)
torch.cuda.synchronize()
print(f"quantize {N}x{K}: {time.time() - t0:.1f} s")
tr = tens["trellis"]
# 1. decode of the packed trellis
q_ext = torch.empty((K, N), dtype=torch.half, device=dev)
ext.reconstruct(q_ext, tr.to(dev), 4, True, False)
q_ref = exl3_ref.reconstruct(tr.numpy(), "mcg")
print("ext.reconstruct == reference decoder:", bool((q_ext.cpu().numpy().view(np.uint16) == q_ref.view(np.uint16)).all()))
# 2. reconstruction through suh / svh
hk = xq.hadamard(128, dev)
Q = q_ext.float()
R = (hk @ Q.reshape(K // 128, 128, N)).reshape(K, N) * tens["suh"].float().to(dev)[:, None]
R = (R.reshape(K, N // 128, 128) @ hk).reshape(K, N) * tens["svh"].float().to(dev)[None, :]
rel = float(((R.T - Wh) ** 2).sum() / (Wh ** 2).sum())
print(f"reconstruction from stored tensors vs W_hat: rel diff {rel:.2e} (fp16 suh/svh rounding only)")
print(f"Gaussian, identity H: rel MSE {float(((Wh - W) ** 2).sum() / (W ** 2).sum()):.5f}")
# 3. correlated Hessian: LDLQ vs none
X = torch.randn(4096, K, device=dev) @ (torch.eye(K, device=dev) + 0.3 * torch.randn(K, K, device=dev) / K ** 0.5)
H = X.T @ X / X.shape[0]
for name, h in (("no feedback", None), ("LDLQ, scaled H", H)):
    _, Wq = xq.quantize(W, h)
    E = Wq - W
    print(f"{name:15s}: H-weighted rel error {float(torch.einsum('nk,kl,nl->', E, H, E) / torch.einsum('nk,kl,nl->', W, H, W)):.5f}")
