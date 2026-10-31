"""Expert weight formats vs BF16 on real activations (GLM-5.3-Flash routed experts).

Runs on the GPU in an image with torch and exllamav3_ext (exl3() below decodes EXL3 tensors with it):
  docker run --rm --gpus all -v $HOME:$HOME --entrypoint python3 <image> fmt_compare.py [our EXL3 dir]
Inputs: the BF16 and NVIDIA NVFP4 snapshots, optionally an EXL3 quant of our own, and MoE input activations dumped by
`grun --trace <dir>` (s<pos>.L<layer>.mlp_in.f32, the normed sub-block input the experts see).
Metric per expert: relative error of its output down(silu(gate x) * up x) over the activations, plus per matrix.
"""
import glob
import json
import os
import sys
import types

import torch

HUB = os.path.expanduser("~/.cache/huggingface/hub")
ACTS = [os.path.expanduser(p) for p in ("~/vref/glm/acts_prose", "~/vref/glm/acts_code")]
LAYERS = [3, 10, 20, 30, 40, 44]
EXPERTS = [0, 7, 70, 150, 287]
dev = "cuda"


def snap(repo):
    return glob.glob(f"{HUB}/models--{repo}/snapshots/*")[0]


class Reader:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = path
        self.idx = json.load(open(path + "/model.safetensors.index.json"))["weight_map"]
        self.open = {}
        self.so = safe_open

    def get(self, name):
        f = self.idx[name]
        if f not in self.open:
            self.open[f] = self.so(f"{self.path}/{f}", framework="pt", device="cpu")
        return self.open[f].get_tensor(name)

    def has(self, name):
        return name in self.idx


E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=dev)
MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=dev)


def e2m1_round(q):   # nearest E2M1 value (saturating at 6), ties to the even code
    a = q.abs()
    idx = torch.bucketize(a, MIDS, right=False)          # a == mid -> lower index
    tie = torch.isin(a, MIDS) & (idx % 2 == 1)
    idx = torch.where(tie, idx + 1, idx).clamp(max=7)
    return E2M1[idx] * torch.where(q < 0, -1.0, 1.0)


def to_e4m3(x):
    return x.clamp(max=448.0).to(torch.float8_e4m3fn).to(torch.float32)


def quant_fp4(w, block, scale="e4m3", mse=False):
    """w [N, K] fp32 -> dequantized fp32: E2M1 codes, one scale per `block` k (e4m3 x fp32 scale2, or e8m0)."""
    n, k = w.shape
    b = w.reshape(n, k // block, block)
    bmax = b.abs().amax(dim=2)
    if scale == "e8m0":   # MXFP4: power-of-two scale, amax maps into [4, 8) -> exponent floor(log2(amax)) - 2
        e = torch.floor(torch.log2(bmax.clamp(min=1e-30))) - 2
        s = torch.exp2(e)
        return (e2m1_round(b / s[..., None]) * s[..., None]).reshape(n, k)
    s2 = float(w.abs().max()) / (6 * 448) or 1.0
    base = to_e4m3(bmax / 6 / s2)
    if not mse:
        sf = torch.where(base == 0, torch.ones_like(base), base) * s2
        return (e2m1_round(b / sf[..., None]) * sf[..., None]).reshape(n, k)
    best, best_err = None, None
    codes = base.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    for off in (-2, -1, 0, 1):
        c = (codes + off).clamp(0, 0x7E).to(torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
        sf = torch.where(c == 0, torch.ones_like(c), c) * s2
        deq = e2m1_round(b / sf[..., None]) * sf[..., None]
        err = ((deq - b) ** 2).sum(dim=2)
        if best is None:
            best, best_err = deq, err
        else:
            m = err < best_err
            best = torch.where(m[..., None], deq, best)
            best_err = torch.where(m, err, best_err)
    return best.reshape(n, k)


def sylvester(n):
    h = torch.ones(1, 1, device=dev)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / h.shape[0] ** 0.5


def rot(w, quant):
    """Hadamard-rotated quantization: W' = W H (blocks of 128 along k), quantize W', Q = Q' H^T (H symmetric
    orthogonal). At run time y = Q' (H x): one fast Walsh-Hadamard transform of the activation per 128-block."""
    n, k = w.shape
    h = sylvester(128)
    wr = (w.view(n, k // 128, 128) @ h).view(n, k)
    return (quant(wr).view(n, k // 128, 128) @ h.T).view(n, k)


def nvidia_nvfp4(r, p):
    w = r.get(p + ".weight").to(dev)                       # uint8 [N, K/2], low nibble = even k
    s = r.get(p + ".weight_scale").to(dev).to(torch.float32)   # e4m3 [N, K/16]
    s2 = float(r.get(p + ".weight_scale_2"))
    codes = torch.stack([w & 15, w >> 4], dim=-1).reshape(w.shape[0], -1).long()
    v = E2M1[codes]
    return (v.reshape(v.shape[0], -1, 16) * s[..., None] * s2).reshape(v.shape[0], -1)


_HAD = {}


def hadamard(dim):
    """exllamav3's own Hadamard (util/hadamard.py, MIT), loaded as a standalone module (its package __init__ pulls in
    the whole generator stack): the matrix get_weight_tensor uses, scaled 1/sqrt(dim)."""
    if dim not in _HAD:
        import importlib.util
        import math
        spec = importlib.util.find_spec("exllamav3")
        path = os.path.join(list(spec.submodule_search_locations)[0], "util", "hadamard.py")
        src = open(path).read().replace("from ..ext import exllamav3_ext as ext", "import exllamav3_ext as ext")
        mod = types.ModuleType("exl3_hadamard")
        mod.__file__ = path
        exec(compile(src, path, "exec"), mod.__dict__)
        _HAD[dim] = mod.get_hadamard_dt(dim, dev, torch.float32, 1 / math.sqrt(dim))
    return _HAD[dim]


def exl3(r, p, n, k):
    """EXL3 weight [n, k]: the extension's trellis reconstruction, then LinearEXL3.get_weight_tensor's steps
    (Hadamard 128 on the input side, * suh, Hadamard 128 on the output side, * svh)."""
    import exllamav3_ext as ext
    t = {x: r.get(f"{p}.{x}").to(dev) for x in ("suh", "svh", "trellis", "mcg") if r.has(f"{p}.{x}")}
    K = t["trellis"].shape[-1] // 16
    w = torch.empty((k, n), dtype=torch.half, device=dev)
    ext.reconstruct(w, t["trellis"], K, "mcg" in t, False)
    w = w.float()
    h = hadamard(128)
    w = (h @ w.view(-1, 128, n)).view(k, n)
    w = w * t["suh"].float().unsqueeze(1)
    w = (w.view(k, -1, 128) @ h).view(k, n)
    w = w * t["svh"].float().unsqueeze(0)
    return w.T.contiguous()


def acts(layer):
    xs = []
    for d in ACTS:
        for f in glob.glob(f"{d}/s*.L{layer}.mlp_in.f32"):
            xs.append(torch.from_file(f, size=4096, dtype=torch.float32))
    return torch.stack(xs).to(dev).half().float()   # the experts see f16 inputs


def main():
    bf = Reader(snap("zai-org--GLM-5.3-Flash-BF16"))
    nv = Reader(snap("nvidia--GLM-5.3-Flash-NVFP4"))
    ex = Reader(os.path.expanduser(sys.argv[1])) if len(sys.argv) > 1 else None   # an EXL3 quant of our own
    fmts = {
        "nvidia NVFP4 (4.5)": None,
        "NVFP4 g16 amax (4.5)": lambda w: quant_fp4(w, 16),
        "NVFP4 g16 MSE (4.5)": lambda w: quant_fp4(w, 16, mse=True),
        "FP4 e4m3/32 MSE (4.25)": lambda w: quant_fp4(w, 32, mse=True),
        "MXFP4 e8m0/32 (4.25)": lambda w: quant_fp4(w, 32, scale="e8m0"),
        "FP4 e4m3/64 MSE (4.125)": lambda w: quant_fp4(w, 64, mse=True),
        "H128 + NVFP4 g16 MSE (4.5)": lambda w: rot(w, lambda x: quant_fp4(x, 16, mse=True)),
        "H128 + FP4 e4m3/32 MSE (4.25)": lambda w: rot(w, lambda x: quant_fp4(x, 32, mse=True)),
        "H128 + FP4 e4m3/64 MSE (4.125)": lambda w: rot(w, lambda x: quant_fp4(x, 64, mse=True)),
    }
    if ex is not None:
        fmts["EXL3 4bpw, ours (4.0)"] = None
    tot = {f: [] for f in fmts}
    per = {f: {m: [] for m in ("gate", "up", "down")} for f in fmts}
    for L in LAYERS:
        X = acts(L)
        for e in EXPERTS:
            p = f"model.language_model.layers.{L}.mlp.experts.{e}"
            W = {m: bf.get(f"{p}.{m}_proj.weight").to(dev).float() for m in ("gate", "up", "down")}
            H = torch.nn.functional.silu(X @ W["gate"].T) * (X @ W["up"].T)
            Y = H @ W["down"].T
            for f, q in fmts.items():
                Q = {}
                for m in ("gate", "up", "down"):
                    n, k = W[m].shape
                    if f.startswith("nvidia"):
                        Q[m] = nvidia_nvfp4(nv, f"{p}.{m}_proj")
                    elif f.startswith("EXL3"):
                        Q[m] = exl3(ex, f"{p}.{m}_proj", n, k)
                    else:
                        Q[m] = q(W[m])
                    inp = X if m != "down" else H
                    ref = inp @ W[m].T
                    per[f][m].append(float(((inp @ Q[m].T - ref) ** 2).sum() / (ref ** 2).sum()))
                Hq = torch.nn.functional.silu(X @ Q["gate"].T) * (X @ Q["up"].T)
                Yq = Hq @ Q["down"].T
                tot[f].append(float(((Yq - Y) ** 2).sum() / (Y ** 2).sum()))
        print(f"layer {L} done ({X.shape[0]} activation rows)", flush=True)
    base = sum(tot["nvidia NVFP4 (4.5)"]) / len(tot["nvidia NVFP4 (4.5)"])
    print("| format (bits/weight) | expert output rel. error | vs NVIDIA NVFP4 | gate | up | down |")
    print("|---|---|---|---|---|---|")
    for f in fmts:
        t = sum(tot[f]) / len(tot[f])
        g, u, d = (sum(per[f][m]) / len(per[f][m]) for m in ("gate", "up", "down"))
        print(f"| {f} | {t:.5f} | {t / base:.2f}x | {g:.5f} | {u:.5f} | {d:.5f} |")


if __name__ == "__main__":
    main()
