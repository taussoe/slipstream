"""EXL3 expert overlay for a converted GLM-5.3-Flash weight set (engine: VE_EXL3=<overlay dir>).

For every chosen MoE layer the overlay holds the routed experts as EXL3 2-4 bpw tensors (this rank's slice; the width
per matrix follows from the trellis size, gate and up of an expert alike) and the
shared expert as a dense NVFP4 pair (the EXL3 MoE kernels run routed experts only); the engine then leaves the base
weight set's FP4 experts / shared expert of those layers on the host (not loaded).

  L<L>.mlp.experts.{e}.{gate,up}.trellis  u8 [K/16, rank N/16, 32 * bits B]   (N = moe_intermediate split by rank)
  L<L>.mlp.experts.{e}.{gate,up}.suh f32 [K], .svh f32 [rank N]
  L<L>.mlp.experts.{e}.down.trellis       u8 [rank K/16, N/16, 32 * bits B]   (K split by rank: partial sums like FP4 down)
  L<L>.mlp.experts.{e}.down.suh f32 [rank K], .svh f32 [N]
  L<L>.mlp.shared_dense.gate_up / .down   NVFP4 (requantized from the base snapshot's BF16 shared expert), or with
  --shared-src the shared expert as EXL3 expert n_routed (L<L>.mlp.experts.288.*: one more MoE slot, weight 1)

The source is any EXL3 checkpoint with exllamav3 tensor names (model.language_model.layers.L.mlp.experts.E.
gate_proj.trellis / suh / svh / mcg), 2-4 bits, mcg codebook: our own quantizer's output (tools/exl3_quant.py) or a
third-party checkpoint for testing.

    python exl3_overlay.py <exl3_src> <base_snapshot (nvidia NVFP4: BF16 shared experts)> <out> --tp 2 --rank r
        [--layers 3,4,5 | all] [--fp4-mse]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert_glm5 import PFX, Writer  # noqa: E402
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import nvfp4_scale2, quantize_nvfp4, quantize_nvfp4_mse  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("base"); ap.add_argument("out")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--fp4-mse", action="store_true")
    ap.add_argument("--shared-src", default="", help="EXL3 shared experts (tools/exl3_quant_shared.py): stored as expert "
                    "n_routed (an EXL3 slot, no dense shared expert)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    src, base = Checkpoint(a.src), Checkpoint(a.base)
    shs = Checkpoint(a.shared_src) if a.shared_src else None
    cfg = json.load(open(f"{a.base}/config.json"))["text_config"]
    tp, rk = a.tp, a.rank
    n_exp, I_full = cfg["n_routed_experts"], cfg["moe_intermediate_size"]
    I = I_full // tp
    assert I % 128 == 0
    moe_layers = [L for L in range(cfg["num_hidden_layers"]) if f"{PFX}layers.{L}.mlp.experts.0.gate_proj.trellis" in src]
    layers = moe_layers if a.layers == "all" else [int(x) for x in a.layers.split(",")]
    assert all(L in moe_layers for L in layers), (layers, moe_layers)
    W = Writer(a.out)
    quant = quantize_nvfp4_mse if a.fp4_mse else quantize_nvfp4
    t0 = time.time()

    def f32(ck, name):
        t = ck.get(name)
        return bf16_to_f32(t) if ck.index[name][3] == "BF16" else t.astype(np.float32)

    def dense(name, mats, s2):
        full = np.concatenate(mats)
        c, s, _ = quant(full, s2)
        W.fp4(name, c, s, s2)
        W.index[name]["parts"] = [int(m.shape[0]) for m in mats]

    for L in layers:
        m, o = f"{PFX}layers.{L}.mlp.", f"L{L}.mlp."
        for e in range(n_exp + (1 if shs else 0)):
            for proj, short in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
                ck, p = (src, f"{m}experts.{e}.{proj}.") if e < n_exp else (shs, f"{m}shared_experts.{proj}.")
                tr = ck.get(p + "trellis")
                assert tr.shape[-1] in (32, 48, 64) and f"{p}mcg" in ck, f"{p}: only 2-4 bpw mcg supported ({tr.shape})"
                if short == "up":
                    assert tr.shape[-1] == gate_w, f"{p}: gate and up differ in width (the engine needs one per pair)"
                gate_w = tr.shape[-1]
                suh, svh = ck.get(p + "suh").astype(np.float32), ck.get(p + "svh").astype(np.float32)
                sl = slice(rk * I // 16, (rk + 1) * I // 16)
                if short == "down":
                    tr, suh = tr[sl], suh[rk * I:(rk + 1) * I]
                else:
                    tr, svh = tr[:, sl], svh[rk * I:(rk + 1) * I]
                W.raw(f"{o}experts.{e}.{short}.trellis", np.ascontiguousarray(tr).view(np.uint8), "u8")
                W.raw(f"{o}experts.{e}.{short}.suh", suh, "f32")
                W.raw(f"{o}experts.{e}.{short}.svh", svh, "f32")
        if shs:
            print(f"layer {L}: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)
            continue
        sh = m + "shared_experts."
        g, u, d = (f32(base, sh + x + ".weight") for x in ("gate_proj", "up_proj", "down_proj"))
        dense(o + "shared_dense.gate_up", [g[rk * I:(rk + 1) * I], u[rk * I:(rk + 1) * I]], max(nvfp4_scale2(g), nvfp4_scale2(u)))
        dense(o + "shared_dense.down", [np.ascontiguousarray(d[:, rk * I:(rk + 1) * I])], nvfp4_scale2(d))
        print(f"layer {L}: {time.time() - t0:.0f}s, {W.off / 1e9:.1f} GB", flush=True)
    W.f.close()
    json.dump({"model": "glm5_next.exl3_overlay", "exl3_layers": layers, "shared_exl3": bool(shs), "tp": {"size": tp, "rank": rk},
               "tensors": W.index}, open(os.path.join(a.out, "index.json"), "w"))
    print(f"done: {len(W.index)} tensors, {W.off / 1e9:.2f} GB in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
