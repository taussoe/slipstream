"""Validate our NVFP4 decoder without trusting anyone's code: dequantize the same weight from two
independently quantized checkpoints (NVIDIA-style NVFP4 and MLX affine 4-bit) and correlate them.
A wrong nibble order, scale layout or e4m3 decode shows up as correlation far below ~0.99.

usage: python check_formats.py <nvfp4_snapshot> <mlx_snapshot>
"""
import json
import sys

import numpy as np

from formats import dequant_mlx_affine, dequant_mxfp8, dequant_nvfp4
from st import Checkpoint


def main():
    nv_get = Checkpoint(sys.argv[1]).get
    mx_get = Checkpoint(sys.argv[2]).get
    cfg = json.load(open(f"{sys.argv[2]}/config.json"))
    group = cfg["quantization"]["group_size"]
    def report(tag, a, b):
        corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        rel = np.linalg.norm(a - b) / np.linalg.norm(b)
        sw = a.copy(); sw[:, 0::2], sw[:, 1::2] = a[:, 1::2], a[:, 0::2]  # wrong-nibble-order control
        corr_sw = np.corrcoef(sw.ravel(), b.ravel())[0, 1]
        print(f"{tag:42s} {str(a.shape):12s} corr={corr:.4f} rel_err={rel:.3f} "
              f"|W| ours={np.abs(a).mean():.5f} mlx={np.abs(b).mean():.5f}  (swapped control {corr_sw:.3f})")

    def mlx(name, e=None):
        w, sc, bi = (mx_get(f"{name}.{x}") for x in ("weight", "scales", "biases"))
        if e is not None:
            w, sc, bi = w[e], sc[e], bi[e]
        return dequant_mlx_affine(w, sc, bi, 4, group)

    for layer, mod in [(3, "gate_proj"), (3, "down_proj"), (47, "up_proj")]:   # MXFP8 shared expert
        nv = f"model.language_model.layers.{layer}.mlp.shared_expert.{mod}"
        a = dequant_mxfp8(nv_get(nv + ".weight"), nv_get(nv + ".weight_scale"))
        report(f"MXFP8 L{layer} shared_expert.{mod}", a, mlx(f"language_model.model.layers.{layer}.mlp.shared_expert.{mod}"))
    for layer, e, mod in [(3, 0, "gate_proj"), (3, 511, "down_proj"), (30, 77, "up_proj")]:   # NVFP4 routed
        nv = f"model.language_model.layers.{layer}.mlp.experts.{e}.{mod}"
        a = dequant_nvfp4(nv_get(nv + ".weight"), nv_get(nv + ".weight_scale"), float(nv_get(nv + ".weight_scale_2")))
        report(f"NVFP4 L{layer} expert {e}.{mod}", a, mlx(f"language_model.model.layers.{layer}.mlp.switch_mlp.{mod}", e))

if __name__ == "__main__":
    main()
