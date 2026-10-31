"""Build a GPU test case from REAL Qwen3.8-Flash-Next experts: repack layer-L experts (lossless
NVFP4 -> slipstream fragment layout), pick R token rows with random activations and random top-k routing,
and compute the expected MoE output in numpy with our validated decoders.

usage: python make_moe_case.py <nvfp4_snapshot> <out_dir> [R] [layer]
Files (little-endian raw): see write() calls; meta.txt holds the integers/floats.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from formats import dequant_nvfp4  # noqa: E402
from st import Checkpoint  # noqa: E402
from vpack import interleave_gate_up, nibbles_from_packed, pack_fragment  # noqa: E402

snap, out = sys.argv[1], sys.argv[2]
R = int(sys.argv[3]) if len(sys.argv) > 3 else 4
L = int(sys.argv[4]) if len(sys.argv) > 4 else 3
TOPK, E, H, I = 10, 512, 2560, 640
os.makedirs(out, exist_ok=True)
ck = Checkpoint(snap)
rng = np.random.default_rng(1)

x = (rng.standard_normal((R, H)) * 0.5).astype(np.float16)
route_ids = np.stack([rng.choice(E, TOPK, replace=False) for _ in range(R)])           # [R, 10]
route_w = rng.random((R, TOPK)).astype(np.float32); route_w /= route_w.sum(1, keepdims=True)
experts = sorted(set(route_ids.ravel().tolist()))                                        # union
slot_of = {e: i for i, e in enumerate(experts)}
S = len(experts)
slot_w = np.zeros((S, R), dtype=np.float32)                                              # weight 0 if not routed
for r in range(R):
    for e, w in zip(route_ids[r], route_w[r]):
        slot_w[slot_of[e], r] = w

blob_gu, blob_d = bytearray(), bytearray()
meta_gu, meta_d = [], []
y_ref = np.zeros((R, H), dtype=np.float64)
xf = x.astype(np.float32)
for e in experts:
    pre = f"model.language_model.layers.{L}.mlp.experts.{e}."
    g_w, g_s, g_s2 = ck.get(pre + "gate_proj.weight"), ck.get(pre + "gate_proj.weight_scale"), float(ck.get(pre + "gate_proj.weight_scale_2"))
    u_w, u_s, u_s2 = ck.get(pre + "up_proj.weight"), ck.get(pre + "up_proj.weight_scale"), float(ck.get(pre + "up_proj.weight_scale_2"))
    d_w, d_s, d_s2 = ck.get(pre + "down_proj.weight"), ck.get(pre + "down_proj.weight_scale"), float(ck.get(pre + "down_proj.weight_scale_2"))
    assert g_s2 == u_s2, "gate/up per-tensor scales differ -> would need per-half scale2"
    codes = interleave_gate_up(nibbles_from_packed(g_w), nibbles_from_packed(u_w))
    scales = interleave_gate_up(g_s, u_s)
    w, s = pack_fragment(codes, scales)
    meta_gu.append((len(blob_gu), len(blob_gu) + len(w), len(w) + len(s), g_s2)); blob_gu += w.tobytes() + s.tobytes()
    w, s = pack_fragment(nibbles_from_packed(d_w), d_s)
    meta_d.append((len(blob_d), len(blob_d) + len(w), len(w) + len(s), d_s2)); blob_d += w.tobytes() + s.tobytes()
    # expected (fp32 math on dequantized weights; h rounded to f16 like the kernel)
    G, U, D = dequant_nvfp4(g_w, g_s, g_s2), dequant_nvfp4(u_w, u_s, u_s2), dequant_nvfp4(d_w, d_s, d_s2)
    gx, ux = xf @ G.T, xf @ U.T
    h = (gx / (1 + np.exp(-gx)) * ux).astype(np.float16).astype(np.float32)
    y_ref += slot_w[slot_of[e]][:, None] * (h @ D.T)

open(f"{out}/gate_up.bin", "wb").write(blob_gu)
open(f"{out}/down.bin", "wb").write(blob_d)
x.tofile(f"{out}/x.bin")
slot_w.tofile(f"{out}/slot_w.bin")
y_ref.astype(np.float32).tofile(f"{out}/y_ref.bin")
with open(f"{out}/meta.txt", "w") as f:
    f.write(f"{R} {S} {H} {I}\n")
    for (wo, so, _, s2g), (dwo, dso, _, s2d) in zip(meta_gu, meta_d):
        f.write(f"{wo} {so} {s2g!r} {dwo} {dso} {s2d!r}\n")
print(f"R={R} layer={L} union={S} experts; gate_up {len(blob_gu)/1e6:.1f} MB, down {len(blob_d)/1e6:.1f} MB; |y_ref|={np.abs(y_ref).mean():.4f}")
