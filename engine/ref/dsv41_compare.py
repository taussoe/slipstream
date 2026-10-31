"""Compare slipstream's DeepSeek-V4.1 run (tools/dsrun) with the CPU reference (ref/dsv41_ref.py), sequence 0.

    python dsv41_compare.py <ref_dir> <engine_trace_dir> [--logits <prefix> --ids ids.txt]

Per block: relative RMS error of the hc stream (engine h_L<i>.bf16 [S][4][D] vs reference h_L<i>.pt [B][S][4][D]) and
the cosine of each row; with --logits, per sequence the KL(ref || engine), top-1 agreement and both ppl (the engine's
<prefix>.r0.f16 / .r1.f16 vocabulary halves, rows of all sequences in order).
"""
import argparse
import glob
import json
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("eng")
    ap.add_argument("--logits"); ap.add_argument("--ids")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.ref, "meta.json")))
    S0 = meta["lens"][0]
    for f in sorted(glob.glob(os.path.join(a.eng, "h_L*.bf16")), key=lambda p: int(p.split("_L")[1].split(".")[0])):
        L = int(f.split("_L")[1].split(".")[0])
        rf = os.path.join(a.ref, f"h_L{L}.pt")
        if not os.path.exists(rf):
            continue
        e = torch.from_numpy(np.fromfile(f, np.uint16).astype(np.int32) << 16).view(torch.float32).reshape(-1, 4, 5120)[:S0]
        r = torch.load(rf)[0, :S0].float()
        err = ((e - r).pow(2).mean() / r.pow(2).mean()).sqrt().item()
        cos = torch.nn.functional.cosine_similarity(e.flatten(1), r.flatten(1), dim=1)
        print(f"layer {L:2d}: rel rms err {err:.4f}, row cos min {cos.min().item():.5f} mean {cos.mean().item():.5f}")
    if a.logits:
        ref = torch.load(os.path.join(a.ref, "logits.pt")).float()
        halves = [np.fromfile(f"{a.logits}.r{k}.f16", np.float16) for k in range(2) if os.path.exists(f"{a.logits}.r{k}.f16")]
        V = ref.shape[-1] // len(halves)
        eng = np.concatenate([h.reshape(-1, V) for h in halves], 1)
        seqs = [[int(t) for t in l.split()] for l in open(a.ids) if l.strip()]
        o = 0
        for b, s in enumerate(seqs):
            n = len(s)
            el = torch.from_numpy(eng[o:o + n].astype(np.float32))
            o += n
            rl = ref[b, :n]
            lr, le = torch.log_softmax(rl, -1), torch.log_softmax(el, -1)
            kl = (lr.exp() * (lr - le)).sum(-1)
            tgt = torch.tensor(s[1:])
            ppl_r = torch.exp(-lr[:-1].gather(1, tgt[:, None]).mean()).item()
            ppl_e = torch.exp(-le[:-1].gather(1, tgt[:, None]).mean()).item()
            agree = (rl.argmax(-1) == el.argmax(-1)).float().mean().item()
            print(f"seq {b}: {n} tokens, KL mean {kl.mean().item():.5f} max {kl.max().item():.4f}, top-1 agree {agree:.3f}, "
                  f"ppl ref {ppl_r:.3f} engine {ppl_e:.3f}")


if __name__ == "__main__":
    main()
