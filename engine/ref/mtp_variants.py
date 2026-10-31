"""Step-1 MTP wiring variants on saved generations (mtp_eval.py --cache-dir output); loads only the MTP layer,
the final mixer and lm_head. Reports top-1 agreement and mean NLL of the main model's greedy token.

    python mtp_variants.py --cache-dir ~/mtp_work/cache --variants global,grouped
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4exp import DEFAULT_SNAPSHOT, Model, MTPState, Tok, log_softmax  # noqa: E402


class Lite(Model):
    def load_layers(self):
        self.mixer = self._gr("model.language_model.hyper_connection_mixer.", combine=False)
        self.lm_head = self.w("lm_head.weight")
        self.dense_bytes = self.lm_head.nbytes
        return []


_fuse = Model.mtp_fuse


def fuse_x(self, t_next, hc, variant="global"):
    """Extra hypothesis 'mixnorm': main streams first normed per stream by the main final mixer's hc_norm,
    then the global pre_fc_norm_hidden (as if the global norm saw already-normalized streams)."""
    if variant == "mixnorm":
        return _fuse(self, t_next, self.group_norm(hc, self.mixer["norm"]), "global")
    return _fuse(self, t_next, hc, variant)


Model.mtp_fuse = fuse_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--variants", default="global,grouped")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = Lite(a.snapshot, 8.0)
    m.load_mtp()
    tok = Tok(m.snapshot)
    from mtp_eval import PROMPTS
    res = {}
    for name, chat, prompt in PROMPTS:
        fs = glob.glob(os.path.join(a.cache_dir, f"{name}_*.npz"))
        if not fs:
            continue
        z = np.load(fs[0])
        seq, H = [int(x) for x in z["seq"]], z["H"]
        P = len(tok.encode(tok.chat(prompt) if chat else prompt))
        r = np.sqrt((H[P:] ** 2).mean(axis=2)).mean(axis=0)
        print(f"[{name}] mean per-stream RMS of main pre-mixer streams: {np.round(r, 3).tolist()}", flush=True)
        res[name] = {"stream_rms": r.tolist()}
        for v in a.variants.split(","):
            mst = MTPState(m)
            hit, nll, n = 0, 0.0, 0
            for i in range(len(seq) - 2):
                logits, _ = m.mtp_step(seq[i + 1], H[i], mst, v)
                if i + 2 >= P:
                    hit += int(np.argmax(logits)) == seq[i + 2]
                    nll -= log_softmax(logits)[seq[i + 2]]
                    n += 1
            res[name][v] = {"n": n, "top1": hit / n, "nll": nll / n}
            print(f"[{name}] {v}: top1 {hit / n:.3f}  nll {nll / n:.3f}  (n={n})", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
