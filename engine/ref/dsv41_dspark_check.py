"""DeepSeek-V4.1-Flash DSpark drafter: slipstream's block drafts against the reference drafter (ref/dsv41/model.py's
DSparkBlock stages, forward_spec) on the same inputs.

slipstream side: tools/dsrun with VE_DS_DRAFT_DUMP=<prefix> writes <prefix>.mh (the drafter's context rows of every
prompt position, bf16 [S][3][5120]: the mean over the hc streams of the inputs of the target layers) and
<prefix>.drafts ("p tok d_1 .. d_B c_1 .. c_B": the block drafted from token tok at position p, the window holding
positions < p). Here the reference stages get the same context rows: the window seeded with rows 0 .. p - 2
(forward_spec at start_pos 0), then the decode call with row p - 1 and token tok at start_pos p - 1 (its block starts
at p). Its routed experts are the original MXFP4 ones, the head bf16; slipstream's are EXL3 (K4) and, by default, bf16.

    dsv41_dspark_check.py <orig_dir> <ids_file> <prefix> [--x3 <dsp_r0_dir>,<dsp_r1_dir>] [--threads 16]

--x3: the routed experts from slipstream's drafter dirs (convert_dsv41.py --part dspark: both ranks' halves of the EXL3
K4 experts, joined here), so both sides run the same weights; without it, the original MXFP4 shards of <orig_dir>.

Prints per cut the drafts of both and how many leading drafts agree, and the confidences (reference: sigmoid of the
confidence head; slipstream's d.cf).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsv41_ref as R   # noqa: E402
M = R.M


class VbinExperts:
    """Experts.fetch from slipstream's two drafter dirs: D<s>.mlp.experts.<e>.<gate|up|down>.{trellis,suh,svh}, the
    rank halves joined (gate / up: N tiles + svh split; down: K tiles + suh split)"""

    def __init__(self, dirs):
        self.r = []
        for d in dirs:
            ix = json.load(open(os.path.join(d, "index.json")))["tensors"]
            self.r.append((ix, np.memmap(os.path.join(d, "weights.vbin"), np.uint8, "r")))

    def get(self, rk, name):
        ix, mm = self.r[rk]
        t = ix[name]
        b = np.array(mm[t["off"]:t["off"] + t["bytes"]])
        if t["kind"] == "f32":
            return torch.from_numpy(b.view(np.float32).reshape(t["shape"]).copy())
        sh = t["shape"]
        return torch.from_numpy(b.view(np.int16).reshape(sh[0], sh[1], sh[2] // 2).copy())

    def fetch(self, prefix, ids):
        st = prefix.split(".")[1]
        out = {}
        for e in ids:
            ws = {}
            for role, w in (("gate", "w1"), ("up", "w3"), ("down", "w2")):
                n = f"D{st}.mlp.experts.{e}.{role}."
                tr = [self.get(r, n + "trellis") for r in range(2)]
                su = [self.get(r, n + "suh") for r in range(2)]
                sv = [self.get(r, n + "svh") for r in range(2)]
                if role == "down":
                    t = {"trellis": torch.cat(tr, 0), "suh": torch.cat(su), "svh": sv[0]}
                else:
                    t = {"trellis": torch.cat(tr, 1), "suh": su[0], "svh": torch.cat(sv)}
                ws[w] = R.exl3_weight(t, "mcg")
            out[e] = (ws["w1"], ws["w2"], ws["w3"])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig"); ap.add_argument("ids"); ap.add_argument("prefix")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--x3", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.bfloat16)
    orig_dir = os.path.expanduser(a.orig)
    seq = [int(t) for t in open(a.ids).readline().split()]
    cuts = [[float(x) for x in l.split()] for l in open(a.prefix + ".drafts") if l.strip()]
    cfg = json.load(open(os.path.join(orig_dir, "inference", "config.json")))
    fields = {f for f in M.ModelArgs.__dataclass_fields__}
    args = M.ModelArgs(**{k: v for k, v in cfg.items() if k in fields})
    args.max_batch_size, args.max_seq_len = 1, (len(seq) + 128 + 127) // 128 * 128
    args.temperature = 0
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
    B = args.dspark_block_size
    S = os.path.getsize(a.prefix + ".mh") // (3 * args.dim * 2)
    mh = torch.from_numpy(np.fromfile(a.prefix + ".mh", np.uint16).reshape(S, 3 * args.dim).view(np.int16)).view(
        torch.bfloat16).reshape(1, S, 3 * args.dim)

    remotes = {}
    orig = R.Store(orig_dir, remotes)
    experts = VbinExperts(a.x3.split(",")) if a.x3 else R.Experts(orig, True)
    embed = M.ParallelEmbedding(args.vocab_size, args.dim)
    R.load_params(embed, "embed.", orig)
    head = M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    R.load_params(head, "head.", orig)
    stages = []
    for s in range(args.n_mtp_layers):
        with torch.device("meta"):
            blk = M.DSparkBlock(args.n_layers + s, args)
        blk.ffn.experts = torch.nn.ModuleList()
        blk.ffn.lazy = (experts, f"mtp.{s}.ffn.experts")
        blk.ffn.forward = R.moe_forward.__get__(blk.ffn)
        blk.to_empty(device="cpu")
        R.load_params(blk, f"mtp.{s}.", orig)
        blk.embed, blk.head = embed, head
        stages.append(blk)
    print(f"{len(stages)} stages loaded, {S} context rows, {len(cuts)} cuts", flush=True)

    def spec(input_ids, main_hidden, start_pos):   # Transformer.forward_spec over our stages
        h, main_x = stages[0].forward_embed(main_hidden, input_ids)
        pre_mix = M.make_identity_pre_mix(h, args.hc_mult)
        for blk in stages:
            h, pre_mix = blk(h, start_pos, pre_mix, main_x)
        return None if start_pos == 0 else stages[-1].forward_head(h, pre_mix, input_ids)

    agree, total, first = 0, 0, 0
    with torch.inference_mode():
        for c in cuts:
            p, tok = int(c[0]), int(c[1])
            ours, ocf = [int(x) for x in c[2:2 + B]], c[2 + B:2 + 2 * B]
            for blk in stages:
                R.init_buffers(blk, args)
            spec(torch.tensor([seq[p - 1]]), mh[:, :p - 1], 0)
            out, _, conf = spec(torch.tensor([tok]), mh[:, p - 1:p], p - 1)
            ref = out[0, 1:].tolist()
            k = 0
            while k < B and ref[k] == ours[k]:
                k += 1
            agree += k; total += B; first += ref[0] == ours[0]
            rc = torch.sigmoid(conf[0].float()).tolist()
            print(f"p {p:5d} tok {tok:6d}: ref {ref} ours {ours} agree {k}/{B}; conf ref "
                  f"{' '.join(f'{x:.3f}' for x in rc)} ours {' '.join(f'{x:.3f}' for x in ocf)}", flush=True)
    print(f"leading drafts equal: {agree} of {total}; first draft equal {first} of {len(cuts)}")


if __name__ == "__main__":
    main()
