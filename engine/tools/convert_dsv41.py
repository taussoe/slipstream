"""Convert DeepSeek-V4.1-Flash into slipstream weight files for one tensor-parallel rank (research/21).

Sources: the original checkpoint's non-expert tensors (tools/dsv41_fetch.py; FP8 with 32x32 UE8M0 blocks, BF16, F32)
and our own EXL3 tree for the routed experts (tools/dsv41_quant.py). The Engram tables (original
shards 47 / 48) go to separate row files, each rank only the rows of its 12 hash columns.

Output: <out>/weights.vbin + index.json (convert_glm5.py's container) and <out>/engram_L<i>.rows (+ .json):
  top        embed bf16 [V, D] (replicated), head bf16 [rank V/2, D], norm f32
  L<i>.      hc_{attn,ffn}_{fn f32 [24, 4D], base f32 [24], scale f32 [3]}, attn_norm / ffn_norm f32
  attn       wq_a mx8 [1280, D], q_norm f32; wq_b mx8 [rank 32 heads * 512, 1280]; wkv mx8 [512, D], kv_norm f32;
             sink f32 [rank 32]; wo_a mx8 [rank 4 groups * 1024, 4096] (block-diagonal: group g reads heads 8g..8g+7);
             wo_b mx8 [D, rank 4096] (row-parallel)
  compressor (KV sources 2, 8, 14, 20) cmp_wkv bf16 [512, D] (+ cmp_wgate bf16 for ratio 2), cmp_norm f32
  indexer    (index sources) idx_wq_b mx8 [4096, 1280] (all 32 heads, replicated), idx_wproj bf16 [32, D];
             key owners (KV sources) idx_wk bf16 [128, 512], idx_knorm f32
  ffn        gate bf16 [384, D], bias / bias_vl f32 [384]; shared.w13 mx8 [rank (1152 w1 | 1152 w3), D],
             shared.w2 mx8 [D, rank 1152] (row-parallel)
  routed     L<i>.mlp.experts.<e>.{gate,up,down}.{trellis u8, suh f32, svh f32} (exl3_overlay.py's layout and TP
             split: gate / up columns, down rows), codebook in index.json "exl3_cb"
  engram     (layers 1, 14) engram.wkv mx8 [25600, 3072] (this rank's 12 hash columns, row-parallel),
             engram.qk f32 [4, D] (q_weight * k_weight); top level engram.token_map / mult / prime / offset i64
FP8 dense weights are MXFP8 without requantization: an MXFP8 row block of 32 takes its 32x32 block's scale, so codes and
scales are the checkpoint's (lossless).

    python convert_dsv41.py <orig_dir> <exl3_dir> <engram_dir> <out> --rank r [--tp 2] [--layers N]
        --part dense | experts | engram   (three directories: the engine loads dense + experts overlay + rows)
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, os.path.join(HERE, "..", "ref", "dsv41"))
sys.path.insert(0, HERE)
from convert_glm5 import Writer, mx8_tiles  # noqa: E402
from formats import bf16_to_f32  # noqa: E402
from st import Checkpoint  # noqa: E402

D, NH, HD, NG, OL, QL = 5120, 64, 512, 8, 1024, 1280
IH, IHD = 32, 128
NE, INTER = 384, 2304


class VbinDspark:
    """an earlier --part dspark output dir (index.json + weights.vbin, one rank) as the source of the drafter's EXL3
    experts, by their original names (mtp.<s>.experts.<e>.<m>.<x> -> D<s>.mlp.experts.<e>.<m>.<x>): converting a
    fine-tuned drafter's dense weights (--override) keeps the experts as they were"""

    def __init__(self, d):
        j = json.load(open(os.path.join(d, "index.json")))
        assert j["model"] == "deepseek_v41.dspark", (d, j["model"])
        self.t, self.f = j["tensors"], os.path.join(d, "weights.vbin")

    @staticmethod
    def key(name):
        p = name.split(".")
        return f"D{p[1]}.mlp." + ".".join(p[2:])

    def __contains__(self, name):
        return self.key(name) in self.t

    def get(self, name):
        e = self.t[self.key(name)]
        with open(self.f, "rb") as h:
            h.seek(e["off"])
            b = h.read(e["bytes"])
        return np.frombuffer(b, {"u8": np.uint8, "f32": np.float32}[e["kind"]]).reshape(e["shape"])


def fp8_to_mx8(codes, scale):
    """FP8 [N, K] with UE8M0 blocks [ceil(N/32), K/32] -> MXFP8 codes [N, K] + per-row scales [N, K/32] (lossless)"""
    n = codes.shape[0]
    return codes, np.repeat(scale, 32, axis=0)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orig"); ap.add_argument("exl3"); ap.add_argument("engram"); ap.add_argument("out")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--part", default="dense", choices=["dense", "experts", "engram", "dense_x3", "dspark"],
                    help="dense: weights.vbin without routed experts (needs ~3 GB of RAM: run it off the serving Sparks); "
                         "experts: the EXL3 routed experts as an overlay (weights.vbin of their own; streams, little RAM); "
                         "engram: the Engram row files; dense_x3: tools/dsv41_dense_quant.py's EXL3 decode copies of "
                         "the dense projections (its out dir as the exl3 argument) as an overlay; dspark: the DSpark drafter (mtp.*: "
                         "MXFP8 dense, EXL3 experts from tools/dsv41_mtp_quant.py's <exl3>/r<k>/, or from an earlier dspark "
                         "output of this rank as <exl3>)")
    ap.add_argument("--override", default="", help="a safetensors file whose tensors replace the original's (same name, "
                    "shape, dtype): --part dspark with dsv41_dspark_train.py export's fine-tuned drafter")
    ap.add_argument("--dense", default="", help="--part engram: a dense output dir (either rank) to take the hash layout from")
    a = ap.parse_args()
    tp, rk = a.tp, a.rank
    assert tp in (1, 2) and 0 <= rk < tp
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(os.path.join(a.orig, "inference", "config.json")))
    nL = a.layers or cfg["n_layers"]
    ck = Checkpoint(a.orig)
    if a.override:
        print(f"override: {ck.overlay(a.override)} tensors from {a.override}", flush=True)
    cx = (Checkpoint(a.exl3) if a.part in ("experts", "dense_x3") else
          (VbinDspark(a.exl3) if os.path.exists(os.path.join(a.exl3, "index.json")) else
           Checkpoint(os.path.join(a.exl3, f"r{rk}"))) if a.part == "dspark" else None)
    W = Writer(a.out) if a.part != "engram" else None
    t0 = time.time()
    H, G, I = NH // tp, NG // tp, INTER // tp

    def f32(name):
        t, dt = ck.get(name), ck.index[name][3]
        return bf16_to_f32(t) if dt == "BF16" else t.astype(np.float32)

    def raw32(name, arr):
        W.raw(name, np.ascontiguousarray(np.asarray(arr, np.float32)), "f32")

    def bf16(name, arr_u16):
        W.raw(name, np.ascontiguousarray(arr_u16), "bf16")

    def mx8(name, src, r=None, c=None, parts=None):
        """original FP8 tensor (rows r / columns c of it, multiples of 32) -> MXFP8 fragment tiles"""
        codes, sc = fp8_to_mx8(ck.get(src + ".weight"), ck.get(src + ".scale"))
        if r is not None:
            codes, sc = codes[r], sc[r]
        if c is not None:
            assert c.start % 32 == 0 and c.stop % 32 == 0
            codes, sc = codes[:, c], sc[:, c.start // 32:c.stop // 32]
        mx8_raw(name, codes, sc, parts)

    def mx8_raw(name, codes, sc, parts=None):
        n = codes.shape[0]
        pad = (-n) % 16
        if pad:
            codes = np.concatenate([codes, np.zeros((pad, codes.shape[1]), np.uint8)])
            sc = np.concatenate([sc, np.full((pad, sc.shape[1]), 127, np.uint8)])
        c, s = mx8_tiles(np.ascontiguousarray(codes), np.ascontiguousarray(sc))
        W.raw(name + ".mx8", c, "u8")
        W.raw(name + ".mx8s", s, "u8")
        W.index.setdefault(name, {"kind": "group"})["parts"] = parts or [int(n)]

    # ---- top level
    if a.part == "dense":
        bf16("embed", ck.get("embed.weight"))
        V = cfg["vocab_size"] // tp
        bf16("head", ck.get("head.weight")[rk * V:(rk + 1) * V])
        raw32("norm", f32("norm.weight"))

    # ---- Engram hashing constants (engram.py), computed here so the engine needs no tokenizer normaliser
    meta = {}
    if a.part == "engram":   # the hashing layout from this rank's dense output (no torch / sympy needed here)
        di = json.load(open(os.path.join(a.dense, "index.json")))
        vb = os.path.join(a.dense, "weights.vbin")

        def vread(n):
            t = di["tensors"][n]
            with open(vb, "rb") as fh:
                fh.seek(t["off"])
                return np.frombuffer(fh.read(t["bytes"]), np.int64).reshape(t["shape"])
        flat, offs = vread("engram.prime"), vread("engram.offset")
        ncol = flat.shape[1]
        c0, c1 = rk * ncol // tp, (rk + 1) * ncol // tp
        eng_layers = di["engram"]["layers"]
    if a.part == "dense":
        from engram import EngramLayout, build_compressed_token_map, compute_hash_multipliers
        from tokenizers import Tokenizer

        class Tok:
            def __init__(self, p):
                self.backend_tokenizer = Tokenizer.from_file(p)

            def __len__(self):
                return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

        class Args:
            pass
        ea = Args()
        for k, v in cfg.items():
            setattr(ea, k, v)
        layout = EngramLayout.from_args(ea)
        eng_layers = list(layout.layer_ids)
        tmap, cvs = build_compressed_token_map(Tok(os.path.join(a.orig, "tokenizer.json")))
        assert cvs == cfg["engram_compressed_vocab_size"], cvs
        tmap = np.array(tmap + [0] * (cfg["vocab_size"] - len(tmap)), np.int64)
        mult = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, cvs).numpy().astype(np.int64)
        primes = np.array(layout.primes, np.int64)                      # [layers][ngram - 1][heads]
        flat = primes.reshape(len(layout.layer_ids), -1)
        offs = np.concatenate([np.zeros((flat.shape[0], 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1)
        W.raw("engram.token_map", tmap, "i64")
        W.raw("engram.mult", mult, "i64")
        W.raw("engram.prime", flat, "i64")
        W.raw("engram.offset", offs, "i64")
        ncol = flat.shape[1]                                            # 24 hash columns
        c0, c1 = rk * ncol // tp, (rk + 1) * ncol // tp                 # this rank's columns
        meta["engram"] = {"layers": list(layout.layer_ids), "cols": [c0, c1], "ncol": ncol,
                          "pad_id": int(tmap[cfg["engram_pad_id"]]), "head_dim": layout.head_dim}

    if a.part == "experts":   # the EXL3 codebook of the expert tree
        any_t = next(k for k in cx.index if ".ffn.experts." in k and k.endswith(".trellis"))
        pre = any_t.rsplit(".", 1)[0]
        meta["exl3_cb"] = "mcg" if pre + ".mcg" in cx else "3inst"

    kv_src, idx_src = cfg["kv_source_layers"], cfg["index_source_layers"]
    ratios = cfg["compress_ratios"]
    if a.part == "dense_x3":   # this rank's matrices: L<i>.<name>.r<k>.* -> L<i>.<name>.*
        n_mat = 0
        for name in sorted(cx.index):
            pre, _, field = name.rpartition(".")
            if not pre.endswith(f".r{rk}") or field == "mcg":
                continue
            dst = pre[:-len(f".r{rk}")] + "." + field
            t = cx.get(name)
            if field == "trellis":
                W.raw(dst, np.ascontiguousarray(t).view(np.uint8), "u8")
                n_mat += 1
            else:
                raw32(dst, t.astype(np.float32))
        meta["exl3_cb"] = "mcg"
        print(f"{n_mat} matrices, {W.off / 2**30:.2f} GiB", flush=True)
    if a.part == "dspark":   # the drafter's stages as blocks D<s> (window attention only: no compressor / indexer)
        todo = [(f"mtp.{s}.", f"D{s}.", None) for s in range(cfg["n_mtp_layers"])]
    else:
        todo = [(f"layers.{i}.", f"L{i}.", i) for i in range(nL if a.part not in ("engram", "dense_x3") else 0)]
    for p, o, i in todo:
        if a.part == "experts":
            F_ = p + "ffn."
            for e in range(NE):
                for src, dst in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
                    q = f"{F_}experts.{e}.{src}."
                    tr, su, sv = cx.get(q + "trellis"), cx.get(q + "suh").astype(np.float32), cx.get(q + "svh").astype(np.float32)
                    # a whole expert is split here; dsv41_quant.py slice's files already hold this rank's half
                    if dst == "down" and tr.shape[0] == INTER // 16:   # K (inter) split: rows of tiles
                        k16 = I // 16
                        tr, su = tr[rk * k16:(rk + 1) * k16], su[rk * I:(rk + 1) * I]
                    elif dst != "down" and tr.shape[1] == INTER // 16:   # N (inter) split: columns of tiles
                        n16 = I // 16
                        tr, sv = tr[:, rk * n16:(rk + 1) * n16], sv[rk * I:(rk + 1) * I]
                    assert tr.shape[0 if dst == "down" else 1] == I // 16, (q, tr.shape)
                    d = f"{o}mlp.experts.{e}.{dst}."
                    W.raw(d + "trellis", np.ascontiguousarray(tr).view(np.uint8), "u8")
                    raw32(d + "suh", su)
                    raw32(d + "svh", sv)
            print(f"layer {i}: {time.time() - t0:.0f} s, {W.off / 2**30:.1f} GiB", flush=True)
            continue
        for w in ("attn", "ffn"):
            raw32(f"{o}hc_{w}_fn", f32(f"{p}hc_{w}_fn"))
            raw32(f"{o}hc_{w}_base", f32(f"{p}hc_{w}_base"))
            raw32(f"{o}hc_{w}_scale", f32(f"{p}hc_{w}_scale"))
        raw32(o + "attn_norm", f32(p + "attn_norm.weight"))
        raw32(o + "ffn_norm", f32(p + "ffn_norm.weight"))
        # attention
        A = p + "attn."
        mx8(o + "attn.wq_a", A + "wq_a")
        raw32(o + "attn.q_norm", f32(A + "q_norm.weight"))
        mx8(o + "attn.wq_b", A + "wq_b", r=slice(rk * H * HD, (rk + 1) * H * HD))
        mx8(o + "attn.wkv", A + "wkv")
        raw32(o + "attn.kv_norm", f32(A + "kv_norm.weight"))
        raw32(o + "attn.sink", f32(A + "attn_sink")[rk * H:(rk + 1) * H])
        mx8(o + "attn.wo_a", A + "wo_a", r=slice(rk * G * OL, (rk + 1) * G * OL))
        mx8(o + "attn.wo_b", A + "wo_b", c=slice(rk * G * OL, (rk + 1) * G * OL))
        if i in kv_src:
            bf16(o + "attn.cmp_wkv", ck.get(A + "compressor.wkv.weight"))
            if ratios[i] > 1:
                bf16(o + "attn.cmp_wgate", ck.get(A + "compressor.wgate.weight"))
            raw32(o + "attn.cmp_norm", f32(A + "compressor.norm.weight"))
            bf16(o + "attn.idx_wk", ck.get(A + "indexer.wk.weight"))
            raw32(o + "attn.idx_knorm", f32(A + "indexer.k_norm.weight"))
        if i in idx_src:
            mx8(o + "attn.idx_wq_b", A + "indexer.wq_b")
            bf16(o + "attn.idx_wproj", ck.get(A + "indexer.weights_proj.weight"))
        # MoE: router, shared expert (FP8 -> MXFP8), routed experts (EXL3)
        F_ = p + "ffn."
        bf16(o + "ffn.gate", ck.get(F_ + "gate.weight"))
        raw32(o + "ffn.bias", f32(F_ + "gate.bias"))
        raw32(o + "ffn.bias_vl", f32(F_ + "gate.bias_vl"))
        S = F_ + "shared_experts."
        c1_, s1_ = fp8_to_mx8(ck.get(S + "w1.weight"), ck.get(S + "w1.scale"))
        c3_, s3_ = fp8_to_mx8(ck.get(S + "w3.weight"), ck.get(S + "w3.scale"))
        rr = slice(rk * I, (rk + 1) * I)
        mx8_raw(o + "ffn.shared.w13", np.concatenate([c1_[rr], c3_[rr]]), np.concatenate([s1_[rr], s3_[rr]]), [I, I])
        mx8(o + "ffn.shared.w2", S + "w2", c=rr)
        # Engram
        if i in cfg["engram_layer_ids"]:
            E = p + "engram."
            codes, sc = fp8_to_mx8(ck.get(E + "wkv.weight"), ck.get(E + "wkv.scale"))
            hd = layout.head_dim
            mx8_raw(o + "engram.wkv", codes[:, c0 * hd:c1 * hd], sc[:, c0 * hd // 32:c1 * hd // 32])
            raw32(o + "engram.qk", f32(E + "q_weight") * f32(E + "k_weight"))
        if a.part == "dspark":
            if p + "main_proj.weight" in ck:   # stage 0: target hiddens (mean over hc of layers 37-39) -> its window KV
                mx8(o + "main_proj", p + "main_proj")
                raw32(o + "main_norm", f32(p + "main_norm.weight"))
            if p + "markov_head.head.weight" in ck:   # last stage: norm, Markov bias (embed full, head by vocab half)
                raw32(o + "norm", f32(p + "norm.weight"))
                bf16(o + "markov.embed", ck.get(p + "markov_head.embed.weight"))
                V = cfg["vocab_size"] // tp
                bf16(o + "markov.head", ck.get(p + "markov_head.head.weight")[rk * V:(rk + 1) * V])
                raw32(o + "conf", f32(p + "confidence_head.proj.weight").reshape(-1))
            n_e = 0
            while f"{p}experts.{n_e}.gate.trellis" in cx:
                for m in ("gate", "up", "down"):
                    q, d = f"{p}experts.{n_e}.{m}.", f"{o}mlp.experts.{n_e}.{m}."
                    W.raw(d + "trellis", np.ascontiguousarray(cx.get(q + "trellis")).view(np.uint8), "u8")
                    raw32(d + "suh", cx.get(q + "suh").astype(np.float32))
                    raw32(d + "svh", cx.get(q + "svh").astype(np.float32))
                n_e += 1
            meta["dspark_experts"] = n_e
            meta["exl3_cb"] = "mcg"
        print(f"layer {o[:-1]}: {time.time() - t0:.0f} s, {W.off / 2**30:.1f} GiB", flush=True)

    if W is not None:
        kind = {"experts": ".exl3_overlay", "dense_x3": ".dense_x3", "dspark": ".dspark"}.get(a.part, "")
        json.dump({"model": "deepseek_v41" + kind, "config": cfg,
                   "tp": {"size": tp, "rank": rk}, "layers": nL, **meta, "tensors": W.index},
                  open(os.path.join(a.out, "index.json"), "w"))
        W.f.close()

    # ---- Engram row files: this rank's hash columns' rows, [rows][256 fp8 | 8 UE8M0]
    if a.part == "engram":
        ce = Checkpoint(a.engram)
        for li, L in enumerate(eng_layers):
            if L >= nL:
                continue
            r0, r1 = int(offs[li, c0]), int(offs[li, c1]) if c1 < ncol else int(flat[li].sum())
            wn, sn = f"layers.{L}.engram.embed.weight", f"layers.{L}.engram.embed.scale"
            fw, ow = ce.index[wn][0], ce.index[wn][1]
            fs, os_ = ce.index[sn][0], ce.index[sn][1]
            path = os.path.join(a.out, f"engram_L{L}.rows")
            chunk = 1 << 16
            with open(fw, "rb") as hw, open(fs, "rb") as hs, open(path, "wb") as out:
                for s in range(r0, r1, chunk):
                    n = min(chunk, r1 - s)
                    hw.seek(ow + s * 256); hs.seek(os_ + s * 8)
                    w_ = np.frombuffer(hw.read(n * 256), np.uint8).reshape(n, 256)
                    s_ = np.frombuffer(hs.read(n * 8), np.uint8).reshape(n, 8)
                    out.write(np.concatenate([w_, s_], 1).tobytes())
            json.dump({"row0": r0, "rows": r1 - r0, "row_bytes": 264}, open(path + ".json", "w"))
            print(f"engram L{L}: rows [{r0}, {r1}) -> {path}, {time.time() - t0:.0f} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
