"""DeepSeek-V4.1-Flash reference forward on CPU (teacher-forced prefill), layer by layer, for checking slipstream.

DeepSeek's own inference/model.py (vendored in ref/dsv41/, MIT) with its tilelang kernels swapped for plain torch
(ref/dsv41/kernel_torch.py). The model is built on the meta device and each block is materialised, run and freed in
turn, so the 552B + 196B (Engram) parameters never have to fit in memory:
- non-expert tensors from the original checkpoint, local (tools/dsv41_fetch.py, ~11 GB);
- routed experts from an EXL3 tree (our own quantization, the weights Slipstream runs; mcg / 3inst), decoded
  to fp32 per used expert -- or with --orig-experts from the original MXFP4 shards;
- Engram rows read one by one from the original shards 47 / 48 (2 x 101.5 GB, never loaded whole).
Remote files (host:path) are read through one ssh pipe with batched pread requests.

    dsv41_ref.py --orig ~/dsv41/orig --experts chip.local:~/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/model \
        --engram chip.local:~/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/engram-src ids.txt out_dir \
        [--dump-layers all|0,1,20] [--logits] [--no-engram]

ids.txt: one sequence per line (space-separated token ids, as grun --multi). Sequences are right-padded to one length
(every op is causal, so padding never reaches real positions). Writes out_dir/meta.json, h_L<i>.pt (the hc stream
after block i, bf16 [B, S, 4, 5120]) for the dumped layers, and logits.pt (fp32 [B, S, vocab]) with --logits.
"""
import argparse
import glob
import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsv41"))
import model as M   # noqa: E402
from engram import EngramLayout, NgramHashState   # noqa: E402

DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8,
      "I16": torch.int16, "I32": torch.int32, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn,
      "F8_E8M0": torch.float8_e8m0fnu}

SERVER = r'''
import json, os, struct, sys
i, o, fd = sys.stdin.buffer, sys.stdout.buffer, {}
while True:
    h = i.read(4)
    if len(h) < 4:
        break
    for p, a, n in json.loads(i.read(struct.unpack("<I", h)[0])):
        if p not in fd:
            fd[p] = os.open(os.path.expanduser(p), os.O_RDONLY)
        b = os.pread(fd[p], n, a)
        while len(b) < n:
            b += os.pread(fd[p], n - len(b), a + len(b))
        o.write(b)
    o.flush()
'''


class Remote:
    """pread over one ssh pipe: read([(path, offset, nbytes), ...]) -> [bytes, ...]"""

    def __init__(self, host):
        subprocess.run(["ssh", host, "cat > ~/.dsv41_rd.py"], input=SERVER.encode(), check=True)
        self.p = subprocess.Popen(["ssh", "-o", "Compression=no", host, "python3", "-u", "~/.dsv41_rd.py"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.lock = threading.Lock()
        self.bytes = 0

    def read(self, reqs):
        if not reqs:
            return []
        with self.lock:
            msg = json.dumps(reqs).encode()
            self.p.stdin.write(struct.pack("<I", len(msg)) + msg)
            out = []
            for _, _, n in reqs:
                buf, got = bytearray(n), 0
                mv = memoryview(buf)
                while got < n:
                    k = self.p.stdout.readinto(mv[got:])
                    if not k:
                        raise IOError("remote reader closed")
                    got += k
                out.append(buf)
            self.bytes += sum(n for _, _, n in reqs)
            return out


class Local:
    def read(self, reqs):
        out = []
        for p, a, n in reqs:
            with open(p, "rb") as f:
                f.seek(a)
                out.append(bytearray(f.read(n)))
        return out


class Store:
    """safetensors files (local dir or host:dir) -> name -> (path, absolute offset, nbytes, dtype, shape)"""

    def __init__(self, spec, remotes, only=None):
        if ":" in spec and not os.path.exists(spec):
            host, d = spec.split(":", 1)
            if host not in remotes:
                remotes[host] = Remote(host)
            self.io = remotes[host]
            files = subprocess.run(["ssh", host, f"ls {d}/*.safetensors"], capture_output=True, text=True,
                                   check=True).stdout.split()
        else:
            self.io = Local()
            files = sorted(glob.glob(os.path.join(os.path.expanduser(spec), "*.safetensors")))
        self.t = {}
        for f in files:
            if only and not any(o in os.path.basename(f) for o in only):
                continue
            n = struct.unpack("<Q", self.io.read([(f, 0, 8)])[0])[0]
            hdr = json.loads(self.io.read([(f, 8, n)])[0])
            for k, v in hdr.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.t[k] = (f, 8 + n + a, b - a, DT[v["dtype"]], v["shape"])

    def __contains__(self, k):
        return k in self.t

    def get_many(self, names):
        bufs = self.io.read([self.t[k][:3] for k in names])
        return [torch.frombuffer(b, dtype=self.t[k][3]).reshape(self.t[k][4]) if b else
                torch.empty(self.t[k][4], dtype=self.t[k][3]) for k, b in zip(names, bufs)]

    def get(self, name):
        return self.get_many([name])[0]

    def rows(self, name, idx):
        """rows idx (1-D int) of a 2-D tensor"""
        f, off, _, dt, shape = self.t[name]
        rb = math.prod(shape[1:]) * torch.empty(0, dtype=dt).element_size()
        bufs = self.io.read([(f, off + int(i) * rb, rb) for i in idx])
        return torch.frombuffer(bytearray(b"".join(bufs)), dtype=dt).reshape(len(idx), *shape[1:])


# ---- EXL3 decode (research/15 section 4; tools/exl3_ref.py is the numpy reference) ----

def _tc_order():
    p = torch.arange(256)
    L, j = p // 8, p % 8
    return (2 * (L % 4) + (j & 1) + 8 * ((j >> 1) & 1)) * 16 + L // 4 + 8 * (j >> 2)


TC = _tc_order()
HAD = {}


def exl3_q(trellis, cb):
    """trellis int16 [K/16, N/16, 16 bits] -> Q fp32 [K, N]"""
    kt, nt, nw = trellis.shape
    bits = nw // 16
    u = trellis.reshape(-1, nw).to(torch.int64) & 0xFFFF
    w = u[:, 0::2] | (u[:, 1::2] << 16)                       # [T, 8 bits] uint32 words, MSB-first ring
    W = w.shape[1]
    start = (((torch.arange(256) + 1) * bits - 16) % (256 * bits))
    i0, off = start >> 5, start & 31
    c = (w[:, i0] << 32) | w[:, (i0 + 1) % W]                  # [T, 256] 64-bit windows
    st = (c >> (48 - off)) & 0xFFFF
    x = ((st * 0xCBAC1FED) if cb == "mcg" else (st * 89226354 + 64248484)) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    lo = (x & 0xFFFF).to(torch.int16).view(torch.float16).float()
    hi = ((x >> 16) & 0xFFFF).to(torch.int16).view(torch.float16).float()
    v = (lo + hi).half()
    tile = torch.empty_like(v)
    tile[:, TC] = v
    return tile.reshape(kt, nt, 16, 16).permute(0, 2, 1, 3).reshape(kt * 16, nt * 16).float()


def had128():
    if "h" not in HAD:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < 128:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        HAD["h"] = h / math.sqrt(128)
    return HAD["h"]


def exl3_weight(t, cb):
    """{trellis, suh, svh} -> Linear weight fp32 [N, K] (y = x W_hat, W_hat = suh Had Q Had svh, K x N)"""
    Q = exl3_q(t["trellis"], cb)
    K, N = Q.shape
    H = had128()
    Q = (H @ Q.reshape(K // 128, 128, N)).reshape(K, N)
    Q = (Q.reshape(K, N // 128, 128) @ H).reshape(K, N)
    return (Q * t["suh"].float()[:, None] * t["svh"].float()[None, :]).T.contiguous()


class Experts:
    """layer, expert -> (w1, w2, w3) fp32 Linear weights, from an EXL3 tree or the original MXFP4 shards"""

    def __init__(self, store, orig_fp4):
        self.s, self.orig = store, orig_fp4
        self.pool = ThreadPoolExecutor(8)

    def fetch(self, prefix, ids):
        if self.orig:
            names = [f"{prefix}.{e}.{w}.{p}" for e in ids for w in ("w1", "w2", "w3") for p in ("weight", "scale")]
            ts = dict(zip(names, self.s.get_many(names)))
            from kernel_torch import fp4_dequant
            dq = lambda e, w: fp4_dequant(ts[f"{prefix}.{e}.{w}.weight"].view(torch.uint8),   # noqa: E731
                                          ts[f"{prefix}.{e}.{w}.scale"])
            return {e: tuple(dq(e, w) for w in ("w1", "w2", "w3")) for e in ids}
        cb = "mcg" if f"{prefix}.{ids[0]}.w1.mcg" in self.s else "3inst"
        names = [f"{prefix}.{e}.{w}.{p}" for e in ids for w in ("w1", "w2", "w3") for p in ("trellis", "suh", "svh")]
        ts = dict(zip(names, self.s.get_many(names)))
        jobs = {(e, w): self.pool.submit(exl3_weight, {p: ts[f"{prefix}.{e}.{w}.{p}"] for p in ("trellis", "suh", "svh")},
                                         cb) for e in ids for w in ("w1", "w2", "w3")}
        return {e: tuple(jobs[(e, w)].result() for w in ("w1", "w2", "w3")) for e in ids}


def moe_forward(self, x, image_mask=None):
    """MoE.forward with lazily fetched routed experts (self.lazy = (Experts, name prefix)); the routed expert math is
    Expert.forward's with bf16 activations into fp32 weights"""
    shape = x.size()
    x = x.view(-1, self.dim)
    weights, indices = self.gate(x, None if image_mask is None else image_mask.flatten())
    y = torch.zeros_like(x, dtype=torch.float32)
    used = sorted(set(indices.flatten().tolist()))
    src, prefix = self.lazy
    lim = self.shared_experts.swiglu_limit
    for c in range(0, len(used), 32):   # fetch in groups: bounded memory, overlapped decode
        ws = src.fetch(prefix, used[c:c + 32])
        for e, (w1, w2, w3) in ws.items():
            idx, top = torch.where(indices == e)
            xe = x[idx].float()
            gate, up = F.linear(xe, w1).to(x.dtype).float(), F.linear(xe, w3).to(x.dtype).float()
            if lim > 0:
                up, gate = up.clamp(-lim, lim), gate.clamp(max=lim)
            h = (F.silu(gate) * up * weights[idx, top, None]).to(x.dtype)
            y[idx] += F.linear(h.float(), w2).to(x.dtype).float()
    y += self.shared_experts(x)
    return y.type_as(x).view(shape)


class EngramRows(nn.Module):
    """ParallelEngramEmbedding.forward over rows read on demand"""

    def __init__(self, store, name, block_size=32):
        super().__init__()
        self.s, self.name, self.bs = store, name, block_size

    def forward(self, indices):
        flat = indices.flatten()
        uniq, inv = torch.unique(flat, return_inverse=True)
        v = self.s.rows(self.name + ".weight", uniq.tolist()).float()
        sc = self.s.rows(self.name + ".scale", uniq.tolist()).float()
        v = (v.unflatten(-1, (-1, self.bs)) * sc.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
        return v[inv].reshape(*indices.shape, -1)


class Tok:
    """what NgramHashState needs of a tokenizer: backend_tokenizer and len()"""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.backend_tokenizer = Tokenizer.from_file(path)

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


def load_params(mod, prefix, store):
    """copy every parameter of mod from store[prefix + name]; wo_a is dequantised to bf16 (convert.py)"""
    params = dict(mod.named_parameters())
    names = [prefix + n for n in params]
    extra = [prefix + n.replace("wo_a.weight", "wo_a.scale") for n in params if n.endswith("wo_a.weight")]
    vals = dict(zip(names + extra, store.get_many(names + extra)))
    for n, p in params.items():
        t = vals[prefix + n]
        if n.endswith("wo_a.weight"):
            s = vals[prefix + n.replace("weight", "scale")].float()
            ob, ib = t.shape[0] // s.shape[0], t.shape[1] // s.shape[1]
            t = (t.float().unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)) * s[:, None, :, None]).flatten(2, 3).flatten(0, 1)
        assert tuple(t.shape) == tuple(p.shape), (prefix + n, t.shape, p.shape)
        with torch.no_grad():
            p.copy_(t if p.dtype == t.dtype or not (t.dtype.is_floating_point and t.element_size() == 1) else t.float())
    for m in mod.modules():   # to_empty made new Parameters: re-attach the fp8 scales linear() reads
        if isinstance(m, M.Linear) and getattr(m, "scale", None) is not None:
            m.weight.scale = m.scale


def init_buffers(blk, args):
    """the buffers model.py fills in __init__ (meta there): rope tables, caches and compressor state"""
    M.precompute_freqs_cis.cache_clear()
    a = blk.attn
    orig, theta = (args.original_seq_len, args.compress_rope_theta) if a.compress_ratio else (0, args.rope_theta)
    a.freqs_cis = M.precompute_freqs_cis(args.rope_head_dim, args.max_seq_len, orig, theta, args.rope_factor,
                                         args.beta_fast, args.beta_slow)
    for name, buf in list(a.named_buffers()):
        if name == "freqs_cis":
            continue
        val = torch.full_like(buf, -torch.inf) if name.endswith("score_state") else torch.zeros_like(buf)
        mod = a.get_submodule(name.rsplit(".", 1)[0]) if "." in name else a
        setattr(mod, name.rsplit(".", 1)[-1], val)


def build_block(i, args, layout, orig, experts, engram):
    with torch.device("meta"):
        blk = M.Block(i, args, layout)
    blk.ffn.experts = nn.ModuleList()
    blk.ffn.lazy = (experts, f"layers.{i}.ffn.experts")
    blk.ffn.forward = moe_forward.__get__(blk.ffn)
    if blk.engram is not None:
        blk.engram.embed = EngramRows(engram, f"layers.{i}.engram.embed") if engram else None
    blk.to_empty(device="cpu")
    load_params(blk, f"layers.{i}.", orig)
    init_buffers(blk, args)
    return blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids"); ap.add_argument("out")
    ap.add_argument("--orig", default="~/dsv41/orig")
    ap.add_argument("--experts", default="chip.local:~/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/model")
    ap.add_argument("--orig-experts", action="store_true", help="--experts holds the original MXFP4 shards")
    ap.add_argument("--engram", default="chip.local:~/DeepSeek-v4.1-Flash-EXL3-2x-DGX-Sparks/engram-src")
    ap.add_argument("--no-engram", action="store_true", help="skip the Engram adds (debug; not the model)")
    ap.add_argument("--dump-layers", default="all")
    ap.add_argument("--logits", action="store_true")
    ap.add_argument("--layers", type=int, default=0, help="stop after this many blocks (debug)")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_default_dtype(torch.bfloat16)
    os.makedirs(a.out, exist_ok=True)
    orig_dir = os.path.expanduser(a.orig)

    seqs = [[int(t) for t in line.split()] for line in open(a.ids) if line.strip()]
    B, S = len(seqs), max(map(len, seqs))
    cfg = json.load(open(os.path.join(orig_dir, "inference", "config.json")))
    fields = {f for f in M.ModelArgs.__dataclass_fields__}
    args = M.ModelArgs(**{k: v for k, v in cfg.items() if k in fields})
    args.max_batch_size, args.max_seq_len = B, (S + 127) // 128 * 128
    args.temperature = 0
    ids = torch.full((B, S), args.engram_pad_id, dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s)

    remotes = {}
    t0 = time.time()
    orig = Store(orig_dir, remotes)
    experts = Experts(Store(a.experts, remotes), a.orig_experts)
    engram = None if a.no_engram else Store(a.engram, remotes, only=["00047", "00048"])
    print(f"indexed in {time.time() - t0:.0f} s: {len(orig.t)} original tensors, {len(experts.s.t)} expert tensors",
          flush=True)

    # Transformer.__init__'s globals and top level, without building the stack
    M.world_size, M.rank, M.default_dtype = 1, 0, torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
    layout = EngramLayout.from_args(args)
    hashes = None
    if layout is not None and engram is not None:
        hashes = NgramHashState(args, layout, Tok(os.path.join(orig_dir, "tokenizer.json")))(ids, 0)
    embed = M.ParallelEmbedding(args.vocab_size, args.dim)
    load_params(embed, "embed.", orig)
    dump = set(range(args.n_layers)) if a.dump_layers == "all" else {int(x) for x in a.dump_layers.split(",") if x}
    json.dump({"B": B, "S": S, "lens": [len(s) for s in seqs], "dump": sorted(dump), "experts": a.experts,
               "orig_experts": a.orig_experts, "engram": not a.no_engram}, open(os.path.join(a.out, "meta.json"), "w"))

    with torch.inference_mode():
        h = embed(ids).unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = M.make_identity_pre_mix(h, args.hc_mult)
        n = a.layers or args.n_layers
        for i in range(n):
            t = time.time()
            blk = build_block(i, args, layout, orig, experts, engram)
            tl = time.time() - t
            if blk.engram is not None and blk.engram.embed is not None:
                h = blk.engram(h, hashes[:, :, blk.engram.layer_hash_index, :], None)
            h, pre_mix = blk(h, 0, pre_mix, None)
            if i in dump:
                torch.save(h.clone(), os.path.join(a.out, f"h_L{i}.pt"))
            print(f"layer {i}: {time.time() - t:.0f} s (build {tl:.0f} s), remote {sum(r.bytes for r in remotes.values()) / 2**30:.1f} GiB, "
                  f"|h| {h.float().pow(2).mean().sqrt():.3f}", flush=True)
            del blk
        if n == args.n_layers:
            final = M.Block.hc_pre(None, h, pre_mix)
            norm = M.RMSNorm(args.dim, args.norm_eps)
            load_params(norm, "norm.", orig)
            head = M.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
            load_params(head, "head.", orig)
            logits = head(norm(final), full_logits=True)
            top = logits.argmax(-1)
            for b, s in enumerate(seqs):
                L = len(s)
                ok = (top[b, :L - 1] == torch.tensor(s[1:])).float().mean().item()
                lp = torch.log_softmax(logits[b, :L - 1], -1).gather(1, torch.tensor(s[1:])[:, None])
                print(f"seq {b}: {L} tokens, ppl {torch.exp(-lp.mean()).item():.3f}, top-1 = next token {ok:.3f}")
            if a.logits:
                torch.save(logits, os.path.join(a.out, "logits.pt"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
