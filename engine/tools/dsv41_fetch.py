#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash: fetch the original checkpoint's small tensors without the routed experts or Engram tables.

Range-reads each shard's safetensors header from Hugging Face, then every tensor that is not a routed expert
(`*.ffn.experts.*`) or an Engram table (`*.engram.embed.*`), in contiguous runs, into one local safetensors file per
shard with the same tensor names (~11 GB in all: attention, compressors, indexers, shared experts, routers, mHC,
Engram wkv / q / k, embed / head, DSpark dense parts, vision). Resumable: a finished shard is skipped.

    dsv41_fetch.py <out_dir> [--repo deepseek-ai/DeepSeek-V4.1-Flash] [--rev main] [--experts]

--experts also fetches the routed experts (the full ~307 GB without Engram tables).
"""
import argparse
import json
import os
import struct
import sys
import time
import urllib.request

SMALL = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
         "model.safetensors.index.json", "inference/config.json", "encoding/encoding.py"]


def get(url, a=None, b=None, tries=5):
    for t in range(tries):
        try:
            h = {"Range": f"bytes={a}-{b}"} if a is not None else {}
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                return r.read()
        except Exception as e:   # transient HF / CDN errors
            if t == tries - 1:
                raise
            print(f"  retry {url.rsplit('/', 1)[-1]} {a}-{b}: {e}", file=sys.stderr)
            time.sleep(2 + 4 * t)


def keep(name, experts):
    if ".engram.embed." in name:
        return False
    return experts or ".ffn.experts." not in name


def fetch_shard(url, path, experts, chunk=256 << 20):
    n = struct.unpack("<Q", get(url, 0, 7))[0]
    hdr = json.loads(get(url, 8, 8 + n - 1))
    meta = hdr.pop("__metadata__", None)
    names = sorted((k for k in hdr if keep(k, experts)), key=lambda k: hdr[k]["data_offsets"][0])
    out_hdr, off = {}, 0
    for k in names:
        a, b = hdr[k]["data_offsets"]
        out_hdr[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + b - a]}
        off += b - a
    if meta:
        out_hdr["__metadata__"] = meta
    hb = json.dumps(out_hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        i = 0
        while i < len(names):   # merge tensors that are adjacent in the source into one range read
            a0, b0 = hdr[names[i]]["data_offsets"]
            j = i + 1
            while j < len(names) and hdr[names[j]]["data_offsets"][0] == b0 and b0 - a0 < chunk:
                b0 = hdr[names[j]]["data_offsets"][1]
                j += 1
            f.write(get(url, 8 + n + a0, 8 + n + b0 - 1))
            i = j
    os.replace(tmp, path)
    return len(names), off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--experts", action="store_true")
    a = ap.parse_args()
    base = f"https://huggingface.co/{a.repo}/resolve/{a.rev}/"
    os.makedirs(a.out, exist_ok=True)
    for f in SMALL:
        p = os.path.join(a.out, f)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            data = get(base + f, tries=2)
            open(p, "wb").write(data)
        except Exception as e:
            print(f"skip {f}: {e}")
    idx = json.load(open(os.path.join(a.out, "model.safetensors.index.json")))
    shards = sorted(set(idx["weight_map"].values()))
    total = 0
    for s in shards:
        p = os.path.join(a.out, s)
        if os.path.exists(p):
            continue
        t = time.time()
        k, nb = fetch_shard(base + s, p, a.experts)
        total += nb
        print(f"{s}: {k} tensors, {nb / 2**30:.2f} GiB, {time.time() - t:.0f} s", flush=True)
    print(f"done, {total / 2**30:.2f} GiB fetched")


if __name__ == "__main__":
    main()
