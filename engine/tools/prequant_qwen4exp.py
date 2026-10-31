"""Stream an official BF16 Qwen4Exp checkpoint (e.g. Qwen/Qwen3.8-Flash-Next) from the Hub into a compact
prequantized snapshot that convert_qwen4exp.py reads like the NVFP4 checkpoints it was written for.

The BF16 checkpoint does not fit on a Spark's disk next to everything else (360 GB for Flash-Next), so the shards
are processed one at a time: download (the next one in the background), quantize the large tensors, write the
output shard, delete the BF16 shard. Peak extra disk: two BF16 shards. Resumable: finished output shards are kept.

Per tensor:
  ...mlp.experts.gate_up_proj [E][2I][D]  -> per expert e: experts.{e}.gate_proj / up_proj (gate = first I rows),
                                             NVFP4 with one scale2 shared by gate and up (the engine fuses them)
  ...mlp.experts.down_proj [E][D][I]      -> experts.{e}.down_proj, NVFP4
  ...ngram_embedding.shard_N.weight       -> NVFP4 rows; per table a power-of-two scale2 (shard_N.weight_scale_2),
                                             so convert_qwen4exp.py can move every table onto one global scale2
                                             exactly (a block scale's exponent shifts by an integer)
  everything else                         -> copied as stored (BF16 / I64; the vision tower too)
NVFP4 storage as in the checkpoints the engine already reads: .weight U8 [N][K/2] (low nibble = even k),
.weight_scale F8_E4M3 [N][K/16], .weight_scale_2 F32 []. Block scales: MSE search (vpack.quantize_nvfp4_mse);
--rtn: plain amax rule. No activation scales (input_scale): the engine runs these experts W4A16 in prefill.

usage: python prequant_qwen4exp.py <repo_id | local snapshot dir> <out_dir> [--staging DIR] [--workers N] [--rtn]
"""
import argparse
import json
import os
import shutil
import struct
import sys
import threading
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
from formats import bf16_to_f32  # noqa: E402
from vpack import nvfp4_scale2, quantize_nvfp4, quantize_nvfp4_mse  # noqa: E402

NGRAM_ROWS = 1 << 14   # rows per ngram work item (~0.1 GB of temporaries per worker)
_QUANT = None


def _init(rtn):
    global _QUANT
    _QUANT = quantize_nvfp4 if rtn else quantize_nvfp4_mse


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def bf16_rows(path, off, shape, r0, r1):
    """rows r0..r1 of the leading dim of a BF16 tensor as float32 (memory-mapped read)"""
    row = int(np.prod(shape[1:]))
    mm = np.memmap(path, dtype=np.uint16, mode="r", offset=off + r0 * row * 2, shape=((r1 - r0) * row,))
    return bf16_to_f32(np.array(mm)).reshape((r1 - r0,) + tuple(shape[1:]))


def packed(codes):
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def q_matrix(w, s2):
    codes, sc, s2 = _QUANT(w, s2)
    return packed(codes), sc, np.float32(s2)


def job_gate_up(path, off, shape, e):
    x = bf16_rows(path, off, shape, e, e + 1)[0]
    I = x.shape[0] // 2
    g, u = x[:I], x[I:]
    s2 = max(nvfp4_scale2(g), nvfp4_scale2(u))
    return e, q_matrix(g, s2), q_matrix(u, s2)


def job_down(path, off, shape, e):
    return e, q_matrix(bf16_rows(path, off, shape, e, e + 1)[0], None)


def job_amax(path, off, shape, r0):
    return float(np.abs(bf16_rows(path, off, shape, r0, min(r0 + NGRAM_ROWS, shape[0]))).max())


def job_ngram(path, off, shape, r0, s2):
    return r0, q_matrix(bf16_rows(path, off, shape, r0, min(r0 + NGRAM_ROWS, shape[0])), s2)


class Out:
    """one output safetensors shard, assembled in memory (a quantized shard is ~1 GB)"""

    def __init__(self):
        self.t = {}

    def add(self, name, dtype, arr):
        self.t[name] = (dtype, list(arr.shape), np.ascontiguousarray(arr).tobytes())

    def add_raw(self, name, dtype, shape, b):
        self.t[name] = (dtype, list(shape), b)

    def write(self, path):
        hdr, off = {}, 0
        for k, (dt, sh, b) in self.t.items():
            hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(b)]}
            off += len(b)
        h = json.dumps(hdr).encode()
        h += b" " * ((-len(h)) % 8)
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(h))); f.write(h)
            for _, _, b in self.t.values():
                f.write(b)
        os.replace(tmp, path)


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 1e9


def convert_shard(pool, path, out_path, log):
    off0, hdr = header(path)
    out = Out()
    with open(path, "rb") as f:
        for name, m in hdr.items():
            if name == "__metadata__":
                continue
            dt, shape = m["dtype"], m["shape"]
            a, b = m["data_offsets"]
            off = off0 + a
            if name.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")):
                assert dt == "BF16" and len(shape) == 3, (name, dt, shape)
                base = name[: -len("gate_up_proj")] if name.endswith("gate_up_proj") else name[: -len("down_proj")]
                gu = name.endswith("gate_up_proj")
                job = job_gate_up if gu else job_down
                for res in pool.starmap(job, [(path, off, shape, e) for e in range(shape[0])], chunksize=4):
                    e = res[0]
                    for part, (w, sc, s2) in zip(("gate_proj", "up_proj") if gu else ("down_proj",), res[1:]):
                        p = f"{base}{e}.{part}."
                        out.add(p + "weight", "U8", w); out.add(p + "weight_scale", "F8_E4M3", sc)
                        out.add(p + "weight_scale_2", "F32", np.array(s2, np.float32).reshape(()))
                log(f"  {name}: {shape[0]} experts")
            elif ".ngram_embedding.shard_" in name and name.endswith(".weight") and dt == "BF16":
                starts = list(range(0, shape[0], NGRAM_ROWS))
                amax = max(pool.starmap(job_amax, [(path, off, shape, r) for r in starts]))
                s2 = float(2.0 ** np.ceil(np.log2(max(amax, 1e-30) / (6.0 * 448.0))))   # power of two (see top)
                parts = sorted(pool.starmap(job_ngram, [(path, off, shape, r, s2) for r in starts]), key=lambda x: x[0])
                out.add(name, "U8", np.concatenate([p[1][0] for p in parts]))
                out.add(name + "_scale", "F8_E4M3", np.concatenate([p[1][1] for p in parts]))
                out.add(name + "_scale_2", "F32", np.array([s2], np.float32))
            else:
                f.seek(off)
                out.add_raw(name, dt, shape, f.read(b - a))
    out.write(out_path)
    return list(out.t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Hub repo id (streamed) or a local snapshot directory (read in place, never deleted)")
    ap.add_argument("out")
    ap.add_argument("--staging", default=None, help="download dir for BF16 shards (default <out>/.staging)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rtn", action="store_true", help="round-to-nearest block scales (default: MSE search)")
    ap.add_argument("--min-free-gb", type=float, default=12.0, help="wait while MemAvailable is below this")
    ap.add_argument("--shards", default=None, help="only these shard numbers, e.g. 1-3,7 (testing)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    staging = a.staging or os.path.join(a.out, ".staging")
    local = os.path.isdir(a.src)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731

    if local:
        files = sorted(os.listdir(a.src))
        fetch = lambda fn: os.path.join(a.src, fn)  # noqa: E731
    else:
        from huggingface_hub import HfApi, hf_hub_download
        files = sorted(HfApi().list_repo_files(a.src))
        os.makedirs(staging, exist_ok=True)
        fetch = lambda fn: hf_hub_download(a.src, fn, local_dir=staging)  # noqa: E731
    shards = [f for f in files if f.endswith(".safetensors")]
    if a.shards:
        want = set()
        for part in a.shards.split(","):
            lo, _, hi = part.partition("-")
            want.update(range(int(lo), int(hi or lo) + 1))
        shards = [f for i, f in enumerate(shards, 1) if i in want]
    for fn in files:   # config, tokenizer, templates, preprocessor configs
        if not fn.endswith(".safetensors") and not fn.endswith(".safetensors.index.json") and "/" not in fn \
                and not fn.startswith(".") and not os.path.exists(os.path.join(a.out, fn)):
            shutil.copy(fetch(fn), os.path.join(a.out, fn))

    weight_map = {}
    done_list = os.path.join(a.out, "prequant_done.json")
    done = json.load(open(done_list)) if os.path.exists(done_list) else {}
    todo = [fn for fn in shards if fn not in done]
    for fn, names in done.items():
        weight_map.update({n: fn for n in names})
    log(f"{len(shards)} shards, {len(shards) - len(todo)} done before, {len(todo)} to go")

    prefetched = {}

    def prefetch(fn):
        prefetched[fn] = fetch(fn)

    with Pool(a.workers, initializer=_init, initargs=(a.rtn,)) as pool:
        th = None
        if todo:
            th = threading.Thread(target=prefetch, args=(todo[0],)); th.start()
        for i, fn in enumerate(todo):
            th.join()
            path = prefetched.pop(fn)
            th = None
            if i + 1 < len(todo):
                th = threading.Thread(target=prefetch, args=(todo[i + 1],)); th.start()
            while mem_available_gb() < a.min_free_gb:
                log(f"waiting: MemAvailable {mem_available_gb():.1f} GB < {a.min_free_gb}")
                time.sleep(30)
            names = convert_shard(pool, path, os.path.join(a.out, fn), log)
            weight_map.update({n: fn for n in names})
            done[fn] = names
            json.dump(done, open(done_list + ".tmp", "w")); os.replace(done_list + ".tmp", done_list)
            if not local:
                os.remove(path)
            log(f"{fn} ({i + 1}/{len(todo)}): {len(names)} tensors, free disk {shutil.disk_usage(a.out).free / 1e9:.0f} GB")
        if th:
            th.join()
    if len(done) == len([f for f in files if f.endswith(".safetensors")]):
        json.dump({"metadata": {"prequant": "nvfp4-rtn" if a.rtn else "nvfp4-mse", "source": a.src},
                   "weight_map": weight_map}, open(os.path.join(a.out, "model.safetensors.index.json"), "w"))
        log("complete")


if __name__ == "__main__":
    main()
