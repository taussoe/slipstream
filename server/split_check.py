#!/usr/bin/env python3
"""Checks videogen's split loader (H3._load_split) against the old way on both Sparks: the transformer loaded whole, the
turbo LoRA fused through PEFT, then split (enable_parallelism). Every rank's slices, the replicated weights and the
buffers must be bit-identical. Run like the server (videoctl.sh launch's environment), rank 1 on leader, rank 0 on follower:

    RANK=r WORLD_SIZE=2 ... ~/media-venv/bin/python split_check.py transformer_ref
"""
import datetime
import gc
import hashlib
import sys
import time

import torch
import torch.distributed as dist

import videogen as vg
from media_common import load_part


def digests(module):
    """{name: (dtype, local shape, sha1 of the local bytes)} of every parameter and buffer."""
    from torch.distributed.tensor import DTensor
    out = {}
    for name, t in list(module.named_parameters()) + list(module.named_buffers()):
        x = t.to_local() if isinstance(t, DTensor) else t
        x = x.detach().contiguous()
        raw = x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32) if x.element_size() == 4 else x
        out[name] = (str(x.dtype), tuple(x.shape), hashlib.sha1(raw.cpu().numpy().tobytes()).hexdigest())
    return out


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "transformer_ref"
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=vg.RANK, world_size=vg.WORLD, device_id=torch.device("cuda:0"),
                            timeout=datetime.timedelta(minutes=20))
    h = object.__new__(vg.H3)
    h.torch, h.repo, h.job = torch, vg.REPO, {}
    turbo = vg.TURBO_REF if name == "transformer_ref" else vg.TURBO

    t0 = time.time()
    from accelerate.hooks import remove_hook_from_module
    from diffusers.models._modeling_parallel import TensorParallelConfig
    old = load_part(vg.REPO, name, "modular_model_index.json", dtype=torch.bfloat16, device_map="cuda")
    h._turbo(old, turbo)
    remove_hook_from_module(old, recurse=True)
    old.hf_device_map = None
    old.enable_parallelism(config=TensorParallelConfig(tp_degree=vg.WORLD))
    t_old = time.time() - t0
    a = digests(old)
    del old
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    new = h._load_split(name, True)
    t_new = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    b = digests(new)

    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(f"[split_check] rank {vg.RANK} {name}: old {t_old:.0f} s, split {t_new:.0f} s, {len(a)} tensors, "
          f"{len(diff)} differ, peak allocated {peak:.0f} GB", flush=True)
    for k in diff[:10]:
        print(f"[split_check]   {k}: old {a.get(k)} new {b.get(k)}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
