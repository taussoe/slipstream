#!/usr/bin/env python3
"""Unified Slipstream quantization CLI (`python3 server/slipstream.py quant ...`).

Brings together:
  * `plan`      — Fisher / H_out bit allocation over [2.0, 2.5, 3.0, 3.5, 4.0] bpw for 64 GB / 128 GB / 2x128 GB Sparks
  * `heal`      — +0 B forward-KL scale healing / inspection / rollback (`exl3_heal.py`)
  * `verify`    — bit-exact round-trip verification of EXL3 integer & half-integer (2.5/3.5 bpw) mcg tiles
  * `import-hf` — inspect a Hugging Face safetensors checkpoint (NVFP4/FP8/BF16/EXL3) and print exact conversion plan
"""
import argparse
import glob
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import exl3_alloc  # noqa: E402
import exl3_heal   # noqa: E402
import exl3_ref    # noqa: E402


def verify_half_bit_codec(seed=42):
    """Verify bit-exact round-trip packing & decoding for all supported bitrates [2, 2.5, 3, 3.5, 4]
    AND verify that the 3-word warp extractor in exl3.cuh matches the ring reference for every lane and position."""
    rng = np.random.default_rng(seed)
    results = {}
    for bits in (2.0, 2.5, 3.0, 3.5, 4.0):
        bx2 = int(round(bits * 2))
        tw = 4 * bx2
        rb = 128 * bx2
        ka = bx2 // 2
        half = bx2 & 1
        # Generate random valid rings (guaranteed ring-consistent states!)
        raw_u32 = rng.integers(0, 1 << 32, size=(4, tw), dtype=np.uint32)
        u16 = np.empty((4, 2 * tw), dtype=np.uint16)
        u16[:, 0::2] = (raw_u32 & 0xFFFF).astype(np.uint16)
        u16[:, 1::2] = (raw_u32 >> 16).astype(np.uint16)
        trellis_in = u16.view(np.int16)

        st1 = exl3_ref.tile_states(trellis_in, bits)
        repacked = exl3_ref.pack_states_np(st1, bits)
        assert np.array_equal(trellis_in, repacked), f"round-trip mismatch at {bits} bpw"

        # Verify the exact 3-word lane extractor used in engine/src/kernels/exl3.cuh (frags_half_b)
        for t in range(4):
            w = raw_u32[t]
            for lane in range(32):
                def bit_end(p):
                    return (p + 1) * ka + (half * ((p + 1) >> 1))

                s0 = ((bit_end(8 * lane) - 16) % rb + rb) % rb
                wa = s0 >> 5
                w0 = int(w[wa])
                w1 = int(w[(wa + 1) % tw])
                w2 = int(w[(wa + 2) % tw])
                v01 = (w0 << 32) | w1
                v12 = (w1 << 32) | w2
                base = wa * 32
                for j in range(8):
                    rel = (bit_end(8 * lane + j) - base + rb) % rb
                    assert 16 <= rel <= 96, f"rel={rel} out of 3-word range at bits={bits}, lane={lane}, j={j}"
                    got = ((v01 >> (64 - rel)) if rel <= 64 else (v12 >> (96 - rel))) & 0xFFFF
                    want = int(st1[t, 8 * lane + j])
                    assert got == want, f"exl3.cuh lane decode mismatch at bits={bits} lane={lane} j={j}: {got:#x} != {want:#x}"
        results[str(bits)] = {"words_u32": tw, "ring_bits": rb, "status": "bit-exact"}
    return results


def inspect_hf_checkpoint(path):
    """Read safetensors headers only (zero weight I/O) to detect model architecture and weight format."""
    p = os.path.expanduser(path)
    cfg_path = os.path.join(p, "config.json")
    model_type = "unknown"
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
            model_type = cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or "unknown"

    files = sorted(glob.glob(os.path.join(p, "*.safetensors")))
    dtypes = {}
    has_trellis = False
    has_nvfp4 = False
    has_fp8 = False
    total_bytes = 0
    for sf in files:
        with open(sf, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            dt = v["dtype"]
            b, e = v["data_offsets"]
            total_bytes += (e - b)
            dtypes[dt] = dtypes.get(dt, 0) + 1
            if k.endswith(".trellis"):
                has_trellis = True
            if k.endswith(".weight_scale_2") or "nvfp4" in k.lower():
                has_nvfp4 = True
            if dt in ("F8_E4M3", "F8_E5M2"):
                has_fp8 = True

    fmt = "exl3" if has_trellis else ("nvfp4" if has_nvfp4 else ("fp8" if has_fp8 else "bf16/fp16"))
    converter_map = {
        "glm5_next": "engine/tools/convert_glm5.py",
        "qwen4_exp": "engine/tools/prequant_qwen4exp.py && engine/tools/convert_qwen4exp.py",
        "qwen3_5": "engine/tools/convert_qwen35.py",
        "deepseek_v41": "engine/tools/convert_dsv41.py",
        "inkling2_loop": "engine/tools/convert_inkling2.py",
    }
    return {
        "path": p,
        "model_type": model_type,
        "detected_format": fmt,
        "shards": len(files),
        "total_gb": round(total_bytes / 1e9, 2),
        "dtypes": dtypes,
        "recommended_converter": converter_map.get(model_type, "custom / blocks SDK"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream unified quantization CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Fisher / H_out bit allocation over [2.0..4.0] bpw")
    p_plan.add_argument("--input", required=True)
    p_plan.add_argument("--target-bpw", type=float, default=None)
    p_plan.add_argument("--target-gb", type=float, default=None)
    p_plan.add_argument("--sku", choices=list(exl3_alloc.SPARK_BUDGET_GB), default=None)
    p_plan.add_argument("--optimize", choices=["storage", "speed"], default="storage")
    p_plan.add_argument("--out", default="")

    p_heal = sub.add_parser("heal", help="+0 B KL healing utilities (inspect / revert)")
    p_heal.add_argument("action", choices=["inspect", "revert"])
    p_heal.add_argument("--quant-dir", required=True)

    sub.add_parser("verify", help="Verify bit-exact EXL3 integer + half-bit (2.5/3.5 bpw) mcg codec")

    p_imp = sub.add_parser("import-hf", help="Inspect HF checkpoint format and print Spark conversion command")
    p_imp.add_argument("path")

    a = ap.parse_args(argv)
    if a.cmd == "verify":
        res = verify_half_bit_codec()
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "plan":
        args = ["--input", a.input, "--optimize", a.optimize]
        if a.target_bpw is not None:
            args += ["--target-bpw", str(a.target_bpw)]
        if a.target_gb is not None:
            args += ["--target-gb", str(a.target_gb)]
        if a.sku:
            args += ["--sku", a.sku]
        if a.out:
            args += ["--out", a.out]
        return exl3_alloc.main(args)
    if a.cmd == "heal":
        return exl3_heal.main([a.action, "--quant-dir", a.quant_dir])
    if a.cmd == "import-hf":
        print(json.dumps(inspect_hf_checkpoint(a.path), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
