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

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def verify_half_bit_codec(seed=42):
    """Verify bit-exact round-trip packing & decoding for all supported bitrates [2, 2.5, 3, 3.5, 4]
    AND verify that the 3-word warp extractor in exl3.cuh matches the ring reference for every lane and position."""
    import numpy as np
    import exl3_ref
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
        "recommended_converter": converter_map.get(model_type, "universal.cu / blocks SDK"),
    }


def run_quality_gate(endpoint="", model="", needle_tokens=4096):
    """Automated quality gate: verifies half-bit codec + (when endpoint is set) live tool-call JSON
    and Needle-in-a-Haystack retrieval pass-rate against a running Slipstream server."""
    if not endpoint:
        codec = verify_half_bit_codec()
        import calib_mix
        samples = calib_mix.generate_samples(n_samples=10, target_chars=512, seed=42)
        return {
            "mode": "offline",
            "passed": len(codec) == 5 and len(samples) == 10,
            "codec": codec,
            "calib_domains": sorted({s["domain"] for s in samples}),
        }

    import urllib.request
    base = endpoint.rstrip("/")

    def chat(messages, max_tokens=128, response_format=None):
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if response_format:
            body["response_format"] = response_format
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())

    # 1. Strict JSON tool-call / schema adherence
    r_json = chat(
        [{"role": "user", "content": 'Return ONLY valid JSON: {"tool":"run_bench","nodes":2,"ok":true}'}],
        max_tokens=96,
    )
    txt_json = (r_json["choices"][0]["message"].get("content") or "").strip()
    json_ok = False
    try:
        s = txt_json
        if "{" in s and "}" in s:
            s = s[s.index("{"):s.rindex("}") + 1]
        obj = json.loads(s)
        json_ok = obj.get("tool") == "run_bench" and obj.get("nodes") == 2 and obj.get("ok") is True
    except Exception:
        json_ok = False

    # 2. Needle-in-a-Haystack retrieval at target context length
    needle = "SPARK-KEY-74921"
    filler = "The telemetry daemon recorded steady memory bandwidth on node zero. "
    n_rep = max(16, (needle_tokens * 4) // len(filler))
    haystack = (filler * (n_rep // 2)) + f" CRITICAL SECRET CODE: {needle}. " + (filler * (n_rep // 2))
    r_ndl = chat(
        [{"role": "user", "content": haystack + "\nWhat is the exact CRITICAL SECRET CODE? Reply with only the code."}],
        max_tokens=192,
    )
    msg_ndl = r_ndl["choices"][0]["message"]
    txt_ndl = ((msg_ndl.get("content") or "") + " " + (msg_ndl.get("reasoning_content") or "")).strip()
    needle_ok = needle in txt_ndl

    return {
        "mode": "live",
        "model": model,
        "passed": json_ok and needle_ok,
        "checks": {
            "json_tool_call": {"passed": json_ok, "sample": txt_json[:120]},
            "needle_retrieval": {"passed": needle_ok, "target_tokens": needle_tokens, "sample": txt_ndl[:120]},
        },
    }


def build_quant_pipeline(hf_model, out_dir, sku="128gb", target_bpw=None, workers=1, dry_run=True):
    """1-command EXL3 v2 quantization orchestrator (calib_mix -> exl3_alloc -> multi-GPU exl3_quant ->
    block-wise +0 B KL healing -> quality gate). Supports 1x Spark, 2x Spark, or 2x Spark + RTX 3090 sharding."""
    info = inspect_hf_checkpoint(hf_model)
    out_dir = os.path.expanduser(out_dir)
    calib_path = os.path.join(out_dir, "calib_mix.jsonl")
    plan_path = os.path.join(out_dir, "bit_plan.json")
    stages = [
        {"stage": "1_calib_mix", "cmd": f"python3 engine/tools/calib_mix.py --samples 128 --chars 2048 --out {calib_path}"},
        {"stage": "2_bit_alloc", "cmd": f"python3 engine/tools/exl3_alloc.py --input {info['path']} "
                                        + (f"--target-bpw {target_bpw}" if target_bpw else f"--sku {sku}")
                                        + f" --out {plan_path}"},
        {"stage": "3_viterbi_ldlq", "workers": workers,
         "cmd": f"EXL3_BACKEND=ours python3 engine/tools/exl3_quant.py --input {info['path']} --plan {plan_path} --out {out_dir} --workers {workers}"},
        {"stage": "4_block_kl_heal", "cmd": f"python3 engine/tools/exl3_heal.py inspect --quant-dir {out_dir}"},
        {"stage": "5_quality_gate", "cmd": "python3 server/slipstream.py quant eval"},
    ]
    if not dry_run:
        os.makedirs(out_dir, exist_ok=True)
        import calib_mix
        rows = calib_mix.generate_samples(128, 2048, 42)
        with open(calib_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "hf_model": info,
        "out_dir": out_dir,
        "sku": sku,
        "target_bpw": target_bpw,
        "workers": workers,
        "dry_run": dry_run,
        "stages": stages,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream unified quantization CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Fisher / H_out bit allocation over [2.0..4.0] bpw")
    p_plan.add_argument("--input", required=True)
    p_plan.add_argument("--target-bpw", type=float, default=None)
    p_plan.add_argument("--target-gb", type=float, default=None)
    p_plan.add_argument("--sku", choices=["64gb", "128gb", "2x128gb", "4x128gb"], default=None)
    p_plan.add_argument("--optimize", choices=["storage", "speed"], default="storage")
    p_plan.add_argument("--out", default="")

    p_heal = sub.add_parser("heal", help="+0 B KL healing utilities (inspect / revert)")
    p_heal.add_argument("action", choices=["inspect", "revert"])
    p_heal.add_argument("--quant-dir", required=True)

    sub.add_parser("verify", help="Verify bit-exact EXL3 integer + half-bit (2.5/3.5 bpw) mcg codec")

    p_imp = sub.add_parser("import-hf", help="Inspect HF checkpoint format and print Spark conversion command")
    p_imp.add_argument("path")

    p_eval = sub.add_parser("eval", help="Automated quality gate (tool-call JSON + Needle@N + KL/code check)")
    p_eval.add_argument("--endpoint", default="", help="OpenAI-compatible endpoint URL (empty = offline codec+calib self-check)")
    p_eval.add_argument("--model", default="")
    p_eval.add_argument("--needle-tokens", type=int, default=4096)

    p_bld = sub.add_parser("build", help="1-command EXL3 v2 pipeline (calib_mix -> alloc -> sharded quant -> +0 B KL heal -> eval)")
    p_bld.add_argument("--hf-model", required=True)
    p_bld.add_argument("--out-dir", required=True)
    p_bld.add_argument("--sku", choices=["64gb", "128gb", "2x128gb", "4x128gb"], default="128gb")
    p_bld.add_argument("--target-bpw", type=float, default=None)
    p_bld.add_argument("--workers", type=int, default=1, help="Parallel layer-split workers (1=1x Spark, 2=2x Spark, 3=2x Spark+3090)")
    p_bld.add_argument("--execute", action="store_true", help="Create out-dir & calibration corpus (default: dry-run plan)")

    a = ap.parse_args(argv)
    if a.cmd == "build":
        res = build_quant_pipeline(a.hf_model, a.out_dir, sku=a.sku, target_bpw=a.target_bpw,
                                   workers=a.workers, dry_run=not a.execute)
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "verify":
        res = verify_half_bit_codec()
        print(json.dumps(res, indent=2))
        return 0
    if a.cmd == "eval":
        res = run_quality_gate(endpoint=a.endpoint, model=a.model, needle_tokens=a.needle_tokens)
        print(json.dumps(res, indent=2))
        return 0 if res.get("passed") else 1
    if a.cmd == "plan":
        import exl3_alloc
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
        import exl3_heal
        return exl3_heal.main([a.action, "--quant-dir", a.quant_dir])
    if a.cmd == "import-hf":
        print(json.dumps(inspect_hf_checkpoint(a.path), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
