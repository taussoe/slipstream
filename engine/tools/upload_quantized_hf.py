#!/usr/bin/env python3
"""Upload all local Slipstream quantized models from chip (and chap via SSH/staging) to Hugging Face.

Requires a Hugging Face token with write access to the target namespace (default: Interactify).
Example:
    HF_TOKEN=hf_xxx python3 engine/tools/upload_quantized_hf.py --dry-run
    HF_TOKEN=hf_xxx python3 engine/tools/upload_quantized_hf.py --namespace Interactify
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi

# Map of (repo_name_under_namespace, list of (local_dir, path_in_repo, host))
# host is "local" (leader Spark) or "follower" (follower Spark SSH host)
UPLOAD_MANIFEST = {
    "GLM-5.3-Flash-Slipstream": [
        ("~/vmodels/glm53c_tp2_r0", "glm53c_tp2_r0", "local"),
        ("~/vmodels/glm53c_tp2_r1", "glm53c_tp2_r1", "chap"),
        ("~/vmodels/x3o_tp2_r0", "x3o_tp2_r0", "local"),
        ("~/vmodels/x3o_tp2_r1", "x3o_tp2_r1", "chap"),
        ("~/vmodels/x3o_25bpw_tp1", "x3o_25bpw_tp1", "local"),
        ("~/vmodels/glm53c_tp1_lean", "glm53c_tp1_lean", "local"),
        ("~/vmodels/glm53_vision", "glm53_vision", "local"),
        ("~/vmodels/glm53_steer.vsteer", "glm53_steer.vsteer", "local"),
    ],
    "Qwen3.8-Flash-Next-Slipstream": [
        ("~/vmodels/qwen38fnc", "qwen38fnc", "local"),
        ("~/vmodels/qwen38fnc_tp2_r0", "qwen38fnc_tp2_r0", "local"),
        ("~/vmodels/qwen38fnc_tp2_r1", "qwen38fnc_tp2_r1", "chap"),
        ("~/vmodels/qwen38_vision", "qwen38_vision", "local"),
        ("~/vmodels/qwen38fn_loop_tp1", "qwen38fn_loop_tp1", "local"),
        ("~/vmodels/qwen38fn_loop_tp2_r0", "qwen38fn_loop_tp2_r0", "local"),
        ("~/vmodels/qwen38fn_loop_tp2_r1", "qwen38fn_loop_tp2_r1", "chap"),
        ("~/vmodels/qwen38fn_steer.vsteer", "qwen38fn_steer.vsteer", "local"),
    ],
    "Qwen3.8-27B-Slipstream": [
        ("~/vmodels/qwen38_27b8", "qwen38_27b8", "local"),
        ("~/vmodels/qwen38_27b8_tp2_r0", "qwen38_27b8_tp2_r0", "local"),
        ("~/vmodels/qwen38_27b8_tp2_r1", "qwen38_27b8_tp2_r1", "chap"),
        ("~/vmodels/qwen38_27b_vision", "qwen38_27b_vision", "local"),
        ("~/vmodels/qwen38_27b_dflash2", "qwen38_27b_dflash2", "local"),
        ("~/vmodels/qwen38_27b_steer.vsteer", "qwen38_27b_steer.vsteer", "local"),
    ],
    "Qwen4-35B-A3B-Slipstream": [
        ("~/vmodels/qwen4_35b", "qwen4_35b", "local"),
        ("~/vmodels/qwen4_35b_tp2_r0", "qwen4_35b_tp2_r0", "local"),
        ("~/vmodels/qwen4_35b_tp2_r1", "qwen4_35b_tp2_r1", "chap"),
        ("~/vmodels/qwen4_35b_vision", "qwen4_35b_vision", "local"),
        ("~/vmodels/qwen4_35b_steer.vsteer", "qwen4_35b_steer.vsteer", "local"),
        ("~/vmodels/qwen4_35b_pq", "qwen4_35b_pq", "local"),
    ],
    "Muse-Glimmer-1.5-30B-Slipstream": [
        ("~/vmodels/glimmer15", "glimmer15", "local"),
        ("~/vmodels/glimmer15_tp2_r0", "glimmer15_tp2_r0", "local"),
        ("~/vmodels/glimmer15_tp2_r1", "glimmer15_tp2_r1", "chap"),
        ("~/vmodels/glimmer15_vision", "glimmer15_vision", "local"),
    ],
    "Inkling-2-Mini-Slipstream": [
        ("~/vmodels/inkling2_mini", "inkling2_mini", "local"),
        ("~/vmodels/inkling2_mini_hf", "inkling2_mini_orig", "local"),
    ],
    "DeepSeek-V4.1-Flash-Slipstream": [
        ("~/dsv41/dense1214_r0", "dense1214_r0", "local"),
        ("~/dsv41/dense1214_r1", "dense1214_r1", "chap"),
        ("~/dsv41/x3_1214_r0", "x3_1214_r0", "local"),
        ("~/dsv41/x3_1214_r1", "x3_1214_r1", "chap"),
        ("~/dsv41/dsp_1214_r0", "dsp_1214_r0", "local"),
        ("~/dsv41/dsp_1214_r1", "dsp_1214_r1", "chap"),
        ("~/dsv41/dx3_1214_r0", "dx3_1214_r0", "local"),
        ("~/dsv41/dx3_1214_r1", "dx3_1214_r1", "chap"),
        ("~/dsv41/dspx3_1214_r0", "dspx3_1214_r0", "local"),
        ("~/dsv41/dspx3_1214_r1", "dspx3_1214_r1", "chap"),
        ("~/dsv41/head4_1214_r0", "head4_1214_r0", "local"),
        ("~/dsv41/head4_1214_r1", "head4_1214_r1", "chap"),
        ("~/dsv41/vision1214", "vision1214", "local"),
        ("~/dsv41/orig1214", "orig1214", "local"),
        ("~/dsv41/dsv41_1214_steer.vsteer", "dsv41_1214_steer.vsteer", "local"),
        ("~/dsv41/loop_r5a_r0", "loop_r5a_r0", "local"),
        ("~/dsv41/loop_r5a_r1", "loop_r5a_r1", "chap"),
        ("~/dsv41/loop_v41_r0", "loop_v41_r0", "local"),
        ("~/dsv41/loop_v41_r1", "loop_v41_r1", "chap"),
        ("~/dsv41/dsv41_steer.vsteer", "dsv41_steer.vsteer", "local"),
    ],
    "NemoChonk-Nano-95B-Slipstream": [
        ("~/vmodels/nemochonk_nano_nv4", "nemochonk_nano_nv4", "local"),
        ("~/vmodels/nemochonk_nano_tp2_nv4_r0", "nemochonk_nano_tp2_nv4_r0", "local"),
        ("~/vmodels/nemochonk_nano_tp2_nv4_r1", "nemochonk_nano_tp2_nv4_r1", "chap"),
        ("~/vmodels/nemochonk_nano_vision", "nemochonk_nano_vision", "local"),
    ],
    "NemoChonk-Flash-422B-Slipstream": [
        ("~/vmodels/nemochonk_flash_tp2_nv4_r0", "nemochonk_flash_tp2_nv4_r0", "local"),
        ("~/vmodels/nemochonk_flash_tp2_nv4_r1", "nemochonk_flash_tp2_nv4_r1", "chap"),
        ("~/vmodels/nemochonk_flash_vision", "nemochonk_flash_vision", "local"),
    ],
}


def upload_one_local(api: HfApi, repo_id: str, local_path: Path, path_in_repo: str, dry_run: bool, existing: set[str]):
    if not local_path.exists():
        print(f"  [skip] missing locally: {local_path}", flush=True)
        return
    if local_path.is_file():
        if path_in_repo in existing:
            print(f"  [ok]   already uploaded: {repo_id}/{path_in_repo}", flush=True)
            return
        print(f"  [up]   file {local_path} -> {repo_id}/{path_in_repo}", flush=True)
        if not dry_run:
            api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo, repo_id=repo_id, repo_type="model")
    else:
        # Ignore raw .safetensors shards inside tokenizer/config snapshot folders (weights live in .vbin)
        rel_files = [
            f"{path_in_repo}/{p.relative_to(local_path).as_posix()}"
            for p in local_path.rglob("*")
            if p.is_file() and not p.name.startswith(".") and not p.name.endswith(".safetensors")
            and "__pycache__" not in p.parts
        ]
        missing = [rf for rf in rel_files if rf not in existing]
        if not missing:
            print(f"  [ok]   already uploaded: {repo_id}/{path_in_repo} ({len(rel_files)} files)", flush=True)
            return
        print(f"  [up]   dir  {local_path} -> {repo_id}/{path_in_repo} ({len(missing)}/{len(rel_files)} missing)", flush=True)
        if not dry_run:
            api.upload_folder(
                folder_path=str(local_path),
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                ignore_patterns=[".*", "*.tmp", "*.safetensors", "__pycache__/*"],
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", default="Interactify")
    ap.add_argument("--host", default="local", choices=["local", "chap"],
                    help="Which host's entries to upload (run once on chip with --host local, once on chap with --host chap)")
    ap.add_argument("--repo", default="", help="Only upload a single repo name (e.g. Qwen4-35B-A3B-Slipstream)")
    ap.add_argument("--private", action="store_true", help="Create new repos as private")
    ap.add_argument("--dry-run", action="store_true", help="Show what would be uploaded without modifying HF")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    if not args.dry_run:
        me = api.whoami()
        print(f"Authenticated as: {me.get('name')} (auth type: {me.get('auth', {}).get('type')})", flush=True)

    for repo_name, items in UPLOAD_MANIFEST.items():
        if args.repo and args.repo != repo_name:
            continue
        repo_id = f"{args.namespace}/{repo_name}"
        host_items = [(p, r) for (p, r, h) in items if h == args.host]
        if not host_items:
            continue
        print(f"\n=== {repo_id} ({args.host}) ===", flush=True)
        existing: set[str] = set()
        try:
            existing = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))
        except Exception:
            print(f"  [new]  creating repo {repo_id}", flush=True)
            if not args.dry_run:
                api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        for raw_path, path_in_repo in host_items:
            local_path = Path(os.path.expanduser(raw_path))
            upload_one_local(api, repo_id, local_path, path_in_repo, args.dry_run, existing)


if __name__ == "__main__":
    main()
