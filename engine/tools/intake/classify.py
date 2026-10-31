#!/usr/bin/env python3
"""Classify a HuggingFace model repo against what Slipstream can actually run.

The dispatch key is `model_type` in the checkpoint's config.json: it matches the
string the converters write into index.json (`{"model": "qwen3_5", ...}`), so the
check is exact rather than name-pattern guessing. A config that carries a
`text_config` (multimodal checkpoints) is classified on its text tower.

    python classify.py <repo_id> [<repo_id> ...]     # human table
    python classify.py --json <repo_id> ...          # machine output

Exit code is 0 when every repo is supported, 1 when at least one is not.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

HF = "https://huggingface.co"
API = f"{HF}/api/models"
TIMEOUT = 25

# GB10 unified memory, minus headroom for the runtime and KV arena. The engine's
# own ceiling is VE_ARENA_GB=118 per node; keep the two in step.
NODE_BUDGET_GB = 118.0
NODES = 2


class Unsupported(Exception):
    pass


# One entry per engine model class. `converter` is the ordered tool chain from
# README "Weights"; `est_bpw` is the storage width the recipe lands on, used only
# for a rough memory fit check (research/ notes hold the real numbers).
REGISTRY: dict[str, dict] = {
    "glm5_next": {
        "name": "GLM-5.x-Flash (glm5_next)",
        "converter": [
            "convert_glm5.py",
            "exl3_quant_glm.py",
            "exl3_overlay.py",
            "convert_glm5_vision.py",
        ],
        "est_bpw": 4.0,  # experts EXL3 4.0 bpw, NVFP4 elsewhere
        "recipe": "glm5",
    },
    "qwen4_exp": {
        "name": "Qwen3.8-Flash-Next (qwen4_exp)",
        "converter": [
            "prequant_qwen4exp.py",
            "convert_qwen4exp.py",
            "convert_qwen_vision.py",
        ],
        "est_bpw": 4.5,  # NVFP4 W4A4 + MXFP8 prefill copies
        "recipe": "qwen4exp",
    },
    "qwen3_5": {
        "name": "Qwen3.5/3.8 dense (qwen3_5)",
        "converter": ["convert_qwen35.py"],
        "est_bpw": 4.5,
        "recipe": "qwen35",
    },
    "deepseek_v41": {
        "name": "DeepSeek-V4.1 family (deepseek_v41)",
        "converter": [
            "dsv41_fetch.py",
            "dsv41_quant.py",
            "dsv41_dense_quant.py",
            "dsv41_head_quant.py",
            "dsv41_mtp_quant.py",
            "convert_dsv41.py",
            "convert_dsv41_vision.py",
        ],
        "est_bpw": 3.04,  # EXL3 experts K2/K3/K4, MXFP8 dense
        "recipe": "dsv41",
    },
}

# Configs that are legitimately not runnable models (drafters, encoders, SAE
# probes) show up under the same official orgs. Say so instead of "unsupported".
# Matched against model_type AND the repo name: draft heads usually carry the
# base model's model_type, so the type alone does not identify them.
NOT_A_MODEL_PATTERNS = {
    "eagle3": "speculative-decoding draft head",
    "dflash": "speculative-decoding draft head",
    "dspark": "speculative-decoding draft head",
    "sae-res": "sparse-autoencoder probe",
    "siglip_vision_model": "vision tower",
    "deepseek_vl_v2": "legacy VL model",
}


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "slipstream-intake/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.load(resp)


def probe(repo_id: str) -> dict:
    """HF metadata: config plus the safetensors parameter total when published."""
    try:
        meta = _get_json(f"{API}/{repo_id}?expand[]=safetensors&expand[]=config")
    except urllib.error.HTTPError as exc:
        raise Unsupported(f"HF metadata {exc.code} for {repo_id}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise Unsupported(f"HF unreachable: {exc}") from exc
    params = ((meta.get("safetensors") or {}).get("total")) or 0
    cfg = meta.get("config") or {}
    if not cfg:
        # Older repos do not serve config inline; fetch the raw file instead.
        try:
            cfg = _get_json(f"{HF}/{repo_id}/raw/main/config.json")
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            cfg = {}
    return {"config": cfg, "params": params}


def model_type_of(config: dict) -> str:
    """The text tower's model_type, falling back to the top level."""
    text = config.get("text_config") or {}
    mt = text.get("model_type") or config.get("model_type") or ""
    return mt[:-5] if mt.endswith("_text") else mt


def classify(repo_id: str) -> dict:
    info = probe(repo_id)
    cfg = info["config"]
    mt = model_type_of(cfg)
    params = info["params"]
    out = {
        "repo": repo_id,
        "model_type": mt,
        "params_b": round(params / 1e9, 2) if params else None,
        "supported": False,
        "engine_class": None,
        "recipe": None,
        "converter": [],
        "est_weight_gb": None,
        "placement": None,
        "note": "",
    }
    # Not-a-model check first: draft heads inherit the base model's model_type.
    haystack = f"{mt} {repo_id.lower()}"
    for pattern, what in NOT_A_MODEL_PATTERNS.items():
        if pattern in haystack:
            out["note"] = f"ikke en kørmodel: {what}"
            return out
    entry = REGISTRY.get(mt)
    if not entry:
        out["note"] = (
            f"model_type '{mt}' har ingen modelklasse i engine/src/models — "
            "kræver ny CUDA-implementering, ikke automatisk konvertering"
        )
        return out

    out["supported"] = True
    out["engine_class"] = mt
    out["recipe"] = entry["recipe"]
    out["converter"] = entry["converter"]
    if params:
        # Uniform-bpw estimate. MoE checkpoints do not weigh every tensor the
        # same (routed experts take the low-bit format, dense/attention stay
        # wide), so this is an upper bound for anything with routed experts.
        gb = params * entry["est_bpw"] / 8 / 1e9
        out["est_weight_gb"] = round(gb, 1)
        budget = NODE_BUDGET_GB * NODES
        if gb <= NODE_BUDGET_GB:
            out["placement"] = "tp1"
        elif gb <= budget:
            out["placement"] = "tp2"
        else:
            out["placement"] = "ubekræftet"
            out["note"] = (
                f"skøn ~{gb:.0f} GB ved ensartet {entry['est_bpw']} bpw overstiger "
                f"{budget:.0f} GB, men MoE-eksperter vejer ikke ens — sammenlign "
                "med den faktiske weights.vbin-størrelse på chip før du afviser"
            )
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repos", nargs="+")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    results = []
    for repo in args.repos:
        try:
            results.append(classify(repo))
        except Unsupported as exc:
            results.append({"repo": repo, "supported": False, "note": str(exc)})

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            mark = "OK  " if r["supported"] else "NEJ "
            size = f"{r['params_b']}B" if r.get("params_b") else "?"
            print(f"{mark}{r['repo']}")
            print(f"     model_type={r.get('model_type') or '?'}  params={size}")
            if r["supported"]:
                place = r.get("placement") or "?"
                gb = r.get("est_weight_gb")
                print(
                    f"     recipe={r['recipe']}  plads={place}"
                    + (f"  ~{gb} GB" if gb else "")
                )
                print(f"     værktøjer: {', '.join(r['converter'])}")
            if r.get("note"):
                print(f"     {r['note']}")
    return 0 if all(r["supported"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
