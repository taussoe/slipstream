#!/usr/bin/env python3
"""Offline checks for classify.py. No network: probe() is replaced.

Run: python test_classify.py    (exit 0 = pass)
"""
from __future__ import annotations

import sys
from unittest import mock

import classify


def cfg(model_type: str, **extra) -> dict:
    return {"config": {"model_type": model_type, **extra}, "params": 0}


def with_probe(info: dict, repo: str) -> dict:
    with mock.patch.object(classify, "probe", return_value=info):
        return classify.classify(repo)


def test_text_config_wins():
    assert classify.model_type_of({"model_type": "outer", "text_config": {"model_type": "qwen4_exp_text"}}) == "qwen4_exp"
    assert classify.model_type_of({"model_type": "glm5_next"}) == "glm5_next"
    assert classify.model_type_of({}) == ""


def test_supported_family():
    r = with_probe(cfg("qwen3_5", num_hidden_layers=64), "Qwen/Qwen3.8-27B")
    assert r["supported"] is True, r
    assert r["recipe"] == "qwen35"
    assert r["converter"] == ["convert_qwen35.py"]


def test_unknown_architecture_is_not_supported():
    r = with_probe(cfg("glm_moe_dsa"), "zai-org/GLM-5.3")
    assert r["supported"] is False
    assert "ingen modelklasse" in r["note"]


def test_draft_head_is_not_a_model_even_with_known_type():
    # Draft heads carry the base model's model_type; the repo name must win.
    r = with_probe(cfg("qwen3_5"), "deepseek-ai/dflash_qwen3_8b_block7")
    assert r["supported"] is False
    assert "draft head" in r["note"]


def test_placement_uses_params_and_bpw():
    info = {"config": {"model_type": "qwen3_5"}, "params": 27_000_000_000}
    r = with_probe(info, "Qwen/Qwen3.8-27B")
    assert r["placement"] == "tp1", r
    assert 14 <= r["est_weight_gb"] <= 17, r


def test_oversized_estimate_is_flagged_not_confirmed():
    # MoE: a uniform-bpw estimate must never be reported as a hard "too large",
    # because routed experts are stored far below the dense width.
    info = {"config": {"model_type": "deepseek_v41"}, "params": 763_000_000_000}
    r = with_probe(info, "deepseek-ai/DeepSeek-V4.1-Flash-1017")
    assert r["placement"] == "ubekræftet", r
    assert "vejer ikke ens" in r["note"]


def test_missing_params_leaves_estimate_empty():
    r = with_probe(cfg("glm5_next"), "zai-org/GLM-5.3-Flash")
    assert r["supported"] is True
    assert r["est_weight_gb"] is None
    assert r["placement"] is None


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_")]

if __name__ == "__main__":
    failed = 0
    for fn in TESTS:
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        else:
            print(f"ok   {fn.__name__}")
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} bestået")
    sys.exit(1 if failed else 0)
