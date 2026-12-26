"""End-to-end unit tests covering Slipstream masterplan Phases 1-6 (host-runnable, no GPU required)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "engine", "tools"))
sys.path.insert(0, os.path.join(ROOT, "bench", "leaderboard"))

import anthropic_api       # noqa: E402
import exl3_alloc          # noqa: E402
import exl3_heal           # noqa: E402
import parallel_writers    # noqa: E402
import responses_api       # noqa: E402
import router              # noqa: E402
import run_leaderboard     # noqa: E402
import slipstream_quant    # noqa: E402


def test_phase1_half_bit_mcg_codec_bit_exact():
    res = slipstream_quant.verify_half_bit_codec(seed=7)
    for b in ("2.0", "2.5", "3.0", "3.5", "4.0"):
        assert res[b]["status"] == "bit-exact"
    assert res["2.5"]["words_u32"] == 20
    assert res["3.5"]["words_u32"] == 28


def test_phase1_fisher_allocator_storage_and_speed():
    items = [
        {"name": f"layer0.exp{i}", "numel": 20_000_000, "sensitivity": 10.0 if i < 4 else 1.0,
         "traffic": 5.0 if i < 4 else 0.5, "min_bpw": 4.0 if i == 0 else 2.0}
        for i in range(20)
    ]
    p_store = exl3_alloc.allocate_bits(items, target_bpw=2.8, optimize="storage")
    assert p_store["mean_bpw"] <= 2.8 + 1e-6
    assert p_store["assignments"]["layer0.exp0"] == 4.0
    assert any(b in (2.5, 3.5) for b in p_store["assignments"].values())
    assert set(p_store["engine_codes"].values()).issubset({2, 25, 3, 35, 4})

    # Budget-constrained 64 GB test
    p_gb = exl3_alloc.allocate_bits(items, target_gb=0.14, optimize="speed")
    assert p_gb["total_gb"] <= 0.14 + 1e-3


def test_phase1_forward_kl_and_optional_torch_healing():
    logits = np.array([[2.0, 0.5, -1.0], [0.1, 1.5, 0.2]])
    assert abs(exl3_heal.forward_kl_np(logits, logits)) < 1e-12
    assert exl3_heal.forward_kl_np(logits, logits * 0.5) > 0.0
    try:
        import torch
    except ImportError:
        return
    rng = np.random.default_rng(1)
    K, N = 128, 128
    Q = rng.standard_normal((K, N)).astype(np.float32)
    su_true = rng.uniform(0.6, 1.4, size=K).astype(np.float32) * rng.choice([-1.0, 1.0], size=K).astype(np.float32)
    sv_true = rng.uniform(0.6, 1.4, size=N).astype(np.float32) * rng.choice([-1.0, 1.0], size=N).astype(np.float32)
    hk = exl3_heal.hadamard_np(128)
    W_ref = (hk @ Q @ hk) * su_true[:, None] * sv_true[None, :]
    X_cal = rng.standard_normal((64, K)).astype(np.float32)
    X_val = rng.standard_normal((32, K)).astype(np.float32)
    # Perturb scales by 20% and verify +0 B healing recovers them
    su_bad = su_true * rng.uniform(0.8, 1.2, size=K).astype(np.float32)
    sv_bad = sv_true * rng.uniform(0.8, 1.2, size=N).astype(np.float32)
    res = exl3_heal.heal_linear_scales_torch(
        Q, su_bad, sv_bad, X_cal, X_cal @ W_ref, X_val, X_val @ W_ref, steps=40, lr=0.05, device="cpu",
    )
    assert res["improved"] is True
    assert res["val_after"] < res["val_before"] * 0.5


def test_phase3_anthropic_prompt_cache_metrics():
    openai_resp = {
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                  "prompt_tokens_details": {"cached_tokens": 800}},
    }
    ant = anthropic_api.from_openai(openai_resp, "Qwen4-35B-A3B")
    assert ant["usage"]["cache_read_input_tokens"] == 800
    assert ant["usage"]["cache_creation_input_tokens"] == 200
    assert ant["usage"]["input_tokens"] == 200
    assert ant["usage"]["output_tokens"] == 50

    conv = anthropic_api.StreamConverter("Qwen4-35B-A3B")
    conv.feed('data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n')
    conv.feed('data: {"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":400}}}\n')
    tail = conv.close().decode()
    assert '"cache_read_input_tokens": 400' in tail
    assert '"cache_creation_input_tokens": 100' in tail


def test_phase3_responses_api_roundtrip_and_stream():
    req = {"model": "Qwen4-35B-A3B", "instructions": "Be brief.", "input": "Explain GB10.", "max_output_tokens": 128}
    chat = responses_api.to_chat_request(req, "Qwen4-35B-A3B")
    assert chat["messages"][0]["role"] == "system"
    assert chat["messages"][1]["content"] == "Explain GB10."
    assert chat["max_tokens"] == 128

    out = responses_api.to_responses_object({
        "choices": [{"message": {"content": "Unified memory Blackwell SoC."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 40, "completion_tokens": 6, "prompt_tokens_details": {"cached_tokens": 30}},
    }, "Qwen4-35B-A3B")
    assert out["object"] == "response"
    assert out["output_text"] == "Unified memory Blackwell SoC."
    assert out["usage"]["input_tokens_details"]["cached_tokens"] == 30

    sc = responses_api.ResponsesStreamConverter("Qwen4-35B-A3B")
    ev1 = sc.feed('data: {"choices":[{"delta":{"content":"Hi "}}]}\n').decode()
    ev2 = sc.feed('data: {"choices":[{"delta":{"content":"Spark"}}],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n').decode()
    ev3 = sc.close().decode()
    assert "response.created" in ev1
    assert "response.output_text.delta" in ev2
    assert "response.completed" in ev3 and "Hi Spark" in ev3


def test_phase4_64gb_config_and_parallel_writers():
    cfg64 = json.load(open(os.path.join(HERE, "router.64gb.example.json")))
    cap = cfg64["node_gb"]["spark1"] - cfg64["reserve_gb"]
    assert cap == 56
    for m in cfg64["models"]:
        assert m["mem_gb"] <= cap

    calls = []

    def fake_backend(sub_req):
        calls.append(sub_req)
        if len(calls) == 1:
            outline = {
                "shared_facts": ["Use Python 3.12"],
                "parts": [
                    {"title": "Part A", "plan": "Intro", "words": 100},
                    {"title": "Part B", "plan": "Details", "words": 120},
                ],
            }
            return {"choices": [{"message": {"content": json.dumps(outline)}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 40}}
        return {"choices": [{"message": {"content": "Section body text."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30}}

    resp = parallel_writers.run_parallel_writers(
        fake_backend, {"messages": [{"role": "user", "content": "Write a 2-part guide"}]}, "Qwen3.8-27B", max_streams=2
    )
    assert len(calls) == 3
    assert "## Part A" in resp["choices"][0]["message"]["content"]
    assert "## Part B" in resp["choices"][0]["message"]["content"]
    assert resp["slipstream"]["parallel_writers"]["parts"] == 2


def test_phase5_and_6_four_spark_hosts_dashboard_and_leaderboard():
    cfg4 = {
        "node_gb": {"spark1": 124, "spark2": 124, "spark3": 124, "spark4": 124},
        "node_hosts": {"spark2": "10.0.0.2", "spark3": "10.0.0.3", "spark4": "10.0.0.4"},
    }
    hosts = router._resolve_node_hosts(cfg4)
    assert hosts == {"spark1": None, "spark2": "10.0.0.2", "spark3": "10.0.0.3", "spark4": "10.0.0.4"}
    assert os.path.isfile(os.path.join(HERE, "dashboard.html"))
    md = run_leaderboard.render_leaderboard("Qwen4-35B-A3B", [
        ("Slipstream", {"slow_state_warning": False, "suites": {
            "decode_c1": {"code": {"decode_tok_s": 119.0}, "prose": {"decode_tok_s": 95.0}, "copy_edit": {"decode_tok_s": 165.0}},
            "decode_c4": {"agg_tok_s": 310.0},
            "prefill": {"8192": {"prefill_tok_s": 3200.0}},
            "interleave": {"decode_max_gap_ms": 95.0},
            "prefix_cache": {"ttft_speedup": 8.4},
        }}),
    ])
    assert "| **Slipstream** | 119.0 | 95.0 | 165.0 | 310.0 | 3200.0 | 95.0 | 8.4x | no |" in md


def test_fase8_calib_mix_and_quant_eval_gate():
    import calib_mix
    import slipstream_quant

    samples = calib_mix.generate_samples(n_samples=15, target_chars=600, seed=7)
    assert len(samples) == 15
    assert set(s["domain"] for s in samples) == {"code", "tool_calls", "reasoning", "danish_and_english", "logs_and_diffs"}
    res = slipstream_quant.run_quality_gate()
    assert res["passed"] is True
    assert res["mode"] == "offline"
    assert len(res["codec"]) == 5


def test_fase8_block_wise_kl_healing_reduces_loss():
    import numpy as np
    import exl3_heal
    import exl3_ref

    try:
        import torch
    except ImportError:
        return  # torch optional on macOS unit runner; verified live on Spark GB10

    rng = np.random.default_rng(123)
    # Build two frozen 2.5 bpw EXL3 projections chained with SiLU in one block
    K, N = 128, 128
    projs = []
    hk = exl3_heal.hadamard_np(128)
    true_su = [rng.uniform(0.8, 1.3, size=K).astype(np.float32) for _ in range(2)]
    true_sv = [rng.uniform(0.8, 1.3, size=N).astype(np.float32) for _ in range(2)]
    M_list = []
    for i in range(2):
        raw = rng.integers(0, 1 << 32, size=(K // 16, N // 16, 20), dtype=np.uint32)
        u16 = np.empty((K // 16, N // 16, 40), dtype=np.uint16)
        u16[:, :, 0::2] = (raw & 0xFFFF).astype(np.uint16)
        u16[:, :, 1::2] = (raw >> 16).astype(np.uint16)
        Q = exl3_ref.reconstruct(u16.view(np.int16), cb="mcg").astype(np.float32)
        M = (hk @ Q.reshape(1, 128, 128)).reshape(128, 128) @ hk
        M_list.append(M)
        # Perturb initial scales away from teacher scales
        projs.append({
            "name": f"proj_{i}",
            "Q_kn": Q,
            "suh": (true_su[i] * rng.uniform(0.85, 1.15, size=K)).astype(np.float32),
            "svh": (true_sv[i] * rng.uniform(0.85, 1.15, size=N)).astype(np.float32),
            "act": "silu" if i == 0 else "none",
        })

    X_cal = rng.normal(size=(32, K)).astype(np.float32)
    X_val = rng.normal(size=(16, K)).astype(np.float32)
    def run_teacher(X):
        h = ((X * true_su[0][None, :]) @ M_list[0]) * true_sv[0][None, :]
        h = h / (1.0 + np.exp(-h))
        return ((h * true_su[1][None, :]) @ M_list[1]) * true_sv[1][None, :]

    res = exl3_heal.heal_block_scales_torch(projs, X_cal, run_teacher(X_cal), X_val, run_teacher(X_val), steps=40, lr=2e-2)
    assert res["improved"] is True
    assert res["val_after"] < res["val_before"] * 0.25
    assert len(res["scales"]) == 2


def test_tier1_to_tier3_router_default_env_and_quant_build(tmp_path):
    import slipstream_quant
    with open(os.path.join(HERE, "router.json")) as f:
        rcfg = json.load(f)
    assert rcfg["default_env"]["VE_INTERLEAVE_CHUNK"] == "1024"
    assert rcfg["default_env"]["VE_DECODE_STARVE_MS"] == "200"

    fake_hf = tmp_path / "hf_model"
    fake_hf.mkdir()
    (fake_hf / "config.json").write_text(json.dumps({"model_type": "llama"}))
    plan = slipstream_quant.build_quant_pipeline(str(fake_hf), str(tmp_path / "out"), sku="2x128gb", workers=2, dry_run=True)
    assert plan["sku"] == "2x128gb"
    assert plan["workers"] == 2
    assert len(plan["stages"]) == 5
    assert plan["stages"][0]["stage"] == "1_calib_mix"
    assert plan["stages"][4]["stage"] == "5_quality_gate"
