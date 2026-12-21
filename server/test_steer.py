#!/usr/bin/env python3
"""Unit tests for runtime steering / abliteration (VSTEER01 format + router shared-engine variants)."""
import http.client
import json
import os
import struct
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    import numpy as np
except ImportError:
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "engine", "tools"))

import router as rtmod
cs = None
if np is not None:
    import calibrate_steer as cs


def test_vsteer_roundtrip_and_math():
    if cs is None:
        print("skip test_vsteer_roundtrip_and_math (no numpy)")
        return
    rng = np.random.default_rng(123)
    L, D = 12, 64
    # Construct synthetic activations with a clear separation along unit vector e0 on layers 3..8
    H_ben = rng.normal(0.0, 0.5, size=(32, L, D)).astype(np.float32)
    H_ref = rng.normal(0.0, 0.5, size=(32, L, D)).astype(np.float32)
    true_dir = rng.normal(size=(D,)).astype(np.float32)
    true_dir /= np.linalg.norm(true_dir)
    for l in range(3, 9):
        H_ref[:, l, :] += 3.0 * true_dir
        H_ben[:, l, :] -= 0.5 * true_dir

    dirs, stats = cs.compute_directions(H_ref, H_ben)
    assert dirs.shape == (L, D)
    for l in range(3, 9):
        assert stats[l]["cohen_d"] > 3.0
        assert float(dirs[l] @ true_dir) > 0.95

    attn_s, mlp_s, active = cs.build_layer_scales(L, stats, post_attn=False)
    assert all(l in active for l in range(3, 9))
    assert float(attn_s.sum()) == 0.0

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.vsteer")
        cs.write_vsteer(p, dirs, attn_s, mlp_s, conditional=True, default_alpha=1.25)
        raw = open(p, "rb").read()
        assert len(raw) == 32 + (2 * L + L * D) * 4
        magic, ver, fl, fd, flags, alpha, r0 = struct.unpack("<8sIIIIfI", raw[:32])
        assert (magic, ver, fl, fd, flags, r0) == (b"VSTEER01", 1, L, D, 1, 0)
        assert abs(alpha - 1.25) < 1e-6

        got = cs.read_vsteer(p)
        assert got["layers"] == L and got["dim"] == D and got["conditional"] is True
        assert np.allclose(got["dirs"], dirs)
        assert np.allclose(got["mlp_scale"], mlp_s)
        assert np.allclose(got["attn_scale"], attn_s)


def test_router_configs_valid():
    with open(os.path.join(HERE, "models.json")) as f:
        models = json.load(f)["models"]
    with open(os.path.join(HERE, "router.json")) as f:
        rcfg = json.load(f)

    for k in ("glm-5.3-flash", "deepseek-v4.1-flash", "qwen3.8-flash-next", "qwen4-35b-a3b", "qwen3.8-27b"):
        assert "VE_STEER" in models[k]["base_env"], f"{k} missing VE_STEER"

    rt = rtmod.Router(rcfg)
    assert len(rt.variants) >= 5
    for v in rt.variants:
        b, rv = rt.resolve(v.id)
        assert rv is v and b is v.base
        # Zero memory duplication: variants are never added to rt.backends
        assert v not in rt.backends


def test_router_shared_engine_e2e():
    seen = []

    class FakeBackend(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            seen.append(req)
            resp = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": req.get("model", "GLM-5.3-Flash"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"steer={req.get('steer', 0.0)}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            }
            b = json.dumps(resp).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    be = HTTPServer(("127.0.0.1", 0), FakeBackend)
    be_port = be.server_address[1]
    threading.Thread(target=be.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as td:
        steer_file = os.path.join(td, "glm53_steer.vsteer")
        cfg = {
            "node_gb": {"spark1": 124, "spark2": 124},
            "reserve_gb": 2,
            "idle_ttl_s": 1800,
            "models": [
                {
                    "id": "GLM-5.3-Flash",
                    "aliases": ["glm"],
                    "backend": "cmd",
                    "host": "127.0.0.1",
                    "port": be_port,
                    "nodes": ["spark1", "spark2"],
                    "mem_gb": 120,
                    "start": "true",
                    "stop": "true",
                },
                {
                    "id": "GLM-5.3-Flash-Abliterated",
                    "aliases": ["glm-abliterated"],
                    "base": "GLM-5.3-Flash",
                    "require_file": steer_file,
                    "request_overrides": {"steer": 1.0},
                },
            ],
        }
        rt = rtmod.Router(cfg)
        rt.backends[0].state = "ready"
        rt.backends[0].last_used = 1e18

        rsrv = HTTPServer(("127.0.0.1", 0), rtmod.make_handler(rt))
        rport = rsrv.server_address[1]
        threading.Thread(target=rsrv.serve_forever, daemon=True).start()

        def call(method, path, payload=None):
            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            body = json.dumps(payload).encode() if payload is not None else None
            hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))} if body is not None else {}
            c.request(method, path, body=body, headers=hdrs)
            r = c.getresponse()
            return r.status, json.loads(r.read())

        try:
            # 1. Before calibration file exists: hidden from /v1/models, direct request returns 503
            st, data = call("GET", "/v1/models")
            assert st == 200 and [m["id"] for m in data["data"]] == ["GLM-5.3-Flash"]
            st, err = call("POST", "/v1/chat/completions", {"model": "glm-abliterated", "messages": [{"role": "user", "content": "hi"}]})
            assert st == 503 and "calibrate_steer.py" in err["error"]["message"]

            # 2. Write .vsteer file -> variant appears immediately without restarting router or backend!
            with open(steer_file, "wb") as f:
                f.write(struct.pack("<8sIIIIfI", b"VSTEER01", 1, 2, 8, 1, 1.0, 0) + b"\x00" * ((4 + 16) * 4))
            st, data = call("GET", "/v1/models")
            ids = [m["id"] for m in data["data"]]
            assert st == 200 and ids == ["GLM-5.3-Flash", "GLM-5.3-Flash-Abliterated"]
            assert data["data"][1]["shared_backend"] == "GLM-5.3-Flash"
            assert data["data"][1]["status"] == "ready"

            # 3. Stock request vs abliterated request vs explicit steer override -> all hit the SAME backend!
            st, r1 = call("POST", "/v1/chat/completions", {"model": "glm", "messages": [{"role": "user", "content": "hi"}]})
            assert st == 200 and r1["model"] == "GLM-5.3-Flash" and "steer" not in seen[-1]

            st, r2 = call("POST", "/v1/chat/completions", {"model": "glm-abliterated", "messages": [{"role": "user", "content": "hi"}]})
            assert st == 200 and r2["model"] == "GLM-5.3-Flash-Abliterated" and seen[-1]["steer"] == 1.0

            st, r3 = call("POST", "/v1/chat/completions", {"model": "glm-abliterated", "steer": 1.5, "messages": [{"role": "user", "content": "hi"}]})
            assert st == 200 and seen[-1]["steer"] == 1.5

            # 4. Anthropic Messages API routes through the shared variant too!
            st, r4 = call("POST", "/v1/messages", {"model": "glm-abliterated", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]})
            assert st == 200 and r4["model"] == "GLM-5.3-Flash-Abliterated" and seen[-1]["steer"] == 1.0

            # Memory ledger still counts only the single base backend (120 GB, not 240 GB!)
            assert rt._held("spark1") == 120.0
        finally:
            rsrv.shutdown()
            be.shutdown()


if __name__ == "__main__":
    test_vsteer_roundtrip_and_math()
    test_router_configs_valid()
    test_router_shared_engine_e2e()
    print("test_steer: all passed")
