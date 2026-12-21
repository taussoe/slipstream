"""Multi-node (dual-Spark) and single-Spark scheduling, per-node eviction, 2-node fallback and parallel streaming tests.

Run: python3 server/test_router_multinode.py
"""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import router
import slipstream as vg

TEST_FOLLOWER_IP = "10.0.0.2"


def make_router(cfg, avail_fn=None, start_fn=None, stop_fn=None):
    """Create a Router with mocked OS memory queries and backend start/stop (no SSH, no real engines)."""
    rt = router.Router(cfg)
    if avail_fn is not None:
        router.mem_available_gb = avail_fn
    else:
        # On a real OS, only already-started ("ready") models consume MemAvailable; a "loading" model has not started yet.
        router.mem_available_gb = lambda node, *_: rt.node_gb[node] - sum(
            x.mem_gb for x in rt.backends if node in x.nodes and x.state == "ready"
        )

    def make_start(b):
        def _start():
            if start_fn:
                return start_fn(b)
            b.load_s = 0.05
            return True, "ok"
        return _start

    def make_stop(b):
        def _stop(nodes=None):
            if stop_fn:
                stop_fn(b, nodes)
        return _stop

    for b in rt.backends:
        b.start = make_start(b)
        b.stop = make_stop(b)
    return rt


def load_example_cfg(name="router.dual-spark.example.json"):
    with open(os.path.join(HERE, name)) as f:
        cfg = json.load(f)
    if "spark2" in cfg.get("node_gb", {}) and "node_hosts" not in cfg:
        cfg["node_hosts"] = {"spark1": None, "spark2": TEST_FOLLOWER_IP}
    return cfg


def test_shipped_router_configs_and_cluster_env():
    """Verify router.json, router.dual-spark.example.json, router.single-spark.example.json, and cluster.env loading."""
    # Single-Spark config
    s_cfg = load_example_cfg("router.single-spark.example.json")
    s_rt = router.Router(s_cfg)
    assert list(s_rt.node_gb) == ["spark1"], s_rt.node_gb
    assert s_rt.node_hosts == {"spark1": None}, s_rt.node_hosts
    assert s_rt.find("Qwen4-35B-A3B") is not None and s_rt.find("Qwen3.8-27B") is not None

    # Default router.json with cluster.env providing SLIPSTREAM_FOLLOWER
    with tempfile.TemporaryDirectory() as td:
        cenv = os.path.join(td, "cluster.env")
        with open(cenv, "w") as f:
            f.write(f"SLIPSTREAM_LEADER_IP=10.0.0.1\nSLIPSTREAM_FOLLOWER={TEST_FOLLOWER_IP}\n")
        prev_cenv = os.environ.get("SLIPSTREAM_CLUSTER_ENV")
        prev_fol = os.environ.pop("SLIPSTREAM_FOLLOWER", None)
        prev_fol_ip = os.environ.pop("SLIPSTREAM_FOLLOWER_IP", None)
        os.environ["SLIPSTREAM_CLUSTER_ENV"] = cenv
        try:
            with open(os.path.join(HERE, "router.json")) as f:
                rcfg = json.load(f)
            rt = router.Router(rcfg)
            assert rt.node_hosts == {"spark1": None, "spark2": TEST_FOLLOWER_IP}, rt.node_hosts
            assert rt.find("MiniMax-H3").host == TEST_FOLLOWER_IP, rt.find("MiniMax-H3").host
            assert rt.find("Qwen-Image-2.1").host == TEST_FOLLOWER_IP, rt.find("Qwen-Image-2.1").host
            assert vg.leader_ip() == "10.0.0.1"
            assert vg.follower_host() == TEST_FOLLOWER_IP
        finally:
            if prev_cenv is None:
                os.environ.pop("SLIPSTREAM_CLUSTER_ENV", None)
            else:
                os.environ["SLIPSTREAM_CLUSTER_ENV"] = prev_cenv
            if prev_fol is not None:
                os.environ["SLIPSTREAM_FOLLOWER"] = prev_fol
            if prev_fol_ip is not None:
                os.environ["SLIPSTREAM_FOLLOWER_IP"] = prev_fol_ip
    print("ok  shipped router configs (single/dual/default) + cluster.env resolution")


def test_two_1node_models_coexist_and_status():
    """GLM-2.5bpw on spark1 + Qwen4-35B-A3B on spark2 stay warm together regardless of call order."""
    for order in (("GLM-5.3-Flash-2.5bpw", "Qwen4-35B-A3B"), ("Qwen4-35B-A3B", "GLM-5.3-Flash-2.5bpw")):
        cfg = load_example_cfg()
        stopped = []
        rt = make_router(cfg, stop_fn=lambda b, _: stopped.append(b.id))
        glm1 = rt.find("GLM-5.3-Flash-2.5bpw")
        qwen = rt.find("Qwen4-35B-A3B")
        assert glm1.context() == 524288, f"expected 512k pre-start context, got {glm1.context()}"

        first, second = rt.find(order[0]), rt.find(order[1])
        rt.acquire(first, wait_s=10)
        rt.release(first)
        rt.acquire(second, wait_s=10)
        rt.release(second)

        assert glm1.state == "ready" and glm1.nodes == ["spark1"] and glm1.host == "127.0.0.1", (glm1.state, glm1.nodes, glm1.host)
        assert qwen.state == "ready" and qwen.nodes == ["spark2"] and qwen.host == TEST_FOLLOWER_IP, (qwen.state, qwen.nodes, qwen.host)
        assert stopped == [], f"neither 1-node model should be evicted: {stopped}"

        st = rt.status()
        assert st["nodes"]["spark1"]["held_gb"] == 120.0 and st["nodes"]["spark1"]["capacity_gb"] == 122, st["nodes"]["spark1"]
        assert st["nodes"]["spark2"]["held_gb"] == 72.0 and st["nodes"]["spark2"]["capacity_gb"] == 122, st["nodes"]["spark2"]
        by_id = {m["id"]: m for m in st["models"]}
        for mid, exp_nodes, exp_mem in (("GLM-5.3-Flash-2.5bpw", ["spark1"], 120.0), ("Qwen4-35B-A3B", ["spark2"], 72.0)):
            m = by_id[mid]
            for k in ("id", "kind", "state", "nodes", "mem_gb", "active", "idle_s", "idle_ttl_s", "load_s", "error"):
                assert k in m, f"missing /router/status key {k}"
            assert m["state"] == "ready" and m["nodes"] == exp_nodes and m["mem_gb"] == exp_mem, m
    print("ok  two 1-node models coexist (both orders) + /router/status schema")


def test_per_node_eviction_never_touches_other_spark():
    """Loading another 1-node model on spark1 evicts only spark1; spark2 stays warm (and vice versa)."""
    cfg = {
        "node_gb": {"spark1": 124, "spark2": 124},
        "node_hosts": {"spark1": None, "spark2": TEST_FOLLOWER_IP},
        "reserve_gb": 2, "idle_ttl_s": 1800,
        "models": [
            {"id": "GLM-1N", "registry": "glm-5.3-flash", "nodes": ["spark1"], "mem_gb": 97},
            {"id": "Qwen-1N", "registry": "qwen4-35b-a3b", "nodes": ["spark2"], "mem_gb": 72},
            {"id": "Spark1Alt", "registry": "inkling-2-mini", "nodes": ["spark1"], "mem_gb": 54},
            {"id": "Spark2Alt", "registry": "qwen3.8-27b", "nodes": ["spark2"], "mem_gb": 80},
        ],
    }
    stopped = []
    rt = make_router(cfg, stop_fn=lambda b, _: stopped.append(b.id))
    glm, qwen, s1_alt, s2_alt = (rt.find(x) for x in ("GLM-1N", "Qwen-1N", "Spark1Alt", "Spark2Alt"))

    # Bring both Sparks warm
    rt.acquire(glm, wait_s=10); rt.release(glm)
    rt.acquire(qwen, wait_s=10)   # keep Qwen busy on spark2 too!

    # Load Spark1Alt on spark1 -> must evict ONLY GLM-1N on spark1, never Qwen on spark2
    rt.acquire(s1_alt, wait_s=10); rt.release(s1_alt)
    assert stopped == ["GLM-1N"], stopped
    assert glm.state == "stopped" and s1_alt.state == "ready" and qwen.state == "ready" and qwen.active == 1

    # Release Qwen and load Spark2Alt on spark2 -> must evict ONLY Qwen on spark2, leaving Spark1Alt on spark1
    rt.release(qwen)
    rt.acquire(s2_alt, wait_s=10); rt.release(s2_alt)
    assert stopped == ["GLM-1N", "Qwen-1N"], stopped
    assert qwen.state == "stopped" and s2_alt.state == "ready" and s1_alt.state == "ready"
    print("ok  per-node eviction isolates spark1 and spark2")


def test_2node_eviction_clears_both_sparks_and_waits_if_busy():
    """A 2-node model waits while either Spark is busy, then evicts both in parallel and loads across both."""
    cfg = load_example_cfg()
    stop_events = {}
    stop_barrier = threading.Barrier(2, timeout=5)
    parallel_stop_ok = [False]

    def on_stop(b, _):
        stop_events[b.id] = time.monotonic()
        try:
            stop_barrier.wait()
            parallel_stop_ok[0] = True
        except threading.BrokenBarrierError:
            pass

    rt = make_router(cfg, stop_fn=on_stop)
    glm1 = rt.find("GLM-5.3-Flash-2.5bpw")
    qwen = rt.find("Qwen4-35B-A3B")
    glm2 = rt.find("GLM-5.3-Flash")

    rt.acquire(glm1, wait_s=10); rt.release(glm1)
    rt.acquire(qwen, wait_s=10)   # busy on spark2

    err = []

    def want_2node():
        try:
            rt.acquire(glm2, wait_s=10)
        except Exception as e:
            err.append(e)

    th = threading.Thread(target=want_2node)
    th.start()
    time.sleep(0.25)
    # While Qwen is busy, GLM-1N must NOT have been evicted prematurely
    assert glm1.state == "ready" and glm2.state == "stopped", (glm1.state, glm2.state)

    rt.release(qwen)
    th.join(timeout=10)
    assert not err and not th.is_alive(), err
    assert glm1.state == "stopped" and qwen.state == "stopped"
    assert glm2.state == "ready" and glm2.nodes == ["spark1", "spark2"] and glm2.active == 1
    assert parallel_stop_ok[0], "expected both 1-node victims to stop in parallel"

    st = rt.status()
    assert st["nodes"]["spark1"]["held_gb"] == 120.0 and st["nodes"]["spark2"]["held_gb"] == 120.0, st["nodes"]
    rt.release(glm2)
    print("ok  2-node model waits for busy Spark, then evicts both Sparks in parallel")


def test_2node_eviction_skips_node_with_enough_free_room():
    """A 2-node model that only lacks room on spark1 must not evict an older idle model on spark2."""
    cfg = {
        "node_gb": {"spark1": 124, "spark2": 124},
        "node_hosts": {"spark1": None, "spark2": TEST_FOLLOWER_IP},
        "reserve_gb": 2, "idle_ttl_s": 1800,
        "models": [
            {"id": "SmallS2", "registry": "x", "nodes": ["spark2"], "mem_gb": 40},
            {"id": "BigS1", "registry": "x", "nodes": ["spark1"], "mem_gb": 90},
            {"id": "MediumTP2", "registry": "x", "nodes": ["spark1", "spark2"], "mem_gb": 60},
        ],
    }
    stopped = []
    rt = make_router(cfg, stop_fn=lambda b, _: stopped.append(b.id))
    small_s2, big_s1, med_tp2 = (rt.find(x) for x in ("SmallS2", "BigS1", "MediumTP2"))

    # Make SmallS2 older (lower last_used) so naive LRU would wrongly pick it first
    rt.acquire(small_s2, wait_s=10); rt.release(small_s2)
    small_s2.last_used -= 100
    rt.acquire(big_s1, wait_s=10); rt.release(big_s1)

    rt.acquire(med_tp2, wait_s=10); rt.release(med_tp2)
    assert stopped == ["BigS1"], f"SmallS2 should not be evicted (spark2 has 82 GB free >= 60): {stopped}"
    assert small_s2.state == "ready" and big_s1.state == "stopped" and med_tp2.state == "ready"
    print("ok  2-node eviction leaves unaffected node's idle model resident")


def test_failed_placement_search_does_not_mutate_status():
    """Waiting for memory must not corrupt a stopped model's reported placement."""
    cfg = {
        "node_gb": {"spark1": 124, "spark2": 124},
        "node_hosts": {"spark1": None, "spark2": TEST_FOLLOWER_IP},
        "reserve_gb": 2, "idle_ttl_s": 1800,
        "models": [
            {"id": "Hog", "registry": "x", "nodes": ["spark1"], "mem_gb": 100},
            {"id": "Flex", "registry": "x", "placements": [
                {"nodes": ["spark1", "spark2"], "mem_gb": 115},
                {"nodes": ["spark1"], "mem_gb": 106},
            ]},
        ],
    }
    rt = make_router(cfg)
    hog, flex = rt.find("Hog"), rt.find("Flex")
    rt.acquire(hog, wait_s=10)   # keep spark1 busy

    try:
        rt.acquire(flex, wait_s=0.3)
        raise AssertionError("should have timed out while Hog held spark1")
    except RuntimeError:
        pass
    assert flex.nodes == ["spark1", "spark2"] and flex.mem_gb == 115.0, (flex.nodes, flex.mem_gb)
    rt.release(hog)
    print("ok  failed placement search preserves model status fields")


def test_true_parallel_streaming_and_loading_across_sparks():
    """Concurrent SSE streams to Spark #1 and Spark #2 overlap truly in parallel, and loading one never blocks the other."""
    barrier = threading.Barrier(2, timeout=5)

    def make_mock_backend(tag):
        class MockH(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a): pass
            def do_GET(self):
                body = json.dumps({"object": "list", "data": [{"id": tag, "max_model_len": 524288}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                if n:
                    self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tag + '-1'}}]})}\n\n".encode())
                self.wfile.flush()
                # Both backends must reach this barrier simultaneously -> proves no global lock between Sparks
                barrier.wait()
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': tag + '-2'}}]})}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockH)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    b1_srv = make_mock_backend("spark1")
    b2_srv = make_mock_backend("spark2")

    s1_load_started = threading.Event()
    s1_load_release = threading.Event()

    cfg = {
        "node_gb": {"spark1": 124, "spark2": 124},
        "node_hosts": {"spark1": None, "spark2": TEST_FOLLOWER_IP},
        "reserve_gb": 2, "idle_ttl_s": 1800,
        "models": [
            {"id": "GLM-1N", "registry": "glm-5.3-flash", "nodes": ["spark1"], "mem_gb": 97,
             "host": "127.0.0.1", "port": b1_srv.server_address[1]},
            {"id": "Qwen-1N", "registry": "qwen4-35b-a3b", "nodes": ["spark2"], "mem_gb": 72,
             "host": "127.0.0.1", "port": b2_srv.server_address[1]},
        ],
    }

    def slow_s1_start(b):
        if b.id == "GLM-1N":
            s1_load_started.set()
            s1_load_release.wait(timeout=5)
        b.load_s = 0.05
        return True, "ok"

    rt = make_router(cfg, start_fn=slow_s1_start)
    rsrv = ThreadingHTTPServer(("127.0.0.1", 0), router.make_handler(rt))
    rsrv.daemon_threads = True
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    rport = rsrv.server_address[1]

    def post_stream(model):
        body = json.dumps({"model": model, "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{rport}/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        chunks = []
        with urllib.request.urlopen(req, timeout=15) as r:
            for line in r:
                t = line.decode().strip()
                if t.startswith("data: ") and t != "data: [DONE]":
                    chunks.append(json.loads(t[6:])["choices"][0]["delta"]["content"])
        return "".join(chunks)

    try:
        # Part A: Start loading GLM-1N on spark1 (held at gate); meanwhile Qwen-1N on spark2 must load immediately!
        t_glm_load = threading.Thread(target=lambda: (rt.acquire(rt.find("GLM-1N")), rt.release(rt.find("GLM-1N"))))
        t_glm_load.start()
        assert s1_load_started.wait(timeout=5), "spark1 did not start loading"

        t0 = time.monotonic()
        rt.acquire(rt.find("Qwen-1N"), wait_s=5)
        rt.release(rt.find("Qwen-1N"))
        assert time.monotonic() - t0 < 2.0, "spark2 load was blocked by spark1 loading!"
        assert rt.find("Qwen-1N").state == "ready" and rt.find("GLM-1N").state == "loading"

        s1_load_release.set()
        t_glm_load.join(timeout=5)
        assert rt.find("GLM-1N").state == "ready"

        # Part B: Stream both models concurrently; the barrier inside mock backends requires true overlap
        out = {}
        errs = []

        def run_one(m):
            try:
                out[m] = post_stream(m)
            except Exception as e:
                errs.append((m, e))

        t1 = threading.Thread(target=run_one, args=("GLM-1N",))
        t2 = threading.Thread(target=run_one, args=("Qwen-1N",))
        t1.start(); t2.start()
        t1.join(timeout=10); t2.join(timeout=10)
        assert not errs, errs
        assert out == {"GLM-1N": "spark1-1spark1-2", "Qwen-1N": "spark2-1spark2-2"}, out

        # Part C: HTTP /router/status check
        with urllib.request.urlopen(f"http://127.0.0.1:{rport}/router/status", timeout=5) as r:
            st = json.loads(r.read())
        assert st["nodes"]["spark1"]["held_gb"] == 97.0 and st["nodes"]["spark2"]["held_gb"] == 72.0, st
        print("ok  true parallel SSE streaming + non-blocking cross-Spark loading + HTTP /router/status")
    finally:
        rsrv.shutdown()
        b1_srv.shutdown()
        b2_srv.shutdown()


def test_slipstream_cmd_local_remote_tp2_and_alive():
    """Verify command generation and alive() for local spark1 TP1, remote spark2 TP1, and TP2."""
    cfg = load_example_cfg()
    rt = router.Router(cfg)
    glm1 = rt.find("GLM-5.3-Flash-2.5bpw")
    qwen = rt.find("Qwen4-35B-A3B")
    glm2 = rt.find("GLM-5.3-Flash")

    # Local 1-node on spark1
    start, stop, env = glm1._slipstream_cmd(["spark1"])
    assert start[0] == "bash" and "start" in start and "--weights" in start, start
    assert start[start.index("--weights") + 1] == os.path.expanduser("~/vmodels/glm53c_tp1_lean"), start
    assert start[start.index("--host") + 1] == "127.0.0.1", start
    assert stop[-1] == "stop-local", stop
    assert env["VE_EXL3"] == os.path.expanduser("~/vmodels/x3o_25bpw_tp1"), env["VE_EXL3"]
    assert env["VE_MAX_POS"] == "524288" and env["VE_PREFIX_POOL"] == "1", env

    # Remote 1-node on spark2
    start, stop, env = qwen._slipstream_cmd(["spark2"])
    assert start[:4] == ["ssh", "-o", "BatchMode=yes", TEST_FOLLOWER_IP], start
    assert "ctl.sh start" in start[4] and f"--host {TEST_FOLLOWER_IP}" in start[4], start[4]
    assert "~/vmodels/qwen4_35b" in start[4], start[4]   # unexpanded ~ for spark2's own filesystem
    assert stop[:4] == ["ssh", "-o", "BatchMode=yes", TEST_FOLLOWER_IP] and "ctl.sh stop-local" in stop[4], stop
    assert env == {}, env
    assert qwen.host == TEST_FOLLOWER_IP, qwen.host

    # 2-node TP2 across spark1 + spark2
    start, stop, env = glm2._slipstream_cmd(["spark1", "spark2"])
    assert start[0] == "bash" and "start-tp2" in start, start
    assert stop[-1] == "stop", stop

    # Remote slipstream alive() checks HTTP /v1/models instead of local PID file
    class OkH(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), OkH)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        qwen._set_placement(["spark2"], 72)
        qwen.host = "127.0.0.1"
        qwen.port = srv.server_address[1]
        assert qwen.alive() is True, "remote slipstream alive() should succeed via HTTP"
        srv.shutdown()
        srv.server_close()
        assert qwen.alive() is False, "remote slipstream alive() should fail once server stops"
    finally:
        try:
            srv.shutdown()
        except Exception:
            pass
    print("ok  _slipstream_cmd (local TP1 / remote spark2 TP1 / TP2) + remote alive()")


def test_explicit_node_selection_and_custom_node_hosts():
    """Clients can load any 1-node model onto any Spark via POST /router/load/<m>?node=<n> or custom node names."""
    cfg = {
        "node_gb": {"nodeA": 124, "nodeB": 124},
        "node_hosts": {"nodeA": None, "nodeB": "10.0.0.2"},
        "reserve_gb": 2,
        "idle_ttl_s": 1800,
        "models": [
            {"id": "GLM-1N", "registry": "glm-5.3-flash", "weights_tp1": "~/vmodels/glm53c_tp1",
             "placements": [{"nodes": ["nodeA"], "mem_gb": 97}, {"nodes": ["nodeB"], "mem_gb": 97}]},
            {"id": "Qwen-1N", "registry": "qwen4-35b-a3b",
             "placements": [{"nodes": ["nodeA"], "mem_gb": 72}, {"nodes": ["nodeB"], "mem_gb": 72}]},
            {"id": "Big-2N", "registry": "glm-5.3-flash", "nodes": ["nodeA", "nodeB"], "mem_gb": 120},
        ],
    }
    stopped = []
    rt = make_router(cfg, stop_fn=lambda b, _: stopped.append((b.id, list(b.nodes))))
    rsrv = ThreadingHTTPServer(("127.0.0.1", 0), router.make_handler(rt))
    rsrv.daemon_threads = True
    threading.Thread(target=rsrv.serve_forever, daemon=True).start()
    rport = rsrv.server_address[1]

    def post_json(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else b""
        req = urllib.request.Request(f"http://127.0.0.1:{rport}{path}", data,
                                     {"Content-Type": "application/json"} if payload is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        # 1. Load GLM-1N explicitly on nodeB (remote) and Qwen-1N on nodeA (local)
        code, info = post_json("/router/load/GLM-1N?node=nodeB")
        assert code == 200 and info["nodes"] == ["nodeB"] and rt.find("GLM-1N").host == "10.0.0.2", (code, info)
        code, info = post_json("/router/load/Qwen-1N", {"node": "nodeA"})
        assert code == 200 and info["nodes"] == ["nodeA"] and rt.find("Qwen-1N").host == "127.0.0.1", (code, info)
        assert stopped == [], stopped

        # 2. /router/status exposes placements for every model + custom node names
        with urllib.request.urlopen(f"http://127.0.0.1:{rport}/router/status", timeout=5) as r:
            st = json.loads(r.read())
        assert set(st["nodes"]) == {"nodeA", "nodeB"}, st["nodes"]
        assert st["nodes"]["nodeA"]["held_gb"] == 72.0 and st["nodes"]["nodeB"]["held_gb"] == 97.0, st["nodes"]
        by_id = {m["id"]: m for m in st["models"]}
        assert [p["nodes"] for p in by_id["GLM-1N"]["placements"]] == [["nodeA"], ["nodeB"]], by_id["GLM-1N"]

        # 3. Invalid node target for 2-node-only model returns 400
        code, err = post_json("/router/load/Big-2N?node=nodeA")
        assert code == 400 and "cannot run on nodeA" in err["error"]["message"], (code, err)

        # 4. Move Qwen-1N from nodeA -> nodeB: stops Qwen on nodeA, evicts GLM on nodeB, loads Qwen on nodeB
        code, info = post_json("/router/load/Qwen-1N?node=nodeB")
        assert code == 200 and info["nodes"] == ["nodeB"] and rt.find("Qwen-1N").host == "10.0.0.2", (code, info)
        assert rt.find("GLM-1N").state == "stopped"
        assert ("Qwen-1N", ["nodeA"]) in stopped and ("GLM-1N", ["nodeB"]) in stopped, stopped
        print("ok  explicit node selection (query/body, move, invalid 400) + custom node_hosts + status placements")
    finally:
        rsrv.shutdown()


def test_auth_cors_hide_missing_and_fast_missing_weights():
    """Verify optional API-key auth, CORS preflight/headers, hide_missing, and fast missing-weights error."""
    with tempfile.TemporaryDirectory() as td:
        present_dir = os.path.join(td, "present_model")
        os.makedirs(present_dir)
        missing_dir = os.path.join(td, "missing_model")
        cfg = {
            "node_gb": {"spark1": 124},
            "reserve_gb": 2,
            "idle_ttl_s": 1800,
            "api_key": "top-secret-key",
            "hide_missing": True,
            "models": [
                {"id": "Present", "registry": "qwen3.8-27b", "weights_tp1": present_dir, "nodes": ["spark1"], "mem_gb": 60},
                {"id": "Missing", "registry": "qwen3.8-27b", "weights_tp1": missing_dir, "nodes": ["spark1"], "mem_gb": 60},
            ],
        }
        rt = router.Router(cfg)
        router.mem_available_gb = lambda node, *_: 120.0
        # Fast pre-flight weights check fails immediately without spawning ctl.sh
        ok, msg = rt.find("Missing").start()
        assert not ok and "weights not found" in msg and "huggingface.co/Interactify" in msg, (ok, msg)

        rsrv = ThreadingHTTPServer(("127.0.0.1", 0), router.make_handler(rt))
        rsrv.daemon_threads = True
        threading.Thread(target=rsrv.serve_forever, daemon=True).start()
        rport = rsrv.server_address[1]

        def req(method, path, headers=None):
            import http.client
            c = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
            c.request(method, path, headers=headers or {})
            r = c.getresponse()
            return r.status, dict(r.getheaders()), r.read()

        try:
            # OPTIONS preflight allowed without auth and returns CORS headers
            st, hdrs, _ = req("OPTIONS", "/v1/chat/completions")
            assert st == 204 and hdrs.get("Access-Control-Allow-Origin") == "*", (st, hdrs)
            assert "Authorization" in hdrs.get("Access-Control-Allow-Headers", ""), hdrs

            # /health exempt from auth
            st, hdrs, _ = req("GET", "/health")
            assert st == 200 and hdrs.get("Access-Control-Allow-Origin") == "*", (st, hdrs)

            # Unauthenticated /v1/models rejected with 401; /v1/messages gets Anthropic error shape
            st, _, _ = req("GET", "/v1/models")
            assert st == 401, st
            st, _, body = req("POST", "/v1/messages")
            assert st == 401 and json.loads(body).get("type") == "error", (st, body)

            # Bearer and x-api-key both accepted; hide_missing hides Missing from /v1/models
            st, hdrs, body = req("GET", "/v1/models", {"Authorization": "Bearer top-secret-key"})
            assert st == 200 and hdrs.get("Access-Control-Allow-Origin") == "*", (st, hdrs)
            ids = [m["id"] for m in json.loads(body)["data"]]
            assert ids == ["Present"], ids

            st, _, body = req("GET", "/router/status", {"x-api-key": "top-secret-key"})
            assert st == 200, st
            by_id = {m["id"]: m for m in json.loads(body)["models"]}
            assert by_id["Present"]["installed"] is True and by_id["Missing"]["installed"] is False, by_id
            print("ok  API key auth (Bearer + x-api-key + /health exempt) + CORS + hide_missing + fast missing-weights")
        finally:
            rsrv.shutdown()


def main():
    test_shipped_router_configs_and_cluster_env()
    test_two_1node_models_coexist_and_status()
    test_per_node_eviction_never_touches_other_spark()
    test_2node_eviction_clears_both_sparks_and_waits_if_busy()
    test_2node_eviction_skips_node_with_enough_free_room()
    test_failed_placement_search_does_not_mutate_status()
    test_true_parallel_streaming_and_loading_across_sparks()
    test_slipstream_cmd_local_remote_tp2_and_alive()
    test_explicit_node_selection_and_custom_node_hosts()
    test_auth_cors_hide_missing_and_fast_missing_weights()
    print("all dual-spark router tests pass")


if __name__ == "__main__":
    main()
