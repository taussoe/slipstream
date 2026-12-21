"""A request for a model that can never fit is refused at once (no models are started): python3 test_router_place.py

2026-11-14: the router ran with spark2's node_gb lowered to 30 (spark2 kept free for another project). DeepSeek-V4.1-Flash
holds 120 GB on each of spark1 and spark2, so none of its placements could fit even with every other model stopped. Even so,
acquire() waited its full 1800 s, and a stream got only ': loading' comments. Agent clients read that silence as a stalled model,
twice, and the run ended with "did not start answering". A placement that is larger than a node's capacity is not
waiting for memory: it is a configuration that cannot be served, and the request is told so.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router

CFG = {"node_gb": {"spark1": 124, "spark2": 30}, "reserve_gb": 2, "idle_ttl_s": 1800, "models": [
    {"id": "Big", "backend": "slipstream", "registry": "x", "nodes": ["spark1", "spark2"], "mem_gb": 120},
    {"id": "Flex", "backend": "slipstream", "registry": "x", "placements": [
        {"nodes": ["spark1", "spark2"], "mem_gb": 115}, {"nodes": ["spark1"], "mem_gb": 106}]},
    {"id": "Small", "backend": "slipstream", "registry": "x", "nodes": ["spark2"], "mem_gb": 20},
]}


STARTED = []


def fake_load(rt):
    def load(b, victims):   # what _load ends with on success, without starting anything
        STARTED.append(b.id)
        with rt.cv:
            b.state = "ready"
            rt.cv.notify_all()
    return load


def main():
    rt = router.Router(CFG)
    rt._load = fake_load(rt)
    big, flex, small = (rt.find(n) for n in ("Big", "Flex", "Small"))

    # 1. never fits: refused at once, and the message names the node and both numbers
    t0 = time.time()
    try:
        rt.acquire(big, wait_s=30)
        raise AssertionError("acquire returned for a model that cannot fit")
    except RuntimeError as e:
        msg = str(e)
    took = time.time() - t0
    assert took < 1, f"took {took:.1f} s: it waited instead of refusing"
    assert "spark2" in msg and "120" in msg and "28" in msg, msg
    assert big.waiting == 0 and big.state == "stopped", (big.waiting, big.state)
    print("ok  never fits -> refused in %.2f s: %s" % (took, msg))

    # 2. one placement fits in principle (spark1 alone): this is a wait for memory, not a refusal. Small on spark2 and a
    #    busy model holding spark1 make it wait until its deadline.
    hog = router.Backend({"id": "Hog", "registry": "x", "nodes": ["spark1"], "mem_gb": 100}, 19999, CFG)
    hog.state, hog.active = "ready", 1
    rt.backends.append(hog)
    t0 = time.time()
    try:
        rt.acquire(flex, wait_s=1)
        raise AssertionError("acquire returned while a busy model held the memory")
    except RuntimeError as e:
        msg = str(e)
    took = time.time() - t0
    assert took >= 1, f"refused after {took:.2f} s: a model that can fit must wait for memory"
    assert "no memory became free" in msg, msg
    print("ok  fits once memory is free -> waited %.1f s: %s" % (took, msg))

    # 3. a model that fits its node is not refused by the check (it is started: here the fake _load)
    rt.acquire(small, wait_s=10)
    assert STARTED == ["Small"] and small.active == 1, (STARTED, small.active)
    assert "Big" not in STARTED
    print("ok  fits -> started")
    print("all ok")


if __name__ == "__main__":
    main()
