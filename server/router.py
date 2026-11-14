#!/usr/bin/env python3
"""slipstream router: one OpenAI-compatible endpoint for every model on the Sparks.

A request names its model; the router starts that model's server on first use (slipstream through ctl.sh, or any other
backend through its own start / stop commands), proxies the request (streams pass through unchanged), and stops a
model once it has been idle for its idle_ttl. When a model needs memory that running models hold, idle ones are
stopped first (lowest priority, then least recently used); busy ones are waited for. Several models run at the same
time when their memory fits.

Memory is never admitted on a live reading alone (a global OOM hard-freezes a Spark): every model declares what it
holds per node (mem_gb), the router keeps a ledger of running models against each node's capacity minus a reserve,
and before a start it also checks MemAvailable on every node it needs.

    python router.py [--config router.json]        (runs on the leader Spark; standard library only)

Routes: /v1/chat/completions, /v1/completions, /v1/images/*, /v1/videos* (to the model's backend), /v1/models (every
configured model with its state), /health, /router/status, POST /router/load/<model>, POST /router/unload/<model>.
"""
import argparse
import http.client
import json
import os
import re
import secrets
import select
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slipstream as vg  # noqa: E402  (registry, saved choices, engine settings)
import anthropic_api  # noqa: E402  (POST /v1/messages)

NODES = {"chip": None, "chap": vg.FOLLOWER}   # name -> ssh host (None: this machine)


def log(*a):
    print(time.strftime("%H:%M:%S"), "[router]", *a, file=sys.stderr, flush=True)


def mem_available_gb(node):
    """MemAvailable of a node in GB (None: unreachable)."""
    host = NODES[node]
    try:
        if host is None:
            txt = open("/proc/meminfo").read()
        else:
            txt = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, "cat /proc/meminfo"],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10).stdout
        kb = int(re.search(r"MemAvailable:\s+(\d+)", txt).group(1))
        return kb / 1e6
    except Exception:
        return None


class Backend:
    """One model: its configuration, state and the commands that start / stop it."""

    def __init__(self, cfg, port, defaults):
        self.id = cfg["id"]
        self.cfg = cfg
        self.aliases = {a.lower() for a in [self.id] + cfg.get("aliases", [])}
        self.kind = cfg.get("kind", "llm")
        # placements in order of preference: [{"nodes": [...], "mem_gb": per node}] (e.g. a model on both Sparks, or on
        # one when the other is busy with a video model); nodes / mem_gb: the current (last chosen) one
        self.placements = [(list(p["nodes"]), float(p["mem_gb"])) for p in cfg.get("placements", [])] or \
            [(cfg.get("nodes", ["chip"]), float(cfg["mem_gb"]))]
        # engine settings of one placement (e.g. fewer slots on one Spark), over the model's own
        self.placement_env = {tuple(p["nodes"]): p.get("env", {}) for p in cfg.get("placements", [])}
        self.ctx_seen = {}   # placement nodes -> the context window its slipstream server reported (max_model_len)
        self.nodes, self.mem_gb = self.placements[0]
        self.port = cfg.get("port", port)
        self.host = cfg.get("host", "127.0.0.1")   # a backend on the other Spark: its address on the direct link
        self.idle_ttl = cfg.get("idle_ttl_s", defaults["idle_ttl_s"])
        self.priority = cfg.get("priority", 0)
        self.keep_loaded = cfg.get("keep_loaded", False)
        self.load_timeout = cfg.get("load_timeout_s", 900)
        self.inst = re.sub(r"[^A-Za-z0-9]+", "-", self.id).strip("-").lower()
        self.state = "stopped"          # stopped | loading | ready | stopping | failed
        self.error = ""
        self.active = 0                 # requests in flight
        self.waiting = 0                # requests waiting in acquire() for this model (it is started for them)
        self.last_used = 0.0
        self.loaded_at = 0.0
        self.load_s = None

    # ---- commands ----
    def _conf(self, m):
        """The engine choices: an entry's own "profile" (router.json: one model under several names, e.g. a fast
        variant) wins; else the saved choices (slipstream.py's questions), else the balanced profile."""
        if "profile" in self.cfg:
            return vg.default_conf(m, vg.PROFILES.get(self.cfg["profile"], self.cfg["profile"]))
        return vg.load_conf(self.cfg["registry"]) or vg.default_conf(m, "balanced")

    def _slipstream_cmd(self):
        reg = vg.registry()
        m = reg[self.cfg["registry"]]
        conf = self._conf(m)
        if "choices" in self.cfg:   # router overrides (e.g. the drafter)
            conf["choices"].update(self.cfg["choices"])
        env = vg.engine_env(m, conf)
        env.update({k: str(v) for k, v in self.cfg.get("env", {}).items()})
        env.update({k: str(v) for k, v in self.placement_env.get(tuple(self.nodes), {}).items()})
        env["VE_INSTANCE"] = self.inst
        tp2 = len(self.nodes) == 2
        w = os.path.expanduser(m["weights_tp2"] if tp2 else m["weights_tp1"])
        args = ["--snapshot", vg.expand(m["snapshot"]), "--model-name", self.id, "--arena-gb", env.get("VE_ARENA_GB", str(m["arena_gb"])),
                "--port", str(self.port), "--host", "127.0.0.1"]
        ctl = os.path.join(HERE, "ctl.sh")
        start = ["bash", ctl] + (["start-tp2", w] if tp2 else ["start", "--weights", w]) + args
        stop = ["bash", ctl, "stop"]
        return start, stop, env

    def start(self):
        t0 = time.time()
        if self.cfg.get("backend", "slipstream") == "slipstream":
            start, _, env = self._slipstream_cmd()
            r = subprocess.run(start, env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=self.load_timeout)
            ok = r.returncode == 0
            out = (r.stdout + r.stderr).strip().splitlines()[-5:]
            if ok:
                self._read_context()
        else:   # any other backend: its own start command, then its health URL
            r = subprocess.run(self.cfg["start"], shell=True, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=self.load_timeout)
            ok = r.returncode == 0 and self._wait_health(t0)
            out = (r.stdout + r.stderr).strip().splitlines()[-5:]
        self.load_s = time.time() - t0
        return ok, "\n".join(out)

    def _wait_health(self, t0):
        url = self.cfg.get("health", "/health")
        while time.time() - t0 < self.load_timeout:
            try:
                c = http.client.HTTPConnection(self.host, self.port, timeout=3)
                c.request("GET", url)
                if c.getresponse().status < 500:
                    return True
            except OSError:
                pass
            time.sleep(1)
        return False

    def stop(self):
        if self.cfg.get("backend", "slipstream") == "slipstream":
            _, stop, env = self._slipstream_cmd()
            subprocess.run(stop, env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        else:
            subprocess.run(self.cfg["stop"], shell=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)

    def alive(self):
        """The running server is still there (slipstream: the leader's pid; others: their health URL answers)."""
        if self.cfg.get("backend", "slipstream") == "slipstream":
            try:
                with open(f"/tmp/vserve-{self.inst}.pid") as f:
                    os.kill(int(f.read().strip()), 0)
                return True
            except (OSError, ValueError):
                return False
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=5)
            c.request("GET", self.cfg.get("health", "/health"))
            return c.getresponse().status < 500
        except OSError:
            return False

    def busy(self):
        """Requests in flight, or (video) jobs the backend still queues / renders after their POST returned."""
        if self.active:
            return True
        if self.kind != "video" or self.state != "ready":
            return False
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=5)
            c.request("GET", "/v1/videos")
            jobs = json.loads(c.getresponse().read()).get("data", [])
            if any(j.get("status") in ("queued", "in_progress") for j in jobs):
                self.last_used = time.time()
                return True
        except (OSError, ValueError):
            pass
        return False

    def _read_context(self):
        """Remember the window the started slipstream server reports (the engine sizes it to the memory of its placement)."""
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=5)
            c.request("GET", "/v1/models")
            n = int(json.loads(c.getresponse().read())["data"][0]["max_model_len"])
            if n > 0:
                self.ctx_seen[tuple(self.nodes)] = n
                log(f"{self.id}: context window {n} tokens on {'+'.join(self.nodes)}")
        except (OSError, ValueError, KeyError, IndexError):
            pass

    def context(self):
        """The context window of the model: slipstream: what its server reported on the current (last chosen) placement,
        before the first start the saved / default choices; others: their configured context, or None."""
        if self.cfg.get("backend", "slipstream") != "slipstream":
            return self.cfg.get("context")
        if tuple(self.nodes) in self.ctx_seen:
            return self.ctx_seen[tuple(self.nodes)]
        try:
            m = vg.registry()[self.cfg["registry"]]
            conf = self._conf(m)
            return int(conf["context"])
        except (KeyError, OSError, ValueError):
            return None

    def info(self):
        return {"id": self.id, "kind": self.kind, "state": self.state, "nodes": self.nodes, "mem_gb": self.mem_gb,
                "active": self.active, "idle_s": round(time.time() - self.last_used) if self.last_used else None,
                "idle_ttl_s": self.idle_ttl, "load_s": round(self.load_s, 1) if self.load_s else None,
                "error": self.error or None}


class Router:
    def __init__(self, cfg):
        self.cfg = cfg
        self.node_gb = cfg.get("node_gb", {"chip": 119, "chap": 119})   # usable per node (of ~121 GB)
        self.reserve_gb = cfg.get("reserve_gb", 4)
        self.backends = []
        port = cfg.get("base_port", 18080)
        for i, b in enumerate(cfg["models"]):
            self.backends.append(Backend(b, port + i, cfg))
        self.cv = threading.Condition()
        threading.Thread(target=self._reaper, daemon=True).start()

    def find(self, name):
        name = (name or "").lower()
        for b in self.backends:
            if name in b.aliases:
                return b
        return None

    # ---- memory ----
    def _held(self, node, excluding=None):
        return sum(b.mem_gb for b in self.backends
                   if b is not excluding and node in b.nodes and b.state in ("loading", "ready", "stopping"))

    def _fits(self, b):
        return all(self._held(n, b) + b.mem_gb <= self.node_gb[n] - self.reserve_gb for n in b.nodes)

    def _victims(self, b):
        """Idle models to stop so that b fits (None: not possible without stopping a busy one)."""
        held = {n: self._held(n, b) for n in b.nodes}
        need = {n: held[n] + b.mem_gb - (self.node_gb[n] - self.reserve_gb) for n in b.nodes}
        out = []
        cands = sorted((o for o in self.backends if o is not b and o.state == "ready" and set(o.nodes) & set(b.nodes)),
                       key=lambda o: (o.priority, o.last_used))
        for o in cands:
            if all(v <= 0 for v in need.values()):
                break
            if o.busy() or o.waiting:   # waiting: just started for a request that has not taken it yet
                continue
            out.append(o)
            for n in o.nodes:
                if n in need:
                    need[n] -= o.mem_gb
        return out if all(v <= 0 for v in need.values()) else None

    def _never_fits(self, b):
        """Why no placement of b can fit even with every other model stopped ("": one can). Such a request is not
        waiting for memory: a node's capacity is below what b holds there (2026-11-14: chap's node_gb lowered to 30
        while DeepSeek holds 120 on it), and waiting the full wait_s only made a client read the silence as a stall."""
        why = []
        for nodes, mem in b.placements:
            short = [n for n in nodes if mem > self.node_gb.get(n, 0) - self.reserve_gb]
            if not short:
                return ""
            why += [f"{mem:g} GB on {n}, which has {self.node_gb.get(n, 0) - self.reserve_gb:g} GB" for n in short]
        return f"{b.id} cannot start here: it needs " + "; or ".join(why) + " (node_gb less reserve_gb)"

    # ---- lifecycle ----
    def acquire(self, b, wait_s=1800):
        """Blocks until b is ready, starting it (and stopping idle models) when needed; counts one active request."""
        deadline = time.time() + wait_s
        with self.cv:
            b.waiting += 1
            try:
                self._acquire(b, deadline, wait_s)
            finally:
                b.waiting -= 1

    def _acquire(self, b, deadline, wait_s):   # holding self.cv
        while True:
            if b.state == "ready":
                b.active += 1
                b.last_used = time.time()
                return
            if b.state == "failed" and time.time() - b.loaded_at < 30:
                raise RuntimeError(f"{b.id} failed to start: {b.error}")
            if b.state in ("stopped", "failed"):
                never = self._never_fits(b)
                if never:
                    log(never)
                    raise RuntimeError(never)
                # a placement that fits as things are (in order of preference), else one that fits once idle
                # models are stopped; never next to a model that is loading / stopping on the same nodes
                def settling():
                    return any(o.state in ("loading", "stopping") and set(o.nodes) & set(b.nodes) for o in self.backends if o is not b)
                victims = None
                for b.nodes, b.mem_gb in b.placements:
                    if self._fits(b) and not settling():
                        victims = []
                        break
                if victims is None:
                    for b.nodes, b.mem_gb in b.placements:
                        v = self._victims(b)
                        if v is not None and not settling():
                            victims = v
                            break
                if victims is not None:
                    for o in victims:
                        o.state = "stopping"
                    b.state = "loading"
                    b.error = ""
                    threading.Thread(target=self._load, args=(b, victims), daemon=True).start()
            if time.time() > deadline:
                raise RuntimeError(f"{b.id}: no memory became free within {wait_s} s (other models busy)")
            self.cv.wait(timeout=5)

    def release(self, b):
        with self.cv:
            b.active -= 1
            b.last_used = time.time()
            self.cv.notify_all()

    def _load(self, b, victims):
        for o in victims:
            log(f"stopping {o.id} (idle {time.time() - o.last_used:.0f} s) to make room for {b.id}")
            o.stop()
            with self.cv:
                o.state = "stopped"
                self.cv.notify_all()
        # the memory must really be back before a start (the follower may still be exiting)
        t0 = time.time()
        while True:
            avail = {n: mem_available_gb(n) for n in b.nodes}
            short = {n: a for n, a in avail.items() if a is None or a < b.mem_gb + self.reserve_gb}
            if not short:
                break
            if time.time() - t0 > 90:
                with self.cv:
                    b.state, b.error, b.loaded_at = "failed", f"not enough free memory: {short} GB available, {b.mem_gb} needed", time.time()
                    self.cv.notify_all()
                log(f"{b.id}: {b.error}")
                return
            time.sleep(2)
        log(f"starting {b.id} on {'+'.join(b.nodes)} (port {b.port})")
        try:
            ok, out = b.start()
        except Exception as e:   # timeout etc.
            ok, out = False, str(e)
        with self.cv:
            b.loaded_at = time.time()
            if ok:
                b.state = "ready"
                b.last_used = time.time()
                log(f"{b.id} ready in {b.load_s:.1f} s")
            else:
                b.state, b.error = "failed", out[-500:]
                log(f"{b.id} failed to start: {out}")
            self.cv.notify_all()
        if not ok:
            b.stop()   # leave nothing half-started behind

    def unload(self, b):
        if b.busy():
            return False
        with self.cv:
            if b.state != "ready" or b.active:
                return False
            b.state = "stopping"
        log(f"stopping {b.id}")
        b.stop()
        with self.cv:
            b.state = "stopped"
            self.cv.notify_all()
        return True

    def dead(self, b):
        """A ready backend's server went away (crash): clean up (the follower too) and mark it stopped, so the next
        request starts it again instead of failing with connection refused."""
        with self.cv:
            if b.state != "ready":
                return
            b.state = "stopping"
        log(f"{b.id} is not running any more: cleaning up; the next request starts it again")
        if b.cfg.get("backend", "slipstream") == "slipstream":   # why it went (ctl.sh keeps the log as <log>.1 on restart)
            try:
                with open(f"/tmp/vserve-{b.inst}.log", errors="replace") as f:
                    for line in f.readlines()[-5:]:
                        log(f"{b.id}   {line.rstrip()}")
            except OSError:
                pass
        b.stop()
        with self.cv:
            b.state, b.error = "stopped", "the server exited unexpectedly"
            self.cv.notify_all()

    def _reaper(self):
        while True:
            time.sleep(15)
            now = time.time()
            for b in self.backends:
                if b.state == "ready" and not b.alive():
                    self.dead(b)
                    continue
                if b.state == "ready" and not b.keep_loaded and b.idle_ttl and now - b.last_used > b.idle_ttl and not b.busy():
                    log(f"{b.id} idle for {now - b.last_used:.0f} s")
                    self.unload(b)

    def shutdown(self):
        for b in self.backends:
            if b.state in ("ready", "loading"):
                b.stop()

    def side_by_side(self, a, v):
        """Some placement of a and some placement of v fit together (disjoint nodes or enough memory on shared ones)."""
        for an, am in a.placements:
            for vn, vm in v.placements:
                if all((am if n in an else 0) + (vm if n in vn else 0) <= self.node_gb[n] - self.reserve_gb
                       for n in set(an) | set(vn)):
                    return True
        return False

    def concurrent_with(self, a, kind):
        """a (an llm) can run while every model of `kind` is resident (None: no model of that kind)."""
        others = [v for v in self.backends if v.kind == kind]
        return all(self.side_by_side(a, v) for v in others) if others else None

    def concurrent_kinds(self):
        """True when some llm and some video model fit side by side."""
        return any(self.side_by_side(a, v) for a in self.backends for v in self.backends if a.kind == "llm" and v.kind == "video")

    def status(self):
        return {"models": [b.info() for b in self.backends],
                "nodes": {n: {"held_gb": self._held(n), "capacity_gb": self.node_gb[n] - self.reserve_gb,
                              "mem_available_gb": round(mem_available_gb(n) or -1, 1)} for n in self.node_gb}}


HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection", "content-length"}


def make_handler(rt):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def hang_up_when_gone(self, socks):
            """Watch the client while a backend works: when it closes its connection (Stop, a reasoning cap, a timeout),
            shut the backend sockets in `socks` (taken right after the request: http.client drops conn.sock once a
            streamed response starts) so the backend sees it too and stops generating. A stream only
            notices a gone client on its next write, and a backend holding a tool call back writes nothing for a while.
            Returns the Event that ends the watch."""
            done = threading.Event()

            def watch():
                while not done.wait(0.1):
                    try:
                        r, _, _ = select.select([self.connection], [], [], 0)
                        if not r or self.connection.recv(1, socket.MSG_PEEK):
                            continue
                    except (OSError, ValueError):   # ValueError: the connection already closed (fd -1)
                        pass
                    for sk in list(socks):
                        try:
                            sk.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    return
            threading.Thread(target=watch, daemon=True).start()
            return done

        def client_gone(self):
            """The client has closed its connection (e.g. it gave up while its model was being started)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, code, msg, typ="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": typ}})

        def do_GET(self):
            p = self.path.split("?")[0].rstrip("/")
            if p in ("/v1/models", "/models"):
                data = []
                for b in rt.backends:
                    e = {"id": b.id, "object": "model", "owned_by": "slipstream", "kind": b.kind, "status": b.state}
                    ins = b.cfg.get("input_modalities") or ["text"]
                    outs = b.cfg.get("output_modalities") or (["text"] if b.kind == "llm" else [b.kind])
                    # the two common conventions: OpenRouter's architecture and Ollama's capabilities
                    e["architecture"] = {"input_modalities": ins, "output_modalities": outs,
                                         "modality": "+".join(ins) + "->" + "+".join(outs)}
                    if b.kind == "llm":
                        e["capabilities"] = ["completion", "tools", "thinking"] + [x for x in ("vision", "video") if
                                                                                    {"vision": "image", "video": "video"}[x] in ins]
                        e["vision"] = "image" in ins
                    else:
                        e["capabilities"] = [f"{b.kind}_generation"] + (["image_input"] if "image" in ins else [])
                    ctx = b.context() if b.kind == "llm" else None
                    if ctx:   # the window the server is started with (max_model_len; clients size their prompts by it)
                        e["max_model_len"] = ctx
                    if b.kind == "llm":   # can it answer while a video / image model is resident (else it waits)
                        for kind in ("video", "image"):
                            c = rt.concurrent_with(b, kind)
                            if c is not None:
                                e[f"concurrent_with_{kind}"] = c
                    data.append(e)
                # concurrent_kinds: some chat (llm) model and some video model can be resident at the same time
                return self._json(200, {"object": "list", "data": data, "concurrent_kinds": rt.concurrent_kinds()})
            if p in ("/health", "/v1/health"):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if p == "/router/status":
                return self._json(200, rt.status())
            if p.startswith("/v1/images/files/"):   # images of response_format=url requests: the running image backend
                b = next((b for b in rt.backends if b.kind == "image" and b.state == "ready"), None)
                if not b:
                    return self._err(404, "no image model is running")
                b.last_used = time.time()
                return self._proxy(b, b"", pre_acquired=False)
            if p == "/v1/videos" and not any(b.kind == "video" and b.state == "ready" for b in rt.backends):
                return self._json(200, {"object": "list", "data": []})
            m = re.match(r"^/v1/videos(/[^/]+)?", p)   # video job list / status / content: the (single) running video backend
            if m:
                b = next((b for b in rt.backends if b.kind == "video" and b.state == "ready"), None)
                if not b:
                    return self._err(404, "no video model is running")
                b.last_used = time.time()
                return self._proxy(b, b"", pre_acquired=False)
            self._err(404, "not found")

        def do_DELETE(self):
            b = next((b for b in rt.backends if b.kind == "video" and b.state == "ready"), None)
            if b and self.path.startswith("/v1/videos/"):
                return self._proxy(b, b"", pre_acquired=False)
            self._err(404, "not found")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            p = self.path.split("?")[0].rstrip("/")
            m = re.match(r"^/router/(load|unload)/(.+)$", p)
            if m:
                b = rt.find(m.group(2))
                if not b:
                    return self._err(404, f"unknown model {m.group(2)}")
                if m.group(1) == "unload":
                    return self._json(200, {"stopped": rt.unload(b), "state": b.state})
                try:
                    rt.acquire(b)
                    rt.release(b)
                except RuntimeError as e:
                    return self._err(503, str(e), "model_unavailable")
                return self._json(200, b.info())
            if not p.startswith("/v1/"):
                return self._err(404, "not found")
            if p in ("/v1/messages", "/v1/messages/count_tokens"):
                return self._anthropic(p, body)
            if p.startswith("/v1/videos/"):   # job actions (cancel): the running video backend
                b = next((b for b in rt.backends if b.kind == "video" and b.state == "ready"), None)
                if not b:
                    return self._err(404, "no video model is running")
                return self._proxy(b, body, pre_acquired=False)
            if self.headers.get("Content-Type", "").startswith("multipart/form-data"):
                # a file upload (image-to-video): the model from its form field, the body passed on unchanged
                import email.parser
                import email.policy
                msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                    b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
                model = next((part.get_payload(decode=True).decode("utf-8", "replace").strip() for part in msg.iter_parts()
                              if part.get_param("name", header="content-disposition") == "model"), None)
                kind = "image" if p.startswith("/v1/images") else "video"
                b = rt.find(model) or next((x for x in rt.backends if x.kind == kind), None)
                if b is None:
                    return self._err(404, f"unknown model '{model}'", "model_not_found")
                return self._proxy(b, body)
            try:
                req = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return self._err(400, "bad json")
            b = rt.find(req.get("model"))
            if b is None:
                running = [x for x in rt.backends if x.state == "ready"]
                if not req.get("model") and len(running) == 1:
                    b = running[0]
                else:
                    return self._err(404, f"unknown model '{req.get('model')}'. Models: " + ", ".join(x.id for x in rt.backends),
                                     "model_not_found")
            if req.get("model") != b.id:   # an alias (or none): the backend gets the model's own name
                req["model"] = b.id
                body = json.dumps(req).encode()
            n = int(req.get("n") or 1)
            if b.kind == "llm" and n > 1 and p in ("/v1/chat/completions", "/v1/completions"):
                return self._fan_out(b, req, n)
            self._proxy(b, body, stream=bool(req.get("stream")))

        def _fan_out(self, b, req, n):
            """n > 1 completions: n requests with n = 1 and seeds seed, seed + 1, ... (no seed: a random start) run side
            by side on the model (it batches them); their choices are merged (index i), streams interleaved chunk by
            chunk, usage summed."""
            if n > 8:
                return self._err(400, "n must be 1-8")
            stream = bool(req.get("stream"))
            usage_wanted = bool((req.get("stream_options") or {}).get("include_usage"))
            seed = int(req["seed"]) if req.get("seed") is not None else secrets.randbits(62)   # absent: random (as OpenAI)
            try:
                rt.acquire(b)
            except RuntimeError as e:
                return self._err(503, str(e), "model_unavailable")
            lock = threading.Lock()
            results = [None] * n
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

            socks = []
            watch = self.hang_up_when_gone(socks)

            def one(i):
                r1 = dict(req, n=1, seed=seed + i)
                if stream:
                    r1["stream_options"] = {"include_usage": True}
                data = json.dumps(r1).encode()
                try:
                    c = http.client.HTTPConnection(b.host, b.port, timeout=None)
                    c.request("POST", self.path, body=data, headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
                    socks.append(c.sock)
                    r = c.getresponse()
                    if not stream:
                        results[i] = (r.status, json.loads(r.read() or b"{}"))
                        return
                    while True:
                        line = r.readline()
                        if not line:
                            break
                        t = line.decode("utf-8", "replace").strip()
                        if not t.startswith("data:") or t[5:].strip() == "[DONE]":
                            continue
                        j = json.loads(t[5:])
                        with lock:
                            if j.get("usage"):
                                for k in usage:
                                    usage[k] += int(j["usage"].get(k, 0))
                            if j.get("choices"):
                                for ch in j["choices"]:
                                    ch["index"] = i
                                j.pop("usage", None)
                                self.wfile.write(f"data: {json.dumps(j)}\n\n".encode())
                                self.wfile.flush()
                except (OSError, ValueError) as e:
                    results[i] = (502, {"error": {"message": str(e), "type": "backend_error"}})
            th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
            try:
                [t.start() for t in th]
                [t.join() for t in th]
            finally:
                watch.set()
                rt.release(b)
            if stream:
                try:
                    if usage_wanted:
                        usage["prompt_tokens"] //= n   # one prompt
                        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
                        self.wfile.write(f"data: {json.dumps({'object': 'chat.completion.chunk', 'model': b.id, 'choices': [], 'usage': usage})}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass
                return
            bad = next((r for r in results if r is None or r[0] != 200), None)
            if bad:
                return self._json(bad[0] if bad else 502, bad[1] if bad else {"error": {"message": "no result"}})
            choices = [list(r.get("choices", [])) for _, r in results]
            out = dict(results[0][1])
            out["choices"] = []
            for i, (_, r) in enumerate(results):
                for ch in choices[i]:
                    ch["index"] = i
                    out["choices"].append(ch)
                for k in usage:
                    usage[k] += int((r.get("usage") or {}).get(k, 0))
            usage["prompt_tokens"] = int((results[0][1].get("usage") or {}).get("prompt_tokens", 0))   # one prompt
            usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
            out["usage"] = usage
            out.pop("slipstream", None)
            self._json(200, out)

        def _anthropic(self, p, body):
            """Anthropic Messages API over the chat model's OpenAI endpoint (anthropic_api.py)."""
            def err(code, msg, typ="invalid_request_error"):
                self._json(code, {"type": "error", "error": {"type": typ, "message": msg}})
            try:
                req = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return err(400, "bad json")
            b = rt.find(req.get("model"))
            if b is None or b.kind != "llm":   # e.g. a client's claude-* name: the configured default chat model
                b = rt.find(rt.cfg.get("anthropic_default_model")) or next((x for x in rt.backends if x.kind == "llm"), None)
            if b is None:
                return err(404, "no chat model configured", "not_found_error")
            if p.endswith("/count_tokens"):   # an estimate (~3.5 characters per token of the request's text)
                n = len(json.dumps([req.get("system"), req.get("messages"), req.get("tools")], ensure_ascii=False))
                return self._json(200, {"input_tokens": int(n / 3.5)})
            oreq = anthropic_api.to_openai(req, b.id)
            stream = oreq["stream"]
            conv = anthropic_api.StreamConverter(b.id) if stream else None
            if stream:   # headers and message_start now, pings while the model starts
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(conv.feed(""))
                self.wfile.flush()
            done = threading.Event()
            if stream and b.state != "ready":
                def ping():
                    while not done.wait(5):
                        try:
                            self.wfile.write(anthropic_api.sse("ping", {"type": "ping"}))
                            self.wfile.flush()
                        except OSError:
                            return
                threading.Thread(target=ping, daemon=True).start()
            try:
                rt.acquire(b)
            except RuntimeError as e:
                done.set()
                if stream:
                    self.wfile.write(anthropic_api.sse("error", {"type": "error", "error": {"type": "overloaded_error", "message": str(e)}}))
                    return
                return err(503, str(e), "overloaded_error")
            done.set()
            watch = None
            try:
                c = http.client.HTTPConnection(b.host, b.port, timeout=None)
                data = json.dumps(oreq).encode()
                c.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
                watch = self.hang_up_when_gone([c.sock])
                r = c.getresponse()
                if r.status != 200:
                    msg = r.read().decode(errors="replace")
                    if stream:
                        self.wfile.write(anthropic_api.sse("error", {"type": "error", "error": {"type": "api_error", "message": msg}}))
                        return
                    return err(r.status, msg, "api_error")
                if not stream:
                    return self._json(200, anthropic_api.from_openai(json.loads(r.read()), b.id))
                while True:
                    line = r.readline()
                    if not line:
                        break
                    out = conv.feed(line.decode("utf-8", "replace"))
                    if out:
                        self.wfile.write(out)
                        self.wfile.flush()
                self.wfile.write(conv.close())
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OSError as e:
                if stream:
                    try:
                        self.wfile.write(anthropic_api.sse("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}}))
                    except OSError:
                        pass
                else:
                    err(502, f"{b.id}: {e}", "api_error")
            finally:
                if watch:
                    watch.set()
                rt.release(b)

        def _proxy(self, b, body, stream=False, pre_acquired=True, retry=True):
            sent_headers = False
            if pre_acquired:
                if b.state != "ready" and stream:
                    # a stream waiting for a model start: headers now and SSE comments while loading (clients keep the
                    # connection; the backend's own stream follows)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sent_headers = True
                    done = threading.Event()

                    def keepalive():
                        while not done.wait(5):
                            try:
                                self.wfile.write(f": loading {b.id}\n\n".encode())
                                self.wfile.flush()
                            except OSError:
                                return
                    threading.Thread(target=keepalive, daemon=True).start()
                    try:
                        rt.acquire(b)
                    except RuntimeError as e:
                        done.set()
                        self.wfile.write(f"data: {json.dumps({'error': {'message': str(e), 'type': 'model_unavailable'}})}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.close_connection = True
                        return
                    done.set()
                else:
                    try:
                        rt.acquire(b)
                    except RuntimeError as e:
                        return self._err(503, str(e), "model_unavailable")
                if self.client_gone():   # nobody to answer: a video job would render for no one
                    rt.release(b)
                    self.close_connection = True
                    return
            watch = None
            try:
                c = http.client.HTTPConnection(b.host, b.port, timeout=None)
                hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
                if body:
                    hdr["Content-Length"] = str(len(body))
                c.request(self.command, self.path, body=body or None, headers=hdr)
                if b.kind == "llm":   # media renders: unchanged
                    watch = self.hang_up_when_gone([c.sock])
                r = c.getresponse()
                if not sent_headers:
                    self.send_response(r.status)
                    for k, v in r.getheaders():
                        if k.lower() not in HOP:
                            self.send_header(k, v)
                    length = r.getheader("Content-Length")
                    if length is not None:
                        self.send_header("Content-Length", length)
                    else:
                        self.send_header("Connection", "close")
                        self.close_connection = True
                    self.end_headers()
                elif r.status != 200:   # the stream's headers are out: the backend's error as an SSE event
                    err = r.read().decode(errors="replace")
                    self.wfile.write(f"data: {json.dumps({'error': {'message': err, 'type': 'backend_error'}})}\n\n".encode())
                    return
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass   # the client went away; closing our side stops the backend's stream
            except ConnectionRefusedError as e:   # the server died since it was started: restart it, try once more
                if pre_acquired and retry and not sent_headers:
                    rt.release(b)
                    pre_acquired = False
                    rt.dead(b)
                    return self._proxy(b, body, stream=stream, pre_acquired=True, retry=False)
                if not sent_headers:
                    self._err(502, f"{b.id}: {e}", "backend_error")
            except OSError as e:
                if not sent_headers:
                    self._err(502, f"{b.id}: {e}", "backend_error")
            finally:
                if watch:
                    watch.set()
                try:
                    c.close()
                except Exception:
                    pass
                if pre_acquired:
                    rt.release(b)
    return H


def main():
    ap = argparse.ArgumentParser(description="slipstream router")
    ap.add_argument("--config", default=os.path.join(HERE, "router.json"))
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    rt = Router(cfg)
    for b in rt.backends:   # leftovers of an earlier router run would hold memory we do not account for
        b.stop()
    for b in rt.backends:
        if b.keep_loaded:
            threading.Thread(target=lambda b=b: (rt.acquire(b), rt.release(b)), daemon=True).start()
    srv = ThreadingHTTPServer((cfg.get("host", "0.0.0.0"), cfg.get("port", 8080)), make_handler(rt))
    srv.daemon_threads = True
    log(f"listening on {cfg.get('host', '0.0.0.0')}:{cfg.get('port', 8080)}: " + ", ".join(b.id for b in rt.backends))
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))   # router-ctl.sh stop
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        log("stopping every model")
        rt.shutdown()


if __name__ == "__main__":
    main()
