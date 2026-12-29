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
import hmac
import http.client
import json
import os
import re
import secrets
import select
import shlex
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slipstream as vg  # noqa: E402  (registry, saved choices, engine settings)
import version as ss_version  # noqa: E402  (auto-computed version)
import anthropic_api  # noqa: E402  (POST /v1/messages)
import responses_api  # noqa: E402  (POST /v1/responses)
import parallel_writers  # noqa: E402  (parallel_writers mode on /v1/chat/completions)

NODES = {"spark1": None, "spark2": vg.follower_host() or None}   # default name -> ssh host (None: this machine)


def _resolve_node_hosts(cfg):
    """Map each configured node name (spark1..sparkN) to its SSH host (None = local leader Spark)."""
    hosts = {}
    node_names = list((cfg.get("node_gb") or {"spark1": 124}).keys())
    ccfg = vg.cluster_config()
    follower_list = [
        vg.follower_host() or NODES.get("spark2") or None,
        (ccfg.get("SLIPSTREAM_FOLLOWER_2") or "").strip() or None,
        (ccfg.get("SLIPSTREAM_FOLLOWER_3") or "").strip() or None,
    ]
    for i, name in enumerate(node_names):
        if i == 0:
            hosts[name] = None
        elif i - 1 < len(follower_list):
            hosts[name] = follower_list[i - 1]
        else:
            hosts[name] = None
    hosts.update(cfg.get("node_hosts", {}))
    return hosts


def log(*a):
    print(time.strftime("%H:%M:%S"), "[router]", *a, file=sys.stderr, flush=True)


def mem_available_gb(node, node_hosts=None):
    """MemAvailable of a node in GB (None: unreachable)."""
    hosts = NODES if node_hosts is None else node_hosts
    host = hosts.get(node)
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

    def __init__(self, cfg, port, defaults, node_hosts=None):
        self.id = cfg["id"]
        self.cfg = cfg
        self.default_env = dict(defaults.get("default_env", {}))
        self.node_hosts = NODES if node_hosts is None else node_hosts
        self.aliases = {a.lower() for a in [self.id] + cfg.get("aliases", [])}
        self.kind = cfg.get("kind", "llm")
        # placements in order of preference: [{"nodes": [...], "mem_gb": per node}] (e.g. a model on both Sparks, or on
        # one when the other is busy with another model); nodes / mem_gb / host: the current (last chosen) one
        default_node = next(iter(defaults.get("node_gb") or {"spark1": 124}))
        self.placements = [(list(p["nodes"]), float(p["mem_gb"])) for p in cfg.get("placements", [])] or \
            [(list(cfg.get("nodes", [default_node])), float(cfg["mem_gb"]))]
        # per-placement overrides (e.g. fewer slots or TP1 weights on one Spark), over the model's own
        self.placement_env = {tuple(p["nodes"]): p.get("env", {}) for p in cfg.get("placements", [])}
        self.placement_weights = {tuple(p["nodes"]): p["weights"] for p in cfg.get("placements", []) if "weights" in p}
        self.placement_host = {tuple(p["nodes"]): p["host"] for p in cfg.get("placements", []) if "host" in p}
        self.ctx_seen = {}   # placement nodes -> the context window its slipstream server reported (max_model_len)
        self.nodes, self.mem_gb = list(self.placements[0][0]), self.placements[0][1]
        self.port = cfg.get("port", port)
        self.host = self._host_for(self.nodes)   # a backend on the other Spark: its address on the direct link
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

    # ---- placement / commands ----
    def _remote_host(self, nodes=None):
        """SSH host when a single-node placement runs on another Spark (None: local or leader-local TP2)."""
        ns = self.nodes if nodes is None else nodes
        if len(ns) == 1:
            return self.node_hosts.get(ns[0])
        return None

    def _host_for(self, nodes):
        """HTTP host for the backend when running on `nodes`."""
        key = tuple(nodes)
        if key in self.placement_host:
            return self.placement_host[key]
        if "host" in self.cfg:
            return self.cfg["host"]
        if "host_node" in self.cfg:
            return self.node_hosts.get(self.cfg["host_node"]) or "127.0.0.1"
        return self._remote_host(nodes) or "127.0.0.1"

    def _set_placement(self, nodes, mem_gb):
        self.nodes = list(nodes)
        self.mem_gb = float(mem_gb)
        self.host = self._host_for(self.nodes)

    def _conf(self, m):
        """The engine choices: an entry's own "profile" (router.json: one model under several names, e.g. a fast
        variant) wins; else the saved choices (slipstream.py's questions), else the balanced profile."""
        if "profile" in self.cfg:
            return vg.default_conf(m, vg.PROFILES.get(self.cfg["profile"], self.cfg["profile"]))
        return vg.load_conf(self.cfg["registry"]) or vg.default_conf(m, "balanced")

    def _slipstream_stop_cmd(self, nodes=None):
        ns = self.nodes if nodes is None else list(nodes)
        remote = self._remote_host(ns)
        if remote:
            rdir = vg.remote_dir()
            cmd = ["ssh", "-o", "BatchMode=yes", remote,
                   f"env VE_INSTANCE={shlex.quote(self.inst)} bash {rdir}/server/ctl.sh stop-local"]
            return cmd, {}
        ctl = os.path.join(HERE, "ctl.sh")
        action = "stop" if len(ns) == 2 else "stop-local"
        return ["bash", ctl, action], {"VE_INSTANCE": self.inst}

    def _slipstream_cmd(self, nodes=None):
        ns = self.nodes if nodes is None else list(nodes)
        tp2 = len(ns) == 2
        remote = self._remote_host(ns)
        reg = vg.registry()
        m = reg[self.cfg["registry"]]
        conf = self._conf(m)
        if "choices" in self.cfg:   # router overrides (e.g. the drafter)
            conf["choices"].update(self.cfg["choices"])
        if remote:
            # Keep ~ paths unexpanded so vserve.py on the remote Spark resolves them against its own filesystem.
            env = dict(m.get("base_env", {}))
            for key, choice in conf["choices"].items():
                if key in m["options"]:
                    env.update(m["options"][key][choice]["env"])
            env["VE_SLOTS"] = str(conf["slots"])
            env["VE_MAX_POS"] = str(conf["context"])
        else:
            env = vg.engine_env(m, conf)
        for extra in (self.default_env, self.cfg.get("env", {}), self.placement_env.get(tuple(ns), {})):
            for k, v in extra.items():
                if v is None:
                    env.pop(k, None)
                else:
                    s = str(v)
                    env[k] = vg.expand(s) if (not remote and s.startswith("~")) else s
        env["VE_INSTANCE"] = self.inst
        w_raw = (self.placement_weights.get(tuple(ns))
                 or self.cfg.get("weights_tp2" if tp2 else "weights_tp1")
                 or self.cfg.get("weights")
                 or (m.get("weights_tp2") if tp2 else m.get("weights_tp1")))
        if not w_raw:
            raise RuntimeError(f"{self.id}: no {'TP2' if tp2 else 'TP1'} weights configured")
        stop, _ = self._slipstream_stop_cmd(ns)
        if remote:
            bind_host = self._host_for(ns)
            rdir = vg.remote_dir()
            args = ["--weights", w_raw, "--snapshot", m["snapshot"], "--model-name", self.id,
                    "--arena-gb", env.get("VE_ARENA_GB", str(m["arena_gb"])),
                    "--port", str(self.port), "--host", bind_host]
            env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
            arg_str = " ".join(shlex.quote(a) for a in args)
            start = ["ssh", "-o", "BatchMode=yes", remote,
                     f"env {env_str} bash {rdir}/server/ctl.sh start {arg_str}"]
            return start, stop, {}
        w = os.path.expanduser(w_raw)
        args = ["--snapshot", vg.expand(m["snapshot"]), "--model-name", self.id, "--arena-gb", env.get("VE_ARENA_GB", str(m["arena_gb"])),
                "--port", str(self.port), "--host", "127.0.0.1"]
        ctl = os.path.join(HERE, "ctl.sh")
        start = ["bash", ctl] + (["start-tp2", w] if tp2 else ["start", "--weights", w]) + args
        return start, stop, env

    def _local_weights_dir(self, nodes=None):
        """Local weights directory expected on this Spark for `nodes` (None for remote-only or non-slipstream)."""
        if self.cfg.get("backend", "slipstream") != "slipstream":
            return None
        ns = self.nodes if nodes is None else list(nodes)
        if self._remote_host(ns):
            return None
        tp2 = len(ns) == 2
        try:
            m = vg.registry()[self.cfg["registry"]]
        except (KeyError, OSError):
            return None
        w_raw = (self.placement_weights.get(tuple(ns))
                 or self.cfg.get("weights_tp2" if tp2 else "weights_tp1")
                 or self.cfg.get("weights")
                 or (m.get("weights_tp2") if tp2 else m.get("weights_tp1")))
        if not w_raw:
            return None
        w = os.path.expanduser(w_raw)
        return w + "_r0" if tp2 else w

    def installed_local(self):
        """True if at least one placement has local weights on disk (or runs remotely / non-slipstream)."""
        if self.cfg.get("backend", "slipstream") != "slipstream":
            return True
        for ns, _ in self.placements:
            if self._remote_host(ns):
                return True
            w = self._local_weights_dir(ns)
            if w and os.path.isdir(w):
                return True
        return False

    def start(self):
        t0 = time.time()
        if self.cfg.get("backend", "slipstream") == "slipstream":
            local_w = self._local_weights_dir()
            if local_w and not os.path.isdir(local_w):
                self.load_s = time.time() - t0
                return False, (f"weights not found: {local_w} "
                               "(download pre-converted weights from https://huggingface.co/Interactify or convert — see README.md)")
            start, _, env = self._slipstream_cmd()
            r = subprocess.run(start, env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=self.load_timeout)
            ok = r.returncode == 0
            out = (r.stdout + r.stderr).strip().splitlines()[-5:]
            if ok:
                self._read_context()
        else:   # any other backend: its own start command, then its health URL
            r = subprocess.run(self.cfg["start"], shell=True,
                               env={**os.environ, **vg.cluster_config(), "SLIPSTREAM_SERVER_DIR": HERE},
                               stdin=subprocess.DEVNULL, capture_output=True, text=True,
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

    def stop(self, nodes=None):
        if self.cfg.get("backend", "slipstream") == "slipstream":
            stop, env = self._slipstream_stop_cmd(nodes)
            subprocess.run(stop, env={**os.environ, **env}, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        else:
            subprocess.run(self.cfg["stop"], shell=True,
                           env={**os.environ, **vg.cluster_config(), "SLIPSTREAM_SERVER_DIR": HERE},
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=120)

    def stop_all(self):
        """Stop potential leftovers across every placement of this model (used at router startup)."""
        if self.cfg.get("backend", "slipstream") != "slipstream":
            self.stop()
            return
        seen = set()
        for ns, _ in self.placements:
            remote = self._remote_host(ns)
            key = ("remote", remote) if remote else ("tp2" if len(ns) == 2 else "local")
            if key in seen:
                continue
            seen.add(key)
            self.stop(ns)

    def alive(self):
        """The running server is still there (local slipstream: pid file; remote slipstream / others: HTTP check)."""
        if self.cfg.get("backend", "slipstream") == "slipstream" and self._remote_host() is None:
            try:
                with open(f"/tmp/vserve-{self.inst}.pid") as f:
                    os.kill(int(f.read().strip()), 0)
                return True
            except (OSError, ValueError):
                return False
        health = "/v1/models" if self.cfg.get("backend", "slipstream") == "slipstream" else self.cfg.get("health", "/health")
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=5)
            c.request("GET", health)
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
        env_pos = (self.placement_env.get(tuple(self.nodes), {}).get("VE_MAX_POS")
                   or self.cfg.get("env", {}).get("VE_MAX_POS"))
        if env_pos:
            try:
                return int(env_pos)
            except ValueError:
                pass
        try:
            m = vg.registry()[self.cfg["registry"]]
            conf = self._conf(m)
            return int(conf["context"])
        except (KeyError, OSError, ValueError):
            return None

    def read_telemetry(self):
        """Fetch live decode GB/s and slow-state telemetry from a running slipstream backend (None if unavailable)."""
        if self.state != "ready" or self.cfg.get("backend", "slipstream") != "slipstream":
            return None
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=0.5)
            c.request("GET", "/telemetry")
            r = c.getresponse()
            raw = r.read()
            c.close()
            if r.status == 200 and raw:
                return json.loads(raw)
        except (OSError, ValueError, http.client.HTTPException):
            pass
        return None

    def info(self):
        d = {"id": self.id, "kind": self.kind, "state": self.state, "nodes": self.nodes, "mem_gb": self.mem_gb,
             "placements": [{"nodes": list(ns), "mem_gb": mg} for ns, mg in self.placements],
             "installed": self.installed_local(),
             "active": self.active, "idle_s": round(time.time() - self.last_used) if self.last_used else None,
             "idle_ttl_s": self.idle_ttl, "load_s": round(self.load_s, 1) if self.load_s else None,
             "error": self.error or None}
        telem = self.read_telemetry()
        if telem:
            d["telemetry"] = telem
        return d


class Variant:
    """A virtual model sharing a base Backend's running engine (0 ms switch, 0 GB extra memory), applying per-request
    overrides such as runtime steering / abliteration (steer: 1.0)."""

    def __init__(self, cfg, base):
        self.id = cfg["id"]
        self.cfg = cfg
        self.base = base
        self.aliases = {a.lower() for a in [self.id] + cfg.get("aliases", [])}
        self.request_overrides = dict(cfg.get("request_overrides") or {})
        rf = cfg.get("require_file")
        self.require_file = os.path.expanduser(rf) if rf else None

    def available(self):
        return not self.require_file or os.path.exists(self.require_file)

    def info(self):
        return {"id": self.id, "base": self.base.id, "available": self.available(),
                "state": self.base.state, "request_overrides": self.request_overrides}


class Router:
    def __init__(self, cfg):
        self.cfg = cfg
        self.node_gb = cfg.get("node_gb", {"spark1": 124})   # usable per node (of ~128 GB unified memory)
        self.node_hosts = _resolve_node_hosts(cfg)
        self.reserve_gb = cfg.get("reserve_gb", 4)
        self.api_key = (cfg.get("api_key") or vg.cluster_config().get("SLIPSTREAM_API_KEY") or "").strip()
        self.cors_origin = cfg.get("cors_origin", "*")
        self.hide_missing = bool(cfg.get("hide_missing", False))
        self.backends = []
        self.variants = []
        port = cfg.get("base_port", 18080)
        pending_variants = []
        for b in cfg["models"]:
            if "base" in b:
                pending_variants.append(b)
            else:
                self.backends.append(Backend(b, port + len(self.backends), cfg, self.node_hosts))
        by_id = {b.id.lower(): b for b in self.backends}
        for v in pending_variants:
            base = by_id.get(v["base"].lower())
            if base is None:
                log(f"variant {v['id']}: unknown base '{v['base']}', skipping")
                continue
            self.variants.append(Variant(v, base))
        self.cv = threading.Condition()
        threading.Thread(target=self._reaper, daemon=True).start()

    def resolve(self, name):
        """Return (Backend, Variant | None) for a configured model id or alias."""
        key = (name or "").lower()
        for b in self.backends:
            if key in b.aliases:
                return b, None
        for v in self.variants:
            if key in v.aliases:
                return v.base, v
        return None, None

    def find(self, name):
        b, _ = self.resolve(name)
        return b

    # ---- memory ----
    def _held(self, node, excluding=None):
        return sum(b.mem_gb for b in self.backends
                   if b is not excluding and node in b.nodes and b.state in ("loading", "ready", "stopping"))

    def _fits(self, b, nodes=None, mem_gb=None):
        ns = b.nodes if nodes is None else nodes
        mg = b.mem_gb if mem_gb is None else mem_gb
        return all(self._held(n, b) + mg <= self.node_gb[n] - self.reserve_gb for n in ns)

    def _victims(self, b, nodes=None, mem_gb=None, busy_ids=()):
        """Idle models to stop so that b fits on (nodes, mem_gb) (None: not possible without stopping a busy one)."""
        ns = b.nodes if nodes is None else nodes
        mg = b.mem_gb if mem_gb is None else mem_gb
        held = {n: self._held(n, b) for n in ns}
        need = {n: held[n] + mg - (self.node_gb[n] - self.reserve_gb) for n in ns}
        out = []
        cands = sorted((o for o in self.backends if o is not b and o.state == "ready" and set(o.nodes) & set(ns)),
                       key=lambda o: (o.priority, o.last_used))
        for o in cands:
            if all(v <= 0 for v in need.values()):
                break
            is_busy = bool(o.active) or (o.id in busy_ids) if o.kind == "video" else o.busy()
            if is_busy or o.waiting:   # waiting: just started for a request that has not taken it yet
                continue
            if not any(need.get(n, 0) > 0 for n in o.nodes):
                continue   # never evict a model whose nodes already have enough free room
            out.append(o)
            for n in o.nodes:
                if n in need:
                    need[n] -= o.mem_gb
        return out if all(v <= 0 for v in need.values()) else None

    def _mem_avail(self, node):
        # Call module-level mem_available_gb (monkeypatchable in tests); pass node_hosts only if customized.
        if self.node_hosts == NODES:
            return mem_available_gb(node)
        return mem_available_gb(node, self.node_hosts)

    def _never_fits(self, b, placements=None):
        """Why no placement of b can fit even with every other model stopped ("": one can). Such a request is not
        waiting for memory: a node's capacity is below what b holds there (e.g. a node reserved for another job),
        and waiting the full wait_s only made a client read the silence as a stall."""
        why = []
        for nodes, mem in (b.placements if placements is None else placements):
            short = [n for n in nodes if mem > self.node_gb.get(n, 0) - self.reserve_gb]
            if not short:
                return ""
            why += [f"{mem:g} GB on {n}, which has {self.node_gb.get(n, 0) - self.reserve_gb:g} GB" for n in short]
        return f"{b.id} cannot start here: it needs " + "; or ".join(why) + " (node_gb less reserve_gb)"

    def _match_placement(self, b, nodes):
        """Return [(ns, mg)] matching an explicit node selection, or raise ValueError if unsupported."""
        want = set(nodes)
        for ns, mg in b.placements:
            if set(ns) == want:
                return [(ns, mg)]
        valid = ", ".join("+".join(ns) for ns, _ in b.placements)
        raise ValueError(f"{b.id} cannot run on {'+'.join(nodes)}; valid placements: {valid}")

    # ---- lifecycle ----
    def acquire(self, b, wait_s=1800, nodes=None):
        """Blocks until b is ready (on `nodes` if specified), starting it (and stopping idle models) when needed."""
        placements = self._match_placement(b, nodes) if nodes else None
        deadline = time.time() + wait_s
        with self.cv:
            b.waiting += 1
            try:
                self._acquire(b, deadline, wait_s, placements)
            finally:
                b.waiting -= 1

    def _acquire(self, b, deadline, wait_s, placements=None):   # holding self.cv
        want_nodes = set(placements[0][0]) if placements else None
        cand_placements = placements if placements is not None else b.placements
        while True:
            if b.state == "ready":
                if want_nodes is None or set(b.nodes) == want_nodes:
                    b.active += 1
                    b.last_used = time.time()
                    return
                # Explicitly requested on different node(s): stop current placement once idle, then reload on target.
                if not b.active and (b.kind != "video" or not b.busy()):
                    b.state = "stopping"
                    self.cv.release()
                    try:
                        log(f"moving {b.id} from {'+'.join(b.nodes)} to {'+'.join(placements[0][0])}")
                        b.stop()
                    finally:
                        self.cv.acquire()
                    b.state = "stopped"
                    self.cv.notify_all()
                    continue
                if time.time() > deadline:
                    raise RuntimeError(f"{b.id}: busy on {'+'.join(b.nodes)}, could not move within {wait_s} s")
                self.cv.wait(timeout=5)
                continue
            if b.state == "failed" and time.time() - b.loaded_at < 30:
                raise RuntimeError(f"{b.id} failed to start: {b.error}")
            if b.state in ("stopped", "failed"):
                never = self._never_fits(b, cand_placements)
                if never:
                    log(never)
                    raise RuntimeError(never)
                # a placement that fits as things are (in order of preference), else one that fits once idle
                # models are stopped; never next to a model that is loading / stopping on the same nodes
                def settling(ns):
                    return any(o.state in ("loading", "stopping") and set(o.nodes) & set(ns)
                               for o in self.backends if o is not b)
                chosen = None
                for ns, mg in cand_placements:
                    if self._fits(b, ns, mg) and not settling(ns):
                        chosen = (ns, mg, [])
                        break
                if chosen is None:
                    # Probe any overlapping video backend's job queue outside self.cv so other nodes never block on HTTP
                    cand_nodes = {n for ns, _ in cand_placements for n in ns}
                    videos = [o for o in self.backends if o is not b and o.kind == "video" and o.state == "ready"
                              and not o.active and not o.waiting and set(o.nodes) & cand_nodes]
                    busy_ids = set()
                    if videos:
                        self.cv.release()
                        try:
                            for o in videos:
                                if o.busy():
                                    busy_ids.add(o.id)
                        finally:
                            self.cv.acquire()
                        if b.state not in ("stopped", "failed") or (b.state == "failed" and time.time() - b.loaded_at < 30):
                            continue
                    for ns, mg in cand_placements:
                        if settling(ns):
                            continue
                        v = self._victims(b, ns, mg, busy_ids=busy_ids)
                        if v is not None:
                            chosen = (ns, mg, v)
                            break
                if chosen is not None:
                    ns, mg, victims = chosen
                    b._set_placement(ns, mg)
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
        def stop_victim(o):
            log(f"stopping {o.id} (idle {time.time() - o.last_used:.0f} s) to make room for {b.id}")
            o.stop()
            with self.cv:
                o.state = "stopped"
                self.cv.notify_all()
        if len(victims) > 1:
            ths = [threading.Thread(target=stop_victim, args=(o,), daemon=True) for o in victims]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
        elif victims:
            stop_victim(victims[0])
        # the memory must really be back before a start (the follower may still be exiting)
        t0 = time.time()
        while True:
            avail = {n: self._mem_avail(n) for n in b.nodes}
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
            remote = b._remote_host()
            if remote:
                try:
                    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", remote,
                                        f"tail -n 5 /tmp/vserve-{shlex.quote(b.inst)}.log"],
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5)
                    for line in r.stdout.splitlines()[-5:]:
                        log(f"{b.id}   {line.rstrip()}")
                except Exception:
                    pass
            else:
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
        out = {"version": ss_version.get_version(),
               "models": [b.info() for b in self.backends],
               "nodes": {n: {"held_gb": self._held(n), "capacity_gb": self.node_gb[n] - self.reserve_gb,
                             "mem_available_gb": round(self._mem_avail(n) or -1, 1)} for n in self.node_gb}}
        if self.variants:
            out["variants"] = [v.info() for v in self.variants]
        return out


HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-connection", "content-length",
       "access-control-allow-origin", "access-control-allow-methods", "access-control-allow-headers"}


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

        def end_headers(self):
            if rt.cors_origin:
                self.send_header("Access-Control-Allow-Origin", rt.cors_origin)
            super().end_headers()

        def do_OPTIONS(self):
            self.send_response(204)
            if rt.cors_origin:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header("Access-Control-Allow-Headers",
                                 "Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, X-Slipstream-Node")
                self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _check_auth(self, path):
            if not rt.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            tok = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not tok:
                tok = (self.headers.get("x-api-key") or "").strip()
            if tok and hmac.compare_digest(tok, rt.api_key):
                return True
            if path.startswith("/v1/messages"):
                self._json(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid API key"}})
            else:
                self._err(401, "invalid API key", "authentication_error")
            return False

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
            if p in ("/health", "/v1/health"):
                self.send_response(200)
                self.send_header("X-Slipstream-Version", ss_version.get_version())
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if p in ("", "/ui", "/dashboard"):
                dash = os.path.join(HERE, "dashboard.html")
                if os.path.exists(dash):
                    html = open(dash, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                return self._err(404, "dashboard.html not found")
            if not self._check_auth(p):
                return
            if p in ("/v1/models", "/models"):
                def model_entry(b, vid=None):
                    e = {"id": vid or b.id, "object": "model", "owned_by": "slipstream", "kind": b.kind, "status": b.state}
                    if vid:
                        e["shared_backend"] = b.id
                    ins = b.cfg.get("input_modalities") or ["text"]
                    outs = b.cfg.get("output_modalities") or (["text"] if b.kind == "llm" else [b.kind])
                    # the two common conventions: OpenRouter's architecture and Ollama's capabilities
                    e["architecture"] = {"input_modalities": ins, "output_modalities": outs,
                                         "modality": "+".join(ins) + "->" + "+".join(outs)}
                    if b.kind == "llm":
                        e["capabilities"] = ["completion", "tools", "thinking"] + [x for x in ("vision", "video") if
                                                                                    {"vision": "image", "video": "video"}[x] in ins]
                        e["vision"] = "image" in ins
                        reg_m = (vg.registry().get(b.cfg.get("registry") or "") or {}) if b.cfg.get("registry") else {}
                        effs = b.cfg.get("reasoning_efforts") or reg_m.get("reasoning_efforts")
                        if effs:
                            e["reasoning_efforts"] = list(effs)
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
                    return e

                visible = [b for b in rt.backends if not rt.hide_missing or b.installed_local()]
                visible_ids = {b.id for b in visible}
                data = [model_entry(b) for b in visible]
                for v in rt.variants:
                    if v.available() and v.base.id in visible_ids:
                        data.append(model_entry(v.base, v.id))
                # concurrent_kinds: some chat (llm) model and some video model can be resident at the same time
                return self._json(200, {"object": "list", "data": data, "concurrent_kinds": rt.concurrent_kinds()})
            if p == "/router/status":
                return self._json(200, rt.status())
            if p in ("/version", "/router/version"):
                return self._json(200, ss_version.get_version_info())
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
            p = self.path.split("?")[0].rstrip("/")
            if not self._check_auth(p):
                return
            b = next((b for b in rt.backends if b.kind == "video" and b.state == "ready"), None)
            if b and self.path.startswith("/v1/videos/"):
                return self._proxy(b, b"", pre_acquired=False)
            self._err(404, "not found")

        def _parse_nodes(self, req=None):
            """Optional target node(s) from ?node=... / ?nodes=..., X-Slipstream-Node header, or JSON body."""
            raw = None
            if req is not None:
                if "nodes" in req:
                    raw = req.pop("nodes")
                elif "node" in req:
                    raw = req.pop("node")
            if raw is None:
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                if "nodes" in qs:
                    raw = qs["nodes"][0]
                elif "node" in qs:
                    raw = qs["node"][0]
            if raw is None:
                raw = self.headers.get("X-Slipstream-Node")
            if not raw:
                return None
            if isinstance(raw, list):
                return [str(x).strip() for x in raw if str(x).strip()]
            return [x.strip() for x in re.split(r"[,+]", str(raw)) if x.strip()]

        def do_POST(self):
            p = self.path.split("?")[0].rstrip("/")
            if not self._check_auth(p):
                return
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n) if n else b""
            m = re.match(r"^/router/(load|unload)/(.+)$", p)
            if m:
                b = rt.find(urllib.parse.unquote(m.group(2)))
                if not b:
                    return self._err(404, f"unknown model {m.group(2)}")
                if m.group(1) == "unload":
                    return self._json(200, {"stopped": rt.unload(b), "state": b.state})
                load_req = None
                if body:
                    try:
                        load_req = json.loads(body)
                    except json.JSONDecodeError:
                        return self._err(400, "bad json")
                target_nodes = self._parse_nodes(load_req if isinstance(load_req, dict) else None)
                try:
                    rt.acquire(b, nodes=target_nodes)
                    rt.release(b)
                except ValueError as e:
                    return self._err(400, str(e))
                except RuntimeError as e:
                    return self._err(503, str(e), "model_unavailable")
                return self._json(200, b.info())
            if not p.startswith("/v1/"):
                return self._err(404, "not found")
            if p in ("/v1/messages", "/v1/messages/count_tokens"):
                return self._anthropic(p, body)
            if p == "/v1/responses":
                return self._responses(body)
            if p in ("/v1/embeddings", "/v1/rerank"):
                try:
                    req = json.loads(body or b"{}")
                except json.JSONDecodeError:
                    return self._err(400, "bad json")
                want_kind = "embedding" if p == "/v1/embeddings" else "rerank"
                b, _ = rt.resolve(req.get("model"))
                if b is None:
                    b = next((x for x in rt.backends if x.kind == want_kind), None)
                if b is None:
                    return self._err(404, f"no {want_kind} model configured", "model_not_found")
                return self._proxy(b, body, target_nodes=self._parse_nodes(req))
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
            b, v = rt.resolve(req.get("model"))
            if b is None:
                running = [x for x in rt.backends if x.state == "ready"]
                if not req.get("model") and len(running) == 1:
                    b = running[0]
                else:
                    names = [x.id for x in rt.backends] + [x.id for x in rt.variants if x.available()]
                    return self._err(404, f"unknown model '{req.get('model')}'. Models: " + ", ".join(names),
                                     "model_not_found")
            if v is not None and not v.available():
                return self._err(503, f"{v.id} is not calibrated yet (missing {v.require_file}); run engine/tools/calibrate_steer.py",
                                 "model_unavailable")
            target_id = v.id if v is not None else b.id
            had_node = "node" in req or "nodes" in req
            target_nodes = self._parse_nodes(req)
            changed = had_node or req.get("model") != target_id
            req["model"] = target_id
            if v is not None:
                for k, val in v.request_overrides.items():
                    if k not in req:
                        req[k] = val
                        changed = True
            if changed:
                body = json.dumps(req).encode()
            if b.kind == "llm" and p == "/v1/chat/completions" and req.get("parallel_writers"):
                return self._parallel_writers(b, req, target_id, target_nodes=target_nodes)
            n = int(req.get("n") or 1)
            if b.kind == "llm" and n > 1 and p in ("/v1/chat/completions", "/v1/completions"):
                return self._fan_out(b, req, n, target_id, target_nodes=target_nodes)
            self._proxy(b, body, stream=bool(req.get("stream")), target_nodes=target_nodes)

        def _parallel_writers(self, b, req, target_id, target_nodes=None):
            pw = req.get("parallel_writers")
            pw_cfg = pw if isinstance(pw, dict) else {}
            max_streams = int(pw_cfg.get("max_streams", 4))
            mode = str(pw_cfg.get("mode", "sections"))
            try:
                rt.acquire(b, nodes=target_nodes)
            except ValueError as e:
                return self._err(400, str(e))
            except RuntimeError as e:
                return self._err(503, str(e), "model_unavailable")
            try:
                def call_backend(sub_req):
                    data = json.dumps(sub_req).encode()
                    c = http.client.HTTPConnection(b.host, b.port, timeout=None)
                    c.request("POST", "/v1/chat/completions", body=data,
                              headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
                    r = c.getresponse()
                    raw = r.read()
                    c.close()
                    if r.status != 200:
                        raise RuntimeError(raw.decode(errors="replace"))
                    return json.loads(raw)

                out = parallel_writers.run_parallel_writers(call_backend, req, target_id, max_streams=max_streams, mode=mode)
                return self._json(200, out)
            except Exception as e:
                return self._err(502, f"parallel_writers failed: {e}", "server_error")
            finally:
                rt.release(b)

        def _responses(self, body):
            try:
                req = json.loads(body or b"{}")
            except json.JSONDecodeError:
                return self._err(400, "bad json")
            b, v = rt.resolve(req.get("model"))
            if b is None:
                b = next((x for x in rt.backends if x.kind == "llm" and x.state == "ready"), None) or \
                    next((x for x in rt.backends if x.kind == "llm"), None)
            if b is None:
                return self._err(404, "no chat model configured", "model_not_found")
            if v is not None and not v.available():
                return self._err(503, f"{v.id} is not available", "model_unavailable")
            target_id = v.id if v is not None else b.id
            target_nodes = self._parse_nodes(req)
            oreq = responses_api.to_chat_request(req, target_id)
            if v is not None:
                for k, val in v.request_overrides.items():
                    oreq.setdefault(k, val)
            stream = bool(oreq.get("stream"))
            conv = responses_api.ResponsesStreamConverter(target_id) if stream else None
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(conv.feed(""))
                self.wfile.flush()
            try:
                rt.acquire(b, nodes=target_nodes)
            except ValueError as e:
                return self._err(400, str(e)) if not stream else None
            except RuntimeError as e:
                return self._err(503, str(e), "model_unavailable") if not stream else None
            watch = None
            try:
                data = json.dumps(oreq).encode()
                c = http.client.HTTPConnection(b.host, b.port, timeout=None)
                c.request("POST", "/v1/chat/completions", body=data,
                          headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
                watch = self.hang_up_when_gone([c.sock])
                r = c.getresponse()
                if r.status != 200:
                    msg = r.read().decode(errors="replace")
                    if not stream:
                        return self._err(r.status, msg, "server_error")
                    return
                if not stream:
                    return self._json(200, responses_api.to_responses_object(json.loads(r.read()), target_id))
                while True:
                    line = r.readline()
                    if not line:
                        break
                    out = conv.feed(line.decode("utf-8", "replace"))
                    if out:
                        self.wfile.write(out)
                        self.wfile.flush()
                self.wfile.write(conv.close())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OSError as e:
                if not stream:
                    return self._err(502, f"{b.id}: {e}", "server_error")
            finally:
                if watch:
                    watch.set()
                rt.release(b)

        def _fan_out(self, b, req, n, resp_model=None, target_nodes=None):
            """n > 1 completions: n requests with n = 1 and seeds seed, seed + 1, ... (no seed: a random start) run side
            by side on the model (it batches them); their choices are merged (index i), streams interleaved chunk by
            chunk, usage summed."""
            if n > 8:
                return self._err(400, "n must be 1-8")
            stream = bool(req.get("stream"))
            usage_wanted = bool((req.get("stream_options") or {}).get("include_usage"))
            seed = int(req["seed"]) if req.get("seed") is not None else secrets.randbits(62)   # absent: random (as OpenAI)
            try:
                rt.acquire(b, nodes=target_nodes)
            except ValueError as e:
                return self._err(400, str(e))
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
                        self.wfile.write(f"data: {json.dumps({'object': 'chat.completion.chunk', 'model': resp_model or b.id, 'choices': [], 'usage': usage})}\n\n".encode())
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
            b, v = rt.resolve(req.get("model"))
            if b is None or b.kind != "llm":   # e.g. a client's claude-* name: the configured default chat model
                b, v = rt.resolve(rt.cfg.get("anthropic_default_model"))
                if b is None or b.kind != "llm":
                    b, v = next((x for x in rt.backends if x.kind == "llm"), None), None
            if b is None:
                return err(404, "no chat model configured", "not_found_error")
            if v is not None and not v.available():
                return err(503, f"{v.id} is not calibrated yet (missing {v.require_file}); run engine/tools/calibrate_steer.py",
                           "overloaded_error")
            if p.endswith("/count_tokens"):   # an estimate (~3.5 characters per token of the request's text)
                n = len(json.dumps([req.get("system"), req.get("messages"), req.get("tools")], ensure_ascii=False))
                return self._json(200, {"input_tokens": int(n / 3.5)})
            target_nodes = self._parse_nodes(req)
            if target_nodes:
                try:
                    rt._match_placement(b, target_nodes)
                except ValueError as e:
                    return err(400, str(e))
            target_id = v.id if v is not None else b.id
            oreq = anthropic_api.to_openai(req, target_id)
            if v is not None:
                for k, val in v.request_overrides.items():
                    oreq.setdefault(k, val)
            stream = oreq["stream"]
            conv = anthropic_api.StreamConverter(target_id) if stream else None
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
            need_load = b.state != "ready" or (target_nodes is not None and set(b.nodes) != set(target_nodes))
            if stream and need_load:
                def ping():
                    while not done.wait(5):
                        try:
                            self.wfile.write(anthropic_api.sse("ping", {"type": "ping"}))
                            self.wfile.flush()
                        except OSError:
                            return
                threading.Thread(target=ping, daemon=True).start()
            try:
                rt.acquire(b, nodes=target_nodes)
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
                    return self._json(200, anthropic_api.from_openai(json.loads(r.read()), target_id))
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

        def _proxy(self, b, body, stream=False, pre_acquired=True, retry=True, target_nodes=None):
            sent_headers = False
            if pre_acquired:
                if target_nodes:
                    try:
                        rt._match_placement(b, target_nodes)
                    except ValueError as e:
                        return self._err(400, str(e))
                need_load = b.state != "ready" or (target_nodes is not None and set(b.nodes) != set(target_nodes))
                if need_load and stream:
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
                        rt.acquire(b, nodes=target_nodes)
                    except RuntimeError as e:
                        done.set()
                        self.wfile.write(f"data: {json.dumps({'error': {'message': str(e), 'type': 'model_unavailable'}})}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.close_connection = True
                        return
                    done.set()
                else:
                    try:
                        rt.acquire(b, nodes=target_nodes)
                    except ValueError as e:
                        return self._err(400, str(e))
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


def default_config_path():
    user_cfg = os.path.join(vg.CONF_DIR, "router.json")
    return user_cfg if os.path.exists(user_cfg) else os.path.join(HERE, "router.json")


def main():
    ap = argparse.ArgumentParser(description="slipstream router")
    ap.add_argument("-V", "--version", action="version", version=f"slipstream-router {ss_version.get_version()}")
    ap.add_argument("--config", default=None,
                    help="path to router JSON config (default: ~/.config/slipstream/router.json if present, else server/router.json)")
    a = ap.parse_args()
    cfg_path = a.config or default_config_path()
    with open(cfg_path) as f:
        cfg = json.load(f)
    rt = Router(cfg)
    for b in rt.backends:   # leftovers of an earlier router run would hold memory we do not account for
        b.stop_all()
    for b in rt.backends:
        if b.keep_loaded:
            threading.Thread(target=lambda b=b: (rt.acquire(b), rt.release(b)), daemon=True).start()
    class _HTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    srv = _HTTPServer((cfg.get("host", "0.0.0.0"), cfg.get("port", 8080)), make_handler(rt))
    srv.daemon_threads = True
    log(f"config {cfg_path}; listening on {cfg.get('host', '0.0.0.0')}:{cfg.get('port', 8080)}: " + ", ".join(b.id for b in rt.backends))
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
