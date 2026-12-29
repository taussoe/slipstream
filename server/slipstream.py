#!/usr/bin/env python3
"""slipstream launcher: starts a model with settings the user chose once, explained in plain words.

    slipstream setup             configure 1-Spark (64/128 GB) or 2/4-Spark cluster (~/.config/slipstream/cluster.env & router.json)
    slipstream doctor            check DGX Spark hardware, UMA memory, CUDA 13, telemetry, and 200 GbE RoCEv2
    slipstream pull MODEL        download pre-converted Slipstream weights + tokenizer for your Spark setup
    slipstream quant ...         quantization CLI (plan, heal, verify, import-hf, eval)
    slipstream bench [--gate]    run automated DGX Spark benchmark & quality regression gate
    slipstream                   choose a model and start it (asks the first time, then remembers)
    slipstream serve MODEL [--profile fast|balanced|precise] [--reconfigure] [--network]
    slipstream configure MODEL   answer the questions again
    slipstream show MODEL        the saved choices and the engine settings they give
    slipstream stop | status | models | version
    slipstream --version         print Slipstream version (auto-computed from VERSION + git)

Profiles: Fast (everything for speed), Balanced (the best measured trade-off, recommended), Precise (everything
for quality) and Advanced (one question per setting). The choices are saved in ~/.config/slipstream/<model>.json and
turned into engine settings (VE_* environment variables) for ctl.sh. Model facts and measured numbers: models.json.
Runs on the leader Spark; standard library only.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import version as ss_version  # noqa: E402
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CONF_DIR = os.path.expanduser("~/.config/slipstream")
CLUSTER_ENV_PATH = os.environ.get("SLIPSTREAM_CLUSTER_ENV") or os.path.join(CONF_DIR, "cluster.env")
PORT = int(os.environ.get("SLIPSTREAM_PORT", "8080"))

PROFILES = {   # user-facing name -> registry key
    "fast": "fast", "balanced": "balanced", "precise": "precise",
}
PROFILE_TEXT = {
    "fast": ("Fast", "Everything is tuned for speed. Answers are slightly less precise, and the same seed does not "
                     "necessarily give the same answer with and without speculative decoding."),
    "balanced": ("Balanced", "The best balance between speed and quality we have measured. Recommended for most uses."),
    "precise": ("Precise", "Everything favours quality. Best for hard agent tasks and long, important documents; "
                           "reads input and/or writes answers more slowly."),
}
QUESTIONS = [   # (option key, title, explanation, {choice: (label, measured key or None)})
    ("prefill", "Compute while the model reads input (prefill)",
     "Standard: 8-bit weights on 8-bit tensor cores (fastest, and closest to the original weights). "
     "Alternative: the same 4-bit compute as when the model writes (bit-identical with decode; for debugging and tests).",
     {"fast": ("Standard (8-bit)", None), "precise": ("Like decode", "prefill_precise")}),
    ("decode", "Precision while the model writes its answer (decode)",
     "The weights can be read in 4-bit (fastest), in 8-bit for the most sensitive parts (standard), or in 8-bit for all "
     "attention parts (best quality, slower).",
     {"fast": ("Fastest (all 4-bit)", "decode_fast"), "standard": ("Standard", None), "precise": ("Precise", "decode_precise")}),
    ("sampling", "Sampling with temperature > 0",
     "Exact: the same seed gives exactly the same answer, whether or not the engine drafts tokens ahead (speculative "
     "decoding). Fast: a little faster, but the answers depend on the drafts.",
     {"exact": ("Exact", None), "fast": ("Fast", "sampling_fast")}),
]
USES = {   # purpose -> (label, suggested choices)
    "chat": ("Chat and general questions", {"prefill": "fast", "decode": "standard", "sampling": "exact"}),
    "agent": ("Coding agent / tools (tool calling)", {"prefill": "fast", "decode": "precise", "sampling": "exact"}),
    "docs": ("Long documents", {"prefill": "fast", "decode": "precise", "sampling": "exact"}),
    "many": ("Many concurrent users", {"prefill": "fast", "decode": "standard", "sampling": "exact"}),
}


# ---- cluster configuration (cluster.env + environment variables) ----
def cluster_config():
    """Load ~/.config/slipstream/cluster.env merged with process environment (env wins)."""
    cfg = {}
    path = os.environ.get("SLIPSTREAM_CLUSTER_ENV") or CLUSTER_ENV_PATH
    try:
        with open(os.path.expanduser(path)) as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                if k.startswith("export "):
                    k = k[len("export "):].strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                cfg[k] = v
    except OSError:
        pass
    for k, v in os.environ.items():
        if k.startswith("SLIPSTREAM_"):
            cfg[k] = v
    return cfg


def follower_host():
    """SSH host/IP of the second Spark (empty string on a single-Spark setup)."""
    c = cluster_config()
    return (c.get("SLIPSTREAM_FOLLOWER") or c.get("SLIPSTREAM_FOLLOWER_IP") or "").strip()


def leader_ip():
    """Leader Spark IP on the direct link (empty string on a single-Spark setup)."""
    return cluster_config().get("SLIPSTREAM_LEADER_IP", "").strip()


def remote_dir():
    """Path to the slipstream checkout on the second Spark (unexpanded ~ for remote shell)."""
    c = cluster_config()
    val = (c.get("SLIPSTREAM_REMOTE_DIR") or c.get("SLIPSTREAM_DIR") or "").strip()
    if val:
        return val
    home = os.path.expanduser("~")
    if ROOT.startswith(home + os.sep):
        return "~/" + os.path.relpath(ROOT, home)
    return "~/slipstream"


FOLLOWER = follower_host()   # compatibility attribute (prefer follower_host() for live reads)


# ---- registry / saved choices ----
def registry():
    with open(os.path.join(HERE, "models.json")) as f:
        return json.load(f)["models"]


def conf_path(model):
    return os.path.join(CONF_DIR, model + ".json")


def load_conf(model):
    try:
        with open(conf_path(model)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def default_conf(m, prof="balanced"):
    """Choices of a profile without questions (the router, --profile)."""
    return {"profile": prof, "context": m["max_context"], "slots": m.get("default_slots", 2),
            "choices": dict(m["profiles"][prof])}


def save_conf(model, conf):
    os.makedirs(CONF_DIR, exist_ok=True)
    with open(conf_path(model), "w") as f:
        json.dump(conf, f, indent=2, ensure_ascii=False)


def expand(v):
    """~ and a glob (HF snapshot dirs) in a registry path value; the first match."""
    v = os.path.expanduser(v)
    if any(c in v for c in "*?["):
        hits = sorted(glob.glob(v))
        if hits:
            return hits[0]
    return v


def engine_env(m, conf, tp2=None):
    """The VE_* settings of the saved choices."""
    env = dict(m.get("base_env", {}))
    for key, choice in conf["choices"].items():
        if key in m["options"]:
            env.update(m["options"][key][choice]["env"])
    env = {k: expand(v) if v.startswith("~") else v for k, v in env.items()}
    env["VE_SLOTS"] = str(conf["slots"])
    env["VE_MAX_POS"] = str(conf["context"])
    if "VE_DECODE_GB" not in env:
        gb = m.get("decode_gb_tp2" if tp2 else "decode_gb_tp1") or m.get("decode_gb_tp2") or m.get("decode_gb_tp1")
        if gb:
            env["VE_DECODE_GB"] = str(gb)
    return env


# ---- hardware detection ----
def two_sparks(m):
    """True when a second Spark is configured, answers SSH, and holds this model's rank-1 weights."""
    w = m.get("weights_tp2")
    follower = follower_host()
    if not w or not follower:
        return False
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", follower, f"test -d {w}_r1"],
                       stdin=subprocess.DEVNULL, capture_output=True)
    return r.returncode == 0 and os.path.isdir(os.path.expanduser(w + "_r0"))


# ---- questions ----
def ask(prompt, options, default=0):
    """options: list of (key, label, detail); returns the chosen key."""
    print(f"\n{prompt}")
    for i, (_, label, detail) in enumerate(options):
        mark = " (recommended)" if i == default else ""
        print(f"  {i + 1}) {label}{mark}")
        if detail:
            print(f"     {detail}")
    while True:
        a = input(f"Choose 1-{len(options)} [{default + 1}]: ").strip()
        if not a:
            return options[default][0]
        if a.isdigit() and 1 <= int(a) <= len(options):
            return options[int(a) - 1][0]
        print("  Type a number from the list.")


def ask_text(prompt, default=""):
    suffix = f" [{default}]" if default else ""
    ans = input(f"{prompt}{suffix}: ").strip()
    return ans if ans else default


def setup_cluster():
    """Interactive first-time cluster & router setup (~/.config/slipstream/cluster.env & router.json)."""
    cur = cluster_config()
    print("=== Slipstream setup ===")
    print("This creates ~/.config/slipstream/cluster.env and optionally ~/.config/slipstream/router.json.")
    topo = ask("How many DGX Sparks will you run on?", [
        ("1", "One DGX Spark (TP1)", "Runs models that fit on one 128 GB Spark (Qwen4-35B-A3B, Qwen3.8-27B, Inkling-2-Mini, Qwen3.8-Flash-Next, GLM-5.3-Flash-2.5bpw)."),
        ("2", "Two DGX Sparks (TP2 + dual-Spark router)", "Full tensor parallelism over the 200 GbE link, plus side-by-side 1-node models."),
    ], default=1 if (cur.get("SLIPSTREAM_FOLLOWER") or cur.get("SLIPSTREAM_FOLLOWER_IP")) else 0)

    lines = ["# Slipstream cluster configuration (sourced by server/*.sh and read by server/slipstream.py)"]
    follower = ""
    if topo == "2":
        print("\nEnter the IP addresses of the 200 GbE direct link between your two Sparks:")
        lip = ask_text("  Leader Spark IP (this machine)", cur.get("SLIPSTREAM_LEADER_IP", "192.168.100.10"))
        follower = ask_text("  Follower Spark SSH host / IP", cur.get("SLIPSTREAM_FOLLOWER", "192.168.100.11"))
        ib_port = ask("Which ConnectX-7 port connects the two Sparks? (check `ibv_devinfo`)", [
            ("rocep1s0f1,roceP2p1s0f1", "Port 1 — rocep1s0f1,roceP2p1s0f1 (enp1s0f1np1)", None),
            ("rocep1s0f0,roceP2p1s0f0", "Port 0 — rocep1s0f0,roceP2p1s0f0 (enp1s0f0np0)", None),
            ("custom", "Custom device list", None),
        ], default=1 if "f0" in cur.get("SLIPSTREAM_IB_DEV", "") else 0)
        if ib_port == "custom":
            ib_dev = ask_text("  RoCE verbs device(s) (comma-separated)", cur.get("SLIPSTREAM_IB_DEV", "rocep1s0f1,roceP2p1s0f1"))
            net_if = ask_text("  Network interface name (for media TP2)", cur.get("SLIPSTREAM_NET_IF", "enp1s0f1np1"))
        else:
            ib_dev = ib_port
            net_if = "enp1s0f0np0" if "f0" in ib_port else "enp1s0f1np1"
        rdir = ask_text("  Repo path on the follower Spark", remote_dir())
        lines += [
            f"SLIPSTREAM_LEADER_IP={lip}",
            f"SLIPSTREAM_FOLLOWER={follower}",
            f"SLIPSTREAM_IB_DEV={ib_dev}",
            f"SLIPSTREAM_NET_IF={net_if}",
            f"SLIPSTREAM_REMOTE_DIR={rdir}",
        ]
        print(f"\nChecking passwordless SSH to {follower} ...", end=" ", flush=True)
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", follower, "true"],
                           stdin=subprocess.DEVNULL, capture_output=True)
        if r.returncode == 0:
            print("OK")
        else:
            print("FAILED")
            print(f"  Tip: set up key-based SSH before starting TP2 models:  ssh-copy-id {follower}")
    else:
        lines += [
            "# Single-Spark setup (leave follower empty)",
            "SLIPSTREAM_LEADER_IP=",
            "SLIPSTREAM_FOLLOWER=",
        ]

    os.makedirs(CONF_DIR, exist_ok=True)
    with open(CLUSTER_ENV_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved {CLUSTER_ENV_PATH}")

    rconf_path = os.path.join(CONF_DIR, "router.json")
    import doctor as _doc
    _mem = _doc.parse_meminfo(_doc.Probe().read_text("/proc/meminfo"))
    _sku = _doc.classify_spark_sku(_mem["total_gb"] if _mem else None)
    if topo == "1":
        template_name = "router.64gb.example.json" if _sku == "64gb" else "router.single-spark.example.json"
        if _sku in ("64gb", "128gb"):
            print(f"Detected {_sku.upper()} DGX Spark -> selecting server/{template_name}")
    else:
        template_name = "router.json"
    write_router = ask(f"Write starter router config to {rconf_path}?", [
        ("yes", f"Yes (from server/{template_name})", "router.py uses ~/.config/slipstream/router.json automatically when present."),
        ("no", "No, I will manage router.json myself", None),
    ], default=0)
    if write_router == "yes":
        with open(os.path.join(HERE, template_name)) as f:
            rcfg = json.load(f)
        if topo == "2" and follower:
            rcfg["node_hosts"] = {"spark1": None, "spark2": follower}
        with open(rconf_path, "w") as f:
            json.dump(rcfg, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"Saved {rconf_path}")

    print("\nNext steps:")
    print("  1. Convert at least one model into ~/vmodels/ (see README.md).")
    print("  2. Start the router:  bash server/router-ctl.sh start")
    print("     or serve one model: python server/slipstream.py")


def configure(model, m):
    meas = m.get("measured", {})
    print(f"\n=== {m['title']} ===")
    if meas.get("tool_eval"):
        print(f"Measured: {meas['tool_eval']}.")
    opts = [(k, f"{PROFILE_TEXT[k][0]}", PROFILE_TEXT[k][1]) for k in ("balanced", "fast", "precise")]
    opts.append(("advanced", "Advanced", "Answer a few questions about use, context length and precision."))
    prof = ask("How should the model run?", opts)
    max_ctx = m["max_context"]
    conf = {"profile": prof, "context": max_ctx, "slots": m.get("default_slots", 2)}
    if prof != "advanced":
        conf["choices"] = dict(m["profiles"][prof])
        return conf
    use = ask("What will the model mostly be used for?", [(k, v[0], None) for k, v in USES.items()])
    suggested = USES[use][1]
    ctxs = [c for c in (16384, 32768, 65536, 131072, 262144) if c <= max_ctx]
    conf["context"] = int(ask("How long are conversations/documents (prompt + answer)? A longer context uses more memory.",
                              [(str(c), f"{c // 1024}k tokens", None) for c in ctxs], default=len(ctxs) - 1))
    slot_opts = [("1", "1 at a time", "The most memory for the one conversation."),
                 ("2", "2 at once", "Good for one user with an agent + chat."),
                 ("4", "4 at once", "Several users; each conversation gets a little slower when they run together.")]
    conf["slots"] = int(ask("How many conversations should be able to run at once?", slot_opts,
                            default=2 if use == "many" else 1))
    conf["choices"] = {}
    for key, title, text, choices in QUESTIONS:
        if key not in m["options"]:
            continue
        print(f"\n{title}\n  {text}")
        items = []
        for c, (label, mk) in choices.items():
            if c in m["options"][key]:
                items.append((c, label, ("Measured: " + meas[mk]) if mk and meas.get(mk) else None))
        if not items:
            continue
        keys_present = [c for c, _, _ in items]
        default = keys_present.index(suggested[key]) if suggested[key] in keys_present else 0
        conf["choices"][key] = ask("Choose:", items, default=default)
    if "drafter" in m["options"]:
        print("\nDraft model (guesses several tokens at a time)\n  MTP is the model's own and may be used commercially. "
              "DFlash2 is faster at temperature 0, but its licence allows non-commercial use only.")
        conf["choices"]["drafter"] = ask("Choose:", [("mtp", "MTP (standard)", None),
                                                      ("dflash2", "DFlash2 (non-commercial use only)", meas.get("drafter_dflash2"))])
    return conf


def describe(model, m, conf):
    prof = PROFILE_TEXT.get(conf["profile"], ("Advanced",))[0]
    ch = ", ".join(f"{k} {v}" for k, v in conf["choices"].items())
    detail = f" ({ch})" if ch else ""
    print(f"{m['title']}: profile {prof}{detail}; context {conf['context'] // 1024}k, {conf['slots']} concurrent conversations")


# ---- server control ----
def status():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return None


def serve(model, m, conf, dry_run=False, host="127.0.0.1"):
    tp2 = two_sparks(m)
    env = engine_env(m, conf, tp2=tp2)
    if not tp2 and not m.get("weights_tp1"):
        follower = follower_host()
        if not follower:
            sys.exit(f"{m['title']} needs two Sparks (TP2), but no follower Spark is configured.\n"
                     f"Run `python server/slipstream.py setup` or set SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER.")
        sys.exit(f"{m['title']} needs two Sparks, but the second Spark ({follower}) does not answer "
                 f"or lacks the weights {m['weights_tp2']}_r1.")
    w = m["weights_tp2"] if tp2 else m["weights_tp1"]
    w_exp = os.path.expanduser(w)
    if not dry_run:
        need_dir = w_exp + "_r0" if tp2 else w_exp
        if not os.path.isdir(need_dir):
            sys.exit(f"Weights directory not found: {need_dir}\n"
                     f"Convert the model first (see README.md -> Weights) or update server/models.json.")
    args = ["--snapshot", m["snapshot"], "--model-name", m["served_name"], "--arena-gb", str(m["arena_gb"]),
            "--port", str(PORT), "--host", host]
    cmd = ["bash", os.path.join(HERE, "ctl.sh")] + (["start-tp2", w_exp] if tp2 else
                                                    ["start", "--weights", w_exp]) + args
    print(f"Starting on {'two Sparks' if tp2 else 'one Spark'}: " + " ".join(f"{k}={v}" for k, v in sorted(env.items())))
    if dry_run:
        print(" ".join(cmd))
        return
    subprocess.run(["bash", os.path.join(HERE, "ctl.sh"), "stop"], stdin=subprocess.DEVNULL)
    r = subprocess.run(cmd, env={**os.environ, **env}, stdin=subprocess.DEVNULL)
    if r.returncode == 0:
        where = "127.0.0.1" if host == "127.0.0.1" else "this machine's address"
        print(f"Ready: http://{where}:{PORT}/v1 (OpenAI-compatible, model \"{m['served_name']}\")")
    sys.exit(r.returncode)


def pick_model(reg, name):
    if name:
        key = name.lower()
        if key not in reg:
            sys.exit(f"Unknown model '{name}'. Known models: {', '.join(reg)}")
        return key
    return ask("Which model do you want to start?", [(k, v["title"], None) for k, v in reg.items()])


# model_key -> (hf_repo, extra_hf_repos_for_tok_or_drafter, local_base, r0_extras, r1_extras, tp1_extras)
HF_PREPACKED = {
    "glm-5.3-flash": (
        "Interactify/GLM-5.3-Flash-Slipstream",
        (("nvidia/GLM-5.3-Flash-NVFP4", ("--exclude", "*.safetensors")),),
        "~/vmodels",
        ("x3o_tp2_r0/*", "glm53_vision/*", "glm53_steer.vsteer"),
        ("x3o_tp2_r1/*",),
        (),
    ),
    "deepseek-v4.1-flash": (
        "Interactify/DeepSeek-V4.1-Flash-Slipstream",
        (),
        "~/dsv41",
        ("x3_1017_r0/*", "dsp_1017_r0/*", "head4_1017_r0/*", "dx3_1017_r0/*", "vision1017/*", "orig/*", "dsv41_steer.vsteer"),
        ("x3_1017_r1/*", "dsp_1017_r1/*", "head4_1017_r1/*", "dx3_1017_r1/*"),
        (),
    ),
    "deepseek-v4.1-flash-1214": (
        "Interactify/DeepSeek-V4.1-Flash-Slipstream",
        (),
        "~/dsv41",
        ("x3_1214_r0/*", "dsp_1214_r0/*", "dspx3_1214_r0/*", "head4_1214_r0/*", "dx3_1214_r0/*", "vision1214/*", "orig1214/*", "dsv41_1214_steer.vsteer"),
        ("x3_1214_r1/*", "dsp_1214_r1/*", "dspx3_1214_r1/*", "head4_1214_r1/*", "dx3_1214_r1/*"),
        (),
    ),
    "qwen3.8-flash-next": (
        "Interactify/Qwen3.8-Flash-Next-Slipstream",
        (("Qwen/Qwen3.8-Flash-Next", ("--exclude", "*.safetensors")),),
        "~/vmodels",
        ("qwen38_vision/*", "qwen38fn_steer.vsteer"),
        (),
        ("qwen38_vision/*", "qwen38fn_steer.vsteer"),
    ),
    "qwen3.8-27b": (
        "Interactify/Qwen3.8-27B-Slipstream",
        (("Qwen/Qwen3.8-27B", ("--exclude", "*.safetensors")),),
        "~/vmodels",
        ("qwen38_27b_vision/*", "qwen38_27b_steer.vsteer"),
        (),
        ("qwen38_27b_vision/*", "qwen38_27b_steer.vsteer"),
    ),
    "qwen4-35b-a3b": (
        "Interactify/Qwen4-35B-A3B-Slipstream",
        (),
        "~/vmodels",
        ("qwen4_35b_pq/*", "qwen4_35b_vision/*", "qwen4_35b_steer.vsteer"),
        (),
        ("qwen4_35b_pq/*", "qwen4_35b_vision/*", "qwen4_35b_steer.vsteer"),
    ),
    "muse-glimmer-1.5": (
        "Interactify/Muse-Glimmer-1.5-30B-Slipstream",
        (
            ("meta-models/Muse-Glimmer-1.5-30B-NVFP4", ("--exclude", "*.safetensors")),
            ("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", ()),
        ),
        "~/vmodels",
        ("glimmer15_vision/*",),
        (),
        ("glimmer15_vision/*",),
    ),
    "inkling-2-mini": (
        "Interactify/Inkling-2-Mini-Slipstream",
        (),
        "~/vmodels",
        (),
        (),
        ("inkling2_mini_orig/*",),
    ),
    "nemochonk-nano-95b": (
        "Interactify/NemoChonk-Nano-95B-Slipstream",
        (),
        "~/vmodels",
        (),
        (),
        (),
    ),
    "nemochonk-flash-422b": (
        "Interactify/NemoChonk-Flash-422B-Slipstream",
        (),
        "~/vmodels",
        (),
        (),
        (),
    ),
}


def pull_model(model, m, dry_run=False):
    """Download pre-converted Slipstream weights + tokenizer for 1-Spark or 2-Spark (including rank 1 on follower).

    Always includes root `config.json` on rank 0 / single-Spark so Hugging Face records the download.
    """
    info = HF_PREPACKED.get(model)
    if not info:
        sys.exit(f"No pre-converted HF repo registered for '{model}'. Convert with engine/tools/ (see README.md).")
    hf_repo, extra_repos, local_base, r0_extras, r1_extras, tp1_extras = info
    follower = follower_host()
    use_tp2 = bool(follower and m.get("weights_tp2"))
    w = m["weights_tp2"] if use_tp2 else m.get("weights_tp1")
    if not w:
        sys.exit(f"{m['title']} requires 2 Sparks (TP2), but no follower Spark is configured (`slipstream setup`).")
    subdir = os.path.basename(w)
    local_dir = os.path.expanduser(local_base)
    hf_bin = os.path.expanduser("~/slipstream-venv/bin/hf")
    if not os.path.exists(hf_bin):
        hf_bin = "hf"
    cmds = []
    if use_tp2:
        r0_inc = ["config.json", f"{subdir}_r0/*", *r0_extras]
        r1_inc = [f"{subdir}_r1/*", *r1_extras]
        cmds.append([hf_bin, "download", hf_repo, "--local-dir", local_dir, "--include", *r0_inc])
        r1_quoted = " ".join(f"'{p}'" for p in r1_inc)
        cmds.append(["ssh", follower, f"{hf_bin} download {hf_repo} --local-dir {local_base} --include {r1_quoted}"])
    else:
        tp1_inc = ["config.json", f"{subdir}/*", *tp1_extras]
        cmds.append([hf_bin, "download", hf_repo, "--local-dir", local_dir, "--include", *tp1_inc])
    for extra_repo, extra_flags in extra_repos:
        cmds.append([hf_bin, "download", extra_repo, *extra_flags])
    print(f"Pulling {m['title']} ({'TP2 on 2 Sparks' if use_tp2 else 'TP1 on 1 Spark'}) from {hf_repo}:")
    for c in cmds:
        print("  $", " ".join(c))
        if not dry_run:
            r = subprocess.run(c)
            if r.returncode != 0:
                sys.exit(r.returncode)
    if not dry_run and model == "inkling-2-mini":
        orig = os.path.join(local_dir, "inkling2_mini_orig")
        hf_dst = os.path.join(local_dir, "inkling2_mini_hf")
        if os.path.isdir(orig) and not os.path.exists(hf_dst):
            os.symlink(orig, hf_dst)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "quant":
        sys.path.insert(0, os.path.join(ROOT, "engine", "tools"))
        import slipstream_quant
        sys.exit(slipstream_quant.main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "bench":
        sys.path.insert(0, os.path.join(ROOT, "bench"))
        import gate
        sys.exit(gate.main(sys.argv[2:]))
    if len(sys.argv) >= 2 and sys.argv[1] == "hf-stats":
        sys.path.insert(0, os.path.join(ROOT, "engine", "tools"))
        import publish_hf_cards
        sys.argv = [sys.argv[0], "--stats", *sys.argv[2:]]
        sys.exit(publish_hf_cards.main())
    if len(sys.argv) >= 2 and sys.argv[1] == "version":
        sys.exit(ss_version.main(sys.argv[2:]))
    ap = argparse.ArgumentParser(description="slipstream launcher")
    ap.add_argument("-V", "--version", action="version", version=f"slipstream {ss_version.get_version()}")
    ap.add_argument("cmd", nargs="?", default="serve",
                    choices=["setup", "doctor", "pull", "serve", "configure", "show", "stop", "status", "models", "version"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--profile", choices=list(PROFILES), metavar="{fast,balanced,precise}",
                    help="start without questions with this profile")
    ap.add_argument("--reconfigure", action="store_true", help="answer the questions again before starting")
    ap.add_argument("--dry-run", action="store_true", help="show the settings and the command, start nothing")
    ap.add_argument("--network", action="store_true", help="listen on every interface (the local network; no "
                    "authentication), not only on this machine")
    ap.add_argument("--json", action="store_true", help="machine-readable JSON output (doctor)")
    ap.add_argument("--quick", action="store_true", help="skip slower probes (doctor)")
    a = ap.parse_args()
    if a.cmd == "setup":
        setup_cluster()
        return
    if a.cmd == "doctor":
        import doctor
        doc_args = ["--port", str(PORT)]
        if a.json:
            doc_args.append("--json")
        if a.quick:
            doc_args.append("--quick")
        sys.exit(doctor.main(doc_args))
    reg = registry()
    if a.cmd == "pull":
        model = pick_model(reg, a.model)
        pull_model(model, reg[model], dry_run=a.dry_run)
        return
    if a.cmd == "models":
        for k, v in reg.items():
            modes = "/".join(m for m, f in (("TP1", v.get("weights_tp1")), ("TP2", v.get("weights_tp2"))) if f)
            present = []
            if v.get("weights_tp1") and os.path.isdir(os.path.expanduser(v["weights_tp1"])):
                present.append("TP1")
            if v.get("weights_tp2") and os.path.isdir(os.path.expanduser(v["weights_tp2"] + "_r0")):
                present.append("TP2")
            state = f"[installed: {'/'.join(present)}]" if present else "[not converted]"
            print(f"{k:22s} {v['title']:28s} {modes:7s} {state}")
        return
    if a.cmd == "status":
        s = status()
        print(f"Running: {s}" if s else "No model is running.")
        return
    if a.cmd == "stop":
        subprocess.run(["bash", os.path.join(HERE, "ctl.sh"), "stop"], stdin=subprocess.DEVNULL)
        return
    model = pick_model(reg, a.model)
    m = reg[model]
    conf = load_conf(model)
    if a.cmd == "show":
        if not conf:
            sys.exit(f"No saved choices for {m['title']} yet (slipstream configure {model}).")
        describe(model, m, conf)
        print(" ".join(f"{k}={v}" for k, v in sorted(engine_env(m, conf).items())))
        return
    if a.profile:
        prof = PROFILES[a.profile]
        conf = default_conf(m, prof)
    elif a.cmd == "configure" or a.reconfigure or not conf:
        if not sys.stdin.isatty():
            sys.exit("No saved choices and no terminal to ask in: use --profile fast|balanced|precise.")
        conf = configure(model, m)
        save_conf(model, conf)
        print(f"\nSaved in {conf_path(model)} (change with: slipstream configure {model}).")
    describe(model, m, conf)
    if a.cmd == "configure":
        return
    serve(model, m, conf, a.dry_run, "0.0.0.0" if a.network else "127.0.0.1")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        sys.exit(130)
