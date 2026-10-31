#!/usr/bin/env python3
"""slipstream launcher: starts a model with settings the user chose once, explained in plain words.

    slipstream                   choose a model and start it (asks the first time, then remembers)
    slipstream serve MODEL [--profile fast|balanced|precise] [--reconfigure] [--network]
    slipstream configure MODEL   answer the questions again
    slipstream show MODEL        the saved choices and the engine settings they give
    slipstream stop | status | models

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
CONF_DIR = os.path.expanduser("~/.config/slipstream")
FOLLOWER = "192.168.100.11"   # second Spark (ctl.sh CHAP)
PORT = 8080

PROFILES = {   # user-facing name -> registry key (the Danish names of earlier versions still work)
    "fast": "fast", "balanced": "balanced", "precise": "precise",
    "hurtigst": "fast", "balanceret": "balanced", "praecis": "precise",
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


def engine_env(m, conf):
    """The VE_* settings of the saved choices."""
    env = dict(m.get("base_env", {}))
    for key, choice in conf["choices"].items():
        if key in m["options"]:
            env.update(m["options"][key][choice]["env"])
    env = {k: expand(v) if v.startswith("~") else v for k, v in env.items()}
    env["VE_SLOTS"] = str(conf["slots"])
    env["VE_MAX_POS"] = str(conf["context"])
    return env


# ---- hardware detection ----
def two_sparks(m):
    """True when the second Spark answers and holds this model's rank-1 weights."""
    w = m.get("weights_tp2")
    if not w:
        return False
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", FOLLOWER, f"test -d {w}_r1"],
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


def configure(model, m):
    meas = m.get("measured", {})
    print(f"\n=== {m['title']} ===")
    if meas.get("tool_eval"):
        print(f"Measured: {meas['tool_eval']}.")
    opts = [(k, f"{PROFILE_TEXT[k][0]}", PROFILE_TEXT[k][1]) for k in ("balanced", "fast", "precise")]
    opts.append(("advanced", "Advanced", "Answer a few questions about use, context length and precision."))
    prof = ask("How should the model run?", opts)
    max_ctx = m["max_context"]
    conf = {"profile": prof, "context": max_ctx, "slots": 2}
    if prof != "advanced":
        conf["choices"] = dict(m["profiles"][prof])
        return conf
    use = ask("What will the model mostly be used for?", [(k, v[0], None) for k, v in USES.items()])
    suggested = USES[use][1]
    ctxs = [c for c in (16384, 32768, 65536, 131072) if c <= max_ctx]
    conf["context"] = int(ask("How long are conversations/documents (prompt + answer)? A longer context uses more memory.",
                              [(str(c), f"{c // 1024}k tokens", None) for c in ctxs], default=len(ctxs) - 1))
    slot_opts = [("1", "1 at a time", "The most memory for the one conversation."),
                 ("2", "2 at once", "Good for one user with an agent + chat."),
                 ("4", "4 at once", "Several users; each conversation gets a little slower when they run together.")]
    conf["slots"] = int(ask("How many conversations should be able to run at once?", slot_opts,
                            default=2 if use == "many" else 1))
    conf["choices"] = {}
    for key, title, text, choices in QUESTIONS:
        print(f"\n{title}\n  {text}")
        items = []
        for c, (label, mk) in choices.items():
            items.append((c, label, ("Measured: " + meas[mk]) if mk and meas.get(mk) else None))
        default = [c for c, _, _ in items].index(suggested[key])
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
    print(f"{m['title']}: profile {prof} ({ch}); context {conf['context'] // 1024}k, {conf['slots']} concurrent conversations")


# ---- server control ----
def status():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return None


def serve(model, m, conf, dry_run=False, host="127.0.0.1"):
    env = engine_env(m, conf)
    tp2 = two_sparks(m)
    if not tp2 and not m.get("weights_tp1"):
        sys.exit(f"{m['title']} needs two Sparks, but the second Spark ({FOLLOWER}) does not answer "
                 f"or lacks the weights {m['weights_tp2']}_r1.")
    w = m["weights_tp2"] if tp2 else m["weights_tp1"]
    args = ["--snapshot", m["snapshot"], "--model-name", m["served_name"], "--arena-gb", str(m["arena_gb"]),
            "--port", str(PORT), "--host", host]
    cmd = ["bash", os.path.join(HERE, "ctl.sh")] + (["start-tp2", os.path.expanduser(w)] if tp2 else
                                                    ["start", "--weights", os.path.expanduser(w)]) + args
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


def main():
    ap = argparse.ArgumentParser(description="slipstream launcher")
    ap.add_argument("cmd", nargs="?", default="serve", choices=["serve", "configure", "show", "stop", "status", "models"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--profile", choices=list(PROFILES), metavar="{fast,balanced,precise}",
                    help="start without questions with this profile")
    ap.add_argument("--reconfigure", action="store_true", help="answer the questions again before starting")
    ap.add_argument("--dry-run", action="store_true", help="show the settings and the command, start nothing")
    ap.add_argument("--network", action="store_true", help="listen on every interface (the local network; no "
                    "authentication), not only on this machine")
    a = ap.parse_args()
    reg = registry()
    if a.cmd == "models":
        for k, v in reg.items():
            print(f"{k:22s} {v['title']}")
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
