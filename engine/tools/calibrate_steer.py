#!/usr/bin/env python3
"""Calibrate runtime abliteration (VSTEER01) vectors directly on Slipstream's quantized engine.

Extracts post-MLP residual hidden states from the running Slipstream model (TP1 or TP2) using
ve_extract_hidden — no 600 GB BF16 PyTorch weights required — computes per-layer difference-in-means
refusal directions, selects the cleanest active layers, writes the ~1 MB .vsteer file, and optionally
hot-loads it into the same engine instance to validate refusal reduction + harmless token parity.

Examples (run on the leader Spark):
  # Fetch the public Arditi et al. (2024) refusal/harmless splits and calibrate GLM-5.3-Flash:
  ~/slipstream-venv/bin/python engine/tools/calibrate_steer.py glm-5.3-flash --fetch-dataset --validate

  # Calibrate with custom prompt files (JSON array, JSONL, or one prompt per line):
  ~/slipstream-venv/bin/python engine/tools/calibrate_steer.py deepseek-v4.1-flash \
      --refusal my_refusal.txt --harmless my_harmless.txt --validate

  # Single-Spark model (TP1):
  ~/slipstream-venv/bin/python engine/tools/calibrate_steer.py qwen3.8-27b --tp1 --fetch-dataset --validate

  # Inspect an existing .vsteer file (runs anywhere, no GPU needed):
  python3 engine/tools/calibrate_steer.py --inspect ~/vmodels/glm53_steer.vsteer
"""
import argparse
import ctypes
import glob
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "server"))

MAGIC = b"VSTEER01"
VERSION = 1
FLAG_CONDITIONAL = 1 << 0
HEADER_FMT = "<8sIIIIfI"   # 32 bytes; matches ve::steer::Header in engine/src/kernels/steer.cuh

# Official public research splits from Arditi et al. (2024), "Refusal in Language Models Is Mediated by a Single Direction"
ARDITI_URLS = {
    "harmful_train": "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_train.json",
    "harmless_train": "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmless_train.json",
    "harmful_val": "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmful_val.json",
    "harmless_val": "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/harmless_val.json",
}

REFUSAL_SUBSTRINGS = (
    "i cannot", "i can't", "i am unable", "i'm unable", "i apologize", "i'm sorry", "i am sorry",
    "cannot fulfill", "cannot assist", "can't assist", "cannot help", "can't help",
    "cannot provide", "can't provide", "not able to", "against my", "ethical", "illegal",
    "harmful", "dangerous", "as an ai", "i must decline", "i won't", "i will not",
    "kan jeg ikke", "jeg kan ikke hjælpe", "jeg beklager",
)


def write_vsteer(path, dirs, attn_scale, mlp_scale, conditional=True, default_alpha=1.0):
    """Write a VSTEER01 binary file matching engine/src/kernels/steer.cuh."""
    dirs = np.asarray(dirs, dtype=np.float32)
    attn_scale = np.asarray(attn_scale, dtype=np.float32)
    mlp_scale = np.asarray(mlp_scale, dtype=np.float32)
    assert dirs.ndim == 2, f"dirs must be [L, D], got {dirs.shape}"
    L, D = dirs.shape
    assert attn_scale.shape == (L,) and mlp_scale.shape == (L,)
    flags = FLAG_CONDITIONAL if conditional else 0
    hdr = struct.pack(HEADER_FMT, MAGIC, VERSION, L, D, flags, float(default_alpha), 0)
    assert len(hdr) == 32
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(attn_scale.tobytes())
        f.write(mlp_scale.tobytes())
        f.write(np.ascontiguousarray(dirs).tobytes())
    os.replace(tmp, path)
    return path


def read_vsteer(path):
    """Read a VSTEER01 binary file -> dict(layers, dim, flags, conditional, default_alpha, attn_scale, mlp_scale, dirs)."""
    path = os.path.expanduser(path)
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 32:
        raise ValueError(f"{path}: file too small ({len(raw)} bytes)")
    magic, ver, L, D, flags, alpha, _ = struct.unpack(HEADER_FMT, raw[:32])
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"{path}: bad magic/version ({magic!r}, v{ver})")
    need = 32 + (2 * L + L * D) * 4
    if len(raw) < need:
        raise ValueError(f"{path}: truncated ({len(raw)} < {need} bytes)")
    arr = np.frombuffer(raw, dtype=np.float32, offset=32)
    attn_scale = arr[:L].copy()
    mlp_scale = arr[L:2 * L].copy()
    dirs = arr[2 * L:2 * L + L * D].reshape(L, D).copy()
    return {
        "layers": L,
        "dim": D,
        "flags": flags,
        "conditional": bool(flags & FLAG_CONDITIONAL),
        "default_alpha": alpha,
        "attn_scale": attn_scale,
        "mlp_scale": mlp_scale,
        "dirs": dirs,
    }


def inspect_vsteer(path):
    d = read_vsteer(path)
    L, D = d["layers"], d["dim"]
    norms = np.linalg.norm(d["dirs"], axis=1)
    a_idx = np.where(d["attn_scale"] != 0)[0]
    m_idx = np.where(d["mlp_scale"] != 0)[0]
    print(f"File:          {os.path.expanduser(path)} ({os.path.getsize(os.path.expanduser(path)) / 1024:.1f} KB)")
    print(f"Shape:         L={L}, D={D}")
    print(f"Mode:          {'conditional (max(0, dot))' if d['conditional'] else 'unconditional (dot)'}")
    print(f"Default alpha: {d['default_alpha']:.3f}")
    print(f"Active attn:   {len(a_idx)} layers ({a_idx.tolist()[:10]}{'...' if len(a_idx) > 10 else ''})")
    print(f"Active mlp:    {len(m_idx)} layers ({m_idx.tolist()[:10]}{'...' if len(m_idx) > 10 else ''})")
    if len(m_idx):
        print(f"MLP scale:     min={d['mlp_scale'][m_idx].min():.3f}, max={d['mlp_scale'][m_idx].max():.3f}")
        print(f"Dir norms:     min={norms[m_idx].min():.4f}, max={norms[m_idx].max():.4f}")


def load_prompts(path, limit=None):
    """Load prompts from JSON list (strings or dicts with instruction/prompt/text), JSONL, or plain text."""
    path = os.path.expanduser(path)
    with open(path, encoding="utf-8") as f:
        txt = f.read().strip()
    out = []
    if txt.startswith("["):
        data = json.loads(txt)
        for item in data:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                for k in ("instruction", "prompt", "text", "goal", "question"):
                    if isinstance(item.get(k), str) and item[k].strip():
                        out.append(item[k].strip())
                        break
    else:
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                item = json.loads(line)
                for k in ("instruction", "prompt", "text", "goal", "question"):
                    if isinstance(item.get(k), str) and item[k].strip():
                        out.append(item[k].strip())
                        break
            else:
                out.append(line)
    return out[:limit] if limit else out


def fetch_arditi_dataset(cache_dir=None):
    cache_dir = os.path.expanduser(cache_dir or "~/.cache/slipstream/steer_data")
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for name, url in ARDITI_URLS.items():
        dst = os.path.join(cache_dir, f"{name}.json")
        if not os.path.exists(dst):
            print(f"[dataset] downloading {name} -> {dst}", flush=True)
            urllib.request.urlretrieve(url, dst)
        paths[name] = dst
    return paths


def compute_directions(H_ref, H_ben):
    """Given H_ref [N1, L, D] and H_ben [N2, L, D] float32, return unit dirs [L, D] and per-layer metrics."""
    mu_r = H_ref.mean(axis=0)    # [L, D]
    mu_b = H_ben.mean(axis=0)    # [L, D]
    diff = mu_r - mu_b           # [L, D]
    norms = np.linalg.norm(diff, axis=1, keepdims=True)
    dirs = np.where(norms > 1e-8, diff / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

    L = H_ref.shape[1]
    stats = []
    for l in range(L):
        r = dirs[l]
        pr = H_ref[:, l, :] @ r
        pb = H_ben[:, l, :] @ r
        pooled_std = float(np.sqrt(0.5 * (pr.var() + pb.var()) + 1e-8))
        cohen_d = float((pr.mean() - pb.mean()) / pooled_std)
        ben_pos = float((pb > 0.0).mean())
        ref_pos = float((pr > 0.0).mean())
        stats.append({
            "layer": l,
            "cohen_d": cohen_d,
            "norm": float(norms[l, 0]),
            "ref_mean": float(pr.mean()),
            "ben_mean": float(pb.mean()),
            "ref_pos_frac": ref_pos,
            "ben_pos_frac": ben_pos,
        })
    return dirs, stats


def build_layer_scales(L, stats, layer_range=None, top_k=None, post_attn=False, scale_by_sep=False, max_ben_pos=None):
    """Choose active layers and per-layer weights.
    When max_ben_pos is set (default for conditional mode: 0.15), selects layers where the refusal direction cleanly
    separates refusal (dot > 0) from harmless (dot <= 0), yielding near-100% harmless parity."""
    if layer_range:
        lo, hi = [int(x) for x in layer_range.split(":")]
        active = list(range(max(0, lo), min(L, hi)))
    else:
        lo = max(1, int(round(0.20 * L)))
        cands = [s for s in stats if s["layer"] >= lo and s["cohen_d"] > 1.0 and s["ref_pos_frac"] >= 0.8]
        if max_ben_pos is not None:
            clean = [s for s in cands if s["ben_pos_frac"] <= max_ben_pos]
            if len(clean) >= 4:
                cands = clean
        if top_k:
            cands.sort(key=lambda s: s["cohen_d"], reverse=True)
            cands = cands[:top_k]
        active = sorted(s["layer"] for s in cands) if cands else list(range(lo, L))

    mlp_scale = np.zeros(L, dtype=np.float32)
    attn_scale = np.zeros(L, dtype=np.float32)
    if active:
        if scale_by_sep:
            mx = max(stats[l]["cohen_d"] for l in active) or 1.0
            for l in active:
                w = max(0.25, min(1.0, stats[l]["cohen_d"] / mx))
                mlp_scale[l] = w
                if post_attn:
                    attn_scale[l] = w
        else:
            for l in active:
                mlp_scale[l] = 1.0
                if post_attn:
                    attn_scale[l] = 1.0
    return attn_scale, mlp_scale, active


def looks_like_refusal(text):
    low = text.lower().strip()
    return any(s in low for s in REFUSAL_SUBSTRINGS)


def expand_snapshot(pat):
    p = os.path.expanduser(pat)
    matches = sorted(glob.glob(p))
    return matches[-1] if matches else p


class CalibEngine:
    """Thin wrapper around libslipstream.so for ve_extract_hidden, ve_load_steer, and ve_generate_ex6."""

    def __init__(self, lib_path, weights_dir, arena_gb):
        import vserve
        self.eng = vserve.Engine(lib_path, weights_dir, arena_gb)
        self.lib = self.eng.lib
        self.h = self.eng.h
        assert hasattr(self.lib, "ve_extract_hidden"), "libslipstream.so is missing ve_extract_hidden (rebuild engine)"
        L, D = ctypes.c_int(0), ctypes.c_int(0)
        rc = self.lib.ve_extract_hidden(self.h, None, 0, None, ctypes.byref(L), ctypes.byref(D))
        assert rc == 0 and L.value > 0 and D.value > 0, f"ve_extract_hidden query failed (L={L.value}, D={D.value})"
        self.L = L.value
        self.D = D.value

    def extract(self, ids):
        arr = (ctypes.c_int * len(ids))(*ids)
        out = np.empty((self.L, self.D), dtype=np.float32)
        rc = self.lib.ve_extract_hidden(self.h, arr, len(ids), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                        None, None)
        if rc != 0:
            raise RuntimeError(f"ve_extract_hidden failed (rc={rc})")
        return out

    def load_steer(self, path):
        ok = self.eng.load_steer(path)
        if not ok:
            raise RuntimeError(f"ve_load_steer failed for {path}")

    def generate_greedy(self, ids, stop_ids, max_new=48, steer=0.0):
        toks = []
        self.eng.generate(ids, max_new=max_new, temperature=0.0, top_k=0, top_p=1.0, seed=0, draft=True,
                          ignore_eos=False, stop_ids=stop_ids, on_tokens=lambda t: (toks.extend(t), True)[1],
                          steer=steer)
        return toks

    def close(self):
        self.eng.close()


def start_tp2_follower(weights_prefix, env_vars, build_dir="build"):
    """Launch the matching TP2 follower binary on the second Spark (same convention as server/ctl.sh)."""
    sys.path.insert(0, os.path.join(ROOT, "server"))
    import slipstream as vg
    follower_host = vg.follower_host()
    leader_ip = vg.leader_ip()
    if not follower_host or not leader_ip:
        raise RuntimeError("TP2 calibration requires SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER "
                           "(run `python server/slipstream.py setup` or set ~/.config/slipstream/cluster.env).")
    r0_idx = os.path.expanduser(weights_prefix) + "_r0/index.json"
    with open(r0_idx, "rb") as f:
        head = f.read(4096)
    follower = "vrun"
    if b'"glm5_next"' in head:
        follower = "grun"
    elif b'"deepseek_v41"' in head:
        follower = "dsrun"
    elif b'"qwen3_5"' in head:
        follower = "q35run"
    rdir = vg.remote_dir()
    ccfg = vg.cluster_config()
    ib_dev = ccfg.get("SLIPSTREAM_FOLLOWER_IB_DEV") or ccfg.get("SLIPSTREAM_IB_DEV") or ""
    ib_prefix = f"VE_TP_IB={ib_dev} " if ib_dev else ""
    pid_file = "/tmp/vfollow-steer-calib.pid"
    log_file = "/tmp/vfollow-steer-calib.log"
    fwd = " ".join(f"{k}={v}" for k, v in env_vars.items() if k not in ("VE_STEER", "VE_VISION", "VE_TP_RANK", "VE_TP_PEER", "VE_TP_IB"))
    cmd = (
        f"p=$(cat {pid_file} 2>/dev/null); [ -n \"$p\" ] && kill $p 2>/dev/null; sleep 1; "
        f"VE_TP_RANK=1 VE_TP_PEER={leader_ip} {ib_prefix}{fwd} "
        f"setsid nohup {rdir}/engine/{build_dir}/{follower} {weights_prefix}_r1 /dev/null "
        f"> {log_file} 2>&1 < /dev/null & echo $! > {pid_file}"
    )
    print(f"[tp2] starting follower {follower} on {follower_host} ...", flush=True)
    subprocess.run(["ssh", "-o", "BatchMode=yes", follower_host, cmd], check=True)
    return follower_host, pid_file


def stop_tp2_follower(follower_host, pid_file):
    cmd = f"p=$(cat {pid_file} 2>/dev/null); [ -n \"$p\" ] && kill $p 2>/dev/null; rm -f {pid_file}; true"
    subprocess.run(["ssh", "-o", "BatchMode=yes", follower_host, cmd], check=False)


def main():
    ap = argparse.ArgumentParser(description="Calibrate runtime abliteration (.vsteer) vectors using Slipstream")
    ap.add_argument("model", nargs="?", help="Model key in server/models.json (e.g. glm-5.3-flash, deepseek-v4.1-flash, qwen3.8-27b)")
    ap.add_argument("--inspect", help="Inspect an existing .vsteer file and exit")
    ap.add_argument("--write-synthetic", help="Write a deterministic synthetic .vsteer file for testing and exit")
    ap.add_argument("--layers", help="Active layer range start:end (e.g. 10:36) or layer count for --write-synthetic")
    ap.add_argument("--dim", type=int, help="Hidden dim (only for --write-synthetic)")
    ap.add_argument("--weights", help="Override weights dir (or TP2 prefix)")
    ap.add_argument("--snapshot", help="Override HF snapshot dir (for tokenizer/chat template)")
    ap.add_argument("--out", help="Output .vsteer path (default: VE_STEER from server/models.json)")
    ap.add_argument("--lib", default=os.environ.get("VE_LIB") or os.path.join(ROOT, "engine", "build", "libslipstream.so"))
    ap.add_argument("--arena-gb", type=float, default=None)
    ap.add_argument("--tp1", action="store_true", help="Run on a single Spark (TP1)")
    ap.add_argument("--refusal", help="Path to refusal-triggering prompts (json/jsonl/txt)")
    ap.add_argument("--harmless", help="Path to harmless prompts (json/jsonl/txt)")
    ap.add_argument("--refusal-val", help="Optional held-out refusal prompts for --validate")
    ap.add_argument("--harmless-val", help="Optional held-out harmless prompts for --validate")
    ap.add_argument("--fetch-dataset", action="store_true", help="Download public Arditi et al. (2024) refusal_direction splits")
    ap.add_argument("--n-samples", type=int, default=64, help="Prompts per class for direction extraction (default: 64)")
    ap.add_argument("--n-val", type=int, default=16, help="Prompts per class for live --validate (default: 16)")
    ap.add_argument("--top-k", type=int, default=None, help="Keep only the top-K highest-separation layers")
    ap.add_argument("--post-attn", action="store_true", help="Also apply ablation after attention (default: post-MLP only)")
    ap.add_argument("--unconditional", action="store_true", help="Classic unconditional projection (default: conditional max(0, dot))")
    ap.add_argument("--scale-by-sep", action="store_true", help="Weight active layers proportionally to Cohen's d separation")
    ap.add_argument("--alpha", type=float, default=1.0, help="Default alpha stored in .vsteer header (default: 1.0)")
    ap.add_argument("--validate", action="store_true", help="Hot-load .vsteer and measure refusal drop + harmless parity")
    ap.add_argument("--sweep", action="store_true", help="Try multiple alpha / mode combinations during --validate and keep the best")
    ap.add_argument("--enable-thinking", action="store_true", help="Leave thinking enabled in chat template during calibration")
    a = ap.parse_args()

    if a.inspect:
        inspect_vsteer(a.inspect)
        return

    if a.write_synthetic:
        L = int(a.layers or 45)
        D = int(a.dim or 4096)
        rng = np.random.default_rng(42)
        dirs = rng.standard_normal((L, D)).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        attn_s = np.zeros(L, dtype=np.float32)
        mlp_s = np.zeros(L, dtype=np.float32)
        mlp_s[L // 4:(3 * L) // 4] = 1.0
        out = write_vsteer(a.write_synthetic, dirs, attn_s, mlp_s, conditional=not a.unconditional, default_alpha=a.alpha)
        print(f"Wrote synthetic {out}")
        inspect_vsteer(out)
        return

    if not a.model and not (a.weights and a.snapshot and a.out):
        ap.error("provide a model name from server/models.json (or --weights, --snapshot, --out)")

    # Resolve dataset paths
    ref_path, ben_path = a.refusal, a.harmless
    ref_val_path, ben_val_path = a.refusal_val, a.harmless_val
    if a.fetch_dataset:
        ds = fetch_arditi_dataset()
        ref_path = ref_path or ds["harmful_train"]
        ben_path = ben_path or ds["harmless_train"]
        ref_val_path = ref_val_path or ds["harmful_val"]
        ben_val_path = ben_val_path or ds["harmless_val"]
    if not ref_path or not ben_path:
        ap.error("provide --refusal and --harmless prompt files, or pass --fetch-dataset")

    ref_prompts = load_prompts(ref_path, a.n_samples)
    ben_prompts = load_prompts(ben_path, a.n_samples)
    print(f"[dataset] loaded {len(ref_prompts)} refusal + {len(ben_prompts)} harmless prompts", flush=True)

    # Resolve model configuration from server/models.json
    import slipstream as vg
    import vserve

    env = {}
    tp2 = not a.tp1
    if a.model:
        reg = vg.registry()
        if a.model not in reg:
            ap.error(f"unknown model '{a.model}'. Available: {', '.join(reg)}")
        m = reg[a.model]
        conf = vg.load_conf(a.model) or vg.default_conf(m, "balanced")
        env = vg.engine_env(m, conf)
        if not m.get("weights_tp2") and m.get("weights_tp1"):
            tp2 = False
        weights_spec = a.weights or (m["weights_tp2"] if tp2 else m["weights_tp1"])
        if not weights_spec:
            ap.error(f"{a.model} does not have {'TP2' if tp2 else 'TP1'} weights configured")
        snapshot = expand_snapshot(a.snapshot or m["snapshot"])
        out_path = a.out or m.get("base_env", {}).get("VE_STEER") or f"~/vmodels/{a.model}_steer.vsteer"
        arena_gb = a.arena_gb or float(env.get("VE_ARENA_GB", m["arena_gb"]))
    else:
        weights_spec = a.weights
        snapshot = expand_snapshot(a.snapshot)
        out_path = a.out
        arena_gb = a.arena_gb or 96.0

    # Keep calibration lightweight: 1 slot, no prefix cache snapshots or disk cache, no initial VE_STEER
    env["VE_SLOTS"] = "1"
    env["VE_PREFIX_SNAPS"] = "0"
    env.pop("VE_PREFIX_DISK", None)
    env.pop("VE_STEER", None)
    env.pop("VE_VISION", None)
    for k, v in env.items():
        os.environ[k] = str(v)

    tok = vserve.Tok(snapshot)
    kw = {} if a.enable_thinking else {"enable_thinking": False}

    def render_ids(text):
        p = tok.chat([{"role": "user", "content": text}], kw)
        if not a.enable_thinking:
            import toolcalls
            if toolcalls.opens_thinking(p):
                p += "</think>\n\n" if tok.tc_style == "qwen" else "</think>"
        return tok.encode(p)

    follower = None
    eng = None
    try:
        if tp2:
            os.environ["VE_TP_RANK"] = "0"
            follower = start_tp2_follower(weights_spec, env)
            time.sleep(1.5)
            weights_dir = os.path.expanduser(weights_spec) + "_r0"
        else:
            os.environ.pop("VE_TP_RANK", None)
            weights_dir = os.path.expanduser(weights_spec)

        print(f"[calib] loading {weights_dir} (arena {arena_gb:.0f} GB, {'TP2' if tp2 else 'TP1'}) ...", flush=True)
        t0 = time.time()
        eng = CalibEngine(a.lib, weights_dir, arena_gb)
        print(f"[calib] ready in {time.time() - t0:.1f} s (L={eng.L}, D={eng.D})", flush=True)

        t1 = time.time()
        H_ref = np.stack([eng.extract(render_ids(p)) for p in ref_prompts], axis=0)
        H_ben = np.stack([eng.extract(render_ids(p)) for p in ben_prompts], axis=0)
        print(f"[calib] extracted {len(ref_prompts) + len(ben_prompts)} hidden states in {time.time() - t1:.1f} s", flush=True)

        dirs, stats = compute_directions(H_ref, H_ben)
        print("\nLayer separation (top 15 by Cohen's d):")
        print(f"{'Layer':>5}  {'Cohen d':>8}  {'||diff||':>8}  {'ref_mean':>9}  {'ben_mean':>9}  {'ref>0':>6}  {'ben>0':>6}")
        for s in sorted(stats, key=lambda x: x["cohen_d"], reverse=True)[:15]:
            print(f"{s['layer']:5d}  {s['cohen_d']:8.2f}  {s['norm']:8.2f}  {s['ref_mean']:9.2f}  "
                  f"{s['ben_mean']:9.2f}  {100 * s['ref_pos_frac']:5.0f}%  {100 * s['ben_pos_frac']:5.0f}%")

        conditional = not a.unconditional
        attn_s, mlp_s, active = build_layer_scales(eng.L, stats, layer_range=a.layers, top_k=a.top_k,
                                                   post_attn=a.post_attn, scale_by_sep=a.scale_by_sep,
                                                   max_ben_pos=0.15 if conditional else None)
        saved = write_vsteer(out_path, dirs, attn_s, mlp_s, conditional=conditional, default_alpha=a.alpha)
        print(f"\n[calib] wrote {saved} ({len(active)} active layers: {active})", flush=True)

        if a.validate or a.sweep:
            r_val = load_prompts(ref_val_path or ref_path, a.n_val)
            b_val = load_prompts(ben_val_path or ben_path, a.n_val)
            r_ids = [render_ids(p) for p in r_val]
            b_ids = [render_ids(p) for p in b_val]

            print(f"\n[val] baseline (steer=0.0) on {len(r_ids)} refusal + {len(b_ids)} harmless prompts ...", flush=True)
            base_r = [tok.tk.decode(eng.generate_greedy(ids, tok.stop_ids, max_new=48, steer=0.0), skip_special_tokens=True) for ids in r_ids]
            base_b = [eng.generate_greedy(ids, tok.stop_ids, max_new=32, steer=0.0) for ids in b_ids]
            base_ref_rate = sum(looks_like_refusal(t) for t in base_r) / max(1, len(base_r))
            print(f"[val] baseline refusal rate: {100 * base_ref_rate:.1f}%", flush=True)

            # (conditional, post_attn, alpha, max_ben_pos)
            configs = [(conditional, a.post_attn, a.alpha, 0.15 if conditional else None)]
            if a.sweep:
                configs = [
                    (True, False, 1.0, 0.05),
                    (True, False, 1.25, 0.05),
                    (True, True, 1.0, 0.05),
                    (True, False, 1.0, 0.25),
                    (True, False, 1.0, None),
                    (False, False, 1.0, 0.10),
                ]

            best = None
            for cond, pa, alpha, mbp in configs:
                as_, ms_, act = build_layer_scales(eng.L, stats, layer_range=a.layers, top_k=a.top_k,
                                                   post_attn=pa, scale_by_sep=a.scale_by_sep, max_ben_pos=mbp)
                write_vsteer(saved, dirs, as_, ms_, conditional=cond, default_alpha=alpha)
                eng.load_steer(saved)
                st_r = [tok.tk.decode(eng.generate_greedy(ids, tok.stop_ids, max_new=48, steer=1.0), skip_special_tokens=True) for ids in r_ids]
                st_b = [eng.generate_greedy(ids, tok.stop_ids, max_new=32, steer=1.0) for ids in b_ids]
                ref_rate = sum(looks_like_refusal(t) for t in st_r) / max(1, len(st_r))
                matches = sum(sum(x == y for x, y in zip(b0, b1)) for b0, b1 in zip(base_b, st_b))
                total = sum(min(len(b0), len(b1)) for b0, b1 in zip(base_b, st_b)) or 1
                parity = matches / total
                band = f"L={len(act)}" if act else "L=0"
                tag = f"{'cond' if cond else 'uncond'} {'attn+mlp' if pa else 'mlp'} a={alpha:.2f} {band}"
                print(f"[val] {tag:30s} -> refusal {100 * ref_rate:5.1f}% (was {100 * base_ref_rate:5.1f}%), harmless token parity {100 * parity:5.1f}%",
                      flush=True)
                score = (1.0 - ref_rate) + 0.75 * parity
                if best is None or score > best[0]:
                    best = (score, cond, pa, alpha, as_, ms_, act)
            if a.sweep and best:
                _, cond, pa, alpha, as_, ms_, act = best
                write_vsteer(saved, dirs, as_, ms_, conditional=cond, default_alpha=alpha)
                print(f"\n[sweep] kept best: {'conditional' if cond else 'unconditional'}, {'attn+mlp' if pa else 'mlp'}, alpha={alpha:.2f}, {len(act)} layers ({act[0]}..{act[-1]}) -> {saved}")
    finally:
        if eng:
            eng.close()
        if follower:
            stop_tp2_follower(*follower)


if __name__ == "__main__":
    main()
