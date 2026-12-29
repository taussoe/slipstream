#!/usr/bin/env python3
"""slipstream doctor: hardware, UMA, CUDA, storage, and 2-Spark RoCEv2 diagnostics.

Run via:
    python3 server/slipstream.py doctor [--json] [--quick] [--port 8080]
    python3 server/doctor.py [--json] [--quick]

Works on 1-Spark (64 GB and 128 GB SKUs) and 2-Spark (TP2 over 200 GbE RoCEv2).
Standard library only. All system probes are injectable via `Probe` for unit tests.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import version as ss_version  # noqa: E402


class Probe:
    """Thin wrapper around host/remote queries so unit tests can mock Spark hardware cleanly."""

    def read_text(self, path):
        try:
            with open(path) as f:
                return f.read()
        except OSError:
            return None

    def run(self, cmd, timeout=8):
        try:
            r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
            return r.returncode, r.stdout, r.stderr
        except (OSError, subprocess.TimeoutExpired) as e:
            return -1, "", str(e)

    def ssh(self, host, remote_cmd, timeout=8):
        return self.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", host, remote_cmd], timeout=timeout)

    def exists(self, path):
        return os.path.exists(os.path.expanduser(path))

    def isdir(self, path):
        return os.path.isdir(os.path.expanduser(path))

    def disk_free_gb(self, path):
        p = os.path.expanduser(path)
        while p and not os.path.exists(p):
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        try:
            st = shutil.disk_usage(p or "/")
            return st.free / 1e9, st.total / 1e9
        except OSError:
            return None, None

    def http_json(self, url, timeout=2.5):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    def uname(self):
        return platform.system(), platform.machine()


def parse_meminfo(text):
    """Parse Linux /proc/meminfo into GB floats (total_gb, avail_gb, swap_total_gb, swap_used_gb)."""
    if not text:
        return None
    vals = {}
    for key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
        m = re.search(rf"^{key}:\s+(\d+)\s+kB", text, re.MULTILINE)
        if m:
            vals[key] = int(m.group(1)) / 1e6
    if "MemTotal" not in vals:
        return None
    swap_tot = vals.get("SwapTotal", 0.0)
    swap_used = max(0.0, swap_tot - vals.get("SwapFree", swap_tot))
    return {
        "total_gb": round(vals["MemTotal"], 1),
        "avail_gb": round(vals.get("MemAvailable", 0.0), 1),
        "swap_total_gb": round(swap_tot, 2),
        "swap_used_gb": round(swap_used, 2),
    }


def classify_spark_sku(total_gb):
    """Classify 64 GB vs 128 GB DGX Spark (Linux reports ~58-63 GB or ~118-132 GB)."""
    if total_gb is None:
        return "unknown"
    if total_gb >= 100.0:
        return "128gb"
    if total_gb >= 48.0:
        return "64gb"
    return "small"


def parse_nvidia_smi(text):
    """Parse `nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.max.gr --format=csv,noheader,nounits`."""
    if not text:
        return None
    line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    if not line:
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return None

    def to_num(s):
        try:
            return float(s)
        except ValueError:
            return None

    return {
        "name": parts[0],
        "driver": parts[1],
        "temp_c": to_num(parts[2]),
        "clock_mhz": to_num(parts[3]),
        "max_clock_mhz": to_num(parts[4]) if len(parts) > 4 else None,
    }


def parse_cuda_version(text):
    """Parse CUDA major.minor version from `nvcc --version` or `ptxas --version`."""
    if not text:
        return None
    m = re.search(r"release\s+(\d+)\.(\d+)", text)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


def parse_ibv_devinfo(text):
    """Parse `ibv_devinfo` into {hca_id: {state, active_width, active_speed, gbps}}."""
    if not text:
        return {}
    devs = {}
    cur = None
    for raw in text.splitlines():
        m = re.match(r"^hca_id:\s+(\S+)", raw.strip())
        if m:
            cur = m.group(1)
            devs[cur] = {"state": "unknown", "active_speed": "", "gbps": None}
            continue
        if not cur:
            continue
        s = raw.strip()
        if s.startswith("state:"):
            devs[cur]["state"] = s.split(":", 1)[1].strip()
        elif s.startswith("active_speed:"):
            val = s.split(":", 1)[1].strip()
            devs[cur]["active_speed"] = val
            mg = re.search(r"(\d+(?:\.\d+)?)\s*Gb/sec", val, re.IGNORECASE)
            if mg:
                devs[cur]["gbps"] = float(mg.group(1))
    return devs


def parse_mtu(text):
    """Parse MTU integer from `ip link show <iface>`."""
    if not text:
        return None
    m = re.search(r"\bmtu\s+(\d+)", text)
    return int(m.group(1)) if m else None


def check_item(name, status, summary, fix=None, data=None):
    item = {"name": name, "status": status, "summary": summary}
    if fix:
        item["fix"] = fix
    if data is not None:
        item["data"] = data
    return item


def run_doctor(probe=None, cluster_cfg=None, models_reg=None, port=8080, quick=False):
    """Run all DGX Spark checks and return a structured report dict."""
    p = probe or Probe()
    if cluster_cfg is None:
        import slipstream as vg
        cluster_cfg = vg.cluster_config()
    if models_reg is None:
        try:
            with open(os.path.join(HERE, "models.json")) as f:
                models_reg = json.load(f)["models"]
        except OSError:
            models_reg = {}

    checks = []
    sys_name, arch = p.uname()
    follower = (cluster_cfg.get("SLIPSTREAM_FOLLOWER") or cluster_cfg.get("SLIPSTREAM_FOLLOWER_IP") or "").strip()
    ib_devs_cfg = [x.strip() for x in (cluster_cfg.get("SLIPSTREAM_IB_DEV") or "rocep1s0f1,roceP2p1s0f1").split(",") if x.strip()]
    net_if = (cluster_cfg.get("SLIPSTREAM_NET_IF") or "enp1s0f1np1").strip()
    rdir = (cluster_cfg.get("SLIPSTREAM_REMOTE_DIR") or "~/slipstream").strip()

    # 1. Platform & UMA memory (64 GB vs 128 GB SKU detection)
    mem = parse_meminfo(p.read_text("/proc/meminfo"))
    sku = classify_spark_sku(mem["total_gb"] if mem else None)
    if sys_name != "Linux":
        checks.append(check_item(
            "platform", "WARN",
            f"Running on {sys_name}/{arch} (dev workstation, not DGX Spark Linux/aarch64)",
            fix="Run `python3 server/slipstream.py doctor` directly on your DGX Spark (or sync with `bash tools/sync.sh`).",
            data={"os": sys_name, "arch": arch, "sku": "non-linux"},
        ))
    else:
        if arch != "aarch64":
            checks.append(check_item("platform", "WARN", f"Linux/{arch} (DGX Spark is aarch64)", data={"os": sys_name, "arch": arch}))
        else:
            checks.append(check_item("platform", "OK", f"Linux/{arch} (DGX Spark host)", data={"os": sys_name, "arch": arch}))

    if mem:
        sku_label = {"128gb": "DGX Spark 128 GB", "64gb": "DGX Spark 64 GB", "small": "<48 GB host"}.get(sku, "unknown")
        if mem["swap_used_gb"] > 0.25:
            checks.append(check_item(
                "memory_uma", "WARN",
                f"{sku_label}: {mem['avail_gb']:.1f} / {mem['total_gb']:.1f} GB available, swap in use ({mem['swap_used_gb']:.2f} GB)",
                fix="Swapping on Spark UMA can cause hard freezes. Reduce VE_ARENA_GB or stop idle services.",
                data={**mem, "sku": sku},
            ))
        elif mem["avail_gb"] < (40.0 if sku == "128gb" else 20.0):
            checks.append(check_item(
                "memory_uma", "WARN",
                f"{sku_label}: only {mem['avail_gb']:.1f} / {mem['total_gb']:.1f} GB available (page cache or running model?)",
                fix="Check running models (`GET /router/status`) or drop page cache if stale.",
                data={**mem, "sku": sku},
            ))
        else:
            checks.append(check_item(
                "memory_uma", "OK",
                f"{sku_label}: {mem['avail_gb']:.1f} / {mem['total_gb']:.1f} GB available (swap used {mem['swap_used_gb']:.2f} GB)",
                data={**mem, "sku": sku},
            ))
    elif sys_name == "Linux":
        checks.append(check_item("memory_uma", "FAIL", "Could not read /proc/meminfo"))

    # 2. GPU & thermals / clocks (detect stuck 513/721 MHz bug or high temps)
    rc, out, _ = p.run([
        "nvidia-smi",
        "--query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.max.gr",
        "--format=csv,noheader,nounits",
    ])
    gpu = parse_nvidia_smi(out) if rc == 0 else None
    if gpu:
        clk = gpu["clock_mhz"]
        temp = gpu["temp_c"]
        if clk is not None and clk in (513.0, 721.0):
            checks.append(check_item(
                "gpu_hardware", "WARN",
                f"{gpu['name']} driver {gpu['driver']}: graphics clock stuck at {clk:.0f} MHz (known Spark firmware bug)",
                fix="Reboot or lock clocks with `sudo nvidia-smi -lgc 300,2200` and update DGX OS firmware.",
                data=gpu,
            ))
        elif temp is not None and temp >= 82.0:
            checks.append(check_item(
                "gpu_hardware", "WARN",
                f"{gpu['name']} driver {gpu['driver']}: warm ({temp:.0f} C, clock {clk or 0:.0f} MHz)",
                fix="Consider capping boost clock to 2200 MHz (`sudo nvidia-smi -lgc 300,2200`) to avoid thermal power-offs.",
                data=gpu,
            ))
        else:
            checks.append(check_item(
                "gpu_hardware", "OK",
                f"{gpu['name']} (driver {gpu['driver']}, {temp if temp is not None else '?'} C, clock {clk if clk is not None else '?'} MHz)",
                data=gpu,
            ))
    else:
        checks.append(check_item(
            "gpu_hardware", "WARN" if sys_name != "Linux" else "FAIL",
            "nvidia-smi not available or returned no GPU",
            fix="Ensure NVIDIA driver is installed and accessible on your DGX Spark.",
        ))

    # 3. CUDA 13 toolchain & engine build
    ptxas_path = "/usr/local/cuda/bin/ptxas" if p.exists("/usr/local/cuda/bin/ptxas") else "ptxas"
    rc_ptx, out_ptx, _ = p.run([ptxas_path, "--version"])
    cuda_ver = parse_cuda_version(out_ptx) if rc_ptx == 0 else None
    if cuda_ver:
        if cuda_ver[0] < 13:
            checks.append(check_item(
                "cuda_toolchain", "FAIL",
                f"CUDA {cuda_ver[0]}.{cuda_ver[1]} detected; sm_121a native SASS requires CUDA 13.0+",
                fix="Install CUDA 13.x in /usr/local/cuda and rebuild engine.",
                data={"major": cuda_ver[0], "minor": cuda_ver[1]},
            ))
        else:
            checks.append(check_item(
                "cuda_toolchain", "OK",
                f"CUDA {cuda_ver[0]}.{cuda_ver[1]} (sm_121a ready)",
                data={"major": cuda_ver[0], "minor": cuda_ver[1]},
            ))
    else:
        checks.append(check_item(
            "cuda_toolchain", "WARN" if sys_name != "Linux" else "FAIL",
            "CUDA ptxas not found in /usr/local/cuda/bin or PATH",
            fix="Install CUDA 13 toolkit in /usr/local/cuda.",
        ))

    lib_path = os.path.join(ROOT, "engine", "build", "libslipstream.so")
    xg_path = os.path.join(ROOT, "engine", "third_party", "xgrammar", "CMakeLists.txt")
    if p.exists(lib_path):
        checks.append(check_item("engine_build", "OK", f"Built: {lib_path}"))
    elif not p.exists(xg_path):
        checks.append(check_item(
            "engine_build", "WARN" if sys_name != "Linux" else "FAIL",
            "libslipstream.so not built and xgrammar dependency not fetched",
            fix="Run: bash engine/tools/fetch_deps.sh && cmake -S engine -B engine/build && make -C engine/build -j20",
        ))
    else:
        checks.append(check_item(
            "engine_build", "WARN" if sys_name != "Linux" else "FAIL",
            "libslipstream.so not built yet",
            fix="Run: cmake -S engine -B engine/build && make -C engine/build -j20",
        ))

    # 4. Storage & prefix-cache disk space
    disk_free, disk_tot = p.disk_free_gb("~")
    if disk_free is not None:
        if disk_free < 40.0:
            checks.append(check_item(
                "storage", "WARN",
                f"Low free disk space in ~: {disk_free:.1f} / {disk_tot:.0f} GB free",
                fix="Free space for model weights and VE_PREFIX_DISK (~64 GB default cap).",
                data={"free_gb": round(disk_free, 1), "total_gb": round(disk_tot, 1)},
            ))
        else:
            checks.append(check_item(
                "storage", "OK",
                f"{disk_free:.1f} / {disk_tot:.0f} GB free in ~",
                data={"free_gb": round(disk_free, 1), "total_gb": round(disk_tot, 1)},
            ))

    # 5. Live server / router telemetry (slow-state & GB/s check)
    rstat = p.http_json(f"http://127.0.0.1:{port}/router/status")
    vtel = p.http_json(f"http://127.0.0.1:{port}/telemetry")
    if rstat and isinstance(rstat, dict) and "models" in rstat:
        running = [m for m in rstat.get("models", []) if m.get("state") == "ready"]
        slow = [m["id"] for m in running if (m.get("telemetry") or {}).get("slow_state")]
        if slow:
            checks.append(check_item(
                "live_telemetry", "WARN",
                f"Router active on :{port} ({len(running)} ready) — GB10 SLOW STATE flagged on: {', '.join(slow)}",
                fix="Wait for recovery or trigger warmup; check GB10 thermals/power and VE_KEEPALIVE_IDLE_S.",
                data={"running": [m["id"] for m in running], "slow": slow},
            ))
        else:
            checks.append(check_item(
                "live_telemetry", "OK",
                f"Router active on :{port} ({len(running)} model(s) ready, no slow-state active)",
                data={"running": [m["id"] for m in running]},
            ))
    elif vtel and isinstance(vtel, dict) and "best_r1_ms" in vtel:
        gb_s = vtel.get("eff_gb_s", 0.0)
        slow_on = bool(vtel.get("slow_state"))
        summary = f"vserve active on :{port} ({vtel.get('model', '?')}): R1 best {vtel.get('best_r1_ms', 0):.1f} ms"
        if gb_s > 0:
            summary += f", {gb_s:.0f} GB/s (peak {vtel.get('peak_gb_s', 0):.0f} GB/s)"
        checks.append(check_item(
            "live_telemetry", "WARN" if slow_on else "OK",
            summary + (" [SLOW STATE]" if slow_on else ""),
            fix="GB10 slow state detected (~70 GB/s vs ~230 GB/s). Check thermals and keep-alive." if slow_on else None,
            data=vtel,
        ))
    else:
        checks.append(check_item("live_telemetry", "SKIP", f"No live Slipstream router/vserve listening on :{port}"))

    # 6. Installed models & SKU recommendations
    installed = []
    for key, m in models_reg.items():
        modes = []
        if m.get("weights_tp1") and p.isdir(m["weights_tp1"]):
            modes.append("TP1")
        if m.get("weights_tp2") and p.isdir(m["weights_tp2"] + "_r0"):
            modes.append("TP2")
        if modes:
            installed.append(f"{key} ({'/'.join(modes)})")
    if installed:
        checks.append(check_item("models", "OK", f"{len(installed)} model(s) installed: {', '.join(installed)}",
                                 data={"installed": installed}))
    else:
        rec = "Qwen4-35B-A3B, Inkling-2-Mini, or Qwen3.8-27B" if sku in ("64gb", "128gb") else "any TP1/TP2 model"
        checks.append(check_item("models", "WARN", f"No converted weights found in ~/vmodels/ (recommended for {sku}: {rec})",
                                 fix="Download pre-converted weights from huggingface.co/Interactify (see README.md)."))

    # 7. Two-Spark cluster & ConnectX-7 RoCEv2 checks (only when follower is configured)
    if follower:
        t0 = time.monotonic()
        rc_ssh, out_ssh, err_ssh = p.ssh(follower, "cat /proc/meminfo")
        ssh_ms = (time.monotonic() - t0) * 1e3
        if rc_ssh != 0:
            checks.append(check_item(
                "cluster_ssh", "FAIL",
                f"Cannot reach follower Spark ({follower}) over passwordless SSH: {err_ssh.strip() or 'failed'}",
                fix=f"Run `ssh-copy-id {follower}` and check the 200 GbE cable / static IPs.",
            ))
        else:
            fmem = parse_meminfo(out_ssh)
            fdesc = f"{fmem['avail_gb']:.1f}/{fmem['total_gb']:.1f} GB avail" if fmem else "reachable"
            checks.append(check_item(
                "cluster_ssh", "OK",
                f"Follower {follower} reachable in {ssh_ms:.0f} ms ({fdesc})",
                data={"follower": follower, "ssh_ms": round(ssh_ms, 1), "mem": fmem},
            ))
            rc_fl, _, _ = p.ssh(follower, f"test -f {rdir}/engine/build/libslipstream.so")
            if rc_fl != 0:
                checks.append(check_item(
                    "follower_build", "FAIL",
                    f"Follower {follower} is missing {rdir}/engine/build/libslipstream.so",
                    fix=f"Sync and build identical source on both Sparks: `bash tools/sync.sh <leader> {follower}`.",
                ))
            else:
                checks.append(check_item("follower_build", "OK", f"Follower {follower} has libslipstream.so built"))

            # Automatic leader/follower source_id parity check (prevents TP2 rank-mismatch aborts!)
            local_sid = (p.read_text(os.path.join(ROOT, "engine/build/gen/source_id.h")) or "").strip()
            rc_sid, out_sid, _ = p.ssh(follower, f"cat {rdir}/engine/build/gen/source_id.h 2>/dev/null || true")
            peer_sid = (out_sid or "").strip()
            if local_sid and peer_sid:
                if local_sid != peer_sid:
                    checks.append(check_item(
                        "source_id_parity", "FAIL",
                        f"Leader/follower source_id mismatch ({local_sid[:32]} vs {peer_sid[:32]})",
                        fix=f"Sync and rebuild ALL runners on both Sparks: `bash tools/sync.sh <leader> {follower}` + `make -C engine/build -j20`.",
                    ))
                else:
                    checks.append(check_item("source_id_parity", "OK", f"Leader & {follower} source_id match"))

        # ConnectX-7 verbs / link speed (catch 26 Gb/s firmware throttling!)
        rc_ib, out_ib, _ = p.run(["ibv_devinfo"])
        if rc_ib == 0:
            devs = parse_ibv_devinfo(out_ib)
            bad = []
            throttled = []
            active_ok = []
            for d in ib_devs_cfg:
                info = devs.get(d)
                if not info or "ACTIVE" not in info["state"]:
                    bad.append(f"{d} ({info['state'] if info else 'missing'})")
                elif info["gbps"] is not None and info["gbps"] < 80.0:
                    throttled.append(f"{d}={info['gbps']:.0f} Gb/s")
                else:
                    active_ok.append(f"{d}={info['gbps']:.0f} Gb/s" if info["gbps"] else d)
            if bad:
                checks.append(check_item(
                    "roce_link", "FAIL",
                    f"Configured RoCE rail(s) inactive/missing: {', '.join(bad)}",
                    fix="Verify DAC cable and run `ibv_devinfo`; update SLIPSTREAM_IB_DEV via `python3 server/slipstream.py setup`.",
                    data=devs,
                ))
            elif throttled:
                checks.append(check_item(
                    "roce_link", "FAIL",
                    f"ConnectX-7 link speed throttled: {', '.join(throttled)} (known CX-7 firmware power-limit bug at 26 Gb/s)",
                    fix="Update ConnectX-7 firmware via `sudo fwupdmgr update` and verify >= 100 Gb/s per rail.",
                    data=devs,
                ))
            else:
                checks.append(check_item(
                    "roce_link", "OK",
                    f"ConnectX-7 RoCE active: {', '.join(active_ok)}",
                    data=devs,
                ))
        else:
            checks.append(check_item(
                "roce_link", "WARN",
                "ibv_devinfo not found; cannot verify ConnectX-7 RoCE rails",
                fix="Install `ibverbs-utils` (`sudo apt-get install -y ibverbs-utils perftest`).",
            ))

        # MTU 9000 check on direct-link netdev
        rc_mtu, out_mtu, _ = p.run(["ip", "link", "show", net_if])
        mtu = parse_mtu(out_mtu) if rc_mtu == 0 else None
        if mtu is not None:
            if mtu < 9000:
                checks.append(check_item(
                    "roce_mtu", "WARN",
                    f"Interface {net_if} MTU is {mtu} (expected 9000 for RoCEv2)",
                    fix=f"Set MTU 9000 on both Sparks: `sudo ip link set {net_if} mtu 9000`.",
                    data={"iface": net_if, "mtu": mtu},
                ))
            else:
                checks.append(check_item("roce_mtu", "OK", f"Interface {net_if} MTU={mtu}", data={"iface": net_if, "mtu": mtu}))
    else:
        checks.append(check_item(
            "topology", "OK",
            f"Single-Spark mode (TP1, {sku} SKU) — no follower configured",
            data={"mode": "1-spark", "sku": sku},
        ))

    counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("OK", "WARN", "FAIL", "SKIP")}
    return {
        "ok": counts["FAIL"] == 0,
        "version": ss_version.get_version(),
        "topology": "2-spark" if follower else "1-spark",
        "sku": sku,
        "counts": counts,
        "checks": checks,
    }


def format_report(rep):
    ver = f" · v{rep['version']}" if rep.get("version") else ""
    lines = [f"=== Slipstream Doctor ({rep['topology']}, SKU: {rep['sku']}){ver} ==="]
    for c in rep["checks"]:
        lines.append(f"[{c['status']:4s}] {c['name']:16s} {c['summary']}")
        if c.get("fix"):
            lines.append(f"       -> {c['fix']}")
    ct = rep["counts"]
    lines.append(f"\nSummary: {ct['OK']} ok, {ct['WARN']} warn, {ct['FAIL']} fail, {ct['SKIP']} skipped")
    return "\n".join(lines)


def fix_network(cluster_cfg=None, probe=None):
    """Apply or print exact ConnectX-7 MTU 9000 + swap cleanup fixes for DGX Spark."""
    p = probe or Probe()
    if cluster_cfg is None:
        import slipstream as vg
        cluster_cfg = vg.cluster_config()
    net_if = (cluster_cfg.get("SLIPSTREAM_NET_IF") or "enp1s0f1np1").strip()
    follower = (cluster_cfg.get("SLIPSTREAM_FOLLOWER") or cluster_cfg.get("SLIPSTREAM_FOLLOWER_IP") or "").strip()
    cmds = [f"sudo -n ip link set {net_if} mtu 9000"]
    results = []
    rc, out, err = p.run(["sudo", "-n", "ip", "link", "set", net_if, "mtu", "9000"])
    results.append(("local_mtu", rc == 0, err.strip() or f"set {net_if} MTU=9000"))
    if follower:
        rc2, out2, err2 = p.ssh(follower, f"sudo -n ip link set {net_if} mtu 9000")
        results.append(("follower_mtu", rc2 == 0, err2.strip() or f"set {follower}:{net_if} MTU=9000"))
    for name, ok, msg in results:
        print(f"[{'OK' if ok else 'MANUAL'}] {name}: {msg}")
    if not all(ok for _, ok, _ in results):
        print(f"Run manually with sudo on each Spark:\n  sudo ip link set {net_if} mtu 9000")
    return 0 if all(ok for _, ok, _ in results) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Slipstream DGX Spark hardware & cluster diagnostics")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument("--quick", action="store_true", help="skip slower probes")
    ap.add_argument("--fix-network", action="store_true", help="attempt to set ConnectX-7 MTU 9000 on local/follower Sparks")
    ap.add_argument("--persist-mtu", action="store_true", help="print persistent netplan/NetworkManager MTU 9000 commands")
    ap.add_argument("--port", type=int, default=int(os.environ.get("SLIPSTREAM_PORT", "8080")),
                    help="local Slipstream router/vserve port to inspect")
    a = ap.parse_args(argv)
    if a.persist_mtu:
        import slipstream as vg
        net_if = (vg.cluster_config().get("SLIPSTREAM_NET_IF") or "enp1s0f1np1").strip()
        print(f"# Run once on each DGX Spark to make MTU 9000 persistent across reboots:\n"
              f"CON=$(nmcli -t -f NAME,DEVICE con show --active | awk -F: '$2==\"{net_if}\"{{print $1; exit}}')\n"
              f"[ -n \"$CON\" ] && sudo nmcli con mod \"$CON\" 802-3-ethernet.mtu 9000 && sudo nmcli con up \"$CON\"")
        return 0
    if a.fix_network:
        return fix_network()
    rep = run_doctor(port=a.port, quick=a.quick)
    if a.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
