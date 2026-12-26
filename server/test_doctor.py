"""Unit tests for server/doctor.py and bench/spark_suite.py (no GPU or Spark required)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import doctor  # noqa: E402
import spark_suite  # noqa: E402


class FakeProbe(doctor.Probe):
    def __init__(self, *, meminfo="", smi="", ptxas="release 13.0, V13.0.48", ibv="", mtu="mtu 9000",
                 files=None, dirs=None, http=None, ssh_ok=True, ssh_mem=None, uname=("Linux", "aarch64"),
                 disk=(500.0, 4000.0)):
        self._meminfo = meminfo
        self._smi = smi
        self._ptxas = ptxas
        self._ibv = ibv
        self._mtu = mtu
        self._files = set(files or [])
        self._dirs = set(dirs or [])
        self._http = dict(http or {})
        self._ssh_ok = ssh_ok
        self._ssh_mem = ssh_mem if ssh_mem is not None else meminfo
        self._uname = uname
        self._disk = disk

    def read_text(self, path):
        if path == "/proc/meminfo":
            return self._meminfo
        return None

    def run(self, cmd, timeout=8):
        prog = os.path.basename(cmd[0])
        if prog == "nvidia-smi":
            return (0, self._smi, "") if self._smi else (1, "", "not found")
        if prog == "ptxas":
            return (0, self._ptxas, "") if self._ptxas else (1, "", "not found")
        if prog == "ibv_devinfo":
            return (0, self._ibv, "") if self._ibv else (1, "", "not found")
        if prog == "ip":
            return (0, self._mtu, "") if self._mtu else (1, "", "not found")
        return 1, "", "unsupported"

    def ssh(self, host, remote_cmd, timeout=8):
        if not self._ssh_ok:
            return 255, "", "Permission denied"
        if "meminfo" in remote_cmd:
            return 0, self._ssh_mem, ""
        if "test -f" in remote_cmd:
            return 0, "", ""
        return 0, "", ""

    def exists(self, path):
        return path in self._files or os.path.basename(path) in self._files

    def isdir(self, path):
        return path in self._dirs

    def disk_free_gb(self, path):
        return self._disk

    def http_json(self, url, timeout=2.5):
        return self._http.get(url)

    def uname(self):
        return self._uname


MEM_128 = "MemTotal:       124000000 kB\nMemAvailable:   112000000 kB\nSwapTotal:        4000000 kB\nSwapFree:         4000000 kB\n"
MEM_64 = "MemTotal:        61000000 kB\nMemAvailable:    54000000 kB\nSwapTotal:        4000000 kB\nSwapFree:         4000000 kB\n"
IBV_OK = (
    "hca_id: rocep1s0f1\n  state: PORT_ACTIVE (4)\n  active_speed: 100.0 Gb/sec (4X EDR)\n"
    "hca_id: roceP2p1s0f1\n  state: PORT_ACTIVE (4)\n  active_speed: 100.0 Gb/sec (4X EDR)\n"
)
IBV_THROTTLED = (
    "hca_id: rocep1s0f1\n  state: PORT_ACTIVE (4)\n  active_speed: 26.0 Gb/sec\n"
    "hca_id: roceP2p1s0f1\n  state: PORT_ACTIVE (4)\n  active_speed: 100.0 Gb/sec\n"
)


def test_doctor_single_spark_64gb_and_128gb():
    p128 = FakeProbe(
        meminfo=MEM_128,
        smi="NVIDIA GB10, 580.65, 58, 2200, 2550",
        files={"libslipstream.so", "ptxas"},
        dirs={"~/vmodels/qwen4_35b"},
        http={"http://127.0.0.1:8080/telemetry": {"model": "Qwen4-35B-A3B", "best_r1_ms": 8.7, "eff_gb_s": 229.0, "peak_gb_s": 231.0, "slow_state": False}},
    )
    reg = {"qwen4-35b-a3b": {"weights_tp1": "~/vmodels/qwen4_35b"}}
    rep = doctor.run_doctor(probe=p128, cluster_cfg={}, models_reg=reg)
    assert rep["ok"] is True
    assert rep["topology"] == "1-spark"
    assert rep["sku"] == "128gb"
    by_name = {c["name"]: c for c in rep["checks"]}
    assert by_name["memory_uma"]["status"] == "OK"
    assert by_name["live_telemetry"]["status"] == "OK"
    assert "229 GB/s" in by_name["live_telemetry"]["summary"]

    p64 = FakeProbe(meminfo=MEM_64, smi="NVIDIA GB10, 580.65, 62, 2100, 2550", files={"libslipstream.so"})
    rep64 = doctor.run_doctor(probe=p64, cluster_cfg={}, models_reg=reg)
    assert rep64["ok"] is True
    assert rep64["sku"] == "64gb"


def test_doctor_catches_slow_state_stuck_clock_and_cx7_throttling():
    p = FakeProbe(
        meminfo=MEM_128,
        smi="NVIDIA GB10, 580.65, 72, 721, 2550",
        ibv=IBV_THROTTLED,
        mtu="2: enp1s0f1np1: <BROADCAST,UP> mtu 1500",
        files={"libslipstream.so"},
        http={"http://127.0.0.1:8080/telemetry": {"model": "DeepSeek-V4.1-Flash", "best_r1_ms": 27.0, "eff_gb_s": 74.0, "peak_gb_s": 225.0, "slow_state": True}},
    )
    cfg = {"SLIPSTREAM_FOLLOWER": "192.168.100.11", "SLIPSTREAM_IB_DEV": "rocep1s0f1,roceP2p1s0f1", "SLIPSTREAM_NET_IF": "enp1s0f1np1"}
    rep = doctor.run_doctor(probe=p, cluster_cfg=cfg, models_reg={})
    assert rep["ok"] is False
    assert rep["topology"] == "2-spark"
    by_name = {c["name"]: c for c in rep["checks"]}
    assert by_name["gpu_hardware"]["status"] == "WARN"
    assert "721 MHz" in by_name["gpu_hardware"]["summary"]
    assert by_name["roce_link"]["status"] == "FAIL"
    assert "26 Gb/s" in by_name["roce_link"]["summary"]
    assert by_name["roce_mtu"]["status"] == "WARN"
    assert by_name["live_telemetry"]["status"] == "WARN"
    assert "SLOW STATE" in by_name["live_telemetry"]["summary"]


def test_doctor_two_spark_healthy():
    p = FakeProbe(
        meminfo=MEM_128,
        smi="NVIDIA GB10, 580.65, 61, 2200, 2550",
        ibv=IBV_OK,
        mtu="2: enp1s0f1np1: <BROADCAST,UP> mtu 9000",
        files={"libslipstream.so"},
    )
    cfg = {"SLIPSTREAM_FOLLOWER": "192.168.100.11", "SLIPSTREAM_IB_DEV": "rocep1s0f1,roceP2p1s0f1", "SLIPSTREAM_NET_IF": "enp1s0f1np1"}
    rep = doctor.run_doctor(probe=p, cluster_cfg=cfg, models_reg={})
    assert rep["ok"] is True
    by_name = {c["name"]: c for c in rep["checks"]}
    assert by_name["cluster_ssh"]["status"] == "OK"
    assert by_name["roce_link"]["status"] == "OK"
    assert by_name["roce_mtu"]["status"] == "OK"
    txt = doctor.format_report(rep)
    assert "Slipstream Doctor (2-spark, SKU: 128gb)" in txt


def test_spark_suite_markdown_and_compare():
    base = {
        "timestamp": "2026-12-26T00:00:00+00:00",
        "url": "http://127.0.0.1:8080",
        "model": "Qwen4-35B-A3B",
        "engine": "slipstream",
        "slow_state_warning": False,
        "suites": {
            "decode_c1": {
                "code": {"decode_tok_s": 100.0, "ttft_ms": 120.0, "itl_p99_ms": 20.0, "accept_rate": 0.72, "eff_gb_s": 215.0, "slow_contaminated": False},
            },
            "decode_c4": {"agg_tok_s": 240.0, "per_stream_tok_s": 60.0, "itl_p99_ms": 35.0, "slow_contaminated": False},
            "interleave": {"prefill_tokens": 16384, "prefill_ttft_ms": 3800.0, "decode_tok_s": 88.0, "decode_max_gap_ms": 900.0, "decode_itl_p99_ms": 110.0},
        },
    }
    curr = json.loads(json.dumps(base))
    curr["suites"]["decode_c1"]["code"]["decode_tok_s"] = 120.0
    curr["suites"]["interleave"]["decode_max_gap_ms"] = 450.0
    md = spark_suite.format_markdown(curr, baseline=base)
    assert "+20.0% ✓" in md
    assert "-50.0% ✓" in md
    assert "Qwen4-35B-A3B" in md
