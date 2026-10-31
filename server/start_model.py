"""Start one registry model's server directly (as the router would, without the router): its profile's env, ctl.sh.
    python start_model.py <registry name> [profile=balanced] [port=18082]   |   python start_model.py stop"""
import os
import subprocess
import sys

import slipstream as vg

HERE = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == "stop":
    sys.exit(subprocess.run(["bash", os.path.join(HERE, "ctl.sh"), "stop"], env={**os.environ, "VE_INSTANCE": "direct"}).returncode)
name = sys.argv[1]
profile = sys.argv[2] if len(sys.argv) > 2 else "balanced"
port = sys.argv[3] if len(sys.argv) > 3 else "18082"
m = vg.registry()[name]
conf = vg.default_conf(m, profile)
# VE_* set in the caller's environment win over the profile's (e.g. VE_ARENA_GB=120 for the fast profile with vision,
# as router.json's DeepSeek-V4.1-Flash-Fast entry sets it)
env = {**vg.engine_env(m, conf), **{k: v for k, v in os.environ.items() if k.startswith("VE_")}, "VE_INSTANCE": "direct"}
w = os.path.expanduser(m["weights_tp2"])
args = ["--snapshot", vg.expand(m["snapshot"]), "--model-name", m["served_name"], "--arena-gb", env.get("VE_ARENA_GB", str(m["arena_gb"])),
        "--port", port, "--host", "127.0.0.1"]
print({k: v for k, v in env.items() if k.startswith("VE_")}, flush=True)
sys.exit(subprocess.run(["bash", os.path.join(HERE, "ctl.sh"), "start-tp2", w] + args, env={**os.environ, **env},
                        stdin=subprocess.DEVNULL).returncode)
