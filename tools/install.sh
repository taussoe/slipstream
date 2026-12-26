#!/usr/bin/env bash
# Slipstream 5-minute one-command installer for NVIDIA DGX Spark (64 GB & 128 GB, 1-Spark & 2-Spark).
# Usage:
#   bash tools/install.sh [--no-apt] [--no-venv] [--tests]
set -euo pipefail
cd "$(dirname "$0")/.."

DO_APT=1
DO_VENV=1
BUILD_TESTS=OFF
for arg in "$@"; do
  case "$arg" in
    --no-apt)  DO_APT=0 ;;
    --no-venv) DO_VENV=0 ;;
    --tests)   BUILD_TESTS=ON ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

echo "=== Slipstream DGX Spark Installer ==="

if [ "$DO_APT" = "1" ] && command -v apt-get >/dev/null 2>&1; then
  echo "[1/5] Checking system build prerequisites..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq cmake build-essential git libibverbs-dev ibverbs-utils python3-venv
else
  echo "[1/5] Skipping apt-get prerequisites"
fi

echo "[2/5] Fetching pinned xgrammar dependency..."
bash engine/tools/fetch_deps.sh

echo "[3/5] Building libslipstream.so + native C++17 slipstream-server (sm_121a)..."
cmake -S engine -B engine/build -DSLIPSTREAM_BUILD_TESTS="$BUILD_TESTS"
make -C engine/build -j"$(nproc 2>/dev/null || echo 8)"

if [ "$DO_VENV" = "1" ]; then
  echo "[4/5] Setting up ~/slipstream-venv..."
  PY="${SLIPSTREAM_PYTHON:-python3.12}"
  command -v "$PY" >/dev/null 2>&1 || PY=python3
  if [ ! -d "$HOME/slipstream-venv" ]; then
    "$PY" -m venv "$HOME/slipstream-venv"
  fi
  "$HOME/slipstream-venv/bin/pip" install --quiet --upgrade pip
  "$HOME/slipstream-venv/bin/pip" install --quiet -r requirements.txt
else
  echo "[4/5] Skipping Python venv setup"
fi

echo "[5/5] Running slipstream doctor..."
python3 server/slipstream.py doctor --quick || true

echo ""
echo "=== Install complete ==="
echo "Next steps:"
echo "  1. Configure 1-Spark (64/128 GB) or 2-Spark:  python3 server/slipstream.py setup"
echo "  2. Pull a pre-converted model:                python3 server/slipstream.py pull qwen3.8-27b"
echo "  3. Start router + dashboard (:8080/ui):       bash server/router-ctl.sh start"
