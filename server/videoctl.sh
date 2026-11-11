#!/bin/bash
# start | stop the video server on this Spark: videogen.py (the /v1/videos API), MiniMax H3 through diffusers.
# Needs ~/media-venv and the model in the Hugging Face cache (hf download MiniMaxAI/MiniMax-H3, without FL2VA/ Ref2VA/ transformer_ref/).
#   videoctl.sh start [port]     (default 18090; waits until it answers)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PY=~/media-venv/bin/python
PORT=${2:-18090}
PID=/tmp/vvideogen.pid
stop() {
  p=$(cat $PID 2>/dev/null)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  [ -n "$p" ] && kill -9 "$p" 2>/dev/null
  rm -f $PID
  true
}
start() {
  cd "$DIR"
  [ -f ~/media/video.env ] && . ~/media/video.env   # local settings (VG_*), e.g. while measuring
  # off CPU 19: the engines' comm proxy spins there; offline: the weights are already here. A memory cap on the
  # process's host memory (GPU memory is not counted): a loader that reads a model into memory is killed there,
  # instead of taking the whole node out of memory (a global OOM can hard-lock a Spark)
  # Triton (torch.compile) builds C helpers against Python's headers: the system has none, uv's Python 3.12 does
  export CPATH=${CPATH:-$(ls -d ~/.local/share/uv/python/cpython-3.12*/include/python3.12 2>/dev/null | head -1)}
  HF_HUB_OFFLINE=1 VG_ATTN=${VG_ATTN-} VG_PROFILE=${VG_PROFILE-} VG_FP8=${VG_FP8-} VG_COMPILE=${VG_COMPILE-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup systemd-run --user --scope -q -p MemoryMax=${MEDIA_CPU_MAX-32G} -p MemorySwapMax=0 taskset -c 0-18 $PY videogen.py --port "$PORT" > /tmp/vvideogen.log 2>&1 < /dev/null &
  echo $! > $PID
  for _ in $(seq 1 240); do
    curl -s -f localhost:$PORT/health > /dev/null && { echo "video server up"; return 0; }
    kill -0 "$(cat $PID)" 2>/dev/null || break
    sleep 1
  done
  echo "video server failed to start"; tail -5 /tmp/vvideogen.log; stop; return 1
}
case "${1:-}" in
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 start|stop [port]"; exit 1 ;;
esac
