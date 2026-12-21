#!/bin/bash
# start | stop the image server on this Spark (or remotely on SLIPSTREAM_FOLLOWER): imagegen.py (/v1/images API),
# Qwen-Image 2.1 through diffusers.
# Needs ~/media-venv (or SLIPSTREAM_MEDIA_PYTHON) and the model in the Hugging Face cache (hf download Qwen/Qwen-Image-2.1).
#   imagectl.sh start|stop [port]                on this Spark (default port 18091; waits until it answers)
#   imagectl.sh start-remote|stop-remote [port]  on SLIPSTREAM_FOLLOWER over SSH
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
source "$DIR/env.sh"
PY="$SLIPSTREAM_MEDIA_PYTHON"
PORT=${2:-18091}
PID=/tmp/iimagegen.pid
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
  # off CPU 19: the engines' comm proxy spins there; offline: the weights are already here. A memory cap on the
  # process's host memory (GPU memory is not counted): a loader that reads a model into memory is killed there,
  # instead of taking the whole node out of memory (a global OOM can hard-lock a Spark)
  HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup systemd-run --user --scope -q -p MemoryMax=${MEDIA_CPU_MAX-32G} -p MemorySwapMax=0 taskset -c 0-18 "$PY" imagegen.py --port "$PORT" > /tmp/iimagegen.log 2>&1 < /dev/null &
  echo $! > $PID
  for _ in $(seq 1 240); do
    curl -s -f "localhost:$PORT/health" > /dev/null && { echo "image server up"; return 0; }
    kill -0 "$(cat $PID)" 2>/dev/null || break
    sleep 1
  done
  echo "image server failed to start"; tail -5 /tmp/iimagegen.log; stop; return 1
}
start_remote() {
  if [ -z "$SLIPSTREAM_FOLLOWER" ]; then
    echo "imagectl.sh start-remote requires SLIPSTREAM_FOLLOWER (see ~/.config/slipstream/cluster.env)" >&2
    return 1
  fi
  ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "bash $SLIPSTREAM_REMOTE_DIR/server/imagectl.sh start $PORT"
}
stop_remote() {
  [ -n "$SLIPSTREAM_FOLLOWER" ] || return 0
  ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "bash $SLIPSTREAM_REMOTE_DIR/server/imagectl.sh stop"
}
case "${1:-}" in
  start) start ;;
  stop) stop ;;
  start-remote) start_remote ;;
  stop-remote) stop_remote ;;
  *) echo "usage: $0 start|stop|start-remote|stop-remote [port]"; exit 1 ;;
esac
