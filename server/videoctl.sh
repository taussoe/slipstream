#!/bin/bash
# start | stop the video server: videogen.py (the /v1/videos API), MiniMax H3 through diffusers.
# Needs ~/media-venv and the model in the Hugging Face cache (hf download MiniMaxAI/MiniMax-H3, without FL2VA/ Ref2VA/;
# transformer_ref/ is the reference model) and lightx2v/Minimax-h3-Turbo's two 8-step 768p LoRAs (fl2v v1.0, ref2v v1.1).
#   videoctl.sh start [port]       on this Spark alone (default port 18090; waits until it answers)
#   videoctl.sh start-tp [port]    on both Sparks, run on chip (where the router is): rank 1 here, rank 0 with the API on
#                                  chap (192.168.100.11); the transformer is split between them (videogen.py)
#   videoctl.sh stop | stop-tp
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
PY=~/media-venv/bin/python
PORT=${2:-18090}
PID=/tmp/vvideogen.pid
CHAP=192.168.100.11
stop() {
  p=$(cat $PID 2>/dev/null)
  [ -n "$p" ] && kill "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
  [ -n "$p" ] && kill -9 "$p" 2>/dev/null
  rm -f $PID
  true
}
# launch [rank world]: the server process on this Spark (rank 0 serves the API; other ranks follow it)
launch() {
  cd "$DIR"
  [ -f ~/media/video.env ] && . ~/media/video.env   # local settings (VG_*), e.g. while measuring
  # off CPU 19: the engines' comm proxy spins there; offline: the weights are already here. A memory cap on the
  # process's host memory (GPU memory is not counted): a loader that reads a model into memory is killed there,
  # instead of taking the whole node out of memory (a global OOM can hard-lock a Spark)
  # Triton (torch.compile) builds C helpers against Python's headers: the system has none, uv's Python 3.12 does
  export CPATH=${CPATH:-$(ls -d ~/.local/share/uv/python/cpython-3.12*/include/python3.12 2>/dev/null | head -1)}
  # both Sparks: NCCL and the control channel over the direct link (both of its RoCE devices)
  export RANK=${1:-0} WORLD_SIZE=${2:-1} MASTER_ADDR=$CHAP MASTER_PORT=29512 NCCL_SOCKET_IFNAME=enp1s0f1np1 \
    GLOO_SOCKET_IFNAME=enp1s0f1np1 NCCL_IB_HCA=rocep1s0f1,roceP2p1s0f1
  HF_HUB_OFFLINE=1 VG_ATTN=${VG_ATTN-} VG_PROFILE=${VG_PROFILE-} VG_FP8=${VG_FP8-} VG_COMPILE=${VG_COMPILE-1} VG_TURBO_FILE=${VG_TURBO_FILE-} VG_TURBO_REF_FILE=${VG_TURBO_REF_FILE-} VG_TURBO_STEPS=${VG_TURBO_STEPS-} VG_PAR_DECODE=${VG_PAR_DECODE-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup systemd-run --user --scope -q -p MemoryMax=${MEDIA_CPU_MAX-32G} -p MemorySwapMax=0 taskset -c 0-18 $PY videogen.py --port "$PORT" > /tmp/vvideogen.log 2>&1 < /dev/null &
  echo $! > $PID
}
# wait_up <host> <seconds>: until the API answers, while this Spark's process lives
wait_up() {
  for _ in $(seq 1 "$2"); do
    curl -s -f "$1:$PORT/health" > /dev/null && { echo "video server up"; return 0; }
    kill -0 "$(cat $PID)" 2>/dev/null || break
    sleep 1
  done
  return 1
}
start() {
  launch
  wait_up localhost 240 && return 0
  echo "video server failed to start"; tail -5 /tmp/vvideogen.log; stop; return 1
}
start_tp() {   # the model loads on both before the API answers: whole transformer (split after), text encoder
  launch 1 2
  ssh -o BatchMode=yes $CHAP "bash ~/slipstream/server/videoctl.sh start-rank0 $PORT" || { stop; return 1; }
  wait_up $CHAP 600 && return 0
  echo "video server failed to start"; tail -5 /tmp/vvideogen.log; ssh -o BatchMode=yes $CHAP "tail -5 /tmp/vvideogen.log"
  stop_tp; return 1
}
stop_tp() {
  ssh -o BatchMode=yes $CHAP "bash ~/slipstream/server/videoctl.sh stop"
  stop
}
case "${1:-}" in
  start) start ;;
  stop) stop ;;
  start-tp) start_tp ;;
  stop-tp) stop_tp ;;
  start-rank0) launch 0 2 ;;   # used by start-tp over ssh
  *) echo "usage: $0 start|stop|start-tp|stop-tp [port]"; exit 1 ;;
esac
