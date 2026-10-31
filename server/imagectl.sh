#!/bin/bash
# start | stop the image server on this Spark: headless ComfyUI (127.0.0.1:8189) + imagegen.py (the /v1/images API).
# Models are in ~/comfy/qimg (hf download Comfy-Org/Qwen-Image-2.1 ...), linked into ComfyUI's model folders.
#   imagectl.sh start [port]     (default 18091; waits until both answer)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
C=~/comfy/ComfyUI
PY=~/comfy-venv/bin/python
PORT=${2:-18091}
link_models() {
  for d in diffusion_models text_encoders vae loras; do
    for f in ~/comfy/qimg/$d/*.safetensors; do [ -e "$f" ] && ln -sf "$f" "$C/models/$d/$(basename "$f")"; done
  done
}
stop() {
  for n in imagegen comfy; do
    p=$(cat /tmp/i$n.pid 2>/dev/null)
    [ -n "$p" ] && kill "$p" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    [ -n "$p" ] && kill -9 "$p" 2>/dev/null
    rm -f /tmp/i$n.pid
  done
  true
}
# Qwen-Image 2.1 default: ComfyUI's int8 build; VG_QIMG_UNET overrides (our NVFP4 build)
start() {
  link_models
  cd "$C"
  # --gpu-only: unified memory; the models stay resident between jobs (unloading only costs reload time)
  # whole files read at once (the default disk-backed lazy loading pages in at ~100 MB/s), no asset scanning;
  # VG_ARGS: extra ComfyUI flags (default: SageAttention, 8-bit attention)
  setsid nohup taskset -c 0-18 $PY main.py --listen 127.0.0.1 --port 8189 --gpu-only --disable-auto-launch --disable-fast-disk --disable-mmap --disable-assets ${VG_ARGS---use-sage-attention} \
    > /tmp/icomfy.log 2>&1 < /dev/null &
  echo $! > /tmp/icomfy.pid
  setsid nohup taskset -c 0-18 $PY "$DIR/imagegen.py" --port "$PORT" --comfy http://127.0.0.1:8189 > /tmp/iimagegen.log 2>&1 < /dev/null &
  echo $! > /tmp/iimagegen.pid
  for _ in $(seq 1 180); do
    curl -s -f localhost:$PORT/health > /dev/null && { echo "image server up"; return 0; }
    kill -0 "$(cat /tmp/icomfy.pid)" 2>/dev/null || break
    sleep 1
  done
  echo "image server failed to start"; tail -5 /tmp/icomfy.log; stop; return 1
}
case "${1:-}" in
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 start|stop [port]"; exit 1 ;;
esac
