#!/bin/bash
# start | stop the video server on this Spark: headless ComfyUI (127.0.0.1:8188) + videogen.py (the /v1/videos API).
# Models are in ~/comfy/h3 (hf download Comfy-Org/MiniMax-H3 ...), linked into ComfyUI's model folders.
#   videoctl.sh start [port]     (default 18090; waits until both answer)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
C=~/comfy/ComfyUI
PY=~/comfy-venv/bin/python
PORT=${2:-18090}
link_models() {
  for d in diffusion_models text_encoders vae loras; do
    for f in ~/comfy/h3/$d/*.safetensors; do [ -e "$f" ] && ln -sf "$f" "$C/models/$d/$(basename "$f")"; done
  done
}
stop() {
  for n in videogen comfy; do
    p=$(cat /tmp/v$n.pid 2>/dev/null)
    [ -n "$p" ] && kill "$p" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    [ -n "$p" ] && kill -9 "$p" 2>/dev/null
    rm -f /tmp/v$n.pid
  done
  true
}
# MiniMax H3 default: our NVFP4 model with the Turbo LoRA merged in (video/h3_nvfp4.py); VG_H3_UNET / VG_H3_MERGED override
export VG_H3_UNET=${VG_H3_UNET-minimax_h3_fl2va_pruned_turbo8_nvfp4.safetensors}
export VG_H3_MERGED=${VG_H3_MERGED-1}
start() {
  link_models
  cd "$C"
  # --gpu-only: unified memory; the models stay resident between jobs (unloading only costs reload time)
  # whole files read at once (the default disk-backed lazy loading pages in at ~100 MB/s), no asset scanning;
  # VG_ARGS: extra ComfyUI flags (default: SageAttention, 8-bit attention)
  setsid nohup taskset -c 0-18 $PY main.py --listen 127.0.0.1 --port 8188 --gpu-only --disable-auto-launch --disable-fast-disk --disable-mmap --disable-assets ${VG_ARGS---use-sage-attention} \
    > /tmp/vcomfy.log 2>&1 < /dev/null &
  echo $! > /tmp/vcomfy.pid
  setsid nohup taskset -c 0-18 $PY "$DIR/videogen.py" --port "$PORT" > /tmp/vvideogen.log 2>&1 < /dev/null &
  echo $! > /tmp/vvideogen.pid
  for _ in $(seq 1 180); do
    curl -s -f localhost:$PORT/health > /dev/null && { echo "video server up"; return 0; }
    kill -0 "$(cat /tmp/vcomfy.pid)" 2>/dev/null || break
    sleep 1
  done
  echo "video server failed to start"; tail -5 /tmp/vcomfy.log; stop; return 1
}
case "${1:-}" in
  start) start ;;
  stop) stop ;;
  *) echo "usage: $0 start|stop [port]"; exit 1 ;;
esac
