#!/bin/bash
# start | stop | restart the slipstream server on this machine (pid file, log in /tmp/vserve.log; the logs of the three
# runs before in /tmp/vserve.log.1 .. .3, so a crash's log survives the router starting the model again)
# VE_INSTANCE=<name>: an independent server (own pid / log files here and on the follower; the router runs one per model)
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
source "$DIR/env.sh"
source "$DIR/ve_forward.sh"
INST=${VE_INSTANCE:+-$VE_INSTANCE}
PID=/tmp/vserve$INST.pid
LOG=/tmp/vserve$INST.log
# keep the logs of the last three runs (<log>.1 newest); the same shell snippet runs on the follower for its log
ROTATE='rot() { for i in 2 1; do [ -f "$1.$i" ] && mv -f "$1.$i" "$1.$((i + 1))"; done; [ -f "$1" ] && mv -f "$1" "$1.1"; true; }'
eval "$ROTATE"
stop() {
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
    kill "$(cat "$PID")"
    for _ in $(seq 1 30); do kill -0 "$(cat "$PID")" 2>/dev/null || break; sleep 1; done
    kill -9 "$(cat "$PID")" 2>/dev/null   # still there after 30 s
  fi
  rm -f "$PID"
}
start() {
  cd "$DIR"
  export VE_SLOTS=${VE_SLOTS:-4}   # concurrent sequences on one Spark (its weights leave less room)
  # VE_LEADER_WRAP / VE_FOLLOWER_WRAP: a command prefix for the server process / the follower (e.g. nsys profile ...)
  rot "$LOG"
  local cpp_bin="$DIR/../engine/${VE_BUILD_DIR:-build}/slipstream-server"
  if [ "${VE_SERVER_BACKEND:-python}" = "cpp" ] && [ -x "$cpp_bin" ]; then
    setsid nohup ${VE_LEADER_WRAP:-} taskset -c 0-18 "$cpp_bin" "$@" > "$LOG" 2>&1 < /dev/null &   # native C++17 zero-Python server
  else
    setsid nohup ${VE_LEADER_WRAP:-} taskset -c 0-18 "$SLIPSTREAM_PYTHON" vserve.py "$@" > "$LOG" 2>&1 < /dev/null &   # CPU 19: comm proxy
  fi
  echo $! > "$PID"
  local port=8080 host=127.0.0.1 prev=""
  for a in "$@"; do
    [ "$prev" = "--port" ] && port=$a
    [ "$prev" = "--host" ] && host=$a
    prev=$a
  done
  [ "$host" = "0.0.0.0" ] && host=127.0.0.1
  for _ in $(seq 1 300); do
    curl -s "http://$host:$port/v1/models" > /dev/null && { echo "vserve up (pid $(cat "$PID"))"; return 0; }
    kill -0 "$(cat "$PID")" 2>/dev/null || break   # died while loading
    sleep 1
  done
  echo "vserve failed to start"; tail -5 "$LOG"; return 1
}
# two-node tensor parallel: follower (rank 1) on SLIPSTREAM_FOLLOWER, server (rank 0) here. Weights <prefix>_r0 / <prefix>_r1.
stop_follower() {
  [ -n "$SLIPSTREAM_FOLLOWER" ] || return 0
  if [ -n "$INST" ]; then
    ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "p=\$(cat /tmp/vfollow$INST.pid 2>/dev/null); [ -n \"\$p\" ] && kill \$p 2>/dev/null; for _ in \$(seq 1 30); do kill -0 \$p 2>/dev/null || break; sleep 1; done; [ -n \"\$p\" ] && kill -9 \$p 2>/dev/null; rm -f /tmp/vfollow$INST.pid; true"
  else
    ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" 'pkill -x vrun; pkill -x grun; pkill -x dsrun; pkill -x q35run; pkill -x glimrun; pkill -x ncrun; true'
  fi
}
start_tp2() {
  local prefix=$1; shift
  if [ -z "$SLIPSTREAM_FOLLOWER" ] || [ -z "$SLIPSTREAM_LEADER_IP" ]; then
    echo "TP2 requires SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER (run \`python server/slipstream.py setup\` or create ~/.config/slipstream/cluster.env)." >&2
    return 1
  fi
  stop_follower
  export VE_SLOTS=${VE_SLOTS:-8}   # concurrent sequences (batched decode); both ranks must agree
  # follower binary by model type (index.json of the leader's shard): GLM-5.3-Flash -> grun, DeepSeek-V4.1 -> dsrun,
  # Qwen3.8-Flash-Next -> vrun, Qwen3.5-family dense (Qwen3.8-27B) -> q35run; from engine/$VE_BUILD_DIR (default build)
  local follower=vrun
  if head -c 4096 "${prefix}_r0/index.json" | grep -q '"glm5_next"'; then
    follower=grun
    # EXL3 expert overlay on GLM-5.3-Flash is optional: fall back to base NVFP4 experts if overlay is absent on disk
    if [ -n "${VE_EXL3:-}" ]; then
      local exl3_exp="${VE_EXL3/#\~/$HOME}"
      if [ ! -d "${exl3_exp}_r0" ] && [ ! -d "$exl3_exp" ]; then
        echo "[ctl] VE_EXL3 ($exl3_exp) not found; starting GLM-5.3-Flash with base NVFP4 weights" >&2
        unset VE_EXL3
      fi
    fi
  fi
  if head -c 4096 "${prefix}_r0/index.json" | grep -q '"deepseek_v41"'; then follower=dsrun; fi
  if head -c 4096 "${prefix}_r0/index.json" | grep -q '"qwen3_5"'; then follower=q35run; fi   # Qwen3.5 family (dense)
  if head -c 4096 "${prefix}_r0/index.json" | grep -q '"muse_glimmer"'; then follower=glimrun; fi
  if head -c 4096 "${prefix}_r0/index.json" | grep -q '"nemochonk"'; then follower=ncrun; fi
  # every mode must match on both ranks (the engines compare a fingerprint at start); ve_forward.sh adds every
  # VE_* read by code both ranks run
  local modes
  modes=$(ve_forward_env VE_DFLASH VE_DFLASH_TARGET VE_DFLASH_BF16 VE_DF_TREE VE_DF_TREE_TEMP VE_DF_W4A16 VE_DF_ALPHA VE_KV_FP8 VE_MEGA VE_MEGA_PF VE_PREFILL_FP8 VE_PREFILL_A4 VE_FAST_MASK VE_AR16 VE_ATTN8 VE_SP VE_PIPE_MIN VE_SLOTS VE_NO_GRAPHS VE_PF_ROWS VE_GLM_FMT \
           VE_MAX_POS VE_MTP_WIRING VE_ATT_TC VE_TC_PROJ VE_ARENA_GB VE_NO_MTP VE_EXL3 VE_IDX_TC VE_KV_TOKENS VE_KV_RESERVE_GB VE_MEM_RESERVE_GB VE_BATCH_ROWS VE_DF_BATCH VE_ATT_DEC_TC VE_X3_FP8 VE_X3_FP8_MIN VE_TOPK VE_DS_DSPARK VE_DS_DX3 VE_DS_HEAD3 VE_DS_HEAD3_MAIN VE_DS_IO_THREADS VE_DS_IO_THREADS_DEC VE_PREFIX_SNAPS VE_PREFIX_POOL VE_COMM_SLOT_MB VE_DS_URING VE_SLOT_POS VE_DS_DRAFT1 VE_DS_SA8 VE_DS_ARP VE_DS_AR16 VE_DS_SA_OLD VE_DS_SA32 VE_COMM_STRIPE_KB VE_DS_DSPX3 VE_DS_DRAFT_K VE_DS_FUSE_FIN VE_DS_HPM1 VE_DS_BOUNDED VE_PREFIX_DISK VE_MTP_HIDDEN VE_MAX_ROWS VE_L2_PIN)
  local leader_ib="${VE_TP_IB:-$SLIPSTREAM_IB_DEV}"
  local follower_ib="${SLIPSTREAM_FOLLOWER_IB_DEV:-$leader_ib}"
  ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "$ROTATE; rot /tmp/vfollow$INST.log; VE_TP_RANK=1 VE_TP_PEER=$SLIPSTREAM_LEADER_IP VE_TP_IB=$follower_ib $modes setsid nohup ${VE_FOLLOWER_WRAP:-} $SLIPSTREAM_REMOTE_DIR/engine/${VE_BUILD_DIR:-build}/$follower ${prefix}_r1 /dev/null > /tmp/vfollow$INST.log 2>&1 < /dev/null & echo \$! > /tmp/vfollow$INST.pid"
  VE_TP_RANK=0 VE_TP_IB="$leader_ib" start --weights "${prefix}_r0" "$@"
}
case "${1:-}" in
  start) shift; start "$@" ;;
  start-tp2) shift; start_tp2 "$@" ;;
  stop) stop; stop_follower ;;
  stop-local) stop ;;
  restart) shift; stop; start "$@" ;;
  *) echo "usage: $0 start|stop|stop-local|restart [vserve args] | start-tp2 <weights prefix> [vserve args]"; exit 1 ;;
esac
