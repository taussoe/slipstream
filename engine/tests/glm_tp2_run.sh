#!/bin/bash
# Two-node tensor-parallel grun (GLM-5.3-Flash): rank 1 (follower) on SLIPSTREAM_FOLLOWER, rank 0 (leader) here.
#   glm_tp2_run.sh <weights_prefix> <ids_file> [grun args...]   (rank r loads <prefix>_r<r> on its own node)
# VE_* variables listed below are passed to the follower too (both ranks must run the same modes).
# VE_LEADER_WRAP: a command prefix for the leader only, e.g. "nsys profile -o /tmp/x -t cuda" (profiling under the guard).
set -u
P=$1; IDS=$2; shift 2
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../../server/env.sh"
source "$SCRIPT_DIR/../../server/ve_forward.sh"   # + every VE_* read by code both ranks run
if [ -z "$SLIPSTREAM_FOLLOWER" ] || [ -z "$SLIPSTREAM_LEADER_IP" ]; then
  echo "glm_tp2_run.sh requires SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER (see ~/.config/slipstream/cluster.env)" >&2
  exit 1
fi
B_LOCAL=${VE_BIN:-$SLIPSTREAM_ROOT/engine/build/grun}
B_REMOTE=${VE_BIN:-$SLIPSTREAM_REMOTE_DIR/engine/build/grun}
LEADER_IB="${VE_TP_IB:-$SLIPSTREAM_IB_DEV}"
FOLLOWER_IB="${SLIPSTREAM_FOLLOWER_IB_DEV:-$LEADER_IB}"
# Guard: refuse to start while a grun / vserve already runs on either node or less than VE_MIN_FREE_GB (default 80) is free.
MINF=${VE_MIN_FREE_GB:-80}
check() {   # $1: node label; stdin: "<running processes>|<MemAvailable GB>"
  IFS='|' read -r procs free
  if [ -n "$procs" ]; then echo "glm_tp2_run: $1 already runs: $procs" >&2; exit 3; fi
  if [ "$free" -lt "$MINF" ]; then echo "glm_tp2_run: $1 has only $free GB available (< $MINF)" >&2; exit 3; fi
}
PROBE='echo "$(pgrep -x grun | tr "\n" " ")$(pgrep -f "[v]serve[.]py" | tr "\n" " ")|$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo)"'
# (check reads from a here-string, not a pipe: a pipe would run it in a subshell whose exit does not stop this script)
check leader <<< "$(bash -c "$PROBE")"
check follower <<< "$(ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "$PROBE")"
ENVS=$(ve_forward_env VE_SPIN VE_CMD_TRACE VE_DFLASH VE_DFLASH_TARGET VE_DFLASH_BF16 VE_COMM_TRACE VE_UNION_STATS VE_MEGA VE_MEGA_PF VE_MEGA_PROF VE_MEGA_SPLIT VE_MEGA_OPS VE_PDL VE_LAYERS VE_SLOTS VE_MAX_POS VE_GLM_FMT VE_ARENA_GB VE_NO_GRAPHS VE_DUMP VE_MTP_WIRING VE_NO_MTP VE_PF_ROWS VE_AR16 VE_PIPE_MIN VE_PREFILL_FP8 VE_PREFILL_A4 VE_ATT_TC VE_TC_PROJ VE_A4_ROWS VE_PF_BF16 VE_FP8_V2 VE_CALIB_DUMP VE_CALIB_LAYERS VE_CALIB_Y VE_TAP_DUMP VE_EXL3 VE_X3_ROWS VE_X3_PF VE_X3_XIN VE_IDX_TC VE_KV_TOKENS VE_KV_RESERVE_GB VE_IDX_CHECK VE_PF_FUSED_AR BB_SAME VE_ATT_DEC_TC VE_X3_FP8 VE_X3_FP8_MIN VE_X3_FP8_UNFUSED VE_HC_RB VE_TOPK)
ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "VE_TP_RANK=1 VE_TP_PEER=$SLIPSTREAM_LEADER_IP VE_TP_IB=$FOLLOWER_IB $ENVS $B_REMOTE ${P}_r1 /dev/null $* > /tmp/glm_follower.log 2>&1" &
F=$!
VE_TP_RANK=0 VE_TP_IB="$LEADER_IB" ${VE_LEADER_WRAP:-} "$B_LOCAL" "${P}_r0" "$IDS" "$@"
rc=$?
wait $F || { echo "follower failed:"; ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "tail -20 /tmp/glm_follower.log"; }
exit $rc
