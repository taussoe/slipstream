#!/bin/bash
# Two-node DeepSeek-V4.1-Flash dsrun: rank 1 on SLIPSTREAM_FOLLOWER, rank 0 here (research/21).
#   ds_tp2_run.sh <ids_file> <out_prefix> [dsrun args...]
# Weights: $DS_DENSE_r<r> (+ engram_L*.rows; default ~/dsv41/dense) and $DS_X3_r<r> (default ~/dsv41/x3) on each node.
# The ids file is copied to the follower.
# VE_LEADER_WRAP / VE_FOLLOWER_WRAP: a command prefix for rank 0 / rank 1, e.g. "nsys profile -o /tmp/x -t cuda".
# Guard (Spark OOM hang): refuses while a grun / vserve / dsrun runs on either node or less than VE_MIN_FREE_GB
# (default 105) is available.
set -u
IDS=$1; OUT=$2; shift 2
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../../server/env.sh"
source "$SCRIPT_DIR/../../server/ve_forward.sh"   # + every VE_* read by code both ranks run
if [ -z "$SLIPSTREAM_FOLLOWER" ] || [ -z "$SLIPSTREAM_LEADER_IP" ]; then
  echo "ds_tp2_run.sh requires SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER (see ~/.config/slipstream/cluster.env)" >&2
  exit 1
fi
B_LOCAL=${VE_BIN:-$SLIPSTREAM_ROOT/engine/build/dsrun}
B_REMOTE=${VE_BIN:-$SLIPSTREAM_REMOTE_DIR/engine/build/dsrun}
DN=${DS_DENSE:-~/dsv41/dense}; X3=${DS_X3:-~/dsv41/x3}
LEADER_IB="${VE_TP_IB:-$SLIPSTREAM_IB_DEV}"
FOLLOWER_IB="${SLIPSTREAM_FOLLOWER_IB_DEV:-$LEADER_IB}"
MINF=${VE_MIN_FREE_GB:-105}
check() {
  IFS='|' read -r procs free
  if [ -n "$procs" ]; then echo "ds_tp2_run: $1 already runs: $procs" >&2; exit 3; fi
  if [ "$free" -lt "$MINF" ]; then echo "ds_tp2_run: $1 has only $free GB available (< $MINF)" >&2; exit 3; fi
}
PROBE='echo "$(pgrep -x grun | tr "\n" " ")$(pgrep -x dsrun | tr "\n" " ")$(pgrep -f "[v]serve[.]py" | tr "\n" " ")|$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo)"'
check leader <<< "$(bash -c "$PROBE")"
check follower <<< "$(ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "$PROBE")"
scp -q "$IDS" "$SLIPSTREAM_FOLLOWER:/tmp/ds_ids.txt"
ENVS=$(ve_forward_env VE_ARENA_GB VE_SPIN VE_COMM_TRACE VE_DS_NO_DEC VE_NO_GRAPHS VE_CALIB_DUMP VE_CALIB_DENSE VE_CALIB_ONLY VE_DS_DX3 VE_DS_HEAD3 VE_DS_HEAD3_MAIN VE_DS_IO_THREADS VE_DS_IO_THREADS_DEC VE_COMM_SLOT_MB VE_DS_URING VE_DS_HTIME VE_DS_EARLY VE_DS_PDL VE_DS_SA_OLD VE_DS_SA8 VE_DS_AR16 VE_DS_ARP VE_DS_DSPARK VE_DS_SPEC VE_DS_SPEC_K VE_COMM_STRIPE_KB VE_DS_DSPX3 VE_DS_DRAFT_K VE_DS_FUSE_FIN VE_DS_HPM1 VE_DS_DRAFT_DUMP VE_DS_FORCE VE_DS_BOUNDED VE_DS_PF_ENDS VE_DS_IPR_OLD VE_DS_REPLAY VE_DS_TOPK_OLD VE_DS_FEAT_DUMP VE_DS_POISON)
ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "VE_TP_RANK=1 VE_TP_PEER=$SLIPSTREAM_LEADER_IP VE_TP_IB=$FOLLOWER_IB $ENVS ${VE_FOLLOWER_WRAP:-} $B_REMOTE ${DN}_r1 ${X3}_r1 /tmp/ds_ids.txt /tmp/ds_out $* > /tmp/ds_follower.log 2>&1" &
F=$!
VE_TP_RANK=0 VE_TP_IB="$LEADER_IB" ${VE_LEADER_WRAP:-} "$B_LOCAL" "${DN}_r0" "${X3}_r0" "$IDS" "$OUT" "$@"
rc=$?
wait $F || { echo "follower failed:"; ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "tail -20 /tmp/ds_follower.log"; }
scp -q "$SLIPSTREAM_FOLLOWER:/tmp/ds_out.r1.f16" "$OUT.r1.f16" 2>/dev/null
exit $rc
