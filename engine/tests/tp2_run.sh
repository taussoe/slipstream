#!/bin/bash
# Two-node tensor-parallel vrun: rank 1 (follower) on SLIPSTREAM_FOLLOWER, rank 0 (leader) here.
#   tp2_run.sh <weights_prefix> <ids_file> [vrun args...]
# weights_prefix: e.g. ~/vmodels/qwen38fnc_tp2 -> rank r loads <prefix>_r<r> on its own node.
# The ids file is only read by the leader (the follower receives every step's tokens).
set -u
P=$1; IDS=$2; shift 2
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../../server/env.sh"
source "$SCRIPT_DIR/../../server/ve_forward.sh"   # + every VE_* read by code both ranks run
if [ -z "$SLIPSTREAM_FOLLOWER" ] || [ -z "$SLIPSTREAM_LEADER_IP" ]; then
  echo "tp2_run.sh requires SLIPSTREAM_LEADER_IP and SLIPSTREAM_FOLLOWER (see ~/.config/slipstream/cluster.env)" >&2
  exit 1
fi
B_LOCAL=${VE_BIN:-$SLIPSTREAM_ROOT/engine/build/vrun}
B_REMOTE=${VE_BIN:-$SLIPSTREAM_REMOTE_DIR/engine/build/vrun}
LEADER_IB="${VE_TP_IB:-$SLIPSTREAM_IB_DEV}"
FOLLOWER_IB="${SLIPSTREAM_FOLLOWER_IB_DEV:-$LEADER_IB}"
ENVS=$(ve_forward_env VE_LAYERS VE_PDL VE_PIPE VE_PREFILL_FP8 VE_PREFILL_A4 VE_AR16 VE_ATTN8 VE_SP VE_PIPE_MIN VE_SLOTS)
ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "VE_TP_RANK=1 VE_TP_PEER=$SLIPSTREAM_LEADER_IP VE_TP_IB=$FOLLOWER_IB $ENVS $B_REMOTE ${P}_r1 /dev/null $* > /tmp/tp2_follower.log 2>&1" &
F=$!
VE_TP_RANK=0 VE_TP_IB="$LEADER_IB" "$B_LOCAL" "${P}_r0" "$IDS" "$@"
rc=$?
wait $F || { echo "follower failed:"; tail -5 /tmp/tp2_follower.log 2>/dev/null; ssh -o BatchMode=yes "$SLIPSTREAM_FOLLOWER" "tail -20 /tmp/tp2_follower.log"; }
exit $rc
