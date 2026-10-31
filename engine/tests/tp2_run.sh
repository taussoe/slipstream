#!/bin/bash
# Two-node tensor-parallel vrun: rank 1 (follower) on chap, rank 0 (leader) here on chip.
#   tp2_run.sh <weights_prefix> <ids_file> [vrun args...]
# weights_prefix: e.g. ~/vmodels/qwen38fn3_tp2 -> rank r loads <prefix>_r<r> on its own node.
# The ids file is only read by the leader (the follower receives every step's tokens).
set -u
P=$1; IDS=$2; shift 2
B=~/slipstream/engine/build/vrun
CHAP=192.168.100.11; LEADER_IP=192.168.100.10
source "$(dirname "$0")/../../server/ve_forward.sh"   # + every VE_* read by code both ranks run
ENVS=$(ve_forward_env VE_LAYERS VE_PDL VE_PIPE VE_PREFILL_FP8 VE_PREFILL_A4 VE_AR16 VE_ATTN8 VE_SP VE_PIPE_MIN VE_SLOTS)
ssh $CHAP "VE_TP_RANK=1 VE_TP_PEER=$LEADER_IP $ENVS $B ${P}_r1 /dev/null $* > /tmp/tp2_follower.log 2>&1" &
F=$!
VE_TP_RANK=0 $B ${P}_r0 "$IDS" "$@"
rc=$?
wait $F || { echo "follower failed:"; tail -5 /tmp/tp2_follower.log 2>/dev/null; ssh $CHAP "tail -20 /tmp/tp2_follower.log"; }
exit $rc
