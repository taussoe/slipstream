#!/bin/bash
# research/17 A, round 2 follow-up: where does the prose loss sit? x3m325_u with x3o's (K4) tensors for one group at a time.
set -u -o pipefail
V=~/vquant; Q=$V/q2; E=$Q/eval; T=~/slipstream/engine/tools; CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
PY=~/slipstream-venv/bin/python; VM=$HOME/vmodels
W=$VM/glm53c_tp2; R19=~/r19/topk; RUN=~/slipstream/engine/tests/glm_tp2_run.sh
CONFIGS="${CONFIGS:-a:3-16 b:17-30 c:31-44 d:down}"
exec >> $Q/run_h.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; }
log "router stop"
bash ~/slipstream/server/router-ctl.sh stop
trap finish EXIT
until ! pgrep -x grun > /dev/null && ! pgrep -f vserve > /dev/null; do sleep 5; done
scp -q $T/exl3_hybrid.py $CHAP:slipstream/engine/tools/ || exit 1
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1
dump() {
  ssh $CHAP "mkdir -p $E; rm -f $3.r1.f16"; rm -f $3.r?.f16
  VE_EXL3=$VM/$1 VE_DUMP=$3 bash $RUN $W $2 --dump | grep -v "^ids:" || return 1
  scp -q $CHAP:$3.r1.f16 $E/ && ssh $CHAP "rm -f $3.r1.f16"
}
for c in $CONFIGS; do
  n=h${c%%:*}; s=${c#*:}; ov=x3h_${n}_tp2
  log "$n = x3m325_u + x3o[$s]"
  ssh $CHAP "~/slipstream-venv/bin/python ~/slipstream/engine/tools/exl3_hybrid.py $VM/x3m325_u_tp2_r1 $VM/x3o_tp2_r1 $VM/${ov}_r1 $s" &
  $PY $T/exl3_hybrid.py $VM/x3m325_u_tp2_r0 $VM/x3o_tp2_r0 $VM/${ov}_r0 $s; wait
  for d in en da; do dump $ov $R19/kl_$d.txt $E/kl_${d}_$ov || { log "dump $ov $d failed"; exit 1; }; done
  rm -rf $VM/${ov}_r0; ssh $CHAP "rm -rf $VM/${ov}_r1"
  for d in en da; do $PY $T/r19_topk_kl.py $R19/kl_$d.txt $R19/kl_${d}_k8 $E/kl_${d}_$ov | grep all; done
done
log "R17_HYB_DONE"
