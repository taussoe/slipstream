#!/bin/bash
# research/13: drafter training features from the self-generated data (router-idle run on chip; chap is rank 1):
#   1. r13_ids.py: ~/r13/dump -> ~/r13/feat/{train,heldout}.ids (+ .meta.jsonl)
#   2. grun --multi <ids> --gen 1 --no-draft with VE_TAP_DUMP (the x3o quant the router serves): taps per row
#      -> ~/r13/feat/{train,heldout}/taps.{f8,sc,pos} (~20 KB per token)
# The router is stopped meanwhile and started again at the end (also on failure). A part with a `done` file is skipped.
# Log: ~/r13/feat/run.log
set -u -o pipefail
R=~/r13; O=$R/feat; T=~/slipstream/engine/tools; VM=/home/tas/vmodels
PY=~/slipstream-venv/bin/python
SNAP=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*)
mkdir -p $O; chmod 700 $O
exec >> $O/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; log "done"; }
[ -f $O/ids.done ] || { $PY $T/r13_ids.py $SNAP $R/dump $O && touch $O/ids.done; } || { log "r13_ids failed"; exit 1; }
log "ids: $(wc -l < $O/train.ids) train, $(wc -l < $O/heldout.ids) heldout"
log "router stop"
bash ~/slipstream/server/router-ctl.sh stop
trap finish EXIT
until ! pgrep -x grun > /dev/null && ! pgrep -f "[v]serve[.]py" > /dev/null; do sleep 5; done
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1 VE_EXL3=$VM/x3o_tp2 VE_PF_ROWS=8192
for part in heldout train; do
  [ -f $O/$part/done ] && continue
  rm -rf $O/$part; mkdir -p $O/$part
  VE_TAP_DUMP=$O/$part bash ~/slipstream/engine/tests/glm_tp2_run.sh $VM/glm53c_tp2 ~/r19/topk/prompt0.txt \
      --multi $O/$part.ids --gen 1 --no-draft | grep -E "multi total|rror" || { log "taps $part failed"; exit 1; }
  touch $O/$part/done
  log "taps $part: $(du -sh $O/$part | cut -f1)"
done
log "R13_TAPS_DONE"
