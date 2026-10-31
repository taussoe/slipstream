#!/bin/bash
# research/17 A: calibration-domain test. Prose / code / math activations of layers 12, 23 (grun --multi, VE_CALIB_DUMP),
# then r17_prose_lt.py (corpus vs prose Hessians, error per domain). Router stopped meanwhile.
set -u -o pipefail
V=~/vquant; Q=$V/q2; PR=$V/prose; T=~/slipstream/engine/tools; VM=/home/tas/vmodels
W=$VM/glm53c_tp2; RUN=~/slipstream/engine/tests/glm_tp2_run.sh
BF=$(ls -d ~/.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash-BF16/snapshots/*)
IMG=nvcr.io/nvidia/pytorch:26.07-py3
LAYERS=${LAYERS:-12,23}
exec >> $Q/run_plt.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; }
log "router stop"
bash ~/slipstream/server/router-ctl.sh stop
trap finish EXIT
until ! pgrep -x grun > /dev/null && ! pgrep -f vserve > /dev/null; do sleep 5; done
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1 VE_EXL3=$VM/x3o_tp2 VE_CALIB_LAYERS=$LAYERS
for d in prose_en prose_da code math; do
  [ -f $PR/$d/done ] && continue
  rm -rf $PR/$d; mkdir -p $PR/$d
  VE_CALIB_DUMP=$PR/$d bash $RUN $W ~/r19/topk/prompt0.txt --multi $PR/$d.txt --gen 1 --no-draft | grep -E "multi total|rror" || { log "dump $d failed"; exit 1; }
  touch $PR/$d/done; log "dump $d: $(ls -la $PR/$d | grep x16 | head -1)"
done
for L in ${LAYERS//,/ }; do
  docker run --rm --gpus all --user 1000:1000 -e HOME=/home/tas -e PYTHONDONTWRITEBYTECODE=1 -v /home/tas:/home/tas -w $T \
    --entrypoint python3 $IMG $T/r17_prose_lt.py $BF $V/calib/dump_all $PR $PR $L 16 $Q/plt_L$L.json 2>&1 | grep --line-buffered -v -i warn
done
log "R17_PLT_DONE"
