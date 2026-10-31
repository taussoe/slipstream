#!/bin/bash
# research/13, a router-idle night on chip + chap: train our own drafter (block 8, DFlash2 layout).
#   1. taps of the held-out ids (VE_TAP_DUMP, grun --multi); on failure the night falls back to r13_gen_run.sh
#   2. DFlash2's held-out score with our forward (the baseline, and a check of the forward; evaluation only)
#   3. taps of the training ids
#   4. r13_train.py on chip until $UNTIL (held-out eval every 1000 steps; $OUT = best, $OUT/last = latest)
# FEAT: the features dir (ids from ~/r13/feat), OUT, TRAIN_ARGS (extra r13_train.py flags). Night 3 (2026-10-15):
# FEAT=~/r13/feat OUT=~/r13/drafter TRAIN_ARGS= (taps only, plain SDPA, 256 blocks / step).
# The router is stopped meanwhile and started again at the end (also on failure). Log: $FEAT/night.log
set -u -o pipefail
R=~/r13; O=${FEAT:-$R/feat2}; OUT=${OUT:-$R/drafter2}; T=~/slipstream/engine/tools; VM=/home/tas/vmodels
UNTIL=${UNTIL:-06:30}
TRAIN_ARGS=${TRAIN_ARGS:---flex --compile --anchors 512 --seg 4096 --kl 1.0 --ce 0.1}
mkdir -p $O; chmod 700 $O
for f in train.ids train.meta.jsonl heldout.ids heldout.meta.jsonl; do [ -f $O/$f ] || cp $R/feat/$f $O/; done
BF=$(ls -d ~/.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash-BF16/snapshots/*)
DF=~/.cache/huggingface/hub/models--incoai--GLM-5.3-Flash-DFlash2/snapshots/bf582e4eacc1810f76656d1811693ff6c6737d2a
IMG=nvcr.io/nvidia/pytorch:26.07-py3
exec >> $O/night.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; log "done"; }
fallback() { log "FALLBACK: $1; data generation instead"; trap - EXIT; UNTIL=06:45 exec bash $T/r13_gen_run.sh; }
taps() {   # $1: part
  [ -f $O/$1/done ] && return 0
  rm -rf $O/$1; mkdir -p $O/$1
  VE_TAP_DUMP=$O/$1 bash ~/slipstream/engine/tests/glm_tp2_run.sh $VM/glm53c_tp2 ~/r19/topk/prompt0.txt \
      --multi $O/$1.ids --gen 1 --no-draft | grep -E "multi total|rror" || return 1
  touch $O/$1/done
  log "taps $1: $(du -sh $O/$1 | cut -f1)"
}
train() {   # args for r13_train.py
  docker run --rm --gpus all --ipc=host --user 1000:1000 -e HOME=/home/tas -e PYTHONDONTWRITEBYTECODE=1 \
    -v /home/tas:/home/tas -w $T --entrypoint python3 $IMG $T/r13_train.py "$@" 2>&1 | grep --line-buffered -v -i warn
}

log "night: router stop ($O -> $OUT; $TRAIN_ARGS)"
bash ~/slipstream/server/router-ctl.sh stop
trap finish EXIT
until ! pgrep -x grun > /dev/null && ! pgrep -f "[v]serve[.]py" > /dev/null; do sleep 5; done
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1 VE_EXL3=$VM/x3o_tp2 VE_PF_ROWS=8192
taps heldout || fallback "held-out taps failed"
train $BF x x $R/none --heldout-ids $O/heldout.ids --heldout-taps $O/heldout --eval-only $DF \
  || log "baseline eval failed (training goes on)"
taps train || fallback "training taps failed"
log "taps done; free memory chip $(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo) GB"
# minutes until $UNTIL (tomorrow if already past)
end=$(date -d "$UNTIL" +%s); now=$(date +%s); [ $end -le $now ] && end=$((end + 86400))
MIN=$(( (end - now) / 60 - 10 ))
log "training for $MIN minutes"
train $BF $O/train.ids $O/train $OUT --heldout-ids $O/heldout.ids --heldout-taps $O/heldout --minutes $MIN $TRAIN_ARGS \
  || fallback "training failed"
log "R13_NIGHT_DONE"
