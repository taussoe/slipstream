#!/bin/bash
# research/17 A: the full mixed-width requant of GLM-5.3-Flash after phase 1 (tools/exl3_quant_mix.py), on chip:
#   1. wait for phase 1 on both nodes (chip layers 3-25, chap 26-44; ~/vquant/q2/p.sh), fetch chap's error stats
#   2. widths for two targets (3.25 and 3.0 bpw decode traffic), phase 2 (the K2 / K4 matrices) on both nodes; a third
#      target 3.0g: 3.0 with layers 3, 43 and 44 at phase 1's widths (their routed output is 100-10000x the others',
#      equal relative-error weighting gave them ~2 bpw); a restart while phase 2 runs waits for it instead
#   3. assemble each target, build the engine overlays (x3m<bpw>_tp2_r0 / _r1)
#   4. quality and speed against today's overlay x3o (build-dev grun, glm53c base, as research/19 step 2):
#      - KL vs x3o's top-8 dumps of step 2 (~/r19/topk/kl_*_k8, 4 texts, ~1500 tokens each) via r19_topk_kl.py
#      - KL vs the BF16 checkpoint (glm5next.py log-probs ~/vquant/r17/lp_{code,en}.npz) via ref/glm_kl.py, x3o too
#      - x3o rerun on one text with this build: must match its step-2 dump (the K2 / per-matrix-width loader)
#      - serial decode (5 prompts x 256 tokens, no draft) and MTP (15 prompts x 512 tokens)
#   5. the router is started again (also on failure; it was stopped for the whole run)
# Log: ~/vquant/q2/run.log. Results: ~/vquant/q2/eval/
set -u -o pipefail
V=~/vquant; Q=$V/q2; E=$Q/eval; T=~/slipstream/engine/tools; CHAP=192.168.100.11
PY=~/slipstream-venv/bin/python
IMG=nvcr.io/nvidia/pytorch:26.07-py3
NV=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*)
W=/home/tas/vmodels/glm53c_tp2; R19=~/r19/topk; R17=$V/r17
RUN=~/slipstream/engine/tests/glm_tp2_run.sh
TARGETS="3.25 3.0 3.0g"
mkdir -p $E
exec >> $Q/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; }
trap finish EXIT
dock() { docker run --rm --gpus all --user 1000:1000 -e HOME=/home/tas -e PYTHONDONTWRITEBYTECODE=1 -v /home/tas:/home/tas \
           -w $T --entrypoint python3 $IMG "$@" 2>&1 | grep --line-buffered -v -i "warn"; }
name() { echo "x3m${1/./}"; }   # 3.25 -> x3m325

log "1. waiting for phase 1"
until grep -q "ALL_DONE p1" $Q/p1_chip.log 2>/dev/null && ssh $CHAP "grep -q 'ALL_DONE p1' vquant/q2/p1_chap.log" 2>/dev/null; do sleep 120; done
n_chip=$(ls $Q/p1/layer_*.safetensors | wc -l); n_chap=$(ssh $CHAP "ls vquant/q2/p1/layer_*.safetensors | wc -l")
log "phase 1: chip $n_chip layers, chap $n_chap layers"
[ $((n_chip + n_chap)) -eq 42 ] || { log "phase 1 incomplete"; exit 1; }
scp -q "$CHAP:vquant/q2/p1/layer_*.json" $Q/p1/ || { log "fetching chap stats failed"; exit 1; }

log "2. allocation"
if [ ! -f $Q/p2_chip.log ]; then
  $PY $T/exl3_quant_mix.py alloc $Q 3.25,3.0 || { log "alloc failed"; exit 1; }
  scp -q $Q/todo.json $CHAP:vquant/q2/ || exit 1
  ssh $CHAP "cd ~; setsid nohup bash ~/vquant/q2/p.sh p2 26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44 > ~/vquant/q2/p2_chap.log 2>&1 < /dev/null &"
  bash $Q/p.sh p2 3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25 > $Q/p2_chip.log 2>&1
fi
$PY $T/exl3_quant_mix.py guard $Q 3.0 3,43,44 3.0g || { log "guard failed"; exit 1; }
until grep -q "ALL_DONE p2" $Q/p2_chip.log && ssh $CHAP "grep -q 'ALL_DONE p2' vquant/q2/p2_chap.log" 2>/dev/null; do sleep 60; done
log "phase 2 done: chip $(grep -c 'tensors in' $Q/p2_chip.log), chap $(ssh $CHAP "grep -c 'tensors in' vquant/q2/p2_chap.log") layers"
for ph in p1 p2; do
  mkdir -p $Q/$ph
  for L in $(seq 26 44); do scp -q "$CHAP:vquant/q2/$ph/layer_$L.*" $Q/$ph/ || { log "fetching $ph L$L failed"; exit 1; }; done
done
[ "$(ls $Q/p2/layer_*.safetensors | wc -l)" -eq 42 ] || { log "phase 2 incomplete"; exit 1; }

log "3. assemble + overlays"
for t in $TARGETS; do
  n=$(name $t)
  [ -f $Q/$n/mix.json ] || dock exl3_quant_mix.py assemble $Q $t $Q/$n || { log "assemble $t failed"; exit 1; }
  for r in 0 1; do
    o=/home/tas/vmodels/${n}_tp2_r$r
    [ -f $o/index.json ] && continue
    $PY $T/exl3_overlay.py $Q/$n $NV $o --tp 2 --rank $r --shared-src $Q/$n | tail -1 || { log "overlay $t r$r failed"; exit 1; }
  done
  ssh $CHAP "rm -rf /home/tas/vmodels/${n}_tp2_r1" && scp -rq /home/tas/vmodels/${n}_tp2_r1 $CHAP:/home/tas/vmodels/ || { log "copy r1 failed"; exit 1; }
  rm -rf /home/tas/vmodels/${n}_tp2_r1
  log "$n: r0 $(du -sh /home/tas/vmodels/${n}_tp2_r0 | cut -f1)"
done

log "4. eval"
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1
head -129 <(tr -s ' ' '\n' < $R17/ids_en.txt) | tr '\n' ' ' > $E/ids_en129.txt
cp $R17/ids_code.txt $E/ids_code.txt
dump() {   # overlay, ids file, out prefix (rank 1 writes its vocab half on chap)
  ssh $CHAP "mkdir -p $E; rm -f $3.r1.f16"; rm -f $3.r?.f16
  VE_EXL3=/home/tas/vmodels/$1 VE_DUMP=$3 bash $RUN $W $2 --dump | grep -v "^ids:" || return 1
  scp -q $CHAP:$3.r1.f16 $E/ && ssh $CHAP "rm -f $3.r1.f16"
}
dump x3o_tp2 $R19/kl_code.txt $E/kl_code_x3o || { log "x3o rerun failed"; exit 1; }
$PY $T/r19_topk_kl.py $R19/kl_code.txt $R19/kl_code_k8 $E/kl_code_x3o | tee $E/rerun.md
for ov in x3o_tp2 $(for t in $TARGETS; do echo $(name $t)_tp2; done); do
  for d in code en; do
    ids=$E/ids_$d.txt; [ $d = en ] && ids=$E/ids_en129.txt
    dump $ov $ids $E/bf_${d}_$ov || { log "dump $ov $d failed"; exit 1; }
  done
  [ $ov = x3o_tp2 ] && continue
  for d in code da en math; do dump $ov $R19/kl_$d.txt $E/kl_${d}_$ov || { log "dump $ov $d failed"; exit 1; }; done
done
for d in code en; do
  ids=$E/ids_$d.txt; [ $d = en ] && ids=$E/ids_en129.txt
  $PY ~/slipstream/engine/ref/glm_kl.py $ids $R17/lp_$d.npz $E/bf_${d}_x3o_tp2 $(for t in $TARGETS; do echo $E/bf_${d}_$(name $t)_tp2; done) | tee $E/bf16_$d.md
done
for d in code da en math; do
  $PY $T/r19_topk_kl.py $R19/kl_$d.txt $R19/kl_${d}_k8 $(for t in $TARGETS; do echo $E/kl_${d}_$(name $t)_tp2; done) | tee $E/x3o_$d.md
done
for ov in x3o_tp2 $(for t in $TARGETS; do echo $(name $t)_tp2; done); do
  log "speed $ov"
  VE_EXL3=/home/tas/vmodels/$ov bash $RUN $W $R19/prompt0.txt --multi $R19/prompts5.txt --gen 256 --no-draft | grep -v "^ids:" | tail -3
  VE_EXL3=/home/tas/vmodels/$ov bash $RUN $W $R19/prompt0.txt --multi $R19/prompts.txt --gen 512 | grep -v "^ids:" | tail -8
done
log "R17_MIX_DONE"
