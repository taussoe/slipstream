#!/bin/bash
# research/17 A, round 2 (after tools/r17_mix_run.sh): widths allocated by serving usage instead of the calibration
# corpus' routing (exl3_quant_mix.py usage / alloc .. _u: English / Danish prose lost 4x the KL of code in round 1),
# on chip with the router stopped:
#   1. phase 3 on both nodes (todo_u.json: the matrices round 1 did not quantize; chip layers 3-25, chap 26-44)
#   2. assemble x3m325_u / x3m30_u, build the overlays
#   3. the same eval as round 1 (KL vs x3o's step-2 dumps and vs BF16, round 1's dumps reused; serial and MTP speed)
#   4. the router is started again
# Log: ~/vquant/q2/run_u.log. Results: ~/vquant/q2/eval/*_u.md
set -u -o pipefail
V=~/vquant; Q=$V/q2; E=$Q/eval; T=~/slipstream/engine/tools; CHAP=192.168.100.11
PY=~/slipstream-venv/bin/python
IMG=nvcr.io/nvidia/pytorch:26.07-py3
NV=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*)
W=/home/tas/vmodels/glm53c_tp2; R19=~/r19/topk; R17=$V/r17
RUN=~/slipstream/engine/tests/glm_tp2_run.sh
TARGETS="3.25_u 3.0_u"
OLD="x3m325_tp2 x3m30_tp2 x3m30g_tp2"
exec >> $Q/run_u.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
finish() { log "router start"; bash ~/slipstream/server/router-ctl.sh start; }
dock() { docker run --rm --gpus all --user 1000:1000 -e HOME=/home/tas -e PYTHONDONTWRITEBYTECODE=1 -v /home/tas:/home/tas \
           -w $T --entrypoint python3 $IMG "$@" 2>&1 | grep --line-buffered -v -i "warn"; }
name() { local t=${1/./}; echo "x3m${t}"; }   # 3.25_u -> x3m325_u

log "router stop"
bash ~/slipstream/server/router-ctl.sh stop
trap finish EXIT
until ! pgrep -x grun > /dev/null && ! pgrep -f vserve > /dev/null; do sleep 5; done

log "1. phase 3"
scp -q $Q/todo_u.json $CHAP:vquant/q2/ && scp -q $T/exl3_quant_mix.py $CHAP:slipstream/engine/tools/ || exit 1
ssh $CHAP "cd ~; setsid nohup bash ~/vquant/q2/p.sh p3 26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44 > ~/vquant/q2/p3_chap.log 2>&1 < /dev/null &"
bash $Q/p.sh p3 3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25 > $Q/p3_chip.log 2>&1
until ssh $CHAP "grep -q 'ALL_DONE p3' vquant/q2/p3_chap.log" 2>/dev/null; do sleep 60; done
mkdir -p $Q/p3
for L in $(seq 26 44); do scp -q "$CHAP:vquant/q2/p3/layer_$L.*" $Q/p3/ || { log "fetching p3 L$L failed"; exit 1; }; done
[ "$(ls $Q/p3/layer_*.safetensors | wc -l)" -eq 42 ] || { log "phase 3 incomplete"; exit 1; }
log "phase 3 done"

log "2. assemble + overlays"
for t in $TARGETS; do
  n=$(name $t)
  [ -f $Q/$n/mix.json ] || dock exl3_quant_mix.py assemble $Q $t $Q/$n || { log "assemble $t failed"; exit 1; }
  for r in 0 1; do
    o=/home/tas/vmodels/${n}_tp2_r$r
    [ -f $o/index.json ] && continue
    $PY $T/exl3_overlay.py $Q/$n $NV $o --tp 2 --rank $r --shared-src $Q/$n | tail -1 || { log "overlay $t r$r failed"; exit 1; }
  done
  ssh $CHAP "rm -rf /home/tas/vmodels/${n}_tp2_r1" && scp -rq /home/tas/vmodels/${n}_tp2_r1 $CHAP:/home/tas/vmodels/ || { log "copy r1 failed"; exit 1; }
  rm -rf /home/tas/vmodels/${n}_tp2_r1 $Q/$n/layer_*.safetensors
  log "$n: r0 $(du -sh /home/tas/vmodels/${n}_tp2_r0 | cut -f1)"
done

log "3. eval"
export VE_BIN=~/slipstream/engine/build-dev/grun VE_ARENA_GB=118 VE_SLOTS=1
dump() {   # overlay, ids file, out prefix (rank 1 writes its vocab half on chap)
  ssh $CHAP "mkdir -p $E; rm -f $3.r1.f16"; rm -f $3.r?.f16
  VE_EXL3=/home/tas/vmodels/$1 VE_DUMP=$3 bash $RUN $W $2 --dump | grep -v "^ids:" || return 1
  scp -q $CHAP:$3.r1.f16 $E/ && ssh $CHAP "rm -f $3.r1.f16"
}
NEW=$(for t in $TARGETS; do echo $(name $t)_tp2; done)
for ov in $NEW; do
  dump $ov $E/ids_code.txt $E/bf_code_$ov && dump $ov $E/ids_en129.txt $E/bf_en_$ov || { log "dump $ov bf failed"; exit 1; }
  for d in code da en math; do dump $ov $R19/kl_$d.txt $E/kl_${d}_$ov || { log "dump $ov $d failed"; exit 1; }; done
done
for d in code en; do
  ids=$E/ids_$d.txt; [ $d = en ] && ids=$E/ids_en129.txt
  $PY ~/slipstream/engine/ref/glm_kl.py $ids $R17/lp_$d.npz $E/bf_${d}_x3o_tp2 $(for o in $OLD $NEW; do echo $E/bf_${d}_$o; done) | tee $E/bf16_${d}_u.md
done
for d in code da en math; do
  $PY $T/r19_topk_kl.py $R19/kl_$d.txt $R19/kl_${d}_k8 $(for o in $OLD $NEW; do echo $E/kl_${d}_$o; done) | tee $E/x3o_${d}_u.md
done
for ov in $NEW; do
  log "speed $ov"
  VE_EXL3=/home/tas/vmodels/$ov bash $RUN $W $R19/prompt0.txt --multi $R19/prompts5.txt --gen 256 --no-draft | grep -v "^ids:" | tail -3
  VE_EXL3=/home/tas/vmodels/$ov bash $RUN $W $R19/prompt0.txt --multi $R19/prompts.txt --gen 512 | grep -v "^ids:" | tail -8
done
log "R17_MIX_U_DONE"
