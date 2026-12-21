#!/bin/bash
# research/17 (after research/19's literature review) on chip, while the router is stopped:
#   1. the engine's routing of two texts (code / English, 257 tokens of each step-1 sample, ~/r19/topk/kl_*.txt), prefill
#      path (one 257-row step) and decode path (1-row steps), build-dev grun with VE_CALIB_DUMP (+ VE_CALIB_DECODE)
#   2. in parallel, both on chip:
#      - GPU: exl3_layer_test.py "mix" (gate / up / down each at K2 / K3 / K4) for layers 3, 20, 40, every 4th expert
#      - CPU: the BF16 numpy reference over the same tokens with --save-routing / --save-lp (expert shift, KL reference)
#   3. the router is started again (also on failure)
# Log: ~/vquant/r17/run.log. Afterwards (no GPU): exl3_proj_alloc.py ~/vquant/r17/mix; route_shift.py ref_<d>.npz eng_*_<d>
set -u -o pipefail
V=~/vquant; O=$V/r17; T=~/slipstream/engine/tools; S=~/slipstream/server; CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
PY=~/slipstream-venv/bin/python
IMG=nvcr.io/nvidia/pytorch:26.07-py3
BF=$(ls -d ~/.cache/huggingface/hub/models--zai-org--GLM-5.3-Flash-BF16/snapshots/*)
NV=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*)
W=$HOME/vmodels/glm53c_tp2
RUN=~/slipstream/engine/tests/glm_tp2_run.sh
mkdir -p $O/mix
exec >> $O/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
dock() { docker run --rm --gpus all --user "$(id -u):$(id -g)" -e HOME=$HOME -e PYTHONDONTWRITEBYTECODE=1 -v $HOME:$HOME \
           -w $T --entrypoint python3 $IMG "$@" 2>&1 | grep -v -i "warn"; }

log "waiting for an idle router"
while true; do
  idle=$(curl -s localhost:8080/router/status | $PY -c "
import json, sys
m = json.load(sys.stdin)['models']
print(int(all(x['active'] == 0 and x['state'] in ('stopped', 'ready') and (x['state'] == 'stopped' or (x['idle_s'] or 0) >= 900) for x in m)))" 2>/dev/null)
  [ "$idle" = 1 ] && break
  sleep 60
done
finish() { log "router start"; bash $S/router-ctl.sh start; log "done"; }
trap finish EXIT
log "router stop"
bash $S/router-ctl.sh stop
sleep 5
PROBE='echo "$(pgrep -x grun | tr "\n" " ")$(pgrep -x vrun | tr "\n" " ")$(pgrep -f "[v]serve[.]py|[v]ideogen|[i]magegen" | tr "\n" " ")|$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo)"'
for n in chip chap; do
  if [ $n = chip ]; then p=$(bash -c "$PROBE"); else p=$(ssh $CHAP "$PROBE"); fi
  procs=${p%|*}; free=${p#*|}
  if [ -n "$procs" ] || [ "$free" -lt 110 ]; then log "$n not free: procs '$procs', $free GB available"; exit 1; fi
done

log "1. engine routing"
for d in code en; do
  tr -s ' ' '\n' < ~/r19/topk/kl_$d.txt | head -257 | tr '\n' ' ' > $O/ids_$d.txt
  rm -rf $O/eng_pf_$d $O/eng_dec_$d; mkdir -p $O/eng_pf_$d $O/eng_dec_$d
  VE_BIN=~/slipstream/engine/build-dev/grun VE_EXL3=$HOME/vmodels/x3o_tp2 VE_ARENA_GB=118 VE_SLOTS=1 VE_CALIB_DUMP=$O/eng_pf_$d \
    VE_CALIB_NOX=1 bash $RUN $W $O/ids_$d.txt --chunk 8192 | grep -v "^ids:" || { log "engine pf $d failed"; exit 1; }
  VE_BIN=~/slipstream/engine/build-dev/grun VE_EXL3=$HOME/vmodels/x3o_tp2 VE_ARENA_GB=118 VE_SLOTS=1 VE_CALIB_DUMP=$O/eng_dec_$d \
    VE_CALIB_NOX=1 VE_CALIB_DECODE=1 VE_NO_GRAPHS=1 bash $RUN $W $O/ids_$d.txt --chunk 1 | grep -v "^ids:" || { log "engine dec $d failed"; exit 1; }
  log "engine $d: pf $(stat -c %s $O/eng_pf_$d/L3.ids) B, dec $(stat -c %s $O/eng_dec_$d/L3.ids) B (36 B per row)"
done

log "2. layer test (GPU) + BF16 reference (CPU)"
for L in 3 20 40; do
  dock exl3_layer_test.py $BF $NV $V/calib/dump $O/mix $L mix every:4 > $O/mix/L$L.log &
done
for d in code en; do
  $PY ~/slipstream/engine/ref/glm5next.py --snapshot $BF --ppl $O/ids_$d.txt --ppl-ids --save-routing $O/ref_$d.npz \
    --save-lp $O/lp_$d.npz --expert-cache-gb 24 > $O/ref_$d.log 2>&1 || log "reference $d failed"
  log "reference $d: $(tail -1 $O/ref_$d.log)"
done
wait
log "layer test: $(grep -c '^L' $O/mix/L3.log) / $(grep -c '^L' $O/mix/L20.log) / $(grep -c '^L' $O/mix/L40.log) experts"
