#!/bin/bash
# research/19 step 1 on chip: GLM-5.3-Flash routing dump per domain (r19_client.py), while the router is idle.
#   r19_run.sh            waits until every router model has been idle >= IDLE_S (default 900 s), then:
#   1. stops the router (and with it its models), checks both nodes are free
#   2. GLM-5.3-Flash with the routing dump (build-dev's libslipstream.so: VE_CALIB_NOX), VE_DUMP_PROMPTS -> $R/gen:
#      chat replies to engine/tools/r19_prompts.json
#   3. restarted without VE_DUMP_PROMPTS: replay of synthetic and Glyph samples (/tmp/vprompts), one at a time
#   4. stops it and starts the router again (also on failure)
# Log: ~/r19/run.log. Analysis afterwards (no GPU): r19_analyze.py ~/r19/dump ~/r19/index.jsonl ~/r19/results.json
set -u
R=~/r19; T=~/slipstream/engine/tools; S=~/slipstream/server
PY=~/slipstream-venv/bin/python
SNAP=$HOME/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/da920bb0b9f4a06727223a349e55468e38352348
W=$HOME/vmodels/glm53c_tp2
PORT=18099
IDLE_S=${IDLE_S:-900}
CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
mkdir -p $R/dump $R/gen; chmod 700 $R $R/gen
exec >> $R/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }

log "waiting for an idle router (>= $IDLE_S s)"
while true; do
  idle=$(curl -s localhost:8080/router/status | $PY -c "
import json, sys
m = json.load(sys.stdin)['models']
print(int(all(x['active'] == 0 and x['state'] in ('stopped', 'ready') and (x['state'] == 'stopped' or (x['idle_s'] or 0) >= $IDLE_S) for x in m)))" 2>/dev/null)
  [ "$idle" = 1 ] && break
  sleep 60
done

serve() {   # serve <extra env...>: GLM-5.3-Flash as the router runs it, minus the drafter and the vision tower
  env VE_INSTANCE=r19 VE_SLOTS=4 VE_ARENA_GB=118 VE_EXL3=$HOME/vmodels/x3o_tp2 VE_MAX_POS=131072 VE_PF_ROWS=8192 \
      VE_PIPE_MIN=0 VE_PREFIX=0 VE_SNAP_MIN=0 VE_CALIB_DUMP=$R/dump VE_CALIB_NOX=1 "$@" \
      bash $S/ctl.sh start-tp2 $W --snapshot $SNAP --model-name GLM-5.3-Flash --arena-gb 118 --port $PORT --host 127.0.0.1 \
      --lib ~/slipstream/engine/build-dev/libslipstream.so
}
unserve() { VE_INSTANCE=r19 bash $S/ctl.sh stop; }
finish() { unserve; log "router start"; bash $S/router-ctl.sh start; log "done"; }
trap finish EXIT

log "router stop"
bash $S/router-ctl.sh stop
sleep 5
PROBE='echo "$(pgrep -x grun | tr "\n" " ")$(pgrep -x vrun | tr "\n" " ")$(pgrep -f "[v]serve[.]py" | tr "\n" " ")|$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo)"'
for n in chip chap; do
  if [ $n = chip ]; then p=$(bash -c "$PROBE"); else p=$(ssh $CHAP "$PROBE"); fi
  procs=${p%|*}; free=${p#*|}
  if [ -n "$procs" ] || [ "$free" -lt 110 ]; then log "$n not free: procs '$procs', $free GB available"; exit 1; fi
done

log "phase 1: replies"
serve VE_DUMP_PROMPTS=$R/gen || exit 1
$PY $T/r19_client.py gen $PORT $T/r19_prompts.json $R
unserve
log "phase 2: replay"
serve || exit 1
$PY $T/r19_client.py replay $PORT $SNAP $T/r19_prompts.json $R/gen /tmp/vprompts $R/dump $R
log "replay finished: $(wc -l < $R/index.jsonl) samples, dump $(du -sh $R/dump | cut -f1)"
