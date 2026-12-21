#!/bin/bash
# research/13 + 17: a night of self-generated GLM-5.3-Flash data (r13_gen.py) on chip, with the router stopped:
#   1. stops the router (and its models), checks both nodes are free
#   2. GLM-5.3-Flash TP2 as the router runs it (x3o, MTP), $SLOTS slots (default 8), VE_DUMP_PROMPTS -> $R/dump (exact prompts / replies)
#   3. r13_gen.py until $UNTIL (default 06:45), then stops the server and starts the router again (also on failure)
# Log: ~/r13/run.log; data: ~/r13/samples.jsonl + ~/r13/dump
set -u
R=~/r13; T=~/slipstream/engine/tools; S=~/slipstream/server
PY=~/slipstream-venv/bin/python
SNAP=$(ls -d ~/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/*)
W=$HOME/vmodels/glm53c_tp2
PORT=18099; CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
UNTIL=${UNTIL:-06:45}
SLOTS=${SLOTS:-8}; WORKERS=${WORKERS:-$((SLOTS * 3 / 2))}
mkdir -p $R/dump; chmod 700 $R
exec >> $R/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }

serve() {
  env VE_INSTANCE=r13 VE_SLOTS=$SLOTS VE_ARENA_GB=118 VE_EXL3=$HOME/vmodels/x3o_tp2 VE_PF_ROWS=8192 VE_DUMP_PROMPTS=$R/dump \
      bash $S/ctl.sh start-tp2 $W --snapshot $SNAP --model-name GLM-5.3-Flash --arena-gb 118 --port $PORT --host 127.0.0.1
}
unserve() { VE_INSTANCE=r13 bash $S/ctl.sh stop; }
finish() { unserve; log "router start"; bash $S/router-ctl.sh start; log "done"; }

log "router stop"
bash $S/router-ctl.sh stop
trap finish EXIT
sleep 5
PROBE='echo "$(pgrep -x grun | tr "\n" " ")$(pgrep -x vrun | tr "\n" " ")$(pgrep -f "[v]serve[.]py" | tr "\n" " ")|$(awk "/MemAvailable/ {print int(\$2 / 1048576)}" /proc/meminfo)"'
for n in chip chap; do
  if [ $n = chip ]; then p=$(bash -c "$PROBE"); else p=$(ssh $CHAP "$PROBE"); fi
  procs=${p%|*}; free=${p#*|}
  if [ -n "$procs" ] || [ "$free" -lt 110 ]; then log "$n not free: procs '$procs', $free GB available"; exit 1; fi
done
serve || { log "serve failed"; exit 1; }
until curl -s -m 5 localhost:$PORT/health > /dev/null; do sleep 10; done
log "server up ($SLOTS slots, $WORKERS workers); generating until $UNTIL"
$PY $T/r13_gen.py $PORT $R --until $UNTIL --workers $WORKERS
log "R13_GEN_DONE $(wc -l < $R/samples.jsonl) samples, dump $(du -sh $R/dump | cut -f1)"
