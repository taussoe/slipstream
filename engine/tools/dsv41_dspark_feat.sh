#!/bin/bash
# research/21: DSpark training data from the self-generated DeepSeek replies (r13_gen.py --model deepseek, run through
# the router into $R/samples.jsonl): stops the generator and the router, builds the ids (dsv41_dspark_ids.py) and dumps
# the features of every row (dsrun VE_DS_FEAT_DUMP: drafter context rows + head input, the balanced configuration),
# then starts the router again (also on failure). Log: $R/feat.log; data: $R/data/{train,heldout}.{ids,meta.jsonl,mh,hd,idx}
set -u
R=${R:-~/r13ds}; T=~/slipstream/engine/tools; S=~/slipstream/server
PY=~/slipstream-venv/bin/python
exec >> $R/feat.log 2>&1
log() { echo "$(date '+%F %T') $*"; }
P=$(pgrep -f "[r]13_gen.py 8080 $R")
[ -n "$P" ] && { log "generator stop ($P)"; kill $P; sleep 5; }
log "router stop"
bash $S/router-ctl.sh stop
trap 'log "router start"; bash $S/router-ctl.sh start; log done' EXIT
sleep 10
rm -rf $R/data
$PY $T/dsv41_dspark_ids.py ~/dsv41/orig $R/samples.jsonl $R/data || exit 1
for part in heldout train; do
  log "features $part: $(wc -l < $R/data/$part.ids) sequences"
  env DS_DENSE=$HOME/dsv41/dense1017 DS_X3=$HOME/dsv41/x3_1017 VE_ARENA_GB=118 VE_COMM_SLOT_MB=34 VE_COMM_STRIPE_KB=8 \
      VE_DS_DSPARK=$HOME/dsv41/dsp_1017 VE_DS_HEAD3=$HOME/dsv41/head4_1017 VE_DS_FEAT_DUMP=$R/data/$part \
      bash ~/slipstream/engine/tests/ds_tp2_run.sh $R/data/$part.ids /tmp/feat_$part --rows 2048 | grep -v '^seq ' || exit 1
  log "features $part done: $(wc -l < $R/data/$part.idx) sequences, $(du -sh $R/data/$part.mh | cut -f1) mh"
done
