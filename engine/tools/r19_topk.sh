#!/bin/bash
# research/19 step 2 on chip: fixed top-k (VE_TOPK) and the expert union of MTP verification on GLM-5.3-Flash (grun, TP2,
# build-dev on both nodes), while the router is stopped.
#   1. KL: teacher-forced logits (grun --dump) of one step-1 chat sample (rendered prompt + GLM's reply, ~/r19/gen) each of
#      code / Danish / English / math, up to 2000 tokens, at top-k 8 7 6 5 4 (r19_topk_kl.py compares with top-8 afterwards)
#   2. decode with MTP drafts (production default), 15 chat prompts x 512 greedy tokens, VE_UNION_STATS=1: tok/s, tok/step,
#      verify step time and experts per MoE layer by window rows R, at top-k 8 7 6
#   3. serial decode (--no-draft), 5 prompts x 256 tokens, at top-k 8 6
#   4. the router is started again (also on failure)
# Log: ~/r19/topk/run.log
set -u -o pipefail
R=~/r19/topk; T=~/slipstream/engine/tools; S=~/slipstream/server
PY=~/slipstream-venv/bin/python
SNAP=$HOME/.cache/huggingface/hub/models--nvidia--GLM-5.3-Flash-NVFP4/snapshots/da920bb0b9f4a06727223a349e55468e38352348
W=$HOME/vmodels/glm53c_tp2
RUN=~/slipstream/engine/tests/glm_tp2_run.sh; CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
export VE_BIN=~/slipstream/engine/build-dev/grun VE_EXL3=$HOME/vmodels/x3o_tp2 VE_ARENA_GB=118 VE_SLOTS=1
mkdir -p $R
exec >> $R/run.log 2>&1
log() { echo "$(date '+%F %T') $*"; }

log "waiting for an idle router"
while true; do
  idle=$(curl -s localhost:8080/router/status | $PY -c "
import json, sys
m = json.load(sys.stdin)['models']
print(int(all(x['active'] == 0 and x['state'] in ('stopped', 'ready') and (x['state'] == 'stopped' or (x['idle_s'] or 0) >= 300) for x in m)))" 2>/dev/null)
  [ "$idle" = 1 ] && break
  sleep 60
done
finish() { log "router start"; bash $S/router-ctl.sh start; log "done"; }
trap finish EXIT
log "router stop"
bash $S/router-ctl.sh stop
sleep 5

# inputs: KL text (a step-1 sample per domain, GLM tokenizer), chat prompts (3 per domain of r19_prompts.json)
$PY - "$T/r19_prompts.json" "$SNAP" ~/r19/gen $R <<'EOF' || { log "inputs failed"; exit 1; }
import json, os, sys
from tokenizers import Tokenizer
P = json.load(open(sys.argv[1]))
tk = Tokenizer.from_file(f"{sys.argv[2]}/tokenizer.json")
gen, out = sys.argv[3], sys.argv[4]
done = set()
for f in sorted(os.listdir(gen)):
    if not f.endswith(".out.txt"):
        continue
    prompt = open(os.path.join(gen, f[:-len(".out.txt")] + ".txt"), encoding="utf-8").read()
    reply = open(os.path.join(gen, f), encoding="utf-8").read().partition("\n")[2]
    for d, short in (("code", "code"), ("prose_da", "da"), ("prose_en", "en"), ("math", "math")):
        if short not in done and any(p in prompt for p in P[d][5:]):   # not one of the decode prompts (ps[:3])
            ids = tk.encode(prompt + reply, add_special_tokens=False).ids[:2000]
            open(f"{out}/kl_{short}.txt", "w").write(" ".join(map(str, ids)))
            done.add(short)
assert len(done) == 4, done
EOF
$PY - "$T/r19_prompts.json" > $R/prompts.json <<'EOF'
import json, sys
P = json.load(open(sys.argv[1]))
print(json.dumps([p for d, ps in P.items() if not d.startswith("_") for p in ps[:3]], ensure_ascii=False))
EOF
: > $R/prompts.txt
$PY -c "import json; [print(p.replace(chr(10), ' ')) for p in json.load(open('$R/prompts.json'))]" | while IFS= read -r p; do
  $PY $T/encode_chat.py $SNAP "$p" >> $R/prompts.txt
done
head -1 $R/prompts.txt > $R/prompt0.txt
head -5 $R/prompts.txt > $R/prompts5.txt
log "inputs: $(cat $R/kl_*.txt | wc -w) KL ids, $(wc -l < $R/prompts.txt) prompts"

for k in 8 7 6 5 4; do
  for d in code da en math; do
    log "kl k=$k $d"
    rm -f $R/kl_${d}_k$k.r?.f16
    ssh $CHAP "mkdir -p $R; rm -f $R/kl_${d}_k$k.r1.f16"   # rank 1 writes its vocab half on chap
    VE_TOPK=$k VE_DUMP=$R/kl_${d}_k$k bash $RUN $W $R/kl_$d.txt --dump | grep -v "^ids:" || { log "kl k=$k $d failed"; exit 1; }
    scp -q $CHAP:$R/kl_${d}_k$k.r1.f16 $R/ && ssh $CHAP "rm -f $R/kl_${d}_k$k.r1.f16" || { log "kl k=$k $d: no rank-1 dump"; exit 1; }
  done
done
for k in 8 7 6; do
  log "gen k=$k"
  VE_TOPK=$k VE_UNION_STATS=1 bash $RUN $W $R/prompt0.txt --multi $R/prompts.txt --gen 512 | grep -v "^ids:" || { log "gen k=$k failed"; exit 1; }
done
for k in 8 6; do
  log "serial k=$k"
  VE_TOPK=$k bash $RUN $W $R/prompt0.txt --multi $R/prompts5.txt --gen 256 --no-draft | grep -v "^ids:" || { log "serial k=$k failed"; exit 1; }
done
log "kl"
for d in code da en math; do
  $PY $T/r19_topk_kl.py $R/kl_$d.txt $R/kl_${d}_k8 $R/kl_${d}_k7 $R/kl_${d}_k6 $R/kl_${d}_k5 $R/kl_${d}_k4 | tee $R/kl_$d.md
done
