#!/bin/bash
# chip: full GLM-5.3 layer tests (mix, every 16th expert) on deep layers while chip's GPU idles between Flash phase 2
# and the eval; never overlaps the eval (stops before / kills at "4. eval" in run.log)
set -u
F=$HOME/vquant/full; SH=$F/shards_lt; Q=$HOME/vquant/q2; CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
IMG=nvcr.io/nvidia/pytorch:26.07-py3
say() { echo "$(date '+%F %T') $*"; }
mkdir -p $SH $F/dump2 $F/res2
say "download"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=$HOME -v $HOME:$HOME --entrypoint python3 $IMG -c "
from huggingface_hub import hf_hub_download
import json, re
d='$SH'
for f in ('config.json', 'model.safetensors.index.json'): hf_hub_download('zai-org/GLM-5.3-BF16', f, local_dir=d)
ix = json.load(open(d + '/model.safetensors.index.json'))['weight_map']
need = sorted({f for k, f in ix.items() if re.match(r'model\.layers\.(40|70|20|77)\.', k)})
print(need, flush=True)
for f in need: print(hf_hub_download('zai-org/GLM-5.3-BF16', f, local_dir=d), flush=True)
" 2>&1 | grep -v -i warn
for L in 40 70 20 77; do scp -q $CHAP:vquant/full/dump2/L$L.* $F/dump2/; done
say "waiting for chip phase 2"
until grep -q "ALL_DONE p2" $Q/p2_chip.log; do sleep 60; done
( until grep -q "4. eval" $Q/run.log; do sleep 5; done; docker stop glt 2>/dev/null; say "eval started: stopped" ) &
G=$!
for L in 40 70 20 77; do
  if ssh $CHAP "grep -q 'ALL_DONE p2' vquant/q2/p2_chap.log"; then say "chap phase 2 done: no more layers"; break; fi
  say "layer $L"
  docker run --rm --name glt --gpus all --user "$(id -u):$(id -g)" -e HOME=$HOME -e PYTHONDONTWRITEBYTECODE=1 -v $HOME:$HOME \
    -w $HOME/slipstream/engine/tools --entrypoint python3 $IMG \
    exl3_layer_test.py $SH - $F/dump2 $F/res2 $L mix every:16 2>&1 | grep --line-buffered -v -i warn
done
kill $G 2>/dev/null
say "LT_DONE"
