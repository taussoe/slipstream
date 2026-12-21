#!/bin/bash
# research/21: a third GPU (any CUDA box with docker + the pytorch image) takes phase-2 layers off the two Sparks.
# Runs on the machine that reaches all three (ssh "${SLIPSTREAM_SYNC_LEADER:?set SLIPSTREAM_SYNC_LEADER}", chap through chip, the helper): per layer it claims the
# layer on its Spark (<out>/p2/layer_<L>.safetensors.claim: dsv41_quant.py skips it there), streams the layer's shard
# and calibration dump to the helper, runs dsv41_quant.py p2 there and copies the result back into the Spark's p2 dir.
# The next layer is fetched while one runs. Layers a Spark has already started are skipped.
#   dsv41_quant_steal.sh <helper> <helper_dir> <queue: chip:12 chap:32 ...>
# helper_dir holds tools/ (exl3_quant.py, dsv41_quant.py), out/calib.json, out/todo.json and run_p2.sh <L> (docker run
# of dsv41_quant.py p2 on L<L>/{src,dump} into out/, log p2_L<L>.log ending in "EXIT <status>").
set -u
H=$1; HD=$2; shift 2
CHAP="${SLIPSTREAM_FOLLOWER:?set SLIPSTREAM_FOLLOWER}"
# one multiplexed connection to the helper: a firewall rate limit (ufw "limit": ~6 new connections / 30 s) refuses
# the many short sessions otherwise
hs() { ssh -o ControlMaster=auto -o ControlPath=/tmp/steal-cm-%r@%h:%p -o ControlPersist=2h $H "$@"; }
on() {   # on <node> <cmd>: run on chip or chap
  if [ "$1" = chip ]; then ssh "${SLIPSTREAM_SYNC_LEADER:?set SLIPSTREAM_SYNC_LEADER}" "$2"; else ssh "${SLIPSTREAM_SYNC_LEADER:?set SLIPSTREAM_SYNC_LEADER}" "ssh $CHAP '$2'"; fi
}
shard_of() {   # the layer's expert shard on its node
  local n=$(printf "model-%05d-of-00048.safetensors" $(( $2 + 3 )))
  if [ "$1" = chip ]; then echo "~/dsv41/src1017/$n"
  else echo "~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*/$n"; fi
}
fetch() {   # fetch <node> <L>: shard + dump into <helper_dir>/L<L> (size-checked, 3 tries each)
  local nd=$1 L=$2 s f d t
  s=$(shard_of $nd $L)
  hs "mkdir -p $HD/L$L/src $HD/L$L/dump" < /dev/null
  for f in "$s:src" "~/dsv41/q/dump/L$L.x16:dump"; do
    d=${f##*:}; f=${f%:*}
    for t in 1 2 3; do
      on $nd "cat $f" | hs "cat > $HD/L$L/$d/$(basename $f).tmp"
      [ "$(on $nd "stat -L -c %s $f" < /dev/null)" = "$(hs "stat -c %s $HD/L$L/$d/$(basename $f).tmp" < /dev/null)" ] &&
        hs "mv $HD/L$L/$d/$(basename $f).tmp $HD/L$L/$d/$(basename $f)" < /dev/null && break
      echo "$(date +%T) L$L: $(basename $f) short, again"
    done
  done
  echo "$(date +%T) L$L fetched"
}
claim() {   # claim <node> <L>: 0 if claimed (the Spark has neither started nor finished it)
  on $1 "f=~/dsv41/q/p2/layer_$2.safetensors; test -e \$f && exit 1; grep -q \"^layer $2 p2: [dg]\" ~/dsv41/q/p2_*.log 2>/dev/null && exit 1; touch \$f.claim"
}
q=("$@"); i=0; next=""
while [ $i -lt ${#q[@]} ] || [ -n "$next" ]; do
  if [ -z "$next" ]; then   # claim + fetch the first claimable layer
    while [ $i -lt ${#q[@]} ]; do
      nd=${q[$i]%%:*}; L=${q[$i]##*:}; i=$((i + 1))
      if claim $nd $L; then fetch $nd $L; next="$nd:$L"; break; fi
      echo "$(date +%T) L$L: started on $nd, skipped"
    done
    [ -z "$next" ] && break
  fi
  cur=$next; next=""; nd=${cur%%:*}; L=${cur##*:}
  echo "$(date +%T) L$L: p2 on $H"
  # detached on the helper (a dropped ssh connection must not kill it): <helper_dir>/run_p2.sh, polled below
  hs "cd $HD && rm -f p2_L$L.log && setsid nohup bash run_p2.sh $L > /dev/null 2>&1 < /dev/null &" < /dev/null
  # prefetch the next layer meanwhile
  while [ $i -lt ${#q[@]} ]; do
    n2=${q[$i]%%:*}; L2=${q[$i]##*:}; i=$((i + 1))
    if claim $n2 $L2; then fetch $n2 $L2; next="$n2:$L2"; break; fi
    echo "$(date +%T) L$L2: started on $n2, skipped"
  done
  until hs "grep -q '^EXIT' $HD/p2_L$L.log" < /dev/null 2>/dev/null; do sleep 30; done
  if ! hs "grep -q 'layer $L p2: .* tensors in' $HD/p2_L$L.log"; then
    echo "$(date +%T) L$L FAILED on $H: claim released"; on $nd "rm -f ~/dsv41/q/p2/layer_$L.safetensors.claim"
    hs "tail -5 $HD/p2_L$L.log"; continue
  fi
  for x in json safetensors; do
    hs "cat $HD/out/p2/layer_$L.$x" | on $nd "cat > ~/dsv41/q/p2/layer_$L.$x.tmp && mv ~/dsv41/q/p2/layer_$L.$x.tmp ~/dsv41/q/p2/layer_$L.$x"
  done
  on $nd "rm -f ~/dsv41/q/p2/layer_$L.safetensors.claim"
  hs "rm -rf $HD/L$L"
  echo "$(date +%T) L$L done on $H, copied to $nd ($(hs "grep 'tensors in' $HD/p2_L$L.log"))"
done
echo "$(date +%T) STEAL_DONE"
