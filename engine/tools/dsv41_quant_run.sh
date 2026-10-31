#!/bin/bash
# research/21: dsv41_quant.py over a layer list on this node's GPU, one process per layer, in the pytorch image
# (exllamav3_ext from torch's extension cache, as ~/vquant/q2/p.sh).
#   [DSQ_PY=<script>] dsv41_quant_run.sh <phase> <shards_dir> <dump_dir> <calib.json> <out> <first> <last>
set -u
ph=$1; src=$2; dump=$3; cal=$4; out=$5; a=$6; b=$7
for L in $(seq $a $b); do
  docker run --rm --gpus all --user 1000:1000 -e HOME=/home/tas -e PYTHONDONTWRITEBYTECODE=1 ${DSQ_EXPERTS:+-e DSQ_EXPERTS=$DSQ_EXPERTS} \
    -v /home/tas:/home/tas -w /home/tas/slipstream/engine/tools --entrypoint python3 nvcr.io/nvidia/pytorch:26.07-py3 \
    ${DSQ_PY:-dsv41_quant.py} $ph $src $dump $cal $out $L 2>&1 | grep --line-buffered -v -i "warn"
done
echo "$(date '+%F %T') ALL_DONE $ph $a-$b"
