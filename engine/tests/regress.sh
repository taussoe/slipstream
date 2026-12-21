#!/bin/bash
# slipstream regression checks on a Spark (run with the server stopped; needs ~75 GB GPU memory free).
#   regress.sh <weights_dir> <ids_dir>
# 1) prefill invariance: logits of the last prompt token must be bit-identical for every chunking
#    (512/64/8 rows vs 1 row) at lengths that exercise each path (< 64, < 512, > 512).
# 2) speculative == serial: greedy output with prompt-lookup drafting must equal plain decoding.
set -u
W=${1:-$HOME/vmodels/qwen38fnc}; I=${2:-$HOME/slipstream-data}   # inputs: tests/make_test_ids.py
source "$(dirname "$0")/../../server/env.sh"
B="$(dirname "$0")/../build/vrun"; PY="$SLIPSTREAM_PYTHON"; fail=0
# 1) and 2) check the exact path (prefill numerics == decode numerics); the fast prefill path (W8A8 projections,
# tensor-core router) is checked separately below for determinism across prefill chunkings
export VE_PREFILL_FP8=0
for f in ids_code.txt ids1900.txt; do
  [ -f "$I/$f" ] || { echo "MISSING $f (run tests/make_test_ids.py)"; fail=1; continue; }
  "$B" "$W" "$I/$f" --gen 1 --dump-logits /tmp/rg_a.f32 > /dev/null 2>&1
  for c in 1 8; do
    "$B" "$W" "$I/$f" --gen 1 --prefill-chunk $c --dump-logits /tmp/rg_b.f32 > /dev/null 2>&1
    r=$($PY -c "import numpy as n;print(n.array_equal(n.fromfile('/tmp/rg_a.f32',n.float32),n.fromfile('/tmp/rg_b.f32',n.float32)))")
    echo "invariance $f default vs chunk $c: $r"; [ "$r" = True ] || fail=1
  done
done
if [ -f "$I/ids8k.txt" ]; then   # long prompt: 4096-row chunks (and their tail chunks) vs 512-row chunks
  "$B" "$W" "$I/ids8k.txt" --gen 1 --dump-logits /tmp/rg_a.f32 > /dev/null 2>&1
  "$B" "$W" "$I/ids8k.txt" --gen 1 --prefill-chunk 512 --dump-logits /tmp/rg_b.f32 > /dev/null 2>&1
  cmp -s /tmp/rg_a.f32 /tmp/rg_b.f32 && r=True || r=False
  echo "invariance ids8k.txt default vs chunk 512: $r"; [ "$r" = True ] || fail=1
fi
if [ -f "$I/ids_code.txt" ]; then
  a=$("$B" "$W" "$I/ids_code.txt" --gen 96 2>&1 | tail -1); b=$("$B" "$W" "$I/ids_code.txt" --gen 96 --spec 7 2>&1 | tail -1)
  [ "$a" = "$b" ] && echo "spec == serial: True" || { echo "spec == serial: False"; fail=1; }
fi
if [ -f "$I/ids8k.txt" ]; then   # fast prefill: 4096-row vs 512-row chunks must agree bit for bit
  VE_PREFILL_FP8=1 "$B" "$W" "$I/ids8k.txt" --gen 1 --dump-logits /tmp/rg_a.f32 > /dev/null 2>&1
  VE_PREFILL_FP8=1 "$B" "$W" "$I/ids8k.txt" --gen 1 --prefill-chunk 512 --dump-logits /tmp/rg_b.f32 > /dev/null 2>&1
  cmp -s /tmp/rg_a.f32 /tmp/rg_b.f32 && r=True || r=False
  echo "fast prefill ids8k.txt: chunk 4096 vs 512: $r"; [ "$r" = True ] || fail=1
fi
[ $fail = 0 ] && echo "ALL PASS" || { echo "FAILURES"; exit 1; }
