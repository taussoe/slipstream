#!/bin/bash
# Third-party sources the engine builds against (not in git: engine/third_party/). Run once per machine.
#   xgrammar (Apache-2.0): grammar-constrained decoding (src/runtime/constraint.cpp), pinned commit
set -euo pipefail
cd "$(dirname "$0")/.."
XG_COMMIT=3641b5c   # mlc-ai/xgrammar main, 2026-10 ("build: update dependencies (#950)")
mkdir -p third_party
if [ ! -d third_party/xgrammar/.git ]; then
  git clone -q https://github.com/mlc-ai/xgrammar.git third_party/xgrammar
fi
cd third_party/xgrammar
git fetch -q origin
git checkout -q "$XG_COMMIT"
git submodule update -q --init 3rdparty/dlpack
echo "xgrammar $(git log --oneline -1)"
