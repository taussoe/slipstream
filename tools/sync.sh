#!/bin/bash
# Sync this repo to both Sparks. chip is reachable from the Mac; chap only via chip's direct link.
# Files ignored by git (build outputs, results, binaries) are neither sent nor deleted remotely; neither are the
# build directories (build, build-dev, build-q35, ...: --delete would remove a router entry's library) or
# .claude/ (local worktrees with old source).
set -euo pipefail
cd "$(dirname "$0")/.."
/usr/bin/rsync -az --delete --exclude .git --filter=':- .gitignore' --exclude 'build/' --exclude 'build-*/' --exclude '.claude/' --exclude 'third_party/' --exclude 'bench/phase0/results/' ./ chip.local:~/slipstream/
ssh chip.local "rsync -az --delete --exclude .git --filter=':- .gitignore' --exclude build/ --exclude 'build-*/' --exclude .claude/ --exclude third_party/ --exclude bench/phase0/results/ ~/slipstream/ 192.168.100.11:~/slipstream/"
echo "synced to chip and chap"
