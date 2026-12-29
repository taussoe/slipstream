#!/bin/bash
# Sync this repo from a development machine to your DGX Spark(s).
# Configure via ~/.config/slipstream/cluster.env or pass SSH targets directly:
#   SLIPSTREAM_SYNC_LEADER=spark1.local [SLIPSTREAM_FOLLOWER=192.168.100.11] bash tools/sync.sh
#   bash tools/sync.sh <leader_ssh> [follower_ssh]
# Files ignored by git (build outputs, results, binaries) are neither sent nor deleted remotely; neither are the
# build directories (build, build-*, third_party/) or .claude/.
set -euo pipefail
cd "$(dirname "$0")/.."
source server/env.sh

LEADER="${1:-${SLIPSTREAM_SYNC_LEADER:-}}"
FOLLOWER="${2:-${SLIPSTREAM_FOLLOWER:-}}"
DEST="${SLIPSTREAM_REMOTE_DIR:-~/slipstream}"
EXCLUDES=(--exclude .git --include='/.version' --filter=':- .gitignore' --exclude 'build/' --exclude 'build-*/' --exclude '.claude/' --exclude 'third_party/' --exclude 'bench/phase0/results/')

if [ -z "$LEADER" ]; then
  echo "usage: $0 <leader_ssh> [follower_ssh]" >&2
  echo "   or: SLIPSTREAM_SYNC_LEADER=spark1.local [SLIPSTREAM_FOLLOWER=192.168.100.11] $0" >&2
  exit 1
fi

VER="$(python3 server/version.py --write 2>/dev/null || true)"
rsync -az --delete "${EXCLUDES[@]}" ./ "$LEADER:$DEST/"
if [ -n "$FOLLOWER" ]; then
  ssh "$LEADER" "rsync -az --delete --exclude .git --include='/.version' --filter=':- .gitignore' --exclude build/ --exclude 'build-*/' --exclude .claude/ --exclude third_party/ --exclude bench/phase0/results/ $DEST/ $FOLLOWER:$DEST/"
  echo "synced${VER:+ (v$VER)} to $LEADER and $FOLLOWER"
else
  echo "synced${VER:+ (v$VER)} to $LEADER"
fi
