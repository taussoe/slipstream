# Shared cluster and path configuration sourced by Slipstream shell scripts.
# Reads ~/.config/slipstream/cluster.env (created by `python server/slipstream.py setup`)
# without overwriting variables already set in the caller's environment.

SLIPSTREAM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

_slipstream_load_cluster_env() {
  local conf="${SLIPSTREAM_CLUSTER_ENV:-$HOME/.config/slipstream/cluster.env}"
  [ -f "$conf" ] || return 0
  local line key val
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line#"${line%%[![:space:]]*}"}"
    [ -z "$line" ] && continue
    case "$line" in \#*) continue ;; esac
    case "$line" in *=*) ;; *) continue ;; esac
    key="${line%%=*}"
    val="${line#*=}"
    key="${key#export }"
    key="${key//[[:space:]]/}"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    case "$val" in
      \"*\") val="${val#\"}"; val="${val%\"}" ;;
      \'*\') val="${val#\'}"; val="${val%\'}" ;;
    esac
    # Caller environment takes precedence over cluster.env
    if [ -n "$key" ] && [ -z "${!key+x}" ]; then
      export "$key=$val"
    fi
  done < "$conf"
}

_slipstream_load_cluster_env

# Two-Spark direct-link settings (leave empty on a single Spark)
export SLIPSTREAM_LEADER_IP="${SLIPSTREAM_LEADER_IP:-}"
export SLIPSTREAM_FOLLOWER="${SLIPSTREAM_FOLLOWER:-${SLIPSTREAM_FOLLOWER_IP:-}}"
export SLIPSTREAM_SYNC_LEADER="${SLIPSTREAM_SYNC_LEADER:-}"

# ConnectX-7 RoCE verbs devices and network interface (GB10 port 1 default; use *f0* if cabled on port 0)
export SLIPSTREAM_IB_DEV="${SLIPSTREAM_IB_DEV:-${VE_TP_IB:-rocep1s0f1,roceP2p1s0f1}}"
export SLIPSTREAM_FOLLOWER_IB_DEV="${SLIPSTREAM_FOLLOWER_IB_DEV:-$SLIPSTREAM_IB_DEV}"
export SLIPSTREAM_NET_IF="${SLIPSTREAM_NET_IF:-enp1s0f1np1}"

# Remote repo path on the second Spark (defaults to the same ~/... path as on this machine)
if [ -z "${SLIPSTREAM_REMOTE_DIR:-}" ]; then
  if [ -n "${SLIPSTREAM_DIR:-}" ]; then
    SLIPSTREAM_REMOTE_DIR="$SLIPSTREAM_DIR"
  elif [ "${SLIPSTREAM_ROOT#"$HOME/"}" != "$SLIPSTREAM_ROOT" ]; then
    SLIPSTREAM_REMOTE_DIR="~/${SLIPSTREAM_ROOT#"$HOME/"}"
  else
    SLIPSTREAM_REMOTE_DIR="~/slipstream"
  fi
fi
export SLIPSTREAM_REMOTE_DIR

# Python interpreters (prefer dedicated venvs when present, otherwise fall back to PATH)
if [ -z "${SLIPSTREAM_PYTHON:-}" ]; then
  if [ -x "$HOME/slipstream-venv/bin/python" ]; then
    SLIPSTREAM_PYTHON="$HOME/slipstream-venv/bin/python"
  else
    SLIPSTREAM_PYTHON="python3"
  fi
fi
export SLIPSTREAM_PYTHON

if [ -z "${SLIPSTREAM_MEDIA_PYTHON:-}" ]; then
  if [ -x "$HOME/media-venv/bin/python" ]; then
    SLIPSTREAM_MEDIA_PYTHON="$HOME/media-venv/bin/python"
  else
    SLIPSTREAM_MEDIA_PYTHON="python3"
  fi
fi
export SLIPSTREAM_MEDIA_PYTHON
