# sourced by ctl.sh and engine/tests/*tp2_run.sh: the VE_* settings a TP2 follower must get too.
#   ve_forward_env <explicit names...>   prints "NAME=value ..." for every set variable that is
#   - named explicitly (the caller's list), or
#   - read by code both ranks run (getenv("VE_...") in engine/src/models, comm, core, kernels): a new toggle there
#     reaches the follower without anyone adding it to a list (VE_PF_FUSED_AR once changed the all-reduce pattern on
#     the leader only, and the ranks hung),
#   minus names that must stay on this node (rank / peer / build paths, the leader-only vision tower).
# Values are passed unquoted, as before (a "~/..." value is expanded by the follower's shell).
VE_FORWARD_DENY="VE_TP_RANK VE_TP_PEER VE_TP_IB VE_INSTANCE VE_LIB VE_BUILD_DIR VE_LEADER_WRAP VE_FOLLOWER_WRAP VE_VISION VE_VISION_MAX_TOKENS VE_BIN VE_STEER"
ve_forward_env() {
  local src
  src="$(cd "$(dirname "${BASH_SOURCE[0]}")/../engine/src" && pwd)"
  local auto
  auto=$(grep -rhoE 'getenv\("VE_[A-Z0-9_]+' "$src/models" "$src/comm" "$src/core" "$src/kernels" 2>/dev/null | sed 's/getenv("//' | sort -u)
  local out="" seen=" " v
  for v in "$@" $auto; do
    case "$seen" in *" $v "*) continue ;; esac
    seen="$seen$v "
    case " $VE_FORWARD_DENY " in *" $v "*) continue ;; esac
    [ -n "${!v:-}" ] && out="$out $v=${!v}"
  done
  echo "$out"
}
