#!/usr/bin/env bash
# mutagen_sync.sh — one-way sync for code, two-way sync for poetry.lock
set -euo pipefail

# --- Usage & args -------------------------------------------------------------
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <ssh-alias>"
  echo "  ssh-alias: one of 'arrakis', 'f1'..'f13', or 'fw1'..'fw4'"
  exit 1
fi

REMOTE_ALIAS="$1"

# --- Paths (per-remote) -------------------------------------------------------
# Local repo root (script lives in repo/scripts or similar; go up one dir)
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"

# Remote repo root depends on destination alias
case "$REMOTE_ALIAS" in
arrakis)
  REMOTE_ROOT="~/Documents/research/hanabi/llm-hanabi"
  ;;
f[1-9] | f1[0-3] | fw[1-4])
  REMOTE_ROOT="~/research/hanabi/llm-hanabi"
  ;;
*)
  echo "Error: unsupported alias '$REMOTE_ALIAS'."
  echo "Supported: arrakis, f1..f13, fw1..fw4"
  exit 1
  ;;
esac

# Session names (unique per-remote)
SESSION_BASE="llm-hanabi-${REMOTE_ALIAS}"
CODE_SESSION="${SESSION_BASE}-code"
LOCK_SESSION="${SESSION_BASE}-lock"

# --- Ignore list from .gitignore ---------------------------------------------
IGNORES_FILE="$LOCAL_ROOT/.gitignore"
IGNORES=""
if [[ -f "$IGNORES_FILE" ]]; then
  IGNORES=$(
    grep -v '^\s*#' "$IGNORES_FILE" |
      sed '/^\s*$/d' |
      grep -v '^COMMIT_HASH$' |
      paste -sd, -
  )
fi

# --- Helpers -----------------------------------------------------------------
terminate_session() {
  # Try to terminate; ignore if it doesn't exist
  mutagen sync terminate "$1" >/dev/null 2>&1 || true
}

remote_rm_path() {
  local target_rel="${1:-}"

  # Basic safety checks
  if [[ -z "$target_rel" ]]; then
    echo "Error: remote_rm_path called with empty path" >&2
    return 2
  fi
  if [[ "$target_rel" == /* ]]; then
    echo "Error: refusing to delete absolute path: $target_rel" >&2
    return 2
  fi
  if [[ "$target_rel" == ".." || "$target_rel" == "../"* || "$target_rel" == *"/../"* || "$target_rel" == *"/.." ]]; then
    echo "Error: refusing to delete path containing '..': $target_rel" >&2
    return 2
  fi
  if [[ "$target_rel" == "." || "$target_rel" == "./"* ]]; then
    echo "Error: refusing to delete '.'-relative path: $target_rel" >&2
    return 2
  fi

  # Send REMOTE_ROOT + target to remote bash; do '~/' expansion on the remote.
  ssh -T "$REMOTE_ALIAS" /usr/bin/env bash -s -- "$REMOTE_ROOT" "$target_rel" <<'REMOTE_BASH'
set -euo pipefail
remote_root="$1"
target_rel="$2"

# Expand "~/" into "$HOME/..." on the remote side
if [[ "$remote_root" == "~/"* ]]; then
  remote_root="$HOME/${remote_root:2}"
fi

echo "Deleting: $remote_root/$target_rel" >&2
rm -rf -- "$remote_root/$target_rel"
REMOTE_BASH
}

# --- Session A – code (one-way, poetry.lock ignored) -------------------------
terminate_session "$CODE_SESSION"
mutagen sync create \
  --name="$CODE_SESSION" \
  --sync-mode=one-way-replica \
  --ignore-vcs \
  --max-staging-file-size="10 MB" \
  --ignore="${IGNORES}${IGNORES:+,}poetry.lock,!/.env,!/.aws" \
  --default-file-mode=664 \
  --default-directory-mode=775 \
  "$LOCAL_ROOT" \
  "$REMOTE_ALIAS:$REMOTE_ROOT"

# --- Session B – lock file (two-way, *only* poetry.lock) ---------------------
terminate_session "$LOCK_SESSION"
mutagen sync create \
  --name="$LOCK_SESSION" \
  --sync-mode=two-way-safe \
  --ignore-vcs \
  --ignore="*,!poetry.lock" \
  --default-file-mode=664 \
  --default-directory-mode=775 \
  "$LOCAL_ROOT" \
  "$REMOTE_ALIAS:$REMOTE_ROOT"

# --- Wait for both sessions to finish initial scan ---------------------------
mutagen sync flush "$CODE_SESSION" "$LOCK_SESSION"

# --- Conflict detection/resolution for the code session only -----------------
conflicts=$(
  mutagen sync list -l "$CODE_SESSION" |
    awk '/^[[:space:]]+\(alpha\)|^[[:space:]]+\(beta\)/ { print $2 }' |
    sort -u
)

if [[ -n "${conflicts}" ]]; then
  echo "Conflicts detected:"
  echo "$conflicts"
  read -r -p "Delete these remote paths to resolve conflicts on '$REMOTE_ALIAS'? (y/N): " confirm
  if ! [[ "$confirm" =~ ^[Yy]$ ]]; then
    echo "Conflict resolution aborted by user."
    exit 1
  fi

  # Delete each conflicted path on the remote under $REMOTE_ROOT
  while IFS= read -r path; do
    [[ -z "$path" ]] && continue
    echo "Deleting remote: $REMOTE_ALIAS:$REMOTE_ROOT/$path"
    remote_rm_path "$path" || true
  done <<<"$conflicts"

  mutagen sync flush "$CODE_SESSION"
fi

echo "Mutagen sync ready: $CODE_SESSION + $LOCK_SESSION"
