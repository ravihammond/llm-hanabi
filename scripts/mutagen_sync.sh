#!/usr/bin/env bash
# mutagen_sync.sh — one-way sync for code, two-way sync for poetry.lock
set -euo pipefail

# Session names
SESSION_BASE="arrakis-llm-hanabi"
CODE_SESSION="${SESSION_BASE}-code"
LOCK_SESSION="${SESSION_BASE}-lock"

# Paths and common options
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
REMOTE_USER="ravi"
REMOTE_HOST="arrakis"
REMOTE_ROOT="~/Documents/research/hanabi/llm-hanabi"

IGNORES_FILE="$LOCAL_ROOT/.gitignore"
IGNORES=$(
  grep -v '^\s*#' "$IGNORES_FILE" |
    sed '/^\s*$/d' |
    grep -v '^COMMIT_HASH$' |
    paste -sd, -
)

# Helper: terminate a session if it exists
terminate_session() {
  if [ "$(mutagen sync list | grep $1)" != "" ]; then
    mutagen sync terminate $1
  fi
}

# Session A – code (one-way, poetry.lock ignored)
terminate_session "$CODE_SESSION"
mutagen sync create \
  --name="$CODE_SESSION" \
  --sync-mode=one-way-replica \
  --ignore-vcs \
  --max-staging-file-size="10 MB" \
  --ignore="$IGNORES,poetry.lock,!/.env" \
  --default-file-mode=664 \
  --default-directory-mode=775 \
  "$LOCAL_ROOT" \
  "$REMOTE_USER@$REMOTE_HOST:$REMOTE_ROOT"

# Session B – lock file (two-way, *only* poetry.lock)
terminate_session "$LOCK_SESSION"
mutagen sync create \
  --name="$LOCK_SESSION" \
  --sync-mode=two-way-safe \
  --ignore-vcs \
  --ignore="*,!poetry.lock" \
  --default-file-mode=664 \
  --default-directory-mode=775 \
  "$LOCAL_ROOT" \
  "$REMOTE_USER@$REMOTE_HOST:$REMOTE_ROOT"

# Wait for both sessions to finish initial scan
mutagen sync flush "$CODE_SESSION" "$LOCK_SESSION"

# Conflict detection/resolution for the code session only
conflicts=$(mutagen sync list -l "$CODE_SESSION" |
  awk '/^[[:space:]]+\(alpha\)|^[[:space:]]+\(beta\)/ { print $2 }' |
  sort -u)

if [ -n "$conflicts" ]; then
  echo "Conflicts detected:"
  echo "$conflicts"

  read -r -p "Delete these remote paths to resolve conflicts? (y/N): " confirm
  if ! [[ "$confirm" =~ ^[Yy]$ ]]; then
    echo "Conflict resolution aborted by user."
    exit 1
  fi

  echo "$conflicts" | while read -r path; do
    echo "Deleting remote file: $REMOTE_USER@$REMOTE_HOST:$REMOTE_ROOT/$path"
    ssh -n "$REMOTE_USER@$REMOTE_HOST" rm -rf "$REMOTE_ROOT/$path" || true
  done
  mutagen sync flush "$CODE_SESSION"
fi
