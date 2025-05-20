#!/usr/bin/env bash
# mutagen_sync.sh — Ensure exactly one Mutagen session and auto‐resolve file conflicts
set -euo pipefail

SESSION_NAME="arrakis-llm-hanabi"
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

if [ "$(mutagen sync list | grep $SESSION_NAME)" != "" ]; then
  mutagen sync terminate $SESSION_NAME
fi

mutagen sync create \
  --name="$SESSION_NAME" \
  --sync-mode=one-way-replica \
  --ignore-vcs \
  --max-staging-file-size="10 MB" \
  --ignore="$IGNORES" \
  --default-file-mode=664 \
  --default-directory-mode=775 \
  "$LOCAL_ROOT" \
  "$REMOTE_USER@$REMOTE_HOST:$REMOTE_ROOT"

# Block to way for sync create to finish.
mutagen sync flush "$SESSION_NAME"

# Detect and resolve file conflicts.
conflicts=$(mutagen sync list -l "$SESSION_NAME" |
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
  mutagen sync flush "$SESSION_NAME"
fi
