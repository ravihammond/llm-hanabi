#!/usr/bin/env bash
# mutagen_sync.sh — Ensure exactly one Mutagen session and auto‐resolve file conflicts
set -euo pipefail

# ─── CONFIGURATION ─────────────────────────────────────────────────────────────
SESSION_NAME="arrakis-llm-hanabi"
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
REMOTE_USER="ravi"
REMOTE_HOST="arrakis"
REMOTE_ROOT="~/Documents/research/hanabi/llm-hanabi"
IGNORES_FILE="$LOCAL_ROOT/.gitignore"
# ────────────────────────────────────────────────────────────────────────────────

# build comma-separated ignore list
IGNORES=$(
  grep -v '^\s*#' "$IGNORES_FILE" |
    sed '/^\s*$/d' |
    grep -v '^COMMIT_HASH$' |
    paste -sd, -
)

# 1) find all sessions with this name
SESSION_IDS=$(
  mutagen sync list |
    awk -v name="Name: $SESSION_NAME" '
        $0 == name { in_block = 1; next }
        in_block && /^Identifier:/ { print $2; in_block = 0 }
      '
)

# 2) create if none, else pick first and kill extras
if [ -z "$SESSION_IDS" ]; then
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
  SESSION_IDS=$(
    mutagen sync list |
      awk -v name="Name: $SESSION_NAME" '
          $0 == name { in_block = 1; next }
          in_block && /^Identifier:/ { print $2; exit }
        '
  )
fi

KEEP_ID=$(echo "$SESSION_IDS" | head -n1)
echo "Connected to session '$SESSION_NAME' with ID: $KEEP_ID."

# terminate any extra sessions
echo "$SESSION_IDS" | tail -n +2 | while read -r id; do
  mutagen sync terminate "$id"
done

# 3) detect & resolve file conflicts
conflicts=$(mutagen sync list -l "$KEEP_ID" |
  awk '/^\s+\(alpha|\s+\(beta/ { print $2 }' |
  sort -u)

if [ -n "$conflicts" ]; then
  echo "Resolving file conflicts"
  echo "$conflicts" | while read -r path; do
    echo "Deleting remote file: $path"
    ssh "$REMOTE_USER@$REMOTE_HOST" rm -f "$REMOTE_ROOT/$path" || true
  done
  mutagen sync flush "$KEEP_ID"
fi
