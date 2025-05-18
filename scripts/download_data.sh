#!/usr/bin/env bash
# download_data.sh — fetch a data_output subfolder from remote to local, with overwrite prompt

set -euo pipefail

# ─── CONFIGURATION ─────────────────────────────────────────────────────────────
REMOTE_USER="ravi"
REMOTE_HOST="arrakis"
REMOTE_ROOT="~/Documents/research/hanabi/llm-hanabi/data_output"
# derive local project root and data_output path
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LOCAL_ROOT="$PROJECT_ROOT/data_output"
# ────────────────────────────────────────────────────────────────────────────────

usage() {
  echo "Usage: $(basename "$0") <folder_name>"
  exit 1
}

if [ "$#" -ne 1 ]; then
  usage
fi

FOLDER="$1"
REMOTE_PATH="$REMOTE_ROOT/$FOLDER"
LOCAL_PATH="$LOCAL_ROOT/$FOLDER"

# ensure local data_output folder exists
mkdir -p "$LOCAL_ROOT"

# if local folder exists, prompt before overwriting
if [ -d "$LOCAL_PATH" ]; then
  printf "Folder '%s' already exists locally. Replace it? [y/N] " "$FOLDER"
  read -r answer
  case "$answer" in
  [Yy] | [Yy][Ee][Ss])
    rm -rf "$LOCAL_PATH"
    ;;
  *)
    echo "Abort: not replacing '$LOCAL_PATH'."
    exit 0
    ;;
  esac
fi

# fetch via rsync (preserves permissions, shows progress)
rsync -av --progress --rsync-path="mkdir -p '$REMOTE_ROOT' && rsync" \
  "${REMOTE_USER}@${REMOTE_HOST}:$REMOTE_PATH/" \
  "$LOCAL_PATH/"

echo "Downloaded '$FOLDER' to '$LOCAL_PATH'."
