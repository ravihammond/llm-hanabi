#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/copy_model.sh <from_ssh> <to_ssh> <run_path>

Example:
  ./scripts/copy_model.sh f9 f1 2026-02-06/02-16-09

What it does:
  - Creates: ./src/obl/outputs/<YYYY-MM-DD>/<RUN_FOLDER> (if missing)
  - Copies from: <from_ssh>:<repo>/src/obl/outputs/<run_path>  -> local path above
  - Copies local -> <to_ssh>:<repo>/src/obl/outputs/<run_path>
EOF
}

if [[ $# -ne 3 ]]; then
  usage
  exit 1
fi

FROM_SSH="$1"
TO_SSH="$2"
RUN_PATH="${3%/}" # strip trailing slash

# Must be run from repo root (or at least have src/obl/outputs)
if [[ ! -d "./src/obl/outputs" ]]; then
  echo "ERROR: ./src/obl/outputs not found. Run this from your repo root."
  exit 1
fi

RUN_FOLDER="$(basename "$RUN_PATH")"
DAY_DATE="$(basename "$(dirname "$RUN_PATH")")"

if [[ ! "$DAY_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "ERROR: Could not parse day-date (YYYY-MM-DD) from: $RUN_PATH"
  echo "Parsed DAY_DATE='$DAY_DATE' RUN_FOLDER='$RUN_FOLDER'"
  exit 1
fi

LOCAL_DEST="./src/obl/outputs/${DAY_DATE}/${RUN_FOLDER}"
mkdir -p "$LOCAL_DEST"

# Resolve absolute repo root on each remote (handles nonstandard $HOME like /scratch/local/homes/...)
remote_repo_root() {
  local host="$1"
  # Prefer the known cluster path relative to HOME
  ssh "$host" "cd \$HOME/research/hanabi/llm-hanabi 2>/dev/null && pwd"
}

FROM_ROOT="$(remote_repo_root "$FROM_SSH" || true)"
TO_ROOT="$(remote_repo_root "$TO_SSH" || true)"

if [[ -z "$FROM_ROOT" ]]; then
  echo "ERROR: Could not find repo on $FROM_SSH at \$HOME/research/hanabi/llm-hanabi" >&2
  exit 1
fi
if [[ -z "$TO_ROOT" ]]; then
  echo "ERROR: Could not find repo on $TO_SSH at \$HOME/research/hanabi/llm-hanabi" >&2
  exit 1
fi

REMOTE_SRC="${FROM_ROOT}/src/obl/outputs/${DAY_DATE}/${RUN_FOLDER}"
REMOTE_DST="${TO_ROOT}/src/obl/outputs/${DAY_DATE}/${RUN_FOLDER}"

echo "FROM_SSH   : $FROM_SSH"
echo "TO_SSH     : $TO_SSH"
echo "RUN_PATH   : $RUN_PATH"
echo "REMOTE_SRC : $REMOTE_SRC"
echo "LOCAL_DEST : $LOCAL_DEST"
echo "REMOTE_DST : $REMOTE_DST"
echo

# Existence check on FROM
if ! ssh "$FROM_SSH" "test -d \"$REMOTE_SRC\""; then
  echo "ERROR: Remote source directory does not exist on $FROM_SSH:" >&2
  echo "  $REMOTE_SRC" >&2
  echo "Tip: ssh $FROM_SSH 'ls -la \"$FROM_ROOT/src/obl/outputs/$DAY_DATE\"'" >&2
  exit 1
fi

echo "==> 1) Copy FROM remote -> local"
rsync -avP --delete-delay "${FROM_SSH}:${REMOTE_SRC}/" "${LOCAL_DEST}/"

echo
echo "==> 2) Ensure destination directory exists on TO remote"
ssh "$TO_SSH" "mkdir -p \"$REMOTE_DST\""

echo
echo "==> 3) Copy local -> TO remote"
rsync -avP --delete-delay "${LOCAL_DEST}/" "${TO_SSH}:${REMOTE_DST}/"

echo
echo "Done."
