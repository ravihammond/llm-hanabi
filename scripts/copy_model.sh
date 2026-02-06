#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./scripts/copy_model.sh <target_ssh> <YYYY-MM-DD/RUN_ID>

Example:
  ./scripts/copy_model.sh f1 2026-02-05/08-45-35
EOF
}

if [[ $# -ne 2 ]]; then
  usage
  exit 1
fi

TO_SSH="$1"
RUN_PATH="${2%/}" # strip trailing slash

# Must be run from repo root (or at least have src/obl/outputs)
if [[ ! -d "./src/obl/outputs" ]]; then
  echo "error: ./src/obl/outputs not found (run from repo root)" >&2
  exit 1
fi

RUN_ID="$(basename "$RUN_PATH")"
DAY_DATE="$(basename "$(dirname "$RUN_PATH")")"
if [[ ! "$DAY_DATE" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
  echo "error: expected YYYY-MM-DD/RUN_ID, got: $RUN_PATH" >&2
  exit 1
fi

# Local destination
LOCAL_DEST="./src/obl/outputs/${DAY_DATE}/${RUN_ID}"
mkdir -p "$LOCAL_DEST"

# Remote base path RELATIVE to remote $HOME (matches what you ls'd on f8)
REMOTE_BASE_REL="research/hanabi/llm-hanabi/src/obl/outputs"
REMOTE_REL="${REMOTE_BASE_REL}/${DAY_DATE}/${RUN_ID}"

flair_servers=(
  "f1" "f6" "f7" "f8" "f9"
  "f10" "f11" "f12" "f13"
  "fw1" "fw2" "fw3" "fw4"
)

echo "Searching for: \$HOME/${REMOTE_REL}"
found_hosts=()

for host in "${flair_servers[@]}"; do
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" \
    "bash -lc 'test -d \"\$HOME/${REMOTE_REL}\"'" 2>/dev/null; then
    found_hosts+=("$host")
  fi
done

# Turn the found_hosts array into a string like: "f1 f8"
hosts="${found_hosts[*]}"

# If hosts is a string like: "f1 f8"
read -r -a host_arr <<<"${hosts}"

if ((${#host_arr[@]} == 0)); then
  echo "error: not found on any flair server: \$HOME/${REMOTE_REL}" >&2
  exit 1
elif ((${#host_arr[@]} > 1)); then
  echo "warning: found on multiple hosts (ambiguous): ${host_arr[*]}" >&2
  echo "warning: using first found host: ${host_arr[0]}" >&2
fi

host="${host_arr[0]}"
FROM_SSH="$host"

echo "Found on: ${FROM_SSH}"
echo

# Resolve absolute home dirs on each remote (avoid $HOME/~ in rsync args)
FROM_HOME="$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$FROM_SSH" 'bash -lc "printf %s \"$HOME\""')"
TO_HOME="$(ssh -o BatchMode=yes -o ConnectTimeout=10 "$TO_SSH" 'bash -lc "printf %s \"$HOME\""')"

REMOTE_SRC_ABS="${FROM_HOME}/${REMOTE_REL}"
REMOTE_DST_ABS="${TO_HOME}/${REMOTE_REL}"

echo "Copying run ${RUN_PATH}"
echo "  ${FROM_SSH}:${REMOTE_SRC_ABS} -> local:${LOCAL_DEST} -> ${TO_SSH}:${REMOTE_DST_ABS}"
echo

echo "1/3  syncing from ${FROM_SSH} -> local..."
rsync -avP --delete-delay "${FROM_SSH}:${REMOTE_SRC_ABS}/" "${LOCAL_DEST}/"

echo "2/3  preparing destination on ${TO_SSH}..."
ssh -o BatchMode=yes -o ConnectTimeout=10 "$TO_SSH" \
  "bash -lc 'mkdir -p \"${REMOTE_DST_ABS}\"'"

echo "3/3  syncing local -> ${TO_SSH}..."
rsync -avP --delete-delay "${LOCAL_DEST}/" "${TO_SSH}:${REMOTE_DST_ABS}/"

echo "Done."
