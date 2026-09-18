#!/usr/bin/env bash
# Generate will-hanabi-bot SP games and convert to JAXmarl .safetensors format.
#
# Usage:
#   bash src/rl/willflame/generate_and_convert.sh \
#       --bot-dir   /path/to/willflame-bot \
#       --output    /path/to/bot_games.safetensors \
#       [--games    1000]          # games per seed (default: 1000)
#       [--seeds    "0 1 2 3 4"]  # seeds to run (default: 0..4)
#       [--min-score 0]            # drop games below this score
#
# Requires: node/npm in PATH, uv-managed Python deps installed.

set -euo pipefail

BOT_DIR=""
OUTPUT=""
GAMES=1000
SEEDS="0 1 2 3 4"
MIN_SCORE=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --bot-dir)   BOT_DIR="$2";   shift 2 ;;
    --output)    OUTPUT="$2";    shift 2 ;;
    --games)     GAMES="$2";     shift 2 ;;
    --seeds)     SEEDS="$2";     shift 2 ;;
    --min-score) MIN_SCORE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -z "$BOT_DIR" ]] && { echo "--bot-dir is required"; exit 1; }
[[ -z "$OUTPUT"  ]] && { echo "--output is required";  exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap "rm -rf $TMP_DIR" EXIT

echo "=== Generating games with will-hanabi-bot ==="
cd "$BOT_DIR"
for seed in $SEEDS; do
  echo "  seed=$seed  games=$GAMES ..."
  npm run self-play -- players=2 games="$GAMES" seed="$seed" convention=HGroup level=1
  # Bot writes to seeds/ inside BOT_DIR; move to tmp dir
  if [[ -d seeds ]]; then
    mv seeds "$TMP_DIR/seed_${seed}"
  fi
done

# Collect all JSONs into one directory
ALL_JSON="$TMP_DIR/all_json"
mkdir -p "$ALL_JSON"
find "$TMP_DIR" -name "*.json" -exec cp {} "$ALL_JSON/" \;
TOTAL=$(ls "$ALL_JSON"/*.json 2>/dev/null | wc -l)
echo "  Total replay files collected: $TOTAL"

echo ""
echo "=== Converting to safetensors ==="
uv run --project "$SCRIPT_DIR/../../.." python -m rl.willflame.convert_bot_games \
  --input-dir "$ALL_JSON" \
  --output    "$OUTPUT" \
  --min-score "$MIN_SCORE"

echo ""
echo "Done. Output: $OUTPUT"
