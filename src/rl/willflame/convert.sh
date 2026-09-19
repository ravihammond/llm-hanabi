#!/usr/bin/env bash
# Convert existing will-hanabi-bot JSON replays to .safetensors and validate.
#
# Usage (from repository root):
#   bash src/rl/willflame/convert.sh [options]
#
# Options:
#   --input-dir   DIR   Root JSON directory (default: artifacts/legacy-obl/obl_train/willflame/data/json)
#   --output      FILE  Output safetensors path (default: artifacts/legacy-obl/obl_train/willflame/data/bot_games.safetensors)
#   --min-score   N     Drop games with score < N (default: 0)
#   --max-games   N     Cap number of converted games (default: unlimited)
#   --validate-n  N     Number of games to replay-validate (default: 200; 0 = skip)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Keep existing dataset storage separate from the migrated executable location.
DATA_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)/artifacts/legacy-obl/obl_train/willflame/data"

INPUT_DIR="$DATA_DIR/json"
OUTPUT="$DATA_DIR/bot_games.safetensors"
MIN_SCORE=0
MAX_GAMES=""
VALIDATE_N=200

while [[ $# -gt 0 ]]; do
  case $1 in
    --input-dir)  INPUT_DIR="$2";  shift 2 ;;
    --output)     OUTPUT="$2";     shift 2 ;;
    --min-score)  MIN_SCORE="$2";  shift 2 ;;
    --max-games)  MAX_GAMES="$2";  shift 2 ;;
    --validate-n) VALIDATE_N="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# ---------------------------------------------------------------------------
echo "=== Converting JSON replays → safetensors ==="
echo "  input-dir : $INPUT_DIR"
echo "  output    : $OUTPUT"
echo "  min-score : $MIN_SCORE"
[[ -n "$MAX_GAMES" ]] && echo "  max-games : $MAX_GAMES"

CONVERT_ARGS=(
  --input-dir "$INPUT_DIR"
  --output    "$OUTPUT"
  --min-score "$MIN_SCORE"
  --recursive
)
[[ -n "$MAX_GAMES" ]] && CONVERT_ARGS+=(--max-games "$MAX_GAMES")

uv run --project "$SCRIPT_DIR/../../.." python -m rl.willflame.convert_bot_games "${CONVERT_ARGS[@]}"

# ---------------------------------------------------------------------------
if [[ "$VALIDATE_N" -eq 0 ]]; then
  echo ""
  echo "Skipping validation (--validate-n 0)."
  exit 0
fi

echo ""
echo "=== Validating $VALIDATE_N games in JAXmarl ==="
uv run --project "$SCRIPT_DIR/../../.." python -m rl.willflame.validate_dataset \
  --dataset "$OUTPUT" \
  --n       "$VALIDATE_N"
