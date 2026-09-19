#!/usr/bin/env bash
# Validate a converted .safetensors dataset against JAXmarl.
#
# Usage:
#   bash src/rl/willflame/validate.sh [options]
#
# Options:
#   --dataset  FILE  Path to .safetensors file (default: artifacts/legacy-obl/obl_train/willflame/data/bot_games.safetensors)
#   --n        N     Number of games to validate (default: 200)
#   --verbose        Print turn-by-turn breakdown for mismatched games

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Keep existing dataset storage separate from the migrated executable location.
DATA_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)/artifacts/legacy-obl/obl_train/willflame/data"

DATASET="$DATA_DIR/bot_games.safetensors"
N=0
BATCH=5000
VERBOSE=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --dataset) DATASET="$2"; shift 2 ;;
    --n)       N="$2";       shift 2 ;;
    --batch)   BATCH="$2";   shift 2 ;;
    --verbose) VERBOSE="--verbose"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

uv run --project "$SCRIPT_DIR/../../.." python -m rl.willflame.validate_dataset \
  --dataset    "$DATASET" \
  --n          "$N" \
  --batch-size "$BATCH" \
  $VERBOSE
