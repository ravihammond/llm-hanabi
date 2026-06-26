#!/usr/bin/env bash
# Validate a converted .safetensors dataset against JAXmarl.
#
# Usage:
#   bash willflame/validate.sh [options]
#
# Options:
#   --dataset  FILE  Path to .safetensors file (default: willflame/data/bot_games.safetensors)
#   --n        N     Number of games to validate (default: 200)
#   --verbose        Print turn-by-turn breakdown for mismatched games

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATASET="$SCRIPT_DIR/data/bot_games.safetensors"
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

uv run python "$SCRIPT_DIR/validate_dataset.py" \
  --dataset    "$DATASET" \
  --n          "$N" \
  --batch-size "$BATCH" \
  $VERBOSE
