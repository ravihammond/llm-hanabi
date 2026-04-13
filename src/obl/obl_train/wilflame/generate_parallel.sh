#!/usr/bin/env bash
# Parallel will-hanabi-bot generation + conversion.
#
# Usage:
#   bash wilflame/generate_parallel.sh \
#       --bot-dir /path/to/hanabi-bot \
#       --output  /path/to/bot_games.safetensors \
#       [--total-games 100000]  # total games on this node (default: 100000)
#       [--workers 4]           # parallel workers (default: 4)
#       [--seed-offset 0]       # global seed offset for this node (default: 0)
#       [--min-score 0]
#       [--no-convert]          # skip conversion step (JSON only)
#
# For multi-node generation (e.g. 1M games across 10 nodes, 100k each):
#   Node 0: --total-games 100000 --seed-offset 0
#   Node 1: --total-games 100000 --seed-offset 100000
#   Node 2: --total-games 100000 --seed-offset 200000
#   ...
#   Node 9: --total-games 100000 --seed-offset 900000

set -euo pipefail

BOT_DIR=""
OUTPUT=""
TOTAL_GAMES=100000
WORKERS=100
SEED_OFFSET=0
MIN_SCORE=0
NO_CONVERT=0

while [[ $# -gt 0 ]]; do
  case $1 in
    --bot-dir)      BOT_DIR="$2";      shift 2 ;;
    --output)       OUTPUT="$2";       shift 2 ;;
    --total-games)  TOTAL_GAMES="$2";  shift 2 ;;
    --workers)      WORKERS="$2";      shift 2 ;;
    --seed-offset)  SEED_OFFSET="$2";  shift 2 ;;
    --min-score)    MIN_SCORE="$2";    shift 2 ;;
    --no-convert)   NO_CONVERT=1;      shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

[[ -z "$BOT_DIR" ]] && { echo "--bot-dir is required"; exit 1; }
[[ $NO_CONVERT -eq 0 && -z "$OUTPUT" ]] && { echo "--output is required (or pass --no-convert)"; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAMES_PER_WORKER=$(( (TOTAL_GAMES + WORKERS - 1) / WORKERS ))  # ceiling division

# All JSON replays go here (persisted, not in a temp dir)
ALL_JSON="$SCRIPT_DIR/data/json"
mkdir -p "$ALL_JSON"

echo "=== Generating $TOTAL_GAMES games across $WORKERS workers ($GAMES_PER_WORKER games each) ==="
echo "    Seed offset: $SEED_OFFSET  (seeds $SEED_OFFSET – $(( SEED_OFFSET + TOTAL_GAMES - 1 )))"
echo "    JSON replays → $ALL_JSON"

# Each worker needs its own subdirectory so seeds/ outputs don't collide
pids=()
for (( w=0; w<WORKERS; w++ )); do
  START_SEED=$(( SEED_OFFSET + w * GAMES_PER_WORKER ))
  WORK_DIR="$ALL_JSON/worker_$w"
  mkdir -p "$WORK_DIR"

  # --env-file=.env is relative to CWD, so each worker needs its own copy
  cp "$BOT_DIR/.env" "$WORK_DIR/.env"

  (
    cd "$WORK_DIR"
    echo "[worker $w] starting: seed=$START_SEED games=$GAMES_PER_WORKER"
    node --experimental-strip-types --env-file=.env \
      "$BOT_DIR/src/self-play.js" \
      players=2 games="$GAMES_PER_WORKER" seed="$START_SEED" \
      convention=HGroup level=1 2>&1 | sed "s/^/[worker $w] /"
    echo "[worker $w] done"
  ) &
  pids+=($!)
done

# Wait for all workers and check exit codes
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || { echo "  worker pid $pid failed"; failed=1; }
done
[[ $failed -eq 1 ]] && { echo "Some workers failed."; exit 1; }

TOTAL=$(find "$ALL_JSON" -name "*.json" | wc -l | tr -d ' ')
echo "  Total replay files: $TOTAL"

if [[ $NO_CONVERT -eq 1 ]]; then
  echo ""
  echo "Skipping conversion (--no-convert). JSONs in: $ALL_JSON"
  exit 0
fi

echo ""
echo "=== Converting to safetensors ==="
python "$SCRIPT_DIR/convert_bot_games.py" \
  --input-dir "$ALL_JSON" \
  --output    "$OUTPUT" \
  --min-score "$MIN_SCORE" \
  --recursive

echo ""
echo "Done. Output: $OUTPUT"
