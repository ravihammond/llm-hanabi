#!/bin/bash

python src/run_game.py \
  --agent llm_simple \
  --model anthropic/claude-3.7-sonnet:thinking \
  --llm_mode single_turn \
  --num_games 1 \
  --seed 0 \
  --run_group testing \
  --run_title test_run \
  --verbose 2
