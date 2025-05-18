#!/bin/bash

python src/run_game.py \
  --num_agents 2 \
  --agent random \
  --model deepseek/deepseek-r1 \
  --llm_mode single_turn \
  --h_group 1 \
  --llm_stub 1 \
  --num_games 1 \
  --seed 0 \
  --start_idx 0 \
  --workers 1 \
  --save 1 \
  --run_group testing \
  --console_log 0
