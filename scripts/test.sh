#!/bin/bash

python src/run_game.py \
  --num_agents 2 \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --llm_mode full_chat \
  --h_group 1 \
  --llm_stub 1 \
  --num_games 10 \
  --seed 0 \
  --start_idx 0 \
  --workers 10 \
  --run_group testing \
  --save 1 \
  --console_log 0
