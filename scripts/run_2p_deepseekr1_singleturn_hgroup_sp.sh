#!/bin/bash

python src/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --llm_mode single_turn \
  --num_agents 2 \
  --num_games 10 \
  --workers 10 \
  --h_group 1 \
  --seed 0 \
  --start_idx 0 \
  --save 1
