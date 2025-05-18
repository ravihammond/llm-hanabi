#!/bin/bash

python src/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --num_agents 3 \
  --num_games 100 \
  --workers 20 \
  --h_group 0 \
  --seed 0 \
  --start_idx 0 \
  --save 1
