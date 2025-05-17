#!/bin/bash

python src/run_game.py \
  --num_agents 2 \
  --num_games 10 \
  --workers 10 \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --llm_mode single_turn \
  --h_group 0 \
  --seed 0 \
  --start_idx 0 \
  --run_group 2p_deepseekr1_singleturn_sp \
  --save 1
