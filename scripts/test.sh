#!/bin/bash

# python src/run_game.py \
#   --agent llm \
#   --model deepseek/deepseek-r1 \
#   --llm_mode single_turn \
#   --num_games 2 \
#   --workers 2 \
#   --seed 0 \
#   --run_group testing \
#   --save 1

# python src/run_game.py \
#   --agent play_0 \
#   --model deepseek/deepseek-r1 \
#   --llm_mode single_turn \
#   --num_games 5 \
#   --workers 1 \
#   --seed 0 \
#   --run_group testing \
#   --save 0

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
