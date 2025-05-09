#!/bin/bash

# python src/run_game.py \
#   --agent0 llm \
#   --agent1 llm \
#   --model0 deepseek/deepseek-r1 \
#   --model1 deepseek/deepseek-r1 \
#   --llm_mode0 single_turn \
#   --llm_mode1 single_turn \
#   --num_games 2 \
#   --workers 2 \
#   --seed 0 \
#   --run_group testing \
#   --run_title testing \
#   --save 1

# python src/run_game.py \
#   --agent0 play_0 \
#   --agent1 play_0 \
#   --model0 deepseek/deepseek-r1 \
#   --model1 deepseek/deepseek-r1 \
#   --llm_mode0 single_turn \
#   --llm_mode1 single_turn \
#   --num_games 5 \
#   --workers 1 \
#   --seed 0 \
#   --run_group testing \
#   --run_title testing \
#   --save 0

python src/run_game.py \
  --agent0 llm \
  --agent1 llm \
  --model0 deepseek/deepseek-r1 \
  --model1 deepseek/deepseek-r1 \
  --llm_mode0 single_turn \
  --llm_mode1 single_turn \
  --h_group0 1 \
  --h_group1 1 \
  --num_games 1 \
  --workers 1 \
  --seed 0 \
  --run_group testing \
  --run_title testing \
  --save 0
