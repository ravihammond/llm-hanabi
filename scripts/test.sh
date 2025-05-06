#!/bin/bash

# python src/run_game.py \
#   --agent0 llm \
#   --agent0 llm \
#   --model0 anthropic/claude-3.7-sonnet:thinking \
#   --model1 anthropic/claude-3.7-sonnet:thinking \
#   --llm_mode0 single_turn \
#   --llm_mode1 single_turn \
#   --num_games 1 \
#   --seed 0 \
#   --run_group testing \
#   --run_title test_run \
#   --verbose 2 \
#   --save 1

python src/run_game.py \
  --agent0 llm \
  --agent0 llm \
  --model0 deepseek/deepseek-r1 \
  --model1 deepseek/deepseek-r1 \
  --llm_mode0 single_turn \
  --llm_mode1 single_turn \
  --num_games 1 \
  --seed 0 \
  --run_group testing \
  --run_title test_run \
  --verbose 2 \
  --save 1
