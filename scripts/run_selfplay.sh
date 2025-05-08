#!/bin/bash

python src/run_game.py \
  --agent0 llm \
  --agent1 llm \
  --model0 deepseek/deepseek-r1 \
  --model1 deepseek/deepseek-r1 \
  --llm_mode0 single_turn \
  --llm_mode1 single_turn \
  --num_games 100 \
  --workers 20 \
  --seed 0 \
  --run_group selfplay_llm \
  --run_title first_run \
  --verbose 2 \
  --save 1
