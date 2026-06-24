#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

# uv run python src/llm_hanabi/game_runner/run_game.py \
#   --agent llm \
#   --model deepseek/deepseek-r1 \
#   --h_group 0 \
#   --num_agents 2 \
#   --num_games 100 \
#   --workers 10 \
#   --seed 0 \
#   --start_idx 0 \
#   --save 1

echo RUNNING!

uv run python src/llm_hanabi/game_runner/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1-distill-qwen-7b \
  --h_group 0 \
  --num_agents 2 \
  --num_games 1 \
  --workers 1 \
  --seed 0 \
  --start_idx 0 \
  --save 0
