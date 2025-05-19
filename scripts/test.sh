#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

python src/llm_hanabi/game_runner/run_game.py \
  --agent llm \
  --model google/gemini-2.5-pro-preview \
  --h_group 0 \
  --llm_stub 1 \
  --num_agents 2 \
  --num_games 5 \
  --workers 5 \
  --seed 0 \
  --start_idx 0 \
  --save 1 \
  --run_group testing \
  --console_log 0

# --model deepseek/deepseek-r1:free \
