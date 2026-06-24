#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

uv run python src/llm_hanabi/game_runner/run_game.py \
  --agent llm \
  --model google/gemini-2.5-pro-preview \
  --h_group 0 \
  --num_agents 3 \
  --num_games 100 \
  --workers 20 \
  --seed 0 \
  --start_idx 0 \
  --save 1
