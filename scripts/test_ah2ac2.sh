#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

uv run python src/llm_hanabi/game_runner/run_ah2ac2_game.py \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --h_group 0 \
  --llm_stub 0 \
  --num_agents 2 \
  --num_games 2 \
  --workers 1 \
  --seed 0 \
  --start_idx 0 \
  --save 1 \
  --run_group testing \
  --console_log 0 \
  --environment_type ah2ac2 \
  --ah2ac2_test 0
