#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

python src/llm_hanabi/game_runner/run_ah2ac2_game.py \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --h_group 1 \
  --llm_stub 1 \
  --num_agents 2 \
  --num_games 1 \
  --workers 1 \
  --seed 0 \
  --start_idx 0 \
  --save 0 \
  --run_group testing \
  --console_log 1 \
  --environment_type ah2ac2
