#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

python src/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1:free \
  --h_group 0 \
  --llm_stub 0 \
  --num_agents 2 \
  --num_games 1 \
  --workers 1 \
  --seed 0 \
  --start_idx 0 \
  --save 1 \
  --run_group testing \
  --console_log 1
