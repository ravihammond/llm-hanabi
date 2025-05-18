#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

python src/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1:free \
  --num_agents 3 \
  --num_games 100 \
  --workers 10 \
  --h_group 0 \
  --seed 0 \
  --start_idx 0 \
  --save 1
