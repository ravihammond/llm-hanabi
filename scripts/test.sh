#!/bin/bash

export CUDA_VISIBLE_DEVICES=-1
export NVIDIA_VISIBLE_DEVICES=none
export JAX_PLATFORMS=cpu

python src/llm_hanabi/game_runner/run_game.py \
  --agent llm \
  --model deepseek/deepseek-r1 \
  --h_group 0 \
  --llm_stub 0 \
  --num_agents 3 \
  --num_games 10 \
  --workers 10 \
  --seed 0 \
  --start_idx 0 \
  --save 1 \
  --run_id rerun-no-future-thoughts \
  --console_log 0

# --run_group 3p_deepseek \
# --model google/gemini-2.5-pro-preview \
