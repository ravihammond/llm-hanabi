# Include .env file if it exists
-include .env

# ---------- GPU selection via extra make goal ----------
# Usage:
#   make run 1,2,5   -> exposes GPUs 1,2,5
#   make run         -> exposes all GPUs if nvcc is present, else CPU-only
# NOTE: EXTRA_GOALS is used for GPU selection (e.g. `make run 0` or `make run 1,2,5`).
# We must filter out *all* real targets; otherwise the target name gets misread as a GPU id
# (e.g. `--gpus "device=proxy-eval-ippo"`), and make will generate a dummy no-op target rule.
EXTRA_GOALS := $(filter-out \
	lock build run run-detached eval-detached bc-detached ippo-hdr-detached ippo-hdr-ah2ac2-detached willflame-generate willflame-convert test test-local play-game workflow-test verify-gpu-jax clean fetch hanabi-live-go-test \
	hanabi-live-compose-up hanabi-live-compose-down hanabi-live-integration-test \
	proxy-eval-ippo proxy-eval-obl proxy-eval-obl-conv proxy-eval-bot-sp-xp plot-bot-xp-matrix proxy-eval-pipeline plot-pipeline-xp \
	pipeline pipeline-obl pipeline-conv-obl pipeline-ippo-maxent pipeline-obl-rs pipeline-conv-obl-bc \
,$(MAKECMDGOALS))
DEVICES := $(firstword $(EXTRA_GOALS))
# Everything after the first extra goal is passed to train/eval.
TRAIN_ARGS := $(wordlist 2,$(words $(EXTRA_GOALS)),$(EXTRA_GOALS))
EVAL_ARGS := $(wordlist 2,$(words $(EXTRA_GOALS)),$(EXTRA_GOALS))

# Detect nvidia-smi to decide default GPU usage when no DEVICES provided
NVIDIA_SMI_PATH := $(shell command -v nvidia-smi 2>/dev/null)
HAVE_GPU := $(if $(NVIDIA_SMI_PATH),1,0)

# Compute the --gpus flag (note the required quoting for multiple IDs)
ifdef DEVICES
GPUS = --gpus '"device=$(DEVICES)"'
else
ifeq ($(HAVE_GPU),1)
GPUS = --gpus all
else
GPUS =
endif
endif

# If extra goals (like "1,2,5" or "foo") were provided, make them no-op targets so make won't error
ifneq ($(strip $(EXTRA_GOALS)),)
.PHONY: $(EXTRA_GOALS)
$(EXTRA_GOALS):
	@:
endif

# ---------- Docker flags & common vars ----------
ID := $(shell id -u)
DOCKER ?= docker

# Avoid echoing secrets into `make` output. Prefer putting WANDB_* in `.env`
# and letting `--env-file .env` populate them.
WANDB_FLAGS =
USE_CUDA ?= 1
# Store retained checkpoints, datasets, and logs outside the active source packages.
WORKDIR = /home/$(USER)/runs/
RL_SOURCE_DIR = /home/$(USER)/src/rl
PROXY_EVAL_DIR = /home/$(USER)/runs/proxy_eval

BASE_FLAGS = -v ${PWD}:/home/$(USER)  --shm-size 20G
IT_RUN_FLAGS = $(GPUS) -it --rm $(BASE_FLAGS)
DET_RUN_FLAGS=$(GPUS) -d $(BASE_FLAGS)
UV_RUN = uv run --frozen

DOCKER_RUN = docker run $(IT_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env
DOCKER_RUN_DETACHED = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(WORKDIR)
DOCKER_RUN_DETACHED_PROXY_EVAL = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(PROXY_EVAL_DIR)

DOCKER_IMAGE_NAME = $(USER)_llm-hanabi
IMAGE = $(DOCKER_IMAGE_NAME):latest

.PHONY: lock build run run-detached eval-detached bc-detached ippo-hdr-detached \
	ippo-hdr-ah2ac2-detached willflame-generate willflame-convert test test-local play-game workflow-test \
	verify-gpu-jax clean fetch hanabi-live-go-test hanabi-live-compose-up hanabi-live-compose-down hanabi-live-integration-test pipeline \
	pipeline-obl pipeline-conv-obl pipeline-ippo-maxent pipeline-obl-rs pipeline-conv-obl-bc proxy-eval-bot-sp-xp \
	plot-bot-xp-matrix proxy-eval-pipeline plot-pipeline-xp setup-completions aws-sync aws-sync-dry

HANABI_LIVE_ENV = configs/hanabi_live/hanabi-live.local.env
HANABI_LIVE_COMPOSE = $(DOCKER) compose --env-file $(HANABI_LIVE_ENV) -f docker-compose.hanabi-live.yml

hanabi-live-go-test:
	cd third_party/hanabi-live/server/src && ../../../../scripts/hanabi_live_go.sh test . -run TestResearchControlAPI -count=1

# Explicitly enable the four real Docker checks in one sequential pytest process.
hanabi-live-integration-test:
	RUN_HANABI_LIVE_BUILD_CACHE=1 \
	RUN_HANABI_LIVE_COMPOSE_SMOKE=1 \
	RUN_HANABI_LIVE_UNIFIED_SMOKE=1 \
	RUN_HANABI_LIVE_TERMINAL_SMOKE=1 \
	uv run pytest -o addopts= -v \
		tests/src/hanabi_live/test_build_cache.py \
		tests/src/hanabi_live/test_compose_smoke.py \
		tests/src/hanabi_live/test_unified_compose_smoke.py \
		tests/src/hanabi_live/test_terminal_compose_smoke.py

hanabi-live-compose-up:
	$(HANABI_LIVE_COMPOSE) up -d --build

hanabi-live-compose-down:
	$(HANABI_LIVE_COMPOSE) --profile remote down --remove-orphans -v

lock:
	uv lock

build: lock
	DOCKER_BUILDKIT=1 docker buildx build \
		--build-arg USE_CUDA=$(USE_CUDA) \
		--build-arg MYUSER=$(USER) \
		--build-arg UID=$(ID) \
		--tag $(IMAGE) \
		.

run:
	$(DOCKER_RUN) $(IMAGE) /bin/bash

run-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.training.train $(TRAIN_ARGS)

eval-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.evaluation.eval $(EVAL_ARGS) > eval.log 2>&1"

bc-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.training.bc $(TRAIN_ARGS)

ippo-hdr-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.training.hdr.ippo_hdr $(TRAIN_ARGS)

ippo-hdr-ah2ac2-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.training.hdr.ippo_hdr_ah2ac2 $(TRAIN_ARGS)

WILLFLAME_BOT_DIR  = /home/$(USER)/third_party/willflame-bot
WILLFLAME_OUTPUT   = /home/$(USER)/runs/willflame/data/bot_games.safetensors
WILLFLAME_JSON_DIR = /home/$(USER)/runs/willflame/data/json
WILLFLAME_GEN_LOG  = /home/$(USER)/runs/willflame/data/generate.log
WILLFLAME_CONV_LOG = /home/$(USER)/runs/willflame/data/convert.log
WILLFLAME_IMAGE    = hanabi-bot:latest

# Step 1: generate JSON replays using the node-only hanabi-bot image
willflame-generate:
	docker run -d \
		-v ${PWD}:/home/$(USER) \
		--user $(ID) \
		-w /home/$(USER) \
		$(WILLFLAME_IMAGE) \
		/bin/bash -c "mkdir -p runs/willflame/data && bash src/rl/willflame/generate_parallel.sh \
			--bot-dir $(WILLFLAME_BOT_DIR) \
			--no-convert \
			> $(WILLFLAME_GEN_LOG) 2>&1"

# Step 2: convert JSON replays to safetensors using the main Python image
willflame-convert:
	$(DOCKER_RUN_DETACHED) $(IMAGE) \
		/bin/bash -c "$(UV_RUN) python -m rl.willflame.convert_bot_games \
			--input-dir $(WILLFLAME_JSON_DIR) \
			--output    $(WILLFLAME_OUTPUT) \
			--recursive \
			> $(WILLFLAME_CONV_LOG) 2>&1"

# Keep broad runs outside every old and new expensive test location.
# Run one explicitly selected HSM/profiler/verifier file (or nodes from it) separately,
# with only one pytest process at a time. Do not run an entire expensive directory.
PYTEST_RESOURCE_EXCLUDES = \
	--ignore=tests/obl/obl_train/conventions/h_group \
	--ignore=tests/obl/obl_train/hsm_profiler \
	--ignore=tests/obl/obl_train/hgroup_verifier \
	--ignore=tests/llm_hanabi \
	--ignore=tests/src/rl/conventions/h_group \
	--ignore=tests/src/rl/hsm_profiler \
	--ignore=tests/src/rl/hgroup_verifier

# Docker-backed test — requires Docker and a built image. For local/agent use: make test-local
test:
	$(DOCKER_RUN) $(IMAGE) /bin/bash -c "$(UV_RUN) pytest ./tests/ $(PYTEST_RESOURCE_EXCLUDES)"

# Local test target — no Docker required; use this for development and agent workflows
test-local:
	uv run pytest tests/ -q $(PYTEST_RESOURCE_EXCLUDES)

MANUAL_GAME_ARGS := --player0 obl --player1 obl --weight0 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors --weight1 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors
play-game:
	$(DOCKER_RUN_DETACHED) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.evaluation.manual_game $(MANUAL_GAME_ARGS) > debug.log 2>&1"

IPPO_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/ippo_full.yaml
OBL_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/obl_full.yaml
OBL_CONV_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/oblconv_full.yaml
BC1_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/bc1.yaml
BC2_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/bc2.yaml
VAE1_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/vae1.yaml
VAE2_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/vae2.yaml
VAE3_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/vae3.yaml
WILLFLAME_L1_CFG = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/willflame_l1.yaml
CONV_DIR = $(RL_SOURCE_DIR)/proxy_eval/eval_configs/conv.yaml

GRU_RESULTS_DIR = p
PIPELINE_MODELS_DIR = ./runs/pipeline_models_final
PIPELINE_EVAL_DIR = $(PIPELINE_MODELS_DIR)
S3_BUCKET ?= s3://hanabi-pipeline-models

IPPO_LOG_DIR = /home/$(USER)/runs/results/ippo
OBL_LOG_DIR = /home/$(USER)/runs/results/obl
OBL_CONV_LOG_DIR = /home/$(USER)/runs/results/obl_conv
BOT_SP_LOG_DIR = /home/$(USER)/runs/results/bot_sp

PROXY_EVAL_ARGS_OBL := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(OBL_DIR) #--pol2_cfg $(OBL_DIR)
PROXY_EVAL_ARGS_IPPO := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(IPPO_DIR) #--pol2_cfg $(IPPO_DIR)
PROXY_EVAL_ARGS_OBL_CONV := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(OBL_CONV_DIR) #--pol2_cfg $(OBL_CONV_DIR)

proxy-eval-ippo:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(IPPO_DIR) > $(IPPO_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(BC1_DIR) > $(IPPO_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(BC2_DIR) > $(IPPO_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE1_DIR) > $(IPPO_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE2_DIR) > $(IPPO_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE3_DIR) > $(IPPO_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(WILLFLAME_L1_CFG) > $(IPPO_LOG_DIR)/willflame_l1.log 2>&1"

proxy-eval-obl:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(OBL_DIR) > $(OBL_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(BC1_DIR) > $(OBL_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(BC2_DIR) > $(OBL_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE1_DIR) > $(OBL_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE2_DIR) > $(OBL_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE3_DIR) > $(OBL_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(WILLFLAME_L1_CFG) > $(OBL_LOG_DIR)/willflame_l1.log 2>&1"

proxy-eval-obl-conv:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(OBL_CONV_DIR) > $(OBL_CONV_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(BC1_DIR) > $(OBL_CONV_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(BC2_DIR) > $(OBL_CONV_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE1_DIR) > $(OBL_CONV_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE2_DIR) > $(OBL_CONV_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE3_DIR) > $(OBL_CONV_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(WILLFLAME_L1_CFG) > $(OBL_CONV_LOG_DIR)/willflame_l1.log 2>&1"


PROXY_EVAL_ARGS_BOT_SP := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR)

# Full XP matrix across all proxy bots (diagonal SP + upper-triangle XP = 21 runs)
proxy-eval-bot-sp-xp:
	# --- diagonal (self-play) ---
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/bc1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/bc2_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/willflame_l1_willflame_l1.log 2>&1"
	# --- cross-play (both directions for each off-diagonal pair) ---
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/bc1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/bc2_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae2_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae3_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/bc1_willflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/willflame_l1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae2_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae3_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/bc2_willflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/willflame_l1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae1_willflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/willflame_l1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae2_willflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/willflame_l1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(WILLFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae3_willflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "$(UV_RUN) python -u -m rl.proxy_eval.sample_crossplay $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILLFLAME_L1_CFG) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/willflame_l1_vae3.log 2>&1"


# Parse bot XP log files and save matrix (JSON + CSV) + heatmap PNG
# Run after proxy-eval-bot-sp-xp has finished.
plot-bot-xp-matrix:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"$(UV_RUN) python -u -m rl.proxy_eval.plot_bot_xp_matrix \
		--log-dir $(BOT_SP_LOG_DIR) \
		--out-dir $(BOT_SP_LOG_DIR) \
		> $(BOT_SP_LOG_DIR)/plot.log 2>&1"

# Pipeline proxy eval — configure via proxy_eval/pipeline_eval_config.yaml
# Usage:
#   make proxy-eval-pipeline
#   make proxy-eval-pipeline gpu=0
proxy-eval-pipeline:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"mkdir -p $(GRU_RESULTS_DIR) && $(UV_RUN) python -u -m rl.proxy_eval.run_pipeline_eval \
		$(if $(only_bots),--only-bots $(only_bots),) \
		$(if $(ignore_algos),--ignore-algos $(ignore_algos),) \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(no_vmap),--no-vmap,) \
		> $(GRU_RESULTS_DIR)/pipeline_eval.log 2>&1"

PIPELINE_RESULTS_DIR  = /home/$(USER)/runs/models/pipeline_v2/results2/pipeline_v2
PLOT_PIPELINE_XP_OUT ?= $(PIPELINE_RESULTS_DIR)/pipeline_xp.png

# Plot heatmap of pipeline XP results across algos.
# All results live flat under PIPELINE_RESULTS_DIR; model-filters select the right entries.
# Usage:
#   make plot-pipeline-xp
#   make plot-pipeline-xp out=/path/to/output.png
plot-pipeline-xp:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"$(UV_RUN) python -u -m rl.proxy_eval.plot_pipeline_xp \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		--labels \
		  'OBL L4' IPPO \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		--model-filters \
		  OBL_OBL_L4 \
		  IPPO_MAXENT_IPPO_MAXENT_L0 \
		  IPPO_MAXENT_PLAY_IPPO_MAXENT_L0    OBL_BI_PLAY_OBL_L4          OBL_BI_L1RS_PLAY_OBL_L4 \
		  IPPO_MAXENT_PLAY_PROMPT_IPPO_MAXENT_L0 OBL_BI_PLAY_PROMPT_OBL_L4 OBL_BI_L1RS_PLAY_PROMPT_OBL_L4 \
		  IPPO_MAXENT_PLAY_GTP_IPPO_MAXENT_L0 OBL_BI_PLAY_GTP_OBL_L4     OBL_BI_L1RS_PLAY_GTP_OBL_L4 \
		  IPPO_MAXENT_PLAY_CHOP_IPPO_MAXENT_L0 OBL_BI_PLAY_CHOP_OBL_L4   OBL_BI_L1RS_PLAY_CHOP_OBL_L4 \
		  IPPO_MAXENT_PLAY_CHOP_GTP_IPPO_MAXENT_L0 OBL_BI_PLAY_CHOP_GTP_OBL_L4 OBL_BI_L1RS_PLAY_CHOP_GTP_OBL_L4 \
		  IPPO_MAXENT_COMBINED_PROMPT_IPPO_MAXENT_L0 OBL_BI_COMBINED_PROMPT_OBL_L4 OBL_BI_L1RS_COMBINED_PROMPT_OBL_L4 \
		--r-mix \
		  _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		--groups \
		  PLAY:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY_PROMPT:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+GTP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+CHOP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+CHOP+GTP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  COMBINED:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		--out $(if $(out),$(out),$(PLOT_PIPELINE_XP_OUT)) \
		> $(PIPELINE_RESULTS_DIR)/plot_pipeline_xp.log 2>&1"

workflow-test:
	# without -it flag
	docker run --rm $(GPUS) \
		-v ${PWD}:/home/workdir \
		--shm-size 20G \
		$(IMAGE) \
		/bin/bash -c "$(UV_RUN) pytest ./tests/ $(PYTEST_RESOURCE_EXCLUDES)"

verify-gpu-jax:
	$(UV_RUN) --extra gpu python scripts/assert_gpu_jax.py

fetch:
	$(UV_RUN) python scripts/fetch_checkpoint.py $(src) $(out) $(if $(pipeline),--pipeline,) $(if $(dry),--dry-run,)

# Pipeline training
# Usage:
#   make pipeline cfg=/home/$USER/src/rl/pipeline_configs/obl.yaml
#   make pipeline cfg=/home/$USER/src/rl/pipeline_configs/obl.yaml gpu=0
#   make pipeline cfg=/home/$USER/src/rl/pipeline_configs/obl.yaml dry=1
#   make pipeline-obl gpu=0
#   make pipeline-conv-obl gpu=1
pipeline:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(cfg) \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-obl:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(RL_SOURCE_DIR)/pipeline_configs/obl.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-conv-obl:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(RL_SOURCE_DIR)/pipeline_configs/conv_obl.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-ippo-maxent:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(RL_SOURCE_DIR)/pipeline_configs/ippo_maxent.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-obl-rs:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(RL_SOURCE_DIR)/pipeline_configs/obl_rs.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-conv-obl-bc:
	$(DOCKER_RUN_DETACHED) $(IMAGE) $(UV_RUN) python -u -m rl.pipelines.pipeline_train $(RL_SOURCE_DIR)/pipeline_configs/conv_obl_bc.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

# AWS S3 sync — upload pipeline_models_final to S3.
# Usage:
#   make aws-sync                          (sync all runs)
#   make aws-sync run=obl_rs_play          (sync a specific run)
#   make aws-sync-dry                      (dry run, no upload)
#   S3_BUCKET=s3://my-bucket make aws-sync (override bucket)
aws-sync:
	aws s3 sync $(PIPELINE_MODELS_DIR)/$(if $(run),$(run),) \
		$(S3_BUCKET)/$(if $(run),$(run),) \
		--exclude "*.tmp" \
		--no-progress

aws-sync-dry:
	aws s3 sync $(PIPELINE_MODELS_DIR)/$(if $(run),$(run),) \
		$(S3_BUCKET)/$(if $(run),$(run),) \
		--exclude "*.tmp" \
		--no-progress \
		--dryrun

# Pipeline setup (one-time per machine):
#   1. make setup-completions   — adds `source completions.bash` to your shell RC
#   2. source ~/.bashrc or ~/.zshrc           — (or ) activate without restarting shell
#   After that: `pipeline <TAB>` works from any directory.
setup-completions:
	@case "$$SHELL" in \
	  */zsh)  RC=~/.zshrc ;; \
	  */bash) RC=~/.bashrc ;; \
	  *)      RC=~/.bashrc ;; \
	esac; \
	LINE="source $(CURDIR)/completions.bash"; \
	grep -qxF "$$LINE" "$$RC" 2>/dev/null || echo "$$LINE" >> "$$RC"; \
	echo "Added to $$RC — run: source $$RC"

clean:
	-docker rmi $(IMAGE)
	-docker image prune -f
	-docker builder prune -af
