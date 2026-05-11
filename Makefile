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
	lock build run run-detached eval-detached bc-detached bc-ah2ac2-detached ippo-hdr-detached ippo-hdr-ah2ac2-detached wilflame-generate wilflame-convert test play-game play-web workflow-test clean fetch \
	proxy-eval-ippo proxy-eval-obl proxy-eval-obl-conv proxy-eval-bot-sp-xp plot-bot-xp-matrix proxy-eval-pipeline plot-pipeline-xp plot-pipeline-xp-combined \
	pipeline pipeline-obl pipeline-conv-obl pipeline-ippo-maxent pipeline-obl-rs pipeline-conv-obl-bc \
	wilflame-bot-server eval-vs-wilflame eval-wilflame-vs-wilflame eval-bc-vs-wilflame eval-bc-100k-vs-wilflame eval-vs-wilflame-kl-sweep eval-vs-wilflame-100k-sweep eval-vs-wilflame-1M-sweep eval-vs-wilflame-pipeline-combined eval-vs-wilflame-pipeline-combined-seeds eval-vs-wilflame-pipeline-combined-rs015-seeds \
	wilflame-pipeline-servers-start wilflame-pipeline-servers-stop \
	wilflame-pipeline-seeds-servers-start wilflame-pipeline-seeds-servers-stop \
	wilflame-pipeline-rs015-servers-start wilflame-pipeline-rs015-servers-stop \
	wilflame-kl-sweep-servers-start wilflame-kl-sweep-servers-stop \
	wilflame-100k-sweep-servers-start wilflame-100k-sweep-servers-stop \
	wilflame-1M-sweep-servers-start wilflame-1M-sweep-servers-stop \
	eval-bc-vs-ippo-1M eval-bc-vs-ippo-100k eval-xp-matrix-bc-ippo \
	ippo-hdr-kl-sweep \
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

# Avoid echoing secrets into `make` output. Prefer putting WANDB_* in `.env`
# and letting `--env-file .env` populate them.
WANDB_FLAGS =
USE_CUDA = $(if $(GPUS),true,false)
WORKDIR = /home/$(USER)/src/obl/obl_train/
PROXY_EVAL_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval

BASE_FLAGS = -v ${PWD}:/home/$(USER)  --shm-size 20G
IT_RUN_FLAGS = $(GPUS) -it --rm $(BASE_FLAGS)
DET_RUN_FLAGS=$(GPUS) -d $(BASE_FLAGS)

DOCKER_RUN = docker run $(IT_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env
DOCKER_RUN_DETACHED = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(WORKDIR)
DOCKER_RUN_DETACHED_PROXY_EVAL = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(PROXY_EVAL_DIR)

DOCKER_IMAGE_NAME = $(USER)_llm-hanabi
IMAGE = $(DOCKER_IMAGE_NAME):latest

.PHONY: lock build run run-detached eval-detached bc-detached bc-ah2ac2-detached ippo-hdr-detached ippo-hdr-ah2ac2-detached wilflame-generate wilflame-convert build-hanabi-bot test play-game play-web workflow-test clean fetch pipeline pipeline-obl pipeline-conv-obl pipeline-ippo-maxent pipeline-obl-rs pipeline-conv-obl-bc proxy-eval-bot-sp-xp plot-bot-xp-matrix proxy-eval-pipeline plot-pipeline-xp plot-pipeline-xp-combined wilflame-bot-server wilflame-pipeline-servers-start wilflame-pipeline-servers-stop wilflame-pipeline-seeds-servers-start wilflame-pipeline-seeds-servers-stop wilflame-pipeline-rs015-servers-start wilflame-pipeline-rs015-servers-stop wilflame-kl-sweep-servers-start wilflame-kl-sweep-servers-stop wilflame-100k-sweep-servers-start wilflame-100k-sweep-servers-stop wilflame-1M-sweep-servers-start wilflame-1M-sweep-servers-stop eval-vs-wilflame eval-wilflame-vs-wilflame eval-vs-wilflame-kl-sweep eval-vs-wilflame-100k-sweep eval-vs-wilflame-1M-sweep eval-vs-wilflame-pipeline-combined-seeds eval-vs-wilflame-pipeline-combined-rs015-seeds setup-completions aws-sync aws-sync-dry ippo-hdr-kl-sweep eval-xp-matrix-bc-ippo

lock:
	DOCKER_BUILDKIT=1 docker buildx build \
		--target export-lock \
		--output type=local,dest=. \
		--build-arg UID=$(ID) \
		--build-arg MYUSER=$(USER) \
		.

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
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u train.py $(TRAIN_ARGS)

eval-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) /bin/bash -c "python -u eval.py $(EVAL_ARGS) > eval.log 2>&1"

bc-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u bc.py $(TRAIN_ARGS)

bc-ah2ac2-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u bc_ah2ac2.py $(TRAIN_ARGS)

ippo-hdr-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u ippo_hdr.py $(TRAIN_ARGS)

ippo-hdr-ah2ac2-detached:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u ippo_hdr_ah2ac2.py $(TRAIN_ARGS)


ippo-hdr-kl-sweep:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u ippo_hdr_kl_sweep.py \
		$(if $(gpu),--gpu $(gpu),)

WILFLAME_BOT_DIR  = /home/$(USER)/src/obl/obl_train/hanabi-bot
WILFLAME_OUTPUT   = /home/$(USER)/src/obl/obl_train/wilflame/data/bot_games.safetensors
WILFLAME_JSON_DIR = /home/$(USER)/src/obl/obl_train/wilflame/data/json
WILFLAME_GEN_LOG  = /home/$(USER)/src/obl/obl_train/wilflame/data/generate.log
WILFLAME_CONV_LOG = /home/$(USER)/src/obl/obl_train/wilflame/data/convert.log
WILFLAME_IMAGE    = hanabi-bot:latest

build-hanabi-bot:
	docker build -f hanabi-bot/Dockerfile \
		--build-arg UID=$(ID) \
		--build-arg MYUSER=$(USER) \
		-t hanabi-bot:latest .

# Step 1: generate JSON replays using the node-only hanabi-bot image
# Single node (112 CPUs): generate all 1M games at once.
# For multi-node, split WILFLAME_TOTAL_GAMES and set WILFLAME_SEED_OFFSET per node.
WILFLAME_WORKERS ?= 110
WILFLAME_TOTAL_GAMES ?= 1000000
WILFLAME_SEED_OFFSET ?= 0

wilflame-generate:
	docker run -d \
		-v ${PWD}:/home/$(USER) \
		--user $(ID) \
		-w /home/$(USER) \
		$(WILFLAME_IMAGE) \
		/bin/bash -c "mkdir -p src/obl/obl_train/wilflame/data && bash src/obl/obl_train/wilflame/generate_parallel.sh \
			--bot-dir $(WILFLAME_BOT_DIR) \
			--total-games $(WILFLAME_TOTAL_GAMES) \
			--workers $(WILFLAME_WORKERS) \
			--seed-offset $(WILFLAME_SEED_OFFSET) \
			--no-convert \
			> $(WILFLAME_GEN_LOG) 2>&1"

# Step 2: convert JSON replays to safetensors using the main Python image
wilflame-convert:
	$(DOCKER_RUN_DETACHED) $(IMAGE) \
		/bin/bash -c "python src/obl/obl_train/wilflame/convert_bot_games.py \
			--input-dir $(WILFLAME_JSON_DIR) \
			--output    $(WILFLAME_OUTPUT) \
			--recursive \
			> $(WILFLAME_CONV_LOG) 2>&1"

test:
	$(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"

MANUAL_GAME_ARGS := --player0 obl --player1 obl --weight0 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors --weight1 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors
play-game:
	$(DOCKER_RUN_DETACHED) $(IMAGE) /bin/bash -c "python -u manual_game.py $(MANUAL_GAME_ARGS) > debug.log 2>&1"

# ssh -L 8765:localhost:8765 shashank@flair-node-08
EVAL_CFG_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs
OBL_BI_CFG              = $(EVAL_CFG_DIR)/obl_bi_combined_prompt_l4.yaml
OBL_BI_L1RS_CFG         = $(EVAL_CFG_DIR)/obl_bi_l1rs_play_l4.yaml
OBL_BI_RS_COMBINED_CFG  = $(EVAL_CFG_DIR)/obl_bi_rs_combined_l4.yaml
IPPO_MAXENT_CFG         = $(EVAL_CFG_DIR)/ippo_maxent_combined_prompt_l4.yaml
# Uncomment one of these to switch the play-web policy:
# PLAY_WEB_POLICY ?= $(OBL_BI_CFG)
#PLAY_WEB_POLICY ?= $(OBL_BI_L1RS_CFG)
PLAY_WEB_POLICY ?= $(OBL_BI_RS_COMBINED_CFG)   # OBL+BI+RS (ALL L)
# PLAY_WEB_POLICY ?= $(IPPO_MAXENT_CFG)
#PLAY_WEB_POLICY ?= $(BC1_DIR)
PLAY_WEB_PORT ?= 8765
play-web:
	docker run $(IT_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env \
		-p $(PLAY_WEB_PORT):$(PLAY_WEB_PORT) \
		-w $(PROXY_EVAL_DIR) \
		$(IMAGE) /bin/bash -c \
		"pip install -q fastapi 'uvicorn[standard]' && python web_game.py \
		--human-player 1 \
		--player0-cfg $(PLAY_WEB_POLICY) \
		--port $(PLAY_WEB_PORT) --host 0.0.0.0 --seed 42"

# ---- Wilflame bot direct crossplay ----
WILFLAME_BOT_PORT ?= 8765
WILFLAME_BOT_SRC = src/obl/obl_train/hanabi-bot
WILFLAME_LOG_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/wilflame_logs
WILFLAME_SERVER_LOG = $(WILFLAME_BOT_SRC)/server.log

wilflame-bot-server:
	docker run -it --rm \
		-p $(WILFLAME_BOT_PORT):$(WILFLAME_BOT_PORT) \
		-v ${PWD}/$(WILFLAME_BOT_SRC):/app \
		-w /app \
		node:22-slim \
		sh -c "npm install --silent && node --experimental-strip-types src/server.js port=$(WILFLAME_BOT_PORT) verbose=true 2>&1 | tee /app/server.log"

WILFLAME_JAX_CFG    = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/wilflame_l1.yaml
WILFLAME_BC_CFG     = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/wilflame_bc.yaml
WILFLAME_BC_100K_CFG = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/wilflame_bc_100k.yaml

DOCKER_RUN_DETACHED_HOSTNET = docker run --network host -d $(BASE_FLAGS) --env-file .env -w $(PROXY_EVAL_DIR)

eval-vs-wilflame:
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && mkdir -p $(WILFLAME_LOG_DIR) && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame.py \
		--policy-cfg $(PLAY_WEB_POLICY) \
		--bot-url ws://localhost:$(WILFLAME_BOT_PORT) \
		--num-games $(if $(num_games),$(num_games),100) \
		--bot-seat $(if $(bot_seat),$(bot_seat),0) \
		--convention $(if $(convention),$(convention),HGroup) \
		--level $(if $(level),$(level),1) \
		$(if $(verbose),--verbose,) \
		> $(WILFLAME_LOG_DIR)/eval_vs_wilflame.log 2>&1"

# Evaluate wilflame JAX proxy bot vs wilflame JS bot
eval-wilflame-vs-wilflame:
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && mkdir -p $(WILFLAME_LOG_DIR) && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame.py \
		--policy-cfg $(WILFLAME_JAX_CFG) \
		--bot-url ws://localhost:$(WILFLAME_BOT_PORT) \
		--num-games $(if $(num_games),$(num_games),100) \
		--bot-seat $(if $(bot_seat),$(bot_seat),0) \
		--convention $(if $(convention),$(convention),HGroup) \
		--level $(if $(level),$(level),1) \
		$(if $(verbose),--verbose,) \
		> $(WILFLAME_LOG_DIR)/eval_wilflame_vs_wilflamemin0.log 2>&1"

# Evaluate 100k BC model vs wilflame JS bot (requires wilflame-bot-server running)
eval-bc-100k-vs-wilflame:
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && mkdir -p $(WILFLAME_LOG_DIR) && \
		CUDA_VISIBLE_DEVICES= python -u eval_bc_100k_vs_wilflame.py \
		--bot-url ws://localhost:$(WILFLAME_BOT_PORT) \
		--num-games $(if $(num_games),$(num_games),100) \
		--bot-seat $(if $(bot_seat),$(bot_seat),0) \
		$(if $(verbose),--verbose,) \
		> $(WILFLAME_LOG_DIR)/eval_bc_100k_vs_wilflame.log 2>&1"

# Evaluate BC model vs wilflame JS bot (requires wilflame-bot-server running)
eval-bc-vs-wilflame:
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && mkdir -p $(WILFLAME_LOG_DIR) && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame.py \
		--policy-cfg $(WILFLAME_BC_CFG) \
		--bot-url ws://localhost:$(WILFLAME_BOT_PORT) \
		--num-games $(if $(num_games),$(num_games),100) \
		--bot-seat $(if $(bot_seat),$(bot_seat),0) \
		$(if $(verbose),--verbose,) \
		> $(WILFLAME_LOG_DIR)/eval_bc_vs_wilflame.log 2>&1"

# Per-model bot servers for the pipeline-combined eval.
# Ports 8770-8777 — one per model, clear of the shared default 8765.
PIPELINE_BOT_PORTS    = 8770 8771 8772 8773 8774 8775 8776 8777
PIPELINE_BOT_URLS     = $(foreach p,$(PIPELINE_BOT_PORTS),ws://localhost:$(p))
PIPELINE_BOT_NODE_CMD = npm install --silent && node --experimental-strip-types src/server.js
WILFLAME_BOT_NAME     = shashank-wilflame-bot

# Per-(model,seed) bot servers for the pipeline-combined seeds eval.
# 32 ports = 8 models × 4 seeds, ports 8810-8841.
# Ordered: model0_seed0, model0_seed1, ..., model0_seed3, model1_seed0, ...
PIPELINE_SEEDS_BOT_PORTS = \
	8810 8811 8812 8813 \
	8814 8815 8816 8817 \
	8818 8819 8820 8821 \
	8822 8823 8824 8825 \
	8826 8827 8828 8829 \
	8830 8831 8832 8833 \
	8834 8835 8836 8837 \
	8838 8839 8840 8841
PIPELINE_SEEDS_BOT_URLS = $(foreach p,$(PIPELINE_SEEDS_BOT_PORTS),ws://localhost:$(p))

# Per-seed bot servers for the IPPO+RS (rmix=0.15) seeds eval.
# 4 ports = 1 model × 4 seeds, ports 8842-8845.
PIPELINE_RS015_BOT_PORTS = 8842 8843 8844 8845
PIPELINE_RS015_BOT_URLS  = $(foreach p,$(PIPELINE_RS015_BOT_PORTS),ws://localhost:$(p))

# Per-model bot servers for the KL-sweep evals.
# 10 ports each — enough for up to 10 parallel models per sweep.
KL_SWEEP_BOT_PORTS    = 8780 8781 8782 8783 8784 8785 8786 8787 8788 8789
KL_SWEEP_BOT_URLS     = $(foreach p,$(KL_SWEEP_BOT_PORTS),ws://localhost:$(p))
SWEEP_100K_BOT_PORTS  = 8790 8791 8792 8793 8794 8795 8796 8797 8798 8799
SWEEP_100K_BOT_URLS   = $(foreach p,$(SWEEP_100K_BOT_PORTS),ws://localhost:$(p))
SWEEP_1M_BOT_PORTS    = 8800 8801 8802 8803 8804 8805 8806 8807 8808 8809
SWEEP_1M_BOT_URLS     = $(foreach p,$(SWEEP_1M_BOT_PORTS),ws://localhost:$(p))

# Start one bot server container per model (background, auto-removed on stop).
wilflame-pipeline-servers-start:
	@for port in $(PIPELINE_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all servers to be ready..."
	@for port in $(PIPELINE_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

# Stop and remove all pipeline bot server containers.
wilflame-pipeline-servers-stop:
	@for port in $(PIPELINE_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Start/stop 32 bot servers for the pipeline-combined seeds eval (ports 8810-8841).
# One server per (model, seed) pair — ordered model0_seed0 … model7_seed3.
wilflame-pipeline-seeds-servers-start:
	@for port in $(PIPELINE_SEEDS_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all 32 servers to be ready..."
	@for port in $(PIPELINE_SEEDS_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

wilflame-pipeline-seeds-servers-stop:
	@for port in $(PIPELINE_SEEDS_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Start/stop 4 bot servers for the IPPO+RS (rmix=0.15) seeds eval (ports 8842-8845).
wilflame-pipeline-rs015-servers-start:
	@for port in $(PIPELINE_RS015_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all 4 servers to be ready..."
	@for port in $(PIPELINE_RS015_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

wilflame-pipeline-rs015-servers-stop:
	@for port in $(PIPELINE_RS015_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Start/stop bot servers for the KL-sweep eval (ports 8780-8789).
wilflame-kl-sweep-servers-start:
	@for port in $(KL_SWEEP_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all servers to be ready..."
	@for port in $(KL_SWEEP_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

wilflame-kl-sweep-servers-stop:
	@for port in $(KL_SWEEP_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Start/stop bot servers for the 100k sweep eval (ports 8790-8799).
wilflame-100k-sweep-servers-start:
	@for port in $(SWEEP_100K_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all servers to be ready..."
	@for port in $(SWEEP_100K_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

wilflame-100k-sweep-servers-stop:
	@for port in $(SWEEP_100K_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Start/stop bot servers for the 1M sweep eval (ports 8800-8809).
wilflame-1M-sweep-servers-start:
	@for port in $(SWEEP_1M_BOT_PORTS); do \
		echo "  Starting bot server on port $$port..."; \
		docker run -d --rm --name $(WILFLAME_BOT_NAME)-$$port \
			--network host \
			-v $(PWD)/$(WILFLAME_BOT_SRC):/app \
			-w /app \
			node:22-slim \
			sh -c "$(PIPELINE_BOT_NODE_CMD) port=$$port" > /dev/null; \
	done
	@echo "Waiting for all servers to be ready..."
	@for port in $(SWEEP_1M_BOT_PORTS); do \
		until nc -z localhost $$port 2>/dev/null; do sleep 0.2; done; \
		echo "  port=$$port  ready"; \
	done

wilflame-1M-sweep-servers-stop:
	@for port in $(SWEEP_1M_BOT_PORTS); do \
		docker stop $(WILFLAME_BOT_NAME)-$$port 2>/dev/null && echo "  stopped $(WILFLAME_BOT_NAME)-$$port" || true; \
	done

# Evaluate the 8 plot-pipeline-xp-combined models vs wilflame bot (parallel).
# Each model gets its own isolated bot server started above.
#   make eval-vs-wilflame-pipeline-combined
#   make eval-vs-wilflame-pipeline-combined dry_run=1 num_games=500
#
# Multi-seed variant: all 8 models × 4 seeds run fully in parallel (32 evals).
# Each (model, seed) pair gets its own isolated bot server on ports 8810-8841.
#   make eval-vs-wilflame-pipeline-combined-seeds
#   make eval-vs-wilflame-pipeline-combined-seeds dry_run=1 num_games=200
eval-vs-wilflame-pipeline-combined-seeds: wilflame-pipeline-seeds-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_pipeline_combined_seeds.py \
		--bot-urls $(PIPELINE_SEEDS_BOT_URLS) \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_games),--num-games $(num_games),) \
		$(if $(bot_seat),--bot-seat $(bot_seat),)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-pipeline-seeds-servers-stop"

# IPPO+RS with rmix=0.15 vs wilflame, 4 seeds in parallel.
# Writes to wilflame_logs/pipeline_combined_seeds/IPPOpRS_0.15/ — does NOT
# touch the existing IPPOpRS/ folder which holds the rmix=0.20 results.
#   make eval-vs-wilflame-pipeline-combined-rs015-seeds
#   make eval-vs-wilflame-pipeline-combined-rs015-seeds dry_run=1 num_games=200
eval-vs-wilflame-pipeline-combined-rs015-seeds: wilflame-pipeline-rs015-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_pipeline_combined_seeds_rs015.py \
		--bot-urls $(PIPELINE_RS015_BOT_URLS) \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_games),--num-games $(num_games),) \
		$(if $(bot_seat),--bot-seat $(bot_seat),)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-pipeline-rs015-servers-stop"

eval-vs-wilflame-pipeline-combined: wilflame-pipeline-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_pipeline_combined.py \
		--bot-urls $(PIPELINE_BOT_URLS) \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_games),--num-games $(num_games),) \
		$(if $(bot_seat),--bot-seat $(bot_seat),)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-pipeline-servers-stop"

# Cross-play 1M BC model vs each 1M IPPO-HDR KL-sweep model (both orderings, parallel)
#   make eval-bc-vs-ippo-1M
#   make eval-bc-vs-ippo-1M dry_run=1 num_rollouts=1024
eval-bc-vs-ippo-1M:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u eval_bc_vs_ippo_1M.py \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_rollouts),--num-rollouts $(num_rollouts),)"

# Cross-play 100k BC model vs each 100k IPPO-HDR KL-sweep model (both orderings, parallel)
#   make eval-bc-vs-ippo-100k
#   make eval-bc-vs-ippo-100k dry_run=1 num_rollouts=1024
eval-bc-vs-ippo-100k:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u eval_bc_vs_ippo_100k.py \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_rollouts),--num-rollouts $(num_rollouts),)"


# 4x4 XP matrix: BC_100k, IPPO_100k, BC_1M, IPPO_1M (16 ordered pairs, parallel)
# IPPO-HDR uses kl005 for both data regimes.
#   make eval-xp-matrix-bc-ippo
#   make eval-xp-matrix-bc-ippo dry_run=1 num_rollouts=1024
#   make eval-xp-matrix-bc-ippo plot_only=1
eval-xp-matrix-bc-ippo:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u eval_xp_matrix_bc_ippo.py \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_rollouts),--num-rollouts $(num_rollouts),) \
		$(if $(plot_only),--plot-only,)"

# Evaluate 1M IPPO-HDR KL-sweep models vs wilflame bot (all kl* dirs in min0_cleaned, parallel)
#   make eval-vs-wilflame-1M-sweep
#   make eval-vs-wilflame-1M-sweep dry_run=1 num_games=500
eval-vs-wilflame-1M-sweep: wilflame-1M-sweep-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_1M_sweep.py \
		--bot-urls $(SWEEP_1M_BOT_URLS) \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_games),--num-games $(num_games),) \
		$(if $(bot_seat),--bot-seat $(bot_seat),)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-1M-sweep-servers-stop"

# Evaluate 100k IPPO-HDR KL-sweep models vs wilflame bot (all kl* dirs, parallel)
#   make eval-vs-wilflame-100k-sweep
#   make eval-vs-wilflame-100k-sweep dry_run=1 num_games=500
eval-vs-wilflame-100k-sweep: wilflame-100k-sweep-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_100k_sweep.py \
		--bot-urls $(SWEEP_100K_BOT_URLS) \
		$(if $(dry_run),--dry-run,) \
		$(if $(num_games),--num-games $(num_games),) \
		$(if $(bot_seat),--bot-seat $(bot_seat),)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-100k-sweep-servers-stop"

# Evaluate all IPPO-HDR KL-sweep models vs wilflame bot (parallel, one server per model)
#   make eval-vs-wilflame-kl-sweep
#   make eval-vs-wilflame-kl-sweep dry_run=1
eval-vs-wilflame-kl-sweep: wilflame-kl-sweep-servers-start
	$(DOCKER_RUN_DETACHED_HOSTNET) $(IMAGE) /bin/bash -c \
		"pip install -q websockets && \
		CUDA_VISIBLE_DEVICES= python -u eval_vs_wilflame_kl_sweep.py \
		--bot-urls $(KL_SWEEP_BOT_URLS) \
		$(if $(dry_run),--dry-run,)"
	@echo ""
	@echo "Eval container launched. When it finishes, run:"
	@echo "  make wilflame-kl-sweep-servers-stop"

IPPO_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/ippo_full.yaml
OBL_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/obl_full.yaml
OBL_CONV_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/oblconv_full.yaml
BC1_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/bc1.yaml
BC2_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/bc2.yaml
VAE1_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/vae1.yaml
VAE2_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/vae2.yaml
VAE3_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/vae3.yaml
WILFLAME_L1_CFG = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/wilflame_l1.yaml
CONV_DIR = /home/$(USER)/src/obl/obl_train/proxy_eval/eval_configs/conv.yaml

GRU_RESULTS_DIR = p
PIPELINE_MODELS_DIR = ./src/obl/obl_train/pipeline_models_final
PIPELINE_EVAL_DIR = $(PIPELINE_MODELS_DIR)
S3_BUCKET ?= s3://hanabi-pipeline-models

IPPO_LOG_DIR = /home/$(USER)/src/obl/obl_train/results/ippo
OBL_LOG_DIR = /home/$(USER)/src/obl/obl_train/results/obl
OBL_CONV_LOG_DIR = /home/$(USER)/src/obl/obl_train/results/obl_conv
BOT_SP_LOG_DIR = /home/$(USER)/src/obl/obl_train/results/bot_sp

PROXY_EVAL_ARGS_OBL := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(OBL_DIR) #--pol2_cfg $(OBL_DIR)
PROXY_EVAL_ARGS_IPPO := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(IPPO_DIR) #--pol2_cfg $(IPPO_DIR)
PROXY_EVAL_ARGS_OBL_CONV := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR) --pol1_cfg $(OBL_CONV_DIR) #--pol2_cfg $(OBL_CONV_DIR)

proxy-eval-ippo:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(IPPO_DIR) > $(IPPO_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(BC1_DIR) > $(IPPO_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(BC2_DIR) > $(IPPO_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE1_DIR) > $(IPPO_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE2_DIR) > $(IPPO_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(VAE3_DIR) > $(IPPO_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_IPPO) --pol2_cfg $(WILFLAME_L1_CFG) > $(IPPO_LOG_DIR)/wilflame_l1.log 2>&1"

proxy-eval-obl:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(OBL_DIR) > $(OBL_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(BC1_DIR) > $(OBL_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(BC2_DIR) > $(OBL_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE1_DIR) > $(OBL_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE2_DIR) > $(OBL_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(VAE3_DIR) > $(OBL_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL) --pol2_cfg $(WILFLAME_L1_CFG) > $(OBL_LOG_DIR)/wilflame_l1.log 2>&1"

proxy-eval-obl-conv:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(OBL_CONV_DIR) > $(OBL_CONV_LOG_DIR)/sp.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(BC1_DIR) > $(OBL_CONV_LOG_DIR)/bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(BC2_DIR) > $(OBL_CONV_LOG_DIR)/bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE1_DIR) > $(OBL_CONV_LOG_DIR)/vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE2_DIR) > $(OBL_CONV_LOG_DIR)/vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(VAE3_DIR) > $(OBL_CONV_LOG_DIR)/vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_OBL_CONV) --pol2_cfg $(WILFLAME_L1_CFG) > $(OBL_CONV_LOG_DIR)/wilflame_l1.log 2>&1"


PROXY_EVAL_ARGS_BOT_SP := --num_players 2 --num_rollouts 4096 --seed 0 --use_jit 1 --eval_mode greedy --convention_metrics --convention_cfg $(CONV_DIR)

# Full XP matrix across all proxy bots (diagonal SP + upper-triangle XP = 21 runs)
proxy-eval-bot-sp-xp:
	# --- diagonal (self-play) ---
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/bc1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/bc2_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/wilflame_l1_wilflame_l1.log 2>&1"
	# --- cross-play (both directions for each off-diagonal pair) ---
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/bc1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/bc2_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae2_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/bc1_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/vae3_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC1_DIR) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/bc1_wilflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(BC1_DIR) > $(BOT_SP_LOG_DIR)/wilflame_l1_bc1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae2_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/bc2_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/vae3_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(BC2_DIR) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/bc2_wilflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(BC2_DIR) > $(BOT_SP_LOG_DIR)/wilflame_l1_bc2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae1_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE1_DIR) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae1_wilflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(VAE1_DIR) > $(BOT_SP_LOG_DIR)/wilflame_l1_vae1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/vae2_vae3.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/vae3_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE2_DIR) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae2_wilflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(VAE2_DIR) > $(BOT_SP_LOG_DIR)/wilflame_l1_vae2.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(VAE3_DIR) --pol2_cfg $(WILFLAME_L1_CFG) > $(BOT_SP_LOG_DIR)/vae3_wilflame_l1.log 2>&1"
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c "python -u sample_crossplay.py $(PROXY_EVAL_ARGS_BOT_SP) --pol1_cfg $(WILFLAME_L1_CFG) --pol2_cfg $(VAE3_DIR) > $(BOT_SP_LOG_DIR)/wilflame_l1_vae3.log 2>&1"


# Parse bot XP log files and save matrix (JSON + CSV) + heatmap PNG
# Run after proxy-eval-bot-sp-xp has finished.
plot-bot-xp-matrix:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u plot_bot_xp_matrix.py \
		--log-dir $(BOT_SP_LOG_DIR) \
		--out-dir $(BOT_SP_LOG_DIR) \
		> $(BOT_SP_LOG_DIR)/plot.log 2>&1"

# Pipeline proxy eval — configure via proxy_eval/pipeline_eval_config.yaml
# Usage:
#   make proxy-eval-pipeline
#   make proxy-eval-pipeline gpu=0
proxy-eval-pipeline:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"mkdir -p $(GRU_RESULTS_DIR) && python -u run_pipeline_eval.py \
		$(if $(only_bots),--only-bots $(only_bots),) \
		$(if $(ignore_algos),--ignore-algos $(ignore_algos),) \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(no_vmap),--no-vmap,) \
		> $(GRU_RESULTS_DIR)/pipeline_eval.log 2>&1"

PIPELINE_RESULTS_DIR  = /home/$(USER)/src/obl/obl_train/models/pipeline_v2/results2/pipeline_v2
PLOT_PIPELINE_XP_OUT ?= $(PIPELINE_RESULTS_DIR)/pipeline_xp.png

# Plot heatmap of pipeline XP results across algos.
# All results live flat under PIPELINE_RESULTS_DIR; model-filters select the right entries.
# Usage:
#   make plot-pipeline-xp
#   make plot-pipeline-xp out=/path/to/output.png
plot-pipeline-xp:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u plot_pipeline_xp.py \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		--labels \
		  'OBL L4' IPPO \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		  IPPO+RS OBL+BI+AM OBL+BI+RS \
		--model-filters \
		  OBL_OBL_L4 \
		  IPPO_MAXENT_IPPO_MAXENT_L0 \
		  IPPO_MAXENT_PLAY_IPPO_MAXENT_L0         OBL_BI_PLAY_OBL_L4              OBL_BI_L1RS_PLAY_OBL_L4 \
		  IPPO_MAXENT_PLAY_PROMPT_IPPO_MAXENT_L0  OBL_BI_PLAY_PROMPT_OBL_L4      OBL_BI_L1RS_PLAY_PROMPT_OBL_L4 \
		  IPPO_MAXENT_PLAY_GTP_IPPO_MAXENT_L0     OBL_BI_PLAY_GTP_OBL_L4         OBL_BI_L1RS_PLAY_GTP_OBL_L4 \
		  IPPO_MAXENT_PLAY_CHOP_IPPO_MAXENT_L0    OBL_BI_PLAY_CHOP_OBL_L4        OBL_BI_L1RS_PLAY_CHOP_OBL_L4 \
		  IPPO_MAXENT_PLAY_CHOP_GTP_IPPO_MAXENT_L0 OBL_BI_PLAY_CHOP_GTP_OBL_L4  OBL_BI_L1RS_PLAY_CHOP_GTP_OBL_L4 \
		  IPPO_MAXENT_COMBINED_IPPO_MAXENT_L0     OBL_BI_COMBINED_OBL_L4         OBL_BI_L1RS_COMBINED_OBL_L4 \
		  IPPO_MAXENT_COMBINED_PROMPT_IPPO_MAXENT_L0 OBL_BI_COMBINED_PROMPT_OBL_L4 OBL_BI_L1RS_COMBINED_PROMPT_OBL_L4 \
		--r-mix \
		  _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		  0.2 _ _ \
		--groups \
		  PLAY:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+PROMPT:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+GTP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+CHOP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  PLAY+CHOP+GTP:IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  'L1 W/O PROMPT':IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		  'L1 W/ PROMPT':IPPO+RS,OBL+BI+AM,OBL+BI+RS \
		--out $(if $(out),$(out),$(PLOT_PIPELINE_XP_OUT)) \
		> $(PIPELINE_RESULTS_DIR)/plot_pipeline_xp.log 2>&1"

PLOT_PIPELINE_XP_COMBINED_OUT ?= $(PIPELINE_RESULTS_DIR)/pipeline_xp_combined.png

# Focused heatmap: OBL L4 + IPPO baselines vs all combined/ (L1 w/o prompt) variants.
# Usage:
#   make plot-pipeline-xp-combined
#   make plot-pipeline-xp-combined out=/path/to/output.png
plot-pipeline-xp-combined:
	$(DOCKER_RUN_DETACHED_PROXY_EVAL) $(IMAGE) /bin/bash -c \
		"python -u plot_pipeline_xp.py \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		$(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) $(PIPELINE_RESULTS_DIR) \
		--labels \
		  'OBL L4' IPPO \
		  'IPPO+RS' 'OBL+BI+AM (L0)' 'OBL+BI+RS (L1)' \
		  'OBL+BI+RS (ALL L)' 'OBL+BI+AM (ALL L)' 'OBL+BI+AM+RS (ALL L)' \
		--model-filters \
		  OBL_OBL_L4 \
		  IPPO_MAXENT_IPPO_MAXENT_L0 \
		  IPPO_MAXENT_COMBINED_IPPO_MAXENT_L0 \
		  OBL_BI_COMBINED_OBL_L4 \
		  OBL_BI_L1RS_COMBINED_OBL_L4 \
		  OBL_BI_RS_COMBINED_OBL_L4 \
		  OBL_BI_RE_COMBINED_OBL_L4 \
		  OBL_BI_RE_RS_COMBINED_OBL_L4 \
		--r-mix \
		  _ _ \
		  0.2 _ _ _ _ _ \
		--groups \
		  'L1 w/o prompt:IPPO+RS,OBL+BI+AM (L0),OBL+BI+RS (L1),OBL+BI+RS (ALL L),OBL+BI+AM (ALL L),OBL+BI+AM+RS (ALL L)' \
		--font-scale 0.7 \
		--out $(if $(out),$(out),$(PLOT_PIPELINE_XP_COMBINED_OUT)) \
		> $(PIPELINE_RESULTS_DIR)/plot_pipeline_xp_combined.log 2>&1"

workflow-test:
	# without -it flag
	docker run --rm $(GPUS) \
		-v ${PWD}:/home/workdir \
		--shm-size 20G \
		$(IMAGE) \
		/bin/bash -c "pytest ./tests/"

fetch:
	python3 scripts/fetch_checkpoint.py $(src) $(out) $(if $(pipeline),--pipeline,) $(if $(dry),--dry-run,)

# Pipeline training
# Usage:
#   make pipeline cfg=pipeline_configs/obl.yaml
#   make pipeline cfg=pipeline_configs/obl.yaml gpu=0
#   make pipeline cfg=pipeline_configs/obl.yaml dry=1
#   make pipeline-obl gpu=0
#   make pipeline-conv-obl gpu=1
pipeline:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py $(cfg) \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-obl:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py pipeline_configs/obl.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-conv-obl:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py pipeline_configs/conv_obl.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-ippo-maxent:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py pipeline_configs/ippo_maxent.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-obl-rs:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py pipeline_configs/obl_rs.yaml \
		$(if $(gpu),--gpu $(gpu),) \
		$(if $(dry),--dry-run,) \
		--proxy-eval --proxy-eval-rollouts 4096

pipeline-conv-obl-bc:
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u pipeline_train.py pipeline_configs/conv_obl_bc.yaml \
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
