# Include .env file if it exists
-include .env

# ---------- GPU selection via extra make goal ----------
# Usage:
#   make run 1,2,5   -> exposes GPUs 1,2,5
#   make run         -> exposes all GPUs if nvcc is present, else CPU-only
EXTRA_GOALS := $(filter-out lock build run run-detached eval-detached test play-game workflow-test clean,$(MAKECMDGOALS))
DEVICES := $(firstword $(EXTRA_GOALS))
# Everything after the first extra goal is passed to train/eval.
TRAIN_ARGS := $(wordlist 2,$(words $(EXTRA_GOALS)),$(EXTRA_GOALS))
EVAL_ARGS := $(wordlist 2,$(words $(EXTRA_GOALS)),$(EXTRA_GOALS))

# Detect nvcc to decide default GPU usage when no DEVICES provided
NVCC_PATH := $(shell command -v nvcc 2>/dev/null)
HAVE_NVCC := $(if $(NVCC_PATH),1,0)

# Compute the --gpus flag (note the required quoting for multiple IDs)
ifdef DEVICES
GPUS = --gpus '"device=$(DEVICES)"'
else
ifeq ($(HAVE_NVCC),1)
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

WANDB_FLAGS = -e WANDB_API_KEY=$(WANDB_API_KEY) -e WANDB_ENTITY=$(WANDB_ENTITY)
USE_CUDA = $(if $(GPUS),true,false)
WORKDIR = /home/$(USER)/src/obl/obl_train/

BASE_FLAGS = -v ${PWD}:/home/$(USER)  --shm-size 20G
IT_RUN_FLAGS = $(GPUS) -it --rm $(BASE_FLAGS)
DET_RUN_FLAGS=$(GPUS) -d $(BASE_FLAGS)

DOCKER_RUN = docker run $(IT_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env 
DOCKER_RUN_DETACHED = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(WORKDIR)

DOCKER_IMAGE_NAME = $(USER)_llm-hanabi
IMAGE = $(DOCKER_IMAGE_NAME):latest

.PHONY: lock build run run-detached eval-detached test play-game workflow-test clean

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

test:
	$(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"

MANUAL_GAME_ARGS := --player0 obl --player1 obl --weight0 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors --weight1 ./pretrained/obl-r2d2-flax/icml_OBL5/OFF_BELIEF1_SHUFFLE_COLOR0_LOAD1_BZA0_BELIEF_a.safetensors
play-game:
	$(DOCKER_RUN_DETACHED) $(IMAGE) /bin/bash -c "python -u manual_game.py $(MANUAL_GAME_ARGS) > debug.log 2>&1"

workflow-test:
	# without -it flag
	docker run --rm $(GPUS) \
		-v ${PWD}:/home/workdir \
		--shm-size 20G \
		$(IMAGE) \
		/bin/bash -c "pytest ./tests/"

clean:
	-docker rmi $(IMAGE)
	-docker image prune -f
	-docker builder prune -af
