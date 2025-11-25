# Include .env file if it exists
-include .env

# ---------- GPU selection via extra make goal ----------
# Usage:
#   make run 1,2,5   -> exposes GPUs 1,2,5
#   make run         -> exposes all GPUs if nvcc is present, else CPU-only
EXTRA_GOALS := $(filter-out lock build run run-detached test workflow-test clean,$(MAKECMDGOALS))
DEVICES     := $(firstword $(EXTRA_GOALS))

# Detect nvcc to decide default GPU usage when no DEVICES provided
NVCC_PATH   := $(shell command -v nvcc 2>/dev/null)
HAVE_NVCC   := $(if $(NVCC_PATH),1,0)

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

# If an extra goal (like "1,2,5") was provided, make it a no-op target so make won't error
ifneq ($(strip $(DEVICES)),)
.PHONY: $(DEVICES)
$(DEVICES):
	@:
endif

# ---------- Docker flags & common vars ----------
# MYUSER = $(USER)
ID := $(shell id -u)

BASE_FLAGS = -it --rm -v ${PWD}:/home/$(USER)  --shm-size 20G
RUN_FLAGS = $(GPUS) $(BASE_FLAGS)
DET_FLAGS=-d -v ${PWD}:/home/$(USER) --shm-size 20G
DET_RUN_FLAGS=$(GPUS) $(DET_FLAGS)
WANDB_FLAGS = -e WANDB_API_KEY=$(WANDB_API_KEY) -e WANDB_ENTITY=$(WANDB_ENTITY)

DOCKER_IMAGE_NAME = $(USER)_llm-hanabi
IMAGE = $(DOCKER_IMAGE_NAME):latest
DOCKER_RUN = docker run $(RUN_FLAGS) $(WANDB_FLAGS) --env-file .env 
USE_CUDA = $(if $(GPUS),true,false)
WORKDIR = /home/$(USER)/src/obl/obl_train/
DOCKER_RUN_DETACHED = docker run $(DET_RUN_FLAGS) $(WANDB_FLAGS) --env-file .env -w $(WORKDIR)

.PHONY: lock build run test workflow-test clean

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
	$(DOCKER_RUN_DETACHED) $(IMAGE) python -u train.py

test:
	$(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"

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
