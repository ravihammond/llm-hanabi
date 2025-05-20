# Include .env file if it exists
-include .env

NVCC_RESULT := $(shell which nvcc 2> NULL; rm NULL)
NVCC_TEST   := $(notdir $(NVCC_RESULT))
ifeq ($(NVCC_TEST),nvcc)
GPUS = --gpus all
else
GPUS =
endif

# Set flags for docker run / build
MYUSER = myuser
BASE_FLAGS = -it --rm -v ${PWD}:/home/$(MYUSER) --shm-size 20G
RUN_FLAGS = $(GPUS) $(BASE_FLAGS)
DOCKER_IMAGE_NAME = llm-hanabi
IMAGE = $(DOCKER_IMAGE_NAME):latest
DOCKER_RUN = docker run $(RUN_FLAGS) -e WANDB_API_KEY=$(WANDB_API_KEY) -e WANDB_ENTITY=$(WANDB_ENTITY)
USE_CUDA = $(if $(GPUS),true,false)
ID = $(shell id -u)

.PHONY: lock build run test workflow-test clean

lock:
	DOCKER_BUILDKIT=1 docker buildx build \
	  --target export-lock \
	  --output type=local,dest=. \
	  --build-arg UID=$(ID) \
	  --build-arg MYUSER=$(MYUSER) \
	  --progress=plain \
		.

build: lock
	DOCKER_BUILDKIT=1 docker buildx build \
	  --build-arg USE_CUDA=$(USE_CUDA) \
	  --build-arg MYUSER=$(MYUSER) \
	  --build-arg UID=$(ID) \
	  --tag $(IMAGE) \
	  --progress=plain \
		.

run:
	$(DOCKER_RUN) $(IMAGE) /bin/bash

test:
	$(DOCKER_RUN) $(IMAGE) /bin/bash -c "pytest ./tests/"

workflow-test:
	# without -it flag
	docker run --rm \
	  -v ${PWD}:/home/workdir \
	  --shm-size 20G \
	  $(IMAGE) \
	  /bin/bash -c "pytest ./tests/"

clean:
	-docker rmi $(IMAGE)
	-docker image prune -f
	-docker builder prune -af

