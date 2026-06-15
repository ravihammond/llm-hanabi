# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working in this environment

- Do not run project commands (make, python, docker, npm, tests, etc.) locally — nothing is installed here. The user runs commands themselves on the remote machine. Verify changes by reading files; do not invoke them.

## Repository shape

Three independent Python packages live under `src/`, all installed by the same Poetry project:

- `llm_hanabi/` — LLM-driven Hanabi agents and the game runner that wires them to environments (`environment/`, `agent/`, `ah2ac2_client/`, `game_runner/`, `learning/`, `persistence/`). Entry points are mostly under `src/obl/obl_train/` (`agent.py`, `manual_game.py`, etc.).
- `rejax/` — JAX/Flax RL algorithms (`algos/{ppo,ippo,dqn,iqn,sac,td3,pqn}.py`) exposed through `rejax.get_algo(name)`. Used by the top-level `train.py`, which vmaps `algo_cls.train` over `--num-seeds` keys.
- `obl/obl_train/` — the heart of the project. Pipeline training, evaluation, conventions, and proxy-eval all live here. This is where the working-directory `WORKDIR` points inside Docker (`/home/$USER/src/obl/obl_train/`).

External pieces:

- `hanabi-bot/` — vendored Node.js wilflame bot (Hanabi.JS heuristic bot). Built/run via its own Dockerfile and exposed over WebSockets.
- `ah2ac2/` — a separate sub-project (its own pyproject/Dockerfile) for the AH2AC2 evaluation client.

## Architecture, big picture

- **Pipeline training** (`obl/obl_train/pipeline_train.py`, driven by YAML in `obl/obl_train/pipeline_configs/`): trains a multi-level curriculum (e.g. BM → OBL across levels, optionally with conventions like `play`, `gtp`, `chop`, `2save`, …). Each level produces a checkpoint consumed by the next. Configs declare `num_levels`, per-stage `experiment` names, and `level_overrides` for selective hparam tweaks. Outputs land under `models/pipeline_v2/<run_name>/...`.
- **Conventions** (`obl/obl_train/conventions/`): pluggable hand-coded Hanabi conventions used both during training (as reward shaping / belief signals) and verification.
- **Proxy evaluation** (`obl/obl_train/proxy_eval/`): batched cross-play harness. `sample_crossplay.py` runs a pair of policies (each described by a YAML in `eval_configs/`) for `--num_rollouts` games. `run_pipeline_eval.py` orchestrates whole sweeps; the various `plot_*` scripts turn log files into XP heatmaps.
- **Wilflame integration** (`obl/obl_train/wilflame/` + `hanabi-bot/`): two-phase data pipeline. `wilflame-generate` runs the JS bot in parallel to produce JSON replays; `wilflame-convert` converts them into `safetensors` shards consumed by behaviour-cloning training. For *evaluation* against the JS bot, `eval_vs_wilflame*.py` scripts connect to one-or-more bot server containers over WebSockets — see the per-port server start/stop targets in the Makefile.
- **Top-level `train.py`** is a thin rejax driver: loads `configs/<env>/<env>.yaml`, instantiates `algo_cls.create(**cfg)`, wraps `eval_callback` to log to W&B, then `jax.vmap`s `train` across seeds. It is *not* the entry point for the OBL pipeline.

## Make / Docker workflow

Everything runs in Docker. The Makefile's "extra goal" trick is the most important convention to know:

```
make run                 # interactive shell, all GPUs if available
make run 0,1,2           # interactive shell, expose GPUs 0,1,2
make pipeline-obl gpu=0  # detached container running pipeline_train.py
```

Anything *after* the target name that isn't itself a real target is parsed as: first word → GPU IDs for `--gpus '"device=…"'`, remaining words → extra args appended to the training/eval command. Every real target must be listed in the `EXTRA_GOALS := $(filter-out …)` line near the top of the Makefile — **add new targets to that filter or they will be silently treated as GPU IDs.**

Common commands:

- `make lock` / `make build` — generate `poetry.lock` via the Docker buildx target, then build the main image.
- `make run` (interactive) / `make run-detached` (background `train.py`).
- `make pipeline cfg=pipeline_configs/<x>.yaml gpu=N [dry=1]` — run a pipeline. `make pipeline-{obl,conv-obl,ippo-maxent,obl-rs,conv-obl-bc}` are pinned shortcuts.
- `make ippo-hdr-detached`, `make bc-detached`, `make bc-ah2ac2-detached` — standalone training scripts inside the same image.
- `make test` / `make workflow-test` — pytest in the container.
- `make fetch src=... out=... [pipeline=1] [dry=1]` — pull checkpoints via `scripts/fetch_checkpoint.py`.

Wilflame eval flow (most Makefile targets are pairs):

1. `make wilflame-pipeline-servers-start` (or `-seeds-`, `-rs015-`, `-kl-sweep-`, `-100k-sweep-`, `-1M-sweep-`) — boots N node:22-slim bot servers on disjoint ports.
2. `make eval-vs-wilflame-…` — runs the matching eval script in a detached `--network host` container that talks to each port.
3. `make wilflame-…-servers-stop` — tear them down once the eval is done.

`.env` is included by the Makefile (`-include .env`) and passed into Docker via `--env-file .env`; put `WANDB_ENTITY`, `WANDB_PROJECT`, and AWS creds there rather than exporting in the shell.

## A few details that bite

- The container runs as `$USER` with `WORKDIR=/home/$USER/src/obl/obl_train/` — paths in Makefile variables (`WILFLAME_OUTPUT`, `PROXY_EVAL_DIR`, etc.) are container-side paths under that root.
- `PIPELINE_MODELS_DIR := ./src/obl/obl_train/pipeline_models_final` and `models/pipeline_v2/...` are the two main checkpoint roots; `make aws-sync [run=…]` mirrors the former to S3 (`s3://hanabi-pipeline-models` by default).
- The bot-server pattern uses host networking and many disjoint ports specifically so all model×seed evals can run fully in parallel — don't reuse a port range across two sweeps.
- `proxy_eval/eval_configs/*.yaml` describe a *policy* (algo type, checkpoint path, RNN params); `proxy_eval/conv.yaml` describes the conventions a run is measured against. `sample_crossplay.py` takes one of each plus `--pol1_cfg` and `--pol2_cfg`.
