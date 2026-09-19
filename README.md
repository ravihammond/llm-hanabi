# llm-hanabi

LLM coordination and constrained reinforcement learning for reproducible
Hanabi research.

Run supported training from the repository root:

```bash
uv run python -m rl.training.train ippo
uv run python -m rl.training.train ippo_maxent
uv run python -m rl.training.train ippo_maxent_hsm_rcpo
```

Production configuration lives in `src/rl/config/`. Pipeline, transfer, and
Live runtime output defaults use `runs/`; training checkpoints follow the
configured `SAVE_PATH` or Hydra output directory. Historical archived runs
and their checkpoint-specific Live examples have been removed.

The active environment helpers live in `src/rl/envs/` and use the pinned
JAXMARL dependency. The unused root simulator and its legacy training launcher
have been removed.

S3 transfer commands live in `scripts/aws_*.sh`; `aws_sync_upload.sh` performs
one-way upload of changed checkpoints. Build the Willflame generation image
with `bash scripts/build_willflame.sh`, using `docker/willflame.Dockerfile`.
The bot implementation remains in `third_party/willflame-bot/`.

## Hanabi.live integration tests

With Docker running (including Compose and Buildx), the repository's npm
dependencies installed, and Playwright's Chromium browser available, run:

```bash
make hanabi-live-integration-test
```

This enables all four optional Docker checks: dependency caching, a browser
game, the unified interface, and the embedded terminal. They run sequentially
in one pytest process. Browser checks use isolated headless sessions and do
not connect to your existing Chrome session. The terminal check captures the
launch URL instead of opening your desktop browser. Ordinary test runs keep
these checks opt-in.

## H-Group

The production H-Group Semantic Model is a bounded forward classifier shared
by training and `uv run hsm-profiler`. It stores current convention state and
advances only from real transitions; it has no replay history, solver, search,
verification machinery, or MCVP mode.

- [Current architecture](docs/reference/h-group-architecture.md)
- [ADR 0025](docs/adr/0025-forward-hsm-replaces-replay-and-solve-runtime.md)
- [Runtime contract](docs/reference/h-group-runtime-contract.md)
- [`hsm-profiler` CLI](docs/reference/hsm-profiler-cli.md)
- [Selected Rollout Timing](docs/reference/hsm-profiler-selected-rollout-timing.md)
- [Preset Game Corpus and Hanabi.live seed parity](docs/reference/hsm-profiler-preset-game-corpus.md)

## Embedded terminal setup

Hanabi.live starts normal interactive login shells with
`HANABI_LIVE_TERMINAL=1`. To avoid repeating Conda and NVM initialization in
these terminals, add conditional guards to your own `~/.zshrc`. The application
does not rewrite your shell configuration.

Before the existing Oh My Zsh loader, disable its automatic updates for embedded
terminals:

```zsh
if [[ ${HANABI_LIVE_TERMINAL:-0} == 1 ]]; then
    zstyle ':omz:update' mode disabled
fi

source "$ZSH/oh-my-zsh.sh"
```

Wrap the complete existing Conda initialization block, placing the guard outside
its generated markers. Separately wrap the existing NVM initialization and NVM
completion commands with the same condition:

```zsh
if [[ ${HANABI_LIVE_TERMINAL:-0} != 1 ]]; then
    # Keep the existing initialization block here.
fi
```

Keep the surrounding configuration and its order unchanged. Oh My Zsh's theme,
colours, aliases, vi editing, syntax highlighting, history, and advanced completion
remain available, including its normal completion cache. Unmarked terminals keep
their existing initialization; embedded terminals retain inherited executable
paths without repeating manager initialization.
