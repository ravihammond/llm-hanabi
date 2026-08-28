# llm-hanabi

LLM coordination and constrained reinforcement learning for reproducible
Hanabi research.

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
