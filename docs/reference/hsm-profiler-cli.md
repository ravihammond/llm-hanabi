# HSM profiler CLI

`uv run hsm-profiler` is the installed H-Group profiler process interface. A
bare invocation performs Selected Rollout Timing for one Preset Game Corpus
game with HSM enabled.

```text
uv run hsm-profiler
uv run hsm-profiler --time-rollout --num-games 10
uv run hsm-profiler --num-games 3 --disable-hsm
uv run hsm-profiler --inspect-boundary --preset-actions ''
uv run hsm-profiler --preset-actions ''
```

The final form preserves the legacy empty-preset Boundary Catalogue Inspection
interface. Timing-only and boundary-only options cannot be mixed, duplicate
logical aliases are rejected, and game counts are validated before worker
launch. `uv run hsm-profiler --help` is the executable source for the complete
option list.

Boundary Catalogue Inspection publishes its established rich catalogue schema.
Selected Rollout Timing publishes a separate closed timing success/failure
schema. The command does not expose a generic evaluator result.
