# Artifacts Preserve Player Runtime Metadata

Resolved local artifacts and Saved Replay metadata preserve both the Hanabi.live-facing player type and the repo-owned runtime metadata. The control API may receive all non-human players as `type: bot`, but artifacts should keep a runtime block such as `random`, `model.path`, or `willflame.convention` and `willflame.level` so completed runs remain auditable without pushing runtime-specific details into the Hanabi.live fork.
