# Player Config Uses Human Bot Discriminators and Model Paths

Status: Superseded by [ADR-0050](0050-roster-type-selects-player-runtime.md).

This ADR records the old legacy schema. Current `hanabi-live play` configs reject `roster`, `type: bot`, `model_path`, and `builtin://random`; use the `players` runtime schema from ADR-0050 instead.
