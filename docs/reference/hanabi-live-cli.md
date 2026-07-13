# Hanabi.live CLI Reference

The `hanabi-live` command exposes intentional image building, live play, lifecycle profiling, local replay inspection, and environment diagnosis.

## Build

```sh
uv run hanabi-live build
```

`build` intentionally builds or refreshes the repository-owned Hanabi.live database and server images. Normal play does not force this operation: stack startup uses ordinary `docker compose up -d`, which reuses existing images and builds a build-only service only when its image is absent. When the required images are already cached, starting a local game does not require a build.

## Play

```sh
uv run hanabi-live play --config path/to/game.yaml
```

`play` resolves configuration and Roster Players, resolves the Seeded Initial Layout, starts the local stack with ordinary Compose image reuse unless disabled, creates the research session, and opens or prints participant links. A Single Game command stays alive after completion so the Restart Controller can use the controller-only New Game menu to replay the current seed or start the next-index game. Single Game participants remain attached to that run instead of returning to the Hanabi.live lobby; Ctrl-C ends the run and cleans up owned resources. See [Hanabi.live configuration](hanabi-live-config.md) and [session lifecycle](../hanabi-live-session-lifecycle.md).

## Profile

```sh
uv run hanabi-live profile --config path/to/game.yaml
```

`profile` accepts a normal Single Game configuration. It first removes the existing Compose stack and session volumes outside the measured region, then runs the real startup path with browser opening and progress output disabled. Startup stops only after repository bot subprocesses are ready and have acknowledged `start_game`; the command immediately runs the ordinary owned-resource teardown path and prints one lifecycle timing report.

The report gives every semantic phase a wall-clock start offset and duration, so concurrent shutdown work remains visible without summing overlapping spans. It identifies the operational-ready boundary, startup, teardown, total time, and the slowest startup phase. A failed run prints the same single report with the failed phase and error, then exits nonzero.

Willflame client joining is not currently observable through the research control plane. Configurations containing a Willflame Bot therefore report `willflame.compose_started` and show operational readiness as `NOT OBSERVABLE`; Compose startup is not presented as proof that the bot joined.

After dependencies and images are already prepared, uv synchronization can be removed from repeated measurements:

```sh
uv sync
uv run hanabi-live build
uv run --no-sync hanabi-live profile --config path/to/game.yaml
```

## Replay

```sh
uv run hanabi-live replay open path/to/replay.json
```

Replay inspection validates the Saved Replay, starts the local stack when needed, imports the stored layout, and opens the local replay URL. It does not recompute the layout from the Game Seed.

## Doctor

```sh
uv run hanabi-live doctor
```

`doctor` runs checks in invariant-first order:

1. Resolve and validate a two-player Seeded Initial Layout for seed `0`. Failure stops the remaining checks.
2. Report the active JAXMARL source classification and filesystem path.
3. Check whether the Hanabi.live UI is reachable at `HANABI_LIVE_PORT`, defaulting to port `1212`.

The command reports each check as it runs and returns a failing exit status when layout resolution or stack reachability fails.
