# Hanabi.live CLI Reference

The `hanabi-live` command exposes live play, local replay inspection, and environment diagnosis.

## Play

```sh
uv run hanabi-live play --config path/to/game.yaml
```

`play` resolves configuration and Roster Players, resolves the Seeded Initial Layout, starts the local stack unless disabled, creates the research session, and opens or prints participant links. A Single Game command stays alive after completion so the Restart Controller can use the controller-only New Game menu to replay the current seed or start the next-index game. Single Game participants remain attached to that run instead of returning to the Hanabi.live lobby; Ctrl-C ends the run and cleans up owned resources. See [Hanabi.live configuration](hanabi-live-config.md) and [session lifecycle](../hanabi-live-session-lifecycle.md).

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
