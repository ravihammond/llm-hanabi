# Hanabi Live Ngrok Smoke Path

Use this manual smoke path when validating real remote-human access through ngrok.
The automated test suite fakes tunnel behavior; this path exercises the real ngrok
binary, public URL discovery, HTTP reachability, and WebSocket reachability.

## Prerequisites

- Run from the repository root after `uv sync`.
- Install and authenticate the `ngrok` CLI.
- Make Docker available for the Hanabi.live stack.
- Use a config with at least one human Roster Player whose `location` is `remote`.

## Single Game

```bash
uv run hanabi-live play \
  --config path/to/single_game_remote_human.yaml \
  --replay-dir artifacts/hanabi-live/replays
```

Expected result:

- The command prints one `remote join ... ready:` URL after HTTP and WebSocket
  reachability checks pass.
- The remote URL contains only `/join/<token>` and does not expose research API
  paths, admin tokens, model paths, or replay paths.
- The ngrok tunnel shuts down after the single game ends.

## Pregame Table

```bash
uv run hanabi-live play \
  --config path/to/pregame_table_remote_human.yaml \
  --pregame-games 2 \
  --replay-dir artifacts/hanabi-live/replays
```

Expected result:

- Ngrok starts once before the remote Pregame Table link is printed as ready.
- The remote human uses the same Roster-Player Join Link to return from completed
  game inspection to the private Pregame Ready Screen.
- The same link works for the next game even when Seat Order changes.
- The ngrok public URL remains stable until the Pregame Table run ends, then the
  tunnel shuts down.
