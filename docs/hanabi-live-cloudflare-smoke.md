# Hanabi Live Cloudflare Smoke Path

Use this manual smoke path when validating real remote-human access through
Cloudflare Quick Tunnel. The automated test suite fakes tunnel behavior; this
path exercises the real `cloudflared` sidecar, public URL discovery, HTTP
reachability, and WebSocket reachability.

## Prerequisites

- Run from the repository root after `uv sync`.
- Make Docker available for the Hanabi.live stack and the `cloudflared` sidecar.
- Use a config with at least one human Roster Player whose `location` is
  `remote`.

## Single Game

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_remote_human_local_model_bot.yaml \
  --replay-dir artifacts/hanabi-live/replays
```

Expected result:

- The command prints one `Remote Human URL: https://<random>.trycloudflare.com/...`
  after HTTP and WebSocket reachability checks pass.
- The remote URL contains only a Roster-Player Join Link and does not expose
  research API paths, admin tokens, model paths, or replay paths.
- The Cloudflare Quick Tunnel shuts down after the Single Game ends.

## Pregame Table

```bash
uv run hanabi-live play \
  --config path/to/pregame_table_remote_human.yaml \
  --pregame-games 2 \
  --replay-dir artifacts/hanabi-live/replays
```

Expected result:

- Cloudflare Quick Tunnel starts once before the remote Pregame Table link is
  printed as ready.
- The remote human uses the same Roster-Player Join Link to return from
  completed game inspection to the private Pregame Ready Screen.
- The same link works for the next game even when Seat Order changes.
- The Cloudflare Quick Tunnel public URL remains stable until the Pregame Table
  run ends, then the tunnel shuts down.
