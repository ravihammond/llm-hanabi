# hanabi-live research workflow

`hanabi-live` launches local Hanabi.live research sessions from this repository.
It exists so a researcher can inspect a JAXMARL-resolved Hanabi game in the
Hanabi.live UI while keeping the same seeded layout contract used by training and
evaluation.

Hanabi.live is authoritative during live play. JAXMARL is authoritative for
resolving the Seeded Initial Layout before play starts. The CLI resolves the
layout, starts the local Docker stack, creates the research session through the
localhost control surface, starts bot subprocesses outside Docker, prints player
join URLs, and writes replay artifacts.

## Domain Terms

- Game Seed: the public seed used for one concrete game. For play configs, the
  CLI computes it as `game.seed + game.game_index`.
- Seeded Initial Layout: the resolved initial game data for a Game Seed.
- Deck Order: the ordered JAXMARL card identities in deal and draw order.
- Seat Order: a seat-indexed list where each physical seat points to the Roster
  Player assigned to that seat for this game.
- Roster Player: a stable participant slot from the config. It can be a human or
  a bot, and it keeps the same identity even when Seat Order changes.
- Seat ID: the physical game seat, such as `seat_0`.
- Roster-Player Join Link: the bearer link for exactly one Roster Player in the
  current session. It supports reconnecting without changing assignment.
- Saved Replay: a completed-game JSON artifact that stores the resolved layout
  and action summary for later local inspection.

## Modes

`single_game` runs one Seed-Resolved Game. It accepts `game.seed` and optional
`game.game_index`; if the seed is omitted, the CLI generates one, prints it, and
stores it in artifacts. After completion, players remain on completed-game
inspection and bot subprocesses shut down.

`pregame_table` runs a private repeated-game session for a fixed roster. It
accepts an initial `game.seed` but not a configured `game.game_index`. Game index
starts at zero, increments after each completed game, and is displayed as
read-only status. Each game resolves a fresh Seat Order from its Game Seed, and
bot subprocesses stay alive across games.

## Doctor

Run doctor before play from the repository root:

```bash
uv run hanabi-live doctor
```

Doctor resolves a Seeded Initial Layout first and fails fast if that check does
not pass, so missing Seat Order support is caught before starting a session. It
then reports the active JAXMARL source and checks that the vanilla Hanabi.live
browser stack is reachable. With the Docker stack already running, healthy output
includes `hanabi-live-stack: reachable (http://127.0.0.1:1212)`.

## Vanilla Hanabi.live Stack

The forked Hanabi.live server/UI is vendored as a pinned git submodule at
`third_party/hanabi-live`. Initialize it from a fresh checkout:

```bash
git submodule update --init third_party/hanabi-live
```

Start the local vanilla stack:

```bash
make hanabi-live-compose-up
```

That target runs Compose with
`--env-file configs/hanabi_live/hanabi-live.local.env`, so port interpolation,
container environment, and the mounted Hanabi.live `.env` all use the shared
local stack env file. The equivalent raw command is:

```bash
docker compose --env-file configs/hanabi_live/hanabi-live.local.env -f docker-compose.hanabi-live.yml up -d --build
```

The compose stack builds the server/UI and Postgres images from the vendored
submodule, starts Postgres with the Hanabi.live schema, exposes the fork-owned
localhost research control API, and serves the browser UI at:

```text
http://127.0.0.1:1212
```

After startup, verify the stack through doctor:

```bash
uv run hanabi-live doctor
```

Recorded manual playable check:

1. Open `http://127.0.0.1:1212` in a browser.
2. Create or log in with two local test users in separate browser profiles.
3. From the first user, create a normal two-player Hanabi table.
4. Join the table from the second user.
5. Start the game and confirm both browser sessions can take normal vanilla
   Hanabi.live game actions.

Clean teardown:

```bash
make hanabi-live-compose-down
```

The equivalent raw command is:

```bash
docker compose --env-file configs/hanabi_live/hanabi-live.local.env -f docker-compose.hanabi-live.yml down --remove-orphans -v
```

## Example Configs

Local Single Game with a built-in random bot:

```yaml
mode: single_game
game:
  seed: 0
  game_index: 0
players:
  - human
  - random
```

This is stored at `configs/hanabi_live/single_game_local_random_bot.yaml`.

Pregame Table:

```yaml
mode: pregame_table
game:
  seed: 900
players:
  - human
  - random
```

This is stored at `configs/hanabi_live/pregame_table_local_random_bot.yaml`.

Remote-human Single Game:

```yaml
mode: single_game
game:
  seed: 1200
  game_index: 0
players:
  - human
  - human: remote
  - random
```

This is stored at `configs/hanabi_live/single_game_remote_human.yaml`.

Remote human vs local RCPO model bot, generated seed:

```yaml
mode: single_game
players:
  - human: remote
  - model:
      path: src/obl/obl_train/outputs/2026-06-16/06-16-12
```

This is stored at `configs/hanabi_live/single_game_remote_human_local_model_bot.yaml`.

Remote human vs local RCPO model bot, fixed seed:

```yaml
mode: single_game
game:
  seed: 1300
players:
  - human: remote
  - model:
      path: src/obl/obl_train/outputs/2026-06-16/06-16-12
```

This is stored at `configs/hanabi_live/single_game_remote_human_local_model_bot_seeded.yaml`.

Trained model path bot:

```yaml
mode: single_game
game:
  seed: 1300
  game_index: 0
players:
  - human
  - model: /absolute/path/to/model-folder
```

This is stored at `configs/hanabi_live/single_game_trained_model.yaml`.

Local human vs local RCPO model bot, generated seed:

```yaml
mode: single_game
game:
  game_index: 0
players:
  - human
  - model: src/obl/obl_train/outputs/2026-06-16/06-16-12
```

This is stored at `configs/hanabi_live/single_game_local_human_local_model_bot.yaml`.

Local human vs local RCPO model bot, fixed seed:

```yaml
mode: single_game
game:
  seed: 1300
  game_index: 0
players:
  - human
  - model: src/obl/obl_train/outputs/2026-06-16/06-16-12
```

This is stored at `configs/hanabi_live/single_game_local_human_local_model_bot_seeded.yaml`.

## Player CLI Overrides

Use numbered `--playerN` flags to replace one complete player entry without
editing the YAML file:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_local_random_bot.yaml \
  --player2 random
```

The override can also extend a player list contiguously:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_local_random_bot.yaml \
  --player3 model.path=/models/override
```

`model=/models/override` is accepted as a shorthand alias for
`model.path=/models/override`:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_local_random_bot.yaml \
  --player3 model=/models/override
```

Human and Willflame shorthands are supported as complete replacements:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_remote_human.yaml \
  --player2 human.remote \
  --player3 willflame.ref-sieve
```

## Willflame Live Play

Willflame live play uses the vendored native Willflame Hanabi.live client instead
of the headless evaluation oracle adapter. After `hanabi-live play` creates the
research Single Game or Pregame Table, the Python CLI mints one Research Bot
Join Session for each Willflame Roster Player and passes only the server URL,
join credential, convention, and optional H-Group level to the Willflame runtime.
The Willflame client never receives the research control admin token.

With the default `--runner native`, each Willflame Roster Player runs as one
host-side Node subprocess from this checkout. This keeps the default no-compose
path usable in local agent/test environments while still exercising the native
Willflame websocket client.

With `--runner compose`, the CLI starts the base Hanabi.live server/database
stack first, creates the research session, mints the Research Bot Join Sessions,
then writes a generated Compose override and starts one Willflame service per
Willflame Roster Player. The checked-in compose file contains only the shared
runtime template; the per-player services are generated for the current session
so logs and startup failures remain player-specific.

## Smoke Tests

First vertical slice command:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_local_random_bot.yaml
```

Expected result:

- The CLI prints the resolved Game Seed.
- The local Docker stack starts from `docker-compose.hanabi-live.yml`.
- The local human gets a Roster-Player Join Link.
- The built-in random bot runs through the same subprocess protocol used by
  trained model paths.
- A Saved Replay is written under `artifacts/hanabi-live/replays`.

Pregame Table smoke:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/pregame_table_local_random_bot.yaml \
  --pregame-games 2
```

Expected result: the command prints the current game index, completes two local
smoke games, writes one Saved Replay per game, and writes a minimal Pregame Table
manifest.

Remote-human Cloudflare Quick Tunnel smoke:

```bash
uv run hanabi-live play \
  --config configs/hanabi_live/single_game_remote_human_local_model_bot.yaml \
  --replay-dir artifacts/hanabi-live/replays
```

The CLI starts the containerized Cloudflare Quick Tunnel sidecar only when at
least one human Roster Player has `location: remote`. It prints
`Remote Human URL: https://<random>.trycloudflare.com/...` only after HTTP and WebSocket
reachability checks pass. Remote users must receive only Roster-Player Join Links.
Do not send control-surface URLs, admin tokens, database ports, Docker
access, host model paths, or local Saved Replay paths to remote users.

Trained model path smoke:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_trained_model.yaml
```

Replace `/absolute/path/to/model-folder` with a local model folder before
running. The bot still runs outside the Hanabi.live containers through
subprocess JSON.

Local RCPO model smoke, generated seed:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_local_human_local_model_bot.yaml
```

Local RCPO model smoke, fixed seed:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_local_human_local_model_bot_seeded.yaml
```

Remote RCPO model smoke, generated seed:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_remote_human_local_model_bot.yaml
```

Remote RCPO model smoke, fixed seed:

```bash
uv run hanabi-live play --config configs/hanabi_live/single_game_remote_human_local_model_bot_seeded.yaml
```

The local and remote RCPO model configs point at
`src/obl/obl_train/outputs/2026-06-16/06-16-12`,
default to that folder's `seed_0` checkpoint when multiple checkpoints exist,
and read architecture plus conventions from its saved config.

Replay open smoke:

```bash
uv run hanabi-live replay open artifacts/hanabi-live/replays/single_game_0.json
```

Use the actual Saved Replay path printed by `play`. `replay open` imports the
stored Deck Order and Seat Order from the Saved Replay; it does not recompute the
layout from the seed.

## Troubleshooting

- Docker: run `make hanabi-live-compose-up` only as a stack check. For normal
  research runs, let `hanabi-live play` start the stack. If startup fails,
  confirm Docker is running and the compose file exists.
- ports: the default control port is `8081`. If it is occupied by an unrelated
  process, stop that process or pass `--control-port <port>`.
- missing Seat Order support: run `uv run hanabi-live doctor`. If doctor fails
  the seeded-layout check, align the active JAXMARL source with the repo
  dependency configuration before starting play.
- Cloudflare Quick Tunnel: confirm Docker can start the `cloudflared` sidecar
  from `docker-compose.hanabi-live.yml`. Links are withheld until both HTTP and
  WebSocket checks pass.
- bot startup: verify every model Roster Player has a valid `model.path`. Use
  `random` to isolate session wiring from trained model loading.
- invalid actions: bot invalid actions fail loudly by default. Inspect the
  failure artifact next to the replay path for request, response, and partial
  action context.
- replay import/open failures: confirm the Saved Replay is JSON and includes
  `seed`, `game_index`, `game_seed`, `seeded_initial_layout`, `players_by_seat`,
  `actions`, and `final_score`.
