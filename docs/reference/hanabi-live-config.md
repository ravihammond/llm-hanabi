# Hanabi.live Configuration Reference

`hanabi-live play` accepts a YAML configuration and optional CLI overrides. Configuration describes the session and participant runtimes; resolved artifacts contain the normalized roster and generated values used for the run.

## Minimal configuration

```yaml
mode: single_game
game:
  seed: 1300
  identity_display: show_display_names
  chat_enabled: false
players:
  - human: local
  - random
```

`mode` and `players` are required. A roster contains two through six players.

## Session modes

`single_game` starts a persistent, manually advanced run with one active game at a time. `game.game_index` selects its initial game and defaults to `0`. The Restart Controller receives a New Game menu that can replay that exact Seeded Initial Layout or advance to the next Game Index without restarting the command. All joined humans remain subject to the Single-Game Attendance Lock until run shutdown.

`pregame_table` uses a stable roster for a sequence of games. Its game index starts at `0`, advances monotonically, and cannot be set in YAML.

If `game.seed` is omitted, the CLI generates and records one Run Seed. Each game uses `game_seed = seed + game_index`, and the resolved Game Seed and layout are written to artifacts. “Start new game” in a Single Game retains this Run Seed and increments only the Game Index.

## Game fields

| Field | Values | Default |
| --- | --- | --- |
| `game.seed` | Non-negative integer | Generated |
| `game.game_index` | Non-negative integer; Single Game only | `0` |
| `game.identity_display` | `anonymous`, `show_display_names` | `show_display_names` |
| `game.chat_enabled` | Boolean | `false` |

The top-level `anonymous` boolean and `game.anonymous` remain accepted aliases for identity display. Conflicting identity settings are rejected.

## Player forms

Common shorthand forms are:

```yaml
players:
  - human
  - human: remote
  - random
  - model: /path/to/model-folder
  - willflame
  - willflame: ref-sieve
```

Mapping forms add explicit settings or names:

```yaml
players:
  - human:
      location: local
      name: Researcher
  - model:
      path: /path/to/model-folder
      name: RCPO checkpoint
  - willflame:
      convention: h-group
      level: 5
      name: Willflame L5
```

Supported player kinds are `human`, `random`, `model`, and `willflame`. Legacy `roster`, `type: bot`, `model_path`, and `builtin://random` forms are rejected rather than treated as compatibility aliases.

Humans default to `location: local`; `remote` starts the remote-human tunnel. Random bots have no runtime settings. Model bots require a model-folder path.

Human mapping forms may grant a run-scoped HSM Debug Capability:

```yaml
players:
  - human:
      location: local
      hsm_debug: own_perspective
      hsm_physical_truth: false
  - human:
      location: remote
      hsm_debug: switchable
hsm_debug_spectator: true
hsm_debug_spectator_physical_truth: false
hsm:
  HSM_SEMANTIC_PROFILE: level-1
  HSM_ENABLE_MCVP: false
```

`hsm_debug` accepts `none` (the default), `own_perspective`, or `switchable`.
The optional `hsm_debug_spectator` is a dedicated seatless, switchable,
read-only identity. The live diagnostic authority mints opaque bearer links only
for these resolved stable identities; debug access never grants action, restart,
chat-as-player, research-control, or Grounded Repair authority.

Physical Truth is not part of an HSM snapshot and is never implied by
`switchable` access. It uses a separate request and publication path and requires
an explicit per-human `hsm_physical_truth: true` or
`hsm_debug_spectator_physical_truth: true` grant. A Physical Truth grant also
requires that identity to have HSM Debug access.

HSM Debug is supported only in `single_game` mode and for two through five
players. The optional `hsm` mapping selects the immutable semantic profile used
for the whole run. The supported profile is `level-1`; `HSM_ENABLE_MCVP`
chooses its MCVP-enabled variant. Hanabi.live assigns every game and restart a
positive Archive Generation ID, and browser requests are accepted only when
their generation, boundaries, perspective, semantic profile, actor, and
authority-owned legal-action projection all match the active game.

Full-fidelity diagnostic data uses a temporary per-run store by default. An
explicit, separate retention directory may preserve it without changing Saved
Replays:

```yaml
hsm_diagnostics:
  retain: true
  retention_dir: /research/hsm-diagnostics
```

Permanent retention records only requested snapshots, immutable action-time
records, reconstruction inputs, semantic configuration, and provenance. It does
not eagerly compute unopened views or persist solver work state.

Willflame conventions use kebab-case names: `h-group`, `ref-sieve`, and `playful-sieve`. H-Group accepts levels 1 through 11 and 13 and defaults to level 1. The other conventions do not accept a level.

## Display names

Explicit names are shown only when identities are visible. Otherwise the UI uses anonymous seat labels.

When identities are visible and generated names collide, only duplicates receive per-name ordinals. For example, two default random bots become `Random 1` and `Random 2`; distinct Willflame levels do not receive ordinals unless the same generated name appears more than once.

## CLI overrides

Named flags override YAML before validation:

```sh
uv run hanabi-live play --config game.yaml --seed 42 --chat-enabled
```

`--set path=value` reaches nested fields with YAML scalar parsing:

```sh
uv run hanabi-live play --config game.yaml --set game.identity_display=anonymous
```

Numbered `--playerN` flags replace a complete player entry and may extend the roster only contiguously:

```sh
uv run hanabi-live play --config game.yaml --player1 human.remote --player2 model.path=/models/run
```

Replacing the complete entry prevents settings from an old runtime kind surviving a kind change.

## Resolved artifacts

Resolved local artifacts preserve the normalized runtime kind and settings. Payloads sent to Hanabi.live map every non-human player to `type: bot`, while Saved Replays retain runtime metadata needed to audit which policy or convention produced the run.
