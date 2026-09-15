# HSM profiler CLI

Run the installed command from the repository environment with `uv run`.
The profiler shares the production forward HSM with training.

## Modes

With no mode flag, the command runs Selected Rollout Timing over the committed
Preset Game Corpus. `--num-players` selects a topology from 2 through 5, and
`--num-games` selects the batch width; their defaults are 5 and 10.

```sh
uv run hsm-profiler --time-rollout --num-players 3 --num-games 1
```

Boundary Catalogue Inspection advances an exact ordered action prefix and
inspects the resulting decision boundary. Boundary N is after N completed
actions, before the next action. `--turn` must equal the number of
`--preset-actions`; an illegal recorded action fails the request.

```sh
uv run hsm-profiler --inspect-boundary --num-players 5 --seed 0 --turn 2 --preset-actions 28,7
```

The Game Seed is `--seed + --game-index`; both default to zero. The observer is
the acting player, and every reported hand uses that observer's perspective.
Inspection neither chooses the next action nor inspects a post-terminal state.

A worker retains compilation and completed reports for repeated inspections:

```sh
uv run hsm-profiler --serve --socket /tmp/hsm.sock --num-players 5 --seed 0
```

In another terminal, set `HSM_PROFILER_SOCKET=/tmp/hsm.sock` when running ordinary
boundary commands to use that worker. Without the environment variable,
boundary commands run independently. Timing and explicit capture remain
separate workloads. The timing, inspection, worker, and capture mode flags are
mutually exclusive.

## Boundary report JSON

Append `--json-output PATH` to explicitly write the completed report. Normal
inspection does not write JSON automatically. Boundary reports use schema
`hsm-profiler-boundary-v10` with `workload: boundary_inspection`.

`result.snapshot` is the single canonical semantic representation, produced
before terminal formatting. It contains:

- The boundary and acting observer's seat, public board facts, Early Game, and
  Actions Available.
- Each hand's occupied cards in current slot order: Stable Card ID, physical
  identity, literal candidates and clues, Grounded identities, concrete meaning
  sets, ready Play/Prompt/Finesse sets, Known Trash, paired conditions,
  literal-clued status, and possible versus established gotten status.
- Every Canonical Action ID, including illegal actions and NOOP: legality,
  exact Follow/Violation, named rule flags, focus alternatives, and supporting
  semantic checks such as Minimum Value, Chop, known playability, affected focus/side
  Bad Touch cards, and the necessary-save exception.
- Required finesse cards and the prioritized card, retaining current hand slots.

Identity sets use explicit codes such as `["R1", "Y2", "B3"]`. Every supported
meaning is present even when empty, such as `"play": []`. A condition retains
its identities together with the blocking Stable Card ID and current seat/slot;
it does not become unconditional card knowledge.

Gotten describes the classifier's effective status, including literal clues and
convention deductions. `possible` means at least one active actor interpretation
has that status; `established` requires all of them. Bad Touch identifies adverse
evidence in any active actor interpretation. The necessary-save exception records
whether the classifier applied that exception in any such interpretation. These
facts remain visible independently of the action's final Follow/Violation.

Run coordinates, display names, timings, state size, and Capacity Overflow
remain report context outside the semantic snapshot. Rendered text and the
derived `beliefs`, `actions`, `authority_hands`, and `game_state_rows` views are
not duplicated in serialized `result` fields. There is no legacy schema alias.

The terminal keeps its compact presentation, shows legal actions only, and
omits empty meaning lines. Terminal presentation and Hanabi.live note delivery
read the same canonical snapshot; display choices do not change its semantics.

## Explicit game capture

Capture replays one seeded game at batch width one and exports every decision
boundary from 0 through N, inclusive. Require exactly N comma-separated action
IDs; omit `--preset-actions` for boundary zero. An illegal action, NOOP, or a
prefix that ends after game-over fails the request without writing a document.

```sh
uv run hsm-profiler --capture-game --num-players 5 --seed 0 --turn 2 --preset-actions 28,7 --json-output /tmp/reviewed-prefix.json
```

Choose a new output path outside
`tests/obl/obl_train/conventions/h_group/approved/`. Capture refuses an existing
destination and requires HSM to be enabled. It ignores `HSM_PROFILER_SOCKET` and
does not run timing or memory measurements. No normal game, inspection, or
worker automatically creates this game document.

The document contains only `num_players`, `game_seed`, `deck_order`, `seat_order`,
`actions`, and `boundaries`. Each boundary is the same canonical snapshot
described above, viewed by that boundary's acting player. The complete deck and
seat ordering are results of seeded generation; they are never replay inputs.
Timings, state sizes, Capacity Overflow, rendered text, and boundary-report
envelopes are absent.

After reviewing a prefix in Hanabi Live, explicitly ask Codex to save the game
using the copied profiler command. Codex captures it, checks existing approved
trajectories, and extends the longest matching action prefix unless instructed
otherwise. Previously approved values must remain unchanged; a discrepancy is
a regression to resolve. Divergent trajectories receive separate files named
`<seed>-<player-count>-<action-id>-...-<action-id>.json`; boundary zero uses
`<seed>-<player-count>.json`. There is no automatic approval or file management.

## Approved regression verification

Run the dedicated verifier from the repository root:

```sh
uv run python tests/obl/obl_train/conventions/h_group/approved/verify.py
```

It reads `approved/games/*.json`, generates each game afresh from its seed, and
compares complete structured values, including types and missing or extra
fields. Games run sequentially with compiled operations reused for each player
count. Expected decks, seats, and semantic facts cannot influence generation.
The verifier never changes expectations or saves actual JSON.

Concise colored output reports passing games, failures, and mismatch totals.
Each mismatch identifies the game, boundary and observer where applicable,
field path, expected value, and actual value. Add `--verbose` for expanded
diagnostics. A recorded illegal action or replay error stops that game, then
verification continues with the remaining games. Failures produce a nonzero
exit status. Timing and memory checks are outside this suite's scope.

An empty suite succeeds with `0 approved games — no reviewed coverage yet`.
Only personally reviewed games belong in approved storage; see the
[approved-suite instructions](../../tests/obl/obl_train/conventions/h_group/approved/AGENTS.md)
for the protection and saving workflow.
