# `hsm-profiler` CLI/configuration union research for Wayfinder ticket 244

## Scope and method

This note records repository facts relevant to
[`Define hsm-profiler as a discriminated CLI/configuration union`](https://github.com/ravihammond/llm-hanabi/issues/244).
It separates existing contracts from product choices that the repository cannot
settle. Evidence is limited to first-party sources: the current worktree,
repository documentation and ADRs, tests, package metadata, and the ticket
itself.

Two read-only inspections were performed independently: one covered production
CLI/configuration code, and one covered tests plus the current Git diff. No
tests or profiler executions were run. No production or test file was edited.

## Already-fixed ticket constraints

The ticket itself fixes these constraints; they are not open questions for this
research:

- The corpus has `Run Seed = 0`.
- A public Game Seed is `Run Seed + Game Index`, using direct JAXMARL reset; no
  PRNG-split selection is introduced.
- Corpus Game Seeds are `0..9`.
- A run selects a starting Game Index and one through ten consecutive games,
  without crossing the corpus boundary.
- If Run Seed remains a CLI input, its only valid value is `0`.
- Static HSM on/off selection belongs only to Selected Rollout Timing.

The repository's existing seed utility already derives Game Seed by adding Run
Seed and Game Index, and checks the resulting unsigned-32-bit range
([`game_seed.py`](../../src/llm_hanabi/game_seed.py#L24-L33),
[`game_seed.py`](../../src/llm_hanabi/game_seed.py#L81-L92),
[`game_seed_contract.py`](../../src/llm_hanabi/game_seed_contract.py#L7-L10)).
Ticket 244 narrows that general repository contract to the immutable `0..9`
corpus.

## Existing public process and packaging seam

- The wheel installs exactly one profiler console script:
  `hsm-profiler = obl.obl_train.conventions.h_group.profiler.command:main`
  ([`pyproject.toml`](../../pyproject.toml#L53-L62)).
- The supported caller interface is `uv run hsm-profiler` plus its versioned
  structured output, not an in-process profiler API
  ([`h-group-runtime-contract.md`](h-group-runtime-contract.md#L136-L140)).
- `command.main` owns composition: parse configuration, supervise the isolated
  worker, construct/render output, optionally write JSON, present the outcome,
  and return process status 0 or 1
  ([`command.py`](../../src/obl/obl_train/conventions/h_group/profiler/command.py#L18-L52)).
- The profiler package is explicitly private behind that installed command
  ([`profiler/__init__.py`](../../src/obl/obl_train/conventions/h_group/profiler/__init__.py#L1)).
  The H-Group package root exports only the selected-action training types
  `FollowViolation` and `HGroupRuntime`
  ([`h_group/__init__.py`](../../src/obl/obl_train/conventions/h_group/__init__.py#L1-L10)).
- The accepted architecture likewise says the command and structured output are
  public while config/report/worker/transport types remain private
  ([ADR 0024](../adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md)).

Therefore a discriminated configuration union can remain a private command
implementation detail. It does not require a second console script or a new
public Python API.

## Current invocation and parser behavior

The current parser exposes this canonical shape:

```text
hsm-profiler
  [--seed NUMBER]
  [--game-index NUMBER]
  [--turn NUMBER]
  --preset-actions ACTIONS
  [--num-players {2,3,4,5}]
  [--show-search-choices]
  [--json-output PATH]
  [--timeout-seconds SECONDS]
  [--heartbeat-interval-seconds SECONDS]
  [--sample-interval-seconds SECONDS]
  [--termination-grace-seconds SECONDS]
```

The parser description and argument declarations are in
[`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L117-L225).
Defaults are Run Seed 0, Game Index 0, Replay Boundary 0, and two players;
`--preset-actions` is still required, with the empty string representing no
actions ([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L104-L180)).

Consequently, the smallest current invocation is:

```text
uv run hsm-profiler --preset-actions ''
```

Its fully explicit equivalent is:

```text
uv run hsm-profiler \
  --seed 0 \
  --game-index 0 \
  --turn 0 \
  --preset-actions '' \
  --num-players 2
```

The parser also retains exact-token aliases before calling `argparse`
([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L122-L131)):

| Retained spelling | Canonical parser spelling |
| --- | --- |
| `--run-seed` | `--seed` |
| `--replay-boundary` | `--turn` |
| `--preset-action-ids` | `--preset-actions` |

Only separate exact option-name tokens are rewritten. The current rewrite does
not recognize `--run-seed=0`, `--replay-boundary=0`, or
`--preset-action-ids=...` as alias tokens. Canonical `--option=value` forms are
left to `argparse`.

The current configuration is one frozen `ProfileConfig` containing semantic
coordinates, display/output choices, and four operational supervision limits
([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L20-L34)).
There is no existing mode discriminator and no existing Selected Rollout Timing
configuration type. Production source has only one caller of
`parse_profile_args`: `command.main`.

## Current normalization and validation

### Preset history and Replay Boundary

`--preset-actions` parses a comma-separated integer tuple; the empty string
becomes an empty tuple
([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L104-L114)).
The parser takes only the first `--turn` actions before constructing the
configuration
([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L226-L240)).
The normalized config then requires exactly one retained action per Replay
Boundary ([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L45-L50)).

This produces an intentional asymmetry:

- too few source actions for the requested turn fail validation;
- surplus source actions are ignored after the first requested turn; and
- the normalized config always satisfies
  `len(preset_action_ids) == replay_boundary`.

The current help text documents both prefix selection and the empty first-turn
value ([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L163-L171)).

### Other current validation

`ProfileConfig` currently requires:

- nonnegative Run Seed, Game Index, and Replay Boundary;
- a supplied preset tuple with length equal to the Replay Boundary;
- two through five players;
- every preset action to be a non-NOOP action ID valid for that topology;
- a Replay Boundary no greater than the topology maximum;
- HSM detail either absent or `decisions`; and
- finite, strictly positive timeout/heartbeat/sampling/termination limits.

These checks live in
[`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L36-L83).
Topology limits are:

| Players | Valid preset IDs | Greatest Replay Boundary |
| ---: | ---: | ---: |
| 2 | `0..19` | 89 |
| 3 | `0..29` | 80 |
| 4 | `0..37` | 79 |
| 5 | `0..47` | 72 |

The action widths and Replay Boundary maxima are owned by
[`capacities.py`](../../src/obl/obl_train/conventions/h_group/solver/capacities.py#L37-L53)
and selected by topology in
[`capacities.py`](../../src/obl/obl_train/conventions/h_group/solver/capacities.py#L199-L222).
The config deliberately excludes the final NOOP slot
([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L52-L65)).

`--show-search-choices` is a Boolean flag mapped to the private detail value
`decisions` ([`configuration.py`](../../src/obl/obl_train/conventions/h_group/profiler/configuration.py#L181-L188));
inspection consumes it as `include_decisions`
([`execution.py`](../../src/obl/obl_train/conventions/h_group/profiler/execution.py#L40-L49)).

## User-owned worktree promises that must be preserved

At research time, read-only `git status`/`git diff` inspection showed:

- unstaged modifications to
  `src/obl/obl_train/conventions/h_group/profiler/configuration.py` (`3+ / 3-`)
  and
  `tests/obl/obl_train/conventions/h_group/test_profiler_command.py` (`22+ / 1-`);
- no staged changes; and
- unrelated user-owned changes to `CONTEXT.md` plus the untracked research note
  `docs/reference/hsm-compiled-callback-timing-research.md`.

All were preserved. This research note is the only file created by this task.

The material profiler change adds a parser-level contract:
`--preset-actions 28,6,9,4 --turn 2 --num-players 5` normalizes successfully to
Replay Boundary 2 with action IDs `(28, 6)`
([`test_profiler_command.py`](../../tests/obl/obl_train/conventions/h_group/test_profiler_command.py#L289-L304)).
This means a complete or longer reusable history may be supplied while
inspecting an earlier prefix. A CLI/configuration redesign must not restore an
exact *source-history* length check before truncation.

Existing tests provide additional compatibility evidence:

- Installed workflow scenarios use the public `--turn` spelling repeatedly
  (for example,
  [`test_workflow_scenarios.py`](../../tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py#L1359-L1364)
  and
  [`test_workflow_scenarios.py`](../../tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py#L1802-L1807)).
- Installed-command tests also use `--replay-boundary`: one resource regression
  inspects boundary 1
  ([`test_profile_resource_regression.py`](../../tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py#L697-L712)),
  and one physical-CSP oracle case inspects boundary 0
  ([`test_physical_csp_oracle.py`](../../tests/obl/obl_train/conventions/h_group/test_physical_csp_oracle.py#L385-L409)).
- Durable semantic anchors require normalized Replay Boundary to equal retained
  preset-action count
  ([`test_h_group_semantic_anchor_contract.py`](../../tests/test_h_group_semantic_anchor_contract.py#L40-L46)).
- Help tests require public coordinate/output/safety vocabulary while excluding
  worker, tensor, collector, protocol, checkpoint, and selected-action internals
  ([`test_profiler_command.py`](../../tests/obl/obl_train/conventions/h_group/test_profiler_command.py#L258-L286)).
- A routing test independently requires `hsm-profiler --help` to remain callable
  and expose `--json-output`
  ([`test_configuration_routes.py`](../../tests/obl/obl_train/conventions/test_configuration_routes.py#L42-L53)).

No existing test passes `--turn` and `--replay-boundary` together. The tests do
not settle duplicate/alias conflict handling, precedence, turn-beyond-history,
whether ignored tail values must themselves parse and validate, or defaults
when neither spelling is present.

## Private worker and result boundaries affected by a union

The command currently launches the worker as:

```text
<current Python> -m obl.obl_train.conventions.h_group.profiler.worker <encoded-config>
```

The worker command construction is in
[`worker.py`](../../src/obl/obl_train/conventions/h_group/profiler/worker.py#L84-L92).
Its payload intentionally contains only semantic fields, not JSON destination
or supervision timing limits, and decoding reconstructs and revalidates
`ProfileConfig` ([`worker.py`](../../src/obl/obl_train/conventions/h_group/profiler/worker.py#L23-L81)).
A configuration union therefore needs a private encoded discriminator if both
variants cross this worker seam, while command-owned output and operational
limits can remain outside the worker payload.

The current public structured output is schema version 5 and wraps a success or
failure outcome ([`structured.py`](../../src/obl/obl_train/conventions/h_group/profiler/structured.py#L11-L52)).
Changing only private configuration does not inherently require exposing the
config types. Whether the new mode changes the versioned output contract is a
separate concern from selecting the CLI/config union.

## Evidence-backed design implications

These are implications of existing contracts, not resolutions of the product
choices below:

1. **Legacy no-selector invocations need an unambiguous variant.** The only
   current behavior is read-only Boundary Catalogue Inspection: replay preset
   history, inspect the unchanged boundary, and evaluate all legal candidate
   actions ([`h-group-runtime-contract.md`](h-group-runtime-contract.md#L142-L167)).
   Preserving the current invocation therefore requires either making that the
   implicit legacy variant or introducing an equally explicit compatibility
   route.
2. **Variant-only flags should be rejected outside their variant.** A real
   discriminated union can prevent Selected Rollout Timing's static HSM switch
   and game-count inputs from leaking into Boundary Catalogue Inspection. Silent
   ignoring would weaken the purpose of the discriminator.
3. **Shared process controls need not be duplicated semantically.** JSON
   destination and supervision limits are command-owned today, whereas game
   coordinates and HSM semantics cross the worker boundary. A shared command
   envelope plus frozen variant configs matches that ownership.
4. **Compatibility is behavioral, not merely spelling-level.** Keeping
   `--turn` while changing longer-history prefix behavior would break the
   user-owned test promise. Keeping only `--turn` would also strand existing
   installed tests that use `--replay-boundary`.
5. **The union should not become a generic HSM evaluator mode.** ADR 0024
   forbids a generic mode-driven evaluator and distinguishes workflows from
   external interfaces. The three workflows are selected-action training,
   Boundary Catalogue Inspection, and Selected Rollout Timing. Selected-action
   training alone uses the training package interface; Boundary Catalogue
   Inspection and Selected Rollout Timing share the installed `hsm-profiler`
   process interface
   ([ADR 0024](../adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md)).
   The CLI selector can choose the two profiler workflows without merging their
   semantic result types into a generic evaluator DTO or creating another
   external interface.

## Likely validation boundary for a later implementation

No validation commands were run for this research-only task. Repository rules
require the smallest meaningful scope first and prohibit aggregate H-Group test
runs; at most one explicit H-Group test file or selected nodes may run in one
pytest process, and only one pytest process may run at a time
([`AGENTS.md`](../../AGENTS.md#L9-L21)).

A proportionate sequence for a later CLI/config implementation is:

1. Run the parser/command file alone:

   ```text
   uv run pytest tests/obl/obl_train/conventions/h_group/test_profiler_command.py -q
   ```

2. In separate, sequential pytest processes, run only selected installed-command
   scenario/resource nodes whose flag spelling or invocation changed. Do not
   collect the H-Group directory.
3. Exercise public help directly:

   ```text
   uv run hsm-profiler --help
   ```

4. If `pyproject.toml` changes, run `uv sync`; never edit `uv.lock` manually
   ([`AGENTS.md`](../../AGENTS.md#L37-L41)). The existing console-script mapping
   already supports changing parser/config internals without a packaging edit.
5. Run JAX verification only when later work runs JAX-marked tests or touches
   `env/`, per the repository guardrail
   ([`AGENTS.md`](../../AGENTS.md#L22-L23)). Selected Rollout Timing execution
   will likely justify targeted JAX coverage even though the CLI union alone may
   not.

## Genuine product decisions not answered by the repository

The repository establishes constraints and compatibility evidence, but it does
not choose the following public surface:

1. **Selector form and stable variant names:** a flag such as `--mode`, CLI
   subcommands, or another discriminator; and the exact reader-facing names for
   Boundary Catalogue Inspection and Selected Rollout Timing.
2. **Legacy default policy:** whether no selector permanently means Boundary
   Catalogue Inspection, is accepted only as a compatibility form, or is
   rejected after a migration period. Preserving today's invocation requires at
   least a compatibility route, but does not choose its lifetime.
3. **Run Seed exposure:** whether to keep the current `--seed`/`--run-seed`
   input constrained to exactly `0`, or remove the input and make `0` entirely
   implicit. If retained, the canonical spelling and alias promise also need to
   be chosen.
4. **Game-range flag spelling:** the exact public name for the consecutive-game
   count, whether the starting coordinate keeps `--game-index`, and whether
   legacy coordinate aliases accept `--name=value` as well as separate-token
   syntax.
5. **Static HSM switch spelling and default:** for Selected Rollout Timing,
   whether the public form is an explicit value (`--hsm on|off`), paired flags,
   or another syntax; whether it is required; and which value is the default if
   omitted.
6. **Wrong-variant and duplicate-option policy:** exact errors for timing-only
   flags in Boundary Catalogue Inspection, boundary-only flags in Selected
   Rollout Timing, both an alias and canonical spelling, or contradictory
   selectors. Current tests establish neither precedence nor diagnostic text.
7. **Corpus restriction scope:** whether Boundary Catalogue Inspection is also
   newly restricted to Game Index `0..9`, or whether the immutable corpus range
   applies only to Selected Rollout Timing while legacy inspection retains its
   general uint32 seed coordinates.
8. **Help examples and migration emphasis:** which examples are canonical, how
   prominently the unchanged current invocation is shown, and whether retained
   aliases appear in normal help or only compatibility documentation.

Everything else above can be derived from the repository or the fixed wording
of ticket 244 and should not require asking the user again.
