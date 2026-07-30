# H-Group runtime contract

The canonical H-Group Semantic Model (HSM) is an authority-neutral deep
module. Its public Python surface is `obl.obl_train.conventions.h_group`. Training,
evaluation, and live diagnostics use the same `evaluate_hsm` compiler-and-solver
operation in one of two static output modes. Full-diagnostic mode returns a
complete `HSMFullDiagnosticOutcome`; selected-action mode returns a
diagnosis-free `HSMSelectedActionOutcome`. Workflow-specific semantic evaluators
and result types are not part of the contract.

## Configuration identity

`VERIFIER_TYPE: legacy-h-group-flat` explicitly selects the existing flat
verifier and preserves its partial convention list, masks, metrics, and reward
configuration. `VERIFIER_TYPE: h-group` selects only the canonical
replay-and-solve HSM. A configuration cannot combine fields from these two
families.

The H-Group semantic profile is selected independently of reward shaping,
constraint learning, and policy features:

```yaml
VERIFIER_TYPE: h-group
HSM_SEMANTIC_PROFILE: level-1
HSM_ENABLE_MCVP: false
```

`level-1` with MCVP disabled is profile ID 1. Enabling the independently
selectable Minimum Clue Value Principle (MCVP) produces profile ID 2. MCVP is
disabled by default.

### Legacy reproduction and migration

Checked-in flat-verifier experiments, evaluation configurations, and checkpoint
fixtures use `legacy-h-group-flat`. That route is reproduction-only: it retains
the historical partial-convention, reward-mix, opportunity/not-followed,
resolved-classifier, injection, and convention action-masking surfaces. Those
fields do not configure the canonical HSM.

Historical configuration containing `VERIFIER_TYPE: h-group` is ambiguous until
its provenance is established. Migrate it to `legacy-h-group-flat` only when it
is known to have been produced by the flat verifier. Otherwise retain or add
artifact/schema provenance that identifies its producer before choosing a route.
The runtime rejects mixed legacy and canonical fields and never guesses an
implementation from legacy fields. A canonical HSM defect is fatal: no legacy
result, neutral substitute, or stale cache can supply a policy decision, reward,
metric, or RCPO update, and there is no automatic fallback.

## Fixed axes

The schemas cover standard two-to-five-player Hanabi and use canonical
padding. Their fixed bounds are five players, five HSM Hand Slots, 25 Physical
Card Identities, 49 Canonical Action IDs including NOOP, 50 Stable Card IDs,
89 Canonical Transitions, and 90 Replay Boundaries. Per-topology generated
manifests tighten those history axes to 89/90, 80/81, 79/80, and 72/73 for two
through five players. The 108/109 shape exists only in the explicitly named
unreachable-history superset manifest. The semantic output axes contain nine
HSM Classification Rows, four focused meanings, and six HSM Semantic Evidence
flags.

An `HSMResult` contains observer-relative card notes, complete bounded Play
Connections, Connection Obligations, final and per-rule follow/violation
masks, focused meanings, HSM Semantic Evidence, universally proven Mistaken
Actions, and solver/capacity diagnostics. Final follow and violation masks are
disjoint but not complementary. Neutral legal actions are valid output, and
acting-player NOOP is always neutral.

Full-diagnostic mode adds every correlated HSM Diagnosis, its exact symbolic
Physical Guard, compiler-declared Convention Application assignments, and an
explicit HSM Consensus Projection. Physically distinct worlds are merged only
when their complete required semantic signature is equal; incompatible card
beliefs, connections, obligations, and classifications remain in separate
diagnoses. Selected-action mode projects exactly one authority-selected action
through the same compiler and solver without constructing or storing diagnosis
tables. Its Follow and Violation values must equal that action's projection
from full-diagnostic mode.

All compiled-path fields are numeric JAX arrays in registered pytrees. Literal
clue knowledge remains in the Observer Replay Projection and is not duplicated
as semantic card notes.

## Environment runtime

`HGroupWrapper` owns one Archive Generation per environment lane. Reset
initializes the archive without evaluating semantics. A normal production step
projects the authority legal-action mask, evaluates exactly the acting policy's
selected action in selected-action mode, and detaches an Action-Time
Classification Record before recording the accepted Canonical Transition.
Terminal auto-reset replaces the Archive Generation without retaining
diagnostic results in rollout state.

The shared production step has a runtime HSM-evaluation control used by the
profiler to advance earlier Replay Boundaries without solving. Suppression still
records the accepted transition and preserves the archive required by the target
evaluation. Ordinary training enables selected-action evaluation on every active
step.

The wrapper publishes raw `hsm_follow` and `hsm_violation` values for the
acting agent and does not alter authority actions, legal masks, rewards, or
successful environment transitions. Reward shaping, constraint costs, and
learning behavior remain caller-owned. A typed HSM failure publishes no
classification, metric, cost, reward, or advanced transition.

## Public operations and scenarios

An implementation supplies four operations through `HSMImplementation`:

1. initialize an Archive Generation from a Boundary-0 physical game;
2. record an accepted, turn-advancing, non-NOOP Canonical Transition;
3. admit an authority-validated Grounded Repair; and
4. evaluate an archive in full-diagnostic or selected-action mode at a target
   Replay Boundary, an equal-or-later evidence Replay Boundary, one perspective
   player, one legal-action mask, and one semantic profile, returning the
   corresponding mutually exclusive success-or-typed-failure outcome.

`ArchiveReplaySpine` implements Boundary-0 initialization, deterministic
accepted-transition replay, generation-scoped boundary lookup, dense Grounded
Repairs, and observer-relative chronological knowledge compilation. Its
`evaluate_hsm` path projects hand structure and complete positive and negative
literal clue knowledge without exposing hidden self identity or future archive
events. The transient compiler emits boundary/player Knowledge Frames, latent
Identity decisions, observer and ontic restrictions, copy cardinalities, and
guarded Counterfactual Post-Clue restrictions for every legal candidate clue.
The exact solver monotonically propagates finite decisions, three-valued guards,
typed identity relations, and general cardinalities. It enforces standard-deck
copy feasibility by retaining only card--Identity edges that participate in a
complete capacitated matching, and answers `POSSIBLE`/`KNOWN` by exact
assumption/refutation subsolves in the owning Knowledge Frame. Exact
branch-and-propagate witness search checks all-singleton leaves from raw
compiler rows. Optional query-cache hits require exact-key equality, and a
disabled or full cache falls back to uncached work. Level-1 rule output and
canonical routing use this same public operation boundary.

Every evaluation returns exactly one complete success or one typed HSM failure.
Observer-evidence and semantic-program contradictions carry a deterministic
subset-minimal privacy-safe HSM Unsatisfiable Core. Structural defects carry a
complete canonical HSM Invariant Failure. No failure path publishes partial
diagnoses, classifications, action-time records, metrics, costs, rewards, or
advanced transitions.

## HSM profiler

`uv run hsm-profiler` runs one reproducible, two-player HSM Profiler Run with
an execution size of one game. It invokes the same reusable production step as
training, including policy inference, belief inference, action selection,
Hanabi state and archive advancement, selected-action HSM evaluation, and the
small returned training metrics. The profiler does not reconstruct a parallel
environment or full-diagnostic workflow.

Run Seed, Game Index, Replay Boundary, and the preset traversal actions identify
the run. The current profiler accepts exactly one preset Canonical Action ID for
each earlier turn: an empty preset reaches Replay Boundary 0, while one preset
reaches Replay Boundary 1. Preset actions enter through the shared production
step's runtime action-override interface. Checkpoint, alternate model
configuration, manual traversal, and policy-selected traversal are outside the
current profiler scope.

The one-game production step is lowered and compiled exactly once for one fixed
two-player selected-action capacity. Replay Boundary, active history, masks,
action overrides, and the HSM-evaluation control are runtime JAX values rather
than executable-specializing Python choices. Every earlier turn calls that same
executable with HSM evaluation disabled, advances Hanabi, and records the
accepted transition. The target turn calls the same executable with HSM
evaluation enabled exactly once, waits for that result, and stops. Within a
Replay Boundary 1 run, reaching the second turn therefore adds another execution
of the already compiled program, not another lowering or compilation.

The production selected-action HSM is pure JAX inside the unified step. It does
not use `jax.pure_callback`, create a JIT executable for each internal HSM
region, or insert synchronization barriers between regions. One named
selected-action HSM region contains Observer Replay Projection, Chronological
Knowledge Compilation, Multi-Root Semantic Compilation, and Exact Solving /
Result Projection. These names are profiling annotations within the real
compiled execution. XLA may fuse, reorder, or overlap the annotated operations,
so region durations are non-additive and must not be presented as sequential
host tasks.

The selected-action computation returns its ordinary compact outcome together
with fixed-shape `HSMProfileTelemetry` only when the profiler builds the
production wrapper. Both values come from that one exact solve; the profiler
does not run a second HSM evaluation or a full-diagnostic route. Ordinary
training keeps the compact selected-action result and does not publish the
sidecar. Profile counters and per-Decision rows saturate at signed 32-bit
capacity and carry sticky overflow flags. The fixed Decision ledger capacity is
1,474 rows, the largest generated selected-action Decision axis across supported
topologies.

The stable successful report is headed `HSM PROFILER` and separates `RUN`,
`EXECUTION`, `HOST TIMING`, and `HSM REGION ATTRIBUTION`. It preserves those
sections and appends `HSM PERSPECTIVE`, `HSM PROGRAM`, `HSM SEARCH`,
`PHYSICAL FEASIBILITY`, `SEARCH REUSE AND SCHEDULING`, `HSM RESULT`, and
`HSM CARD BELIEFS` before parent-owned `SUPERVISION` measurements. `EXECUTION`
reports one unified-step
executable compilation, the number of step executions, zero earlier-turn HSM
evaluations, one target selected-action evaluation, its final
follow/violation projection, and whether reuse across turns applied. Retaining
that small semantic result in the profiler output keeps selected-result
projection live in the compiled executable. Environment initialization belongs
to Startup and is not included in the unified-step compilation count.
`HOST TIMING` reports only the host-observable boundaries:

1. Startup;
2. Preparation;
3. Unified Step Lowering;
4. Unified Step Compilation;
5. Boundary Advancement;
6. Target Step Dispatch;
7. Target Completion Wait; and
8. Host Report Materialization.

HSM region attribution names correspond to JAX/XLA named scopes and never
substitute host timing for unavailable device measurements. The command
reports region values as `n/a`; externally resource-controlled JAX/XLA
profilers can observe the same scopes without changing the executable.
Profiling must not add Python callbacks, separate executables, per-region
device synchronization, or other work merely to populate those rows.
Completed phase values reconcile to the authoritative report measurements
rather than retaining approximate heartbeat durations.

The structured search report deliberately has no generic “Searches” value. It
distinguishes selected exact-solver invocations, Mistaken Action fixed-point
passes, historical multi-root invocations and roots, relevant and pruned
Decisions, choice attempts, immediate contradictions, completed residuals,
retained interpretations, semantic cells attempted and verified, Knowledge
Frame and matching work, completed-state reuse and cache behavior, and lane
scheduling/backpressure. The solver increments these values at the operations
they name. Historical passes saturating-add their shared multi-root work to the
current selected solve; peak active lanes use a maximum.

The default card-belief report is the outer observer's aggregate `CardNotes`.
Each valid current-hand slot contains an exact Candidate Identity set and the
Play, Ready/Waiting, Save, Prompt, Finesse, Good-Touch, and Trash convention
reason sets. These masks are exact possibilities, not neural probabilities.
They do not preserve cross-card diagnosis correlation. The profiler never
materializes individual HSM Diagnosis worlds or cross-card diagnosis tables.

`--hsm-detail decisions` appends the bounded `HSM DECISION LEDGER`. Each
represented Decision reports its kind, associated Stable Card, Source, semantic
root, rule, domain width, relevant/pruned status, choices, feasible and
contradictory children, and completed residuals below it. The report states
whether rows or counters were truncated or saturated. No per-event search
stream is supported.

The live terminal uses the established Hanabi.live visual language: blue
`: `, `˙˙`, ` :`, and `..` frames for the active task; green `OK` for a
completed task; red `!!` for a failed task; and dim `--` for a waiting task.
Each task keeps its indicator, label, optional detail, and aligned timer on one
physical line. Interactive redraw is used only when ANSI terminal control is
available. Redirected output, CI, and `TERM=dumb` use line-oriented progress.
During `Target Completion Wait`, elapsed time, combined memory, and process
count continue to update while exact HSM counters are explicitly
`pending device synchronization`. JAX dispatch returns future values, so the
host does not inspect those counters before `block_until_ready`. The worker
publishes the selected-invocation, choice-attempt, and verified-cell summary
atomically with its post-synchronization result; the live row then marks the
counters available. Debug callbacks are not an authoritative exactly-once
event stream because JAX transformations may drop, duplicate, or reorder them.

Every installed-command run is supervised as one worker process tree. Safe
defaults cap combined resident memory at 8 GiB and whole-command wall time at
120 seconds. The parent samples the tree every 0.25 seconds, prints a
standard-output heartbeat every 5 seconds, requests graceful process-group
termination on a breach, and force-terminates survivors after a 2-second grace
period. `--memory-limit-gib`, `--timeout-seconds`,
`--heartbeat-interval-seconds`, `--sample-interval-seconds`, and
`--termination-grace-seconds` deliberately override those defaults. Completed
results and progress use standard output; comprehensive supervised-stop
diagnostics use standard error and never publish captured partial worker
output.

The successful supervision section reports configured memory and wall-time
ceilings, whole-command elapsed time, peak combined process-tree memory and
size, and an aligned duration/peak-memory/peak-process table for the same eight
host-observable phases. Unsampled phase resources remain `n/a`. The worker
protocol carries phase changes and the final result with its authoritative
post-synchronization HSM counter projection; internal HSM region
boundaries do not cross the parent-process boundary as artificial lifecycle
events. A successful terminal result is valid only after all eight phases have
appeared in order and carries all eight finite authoritative timings. A typed
failure may carry partial timings, including `n/a` for work that never began,
so completed failure rows also reconcile to measured values.

A typed HSM evaluation failure prints no classification or card belief as
valid semantic output. Its `HSM RESULT` gives the typed failure phase/category
and reason. Any sidecar work retained before failure appears only under
`PARTIAL WORK TELEMETRY`, with `Semantic Result Valid: no` and overflow state.

The command does not expose an in-process JAX/Perfetto timeline collector.
JAX finalizes trace data before returning control and provides no write-time
memory or output-size bound for this route, so post-hoc cleanup cannot satisfy
the profiler's resource contract. Normal runs therefore create no timeline or
temporary trace artifact. The offline trace parser reads at most 8 MiB from
any supplied document; named scopes remain available to externally
resource-controlled profiling tools.

Intermediate HSM arrays that are absent from the returned step state and
metrics are compiler-managed temporaries. They become available for reuse when
their compiled lifetimes end; safe state buffers may also be donated. The
profiler does not clear JAX compilation caches between turns. Allocator
reservations need not be returned to the operating system after each action for
temporary storage to be reusable.

### Manual two-player resource acceptance

The project owner performs the first real resource acceptance only after
reviewing the completed safety and performance changes. Run each case alone
from the repository root:

```console
uv run hsm-profiler --num-players 2 --replay-boundary 0 --preset-actions ""
uv run hsm-profiler --num-players 2 --replay-boundary 1 --preset-actions "5"
uv run hsm-profiler --preset-actions "" --hsm-detail decisions
```

The first command profiles the target action at Replay Boundary 0. The second
advances one earlier turn with HSM evaluation disabled, reuses the unified
executable, and profiles the target action at Replay Boundary 1.
The third command requests the bounded per-Decision ledger in addition to the
default aggregate telemetry and card beliefs.

The external process-tree acceptance harness is owner-run and requires an
explicit opt-in. Run exactly one resource case at a time:

```console
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_default_two_player_boundary_zero_installed_command -q
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_two_player_boundary_one_installed_command -q
```

Success means each installed command exits zero, emits exactly one complete
`HSM PROFILER` result, reports exactly one unified-step executable compilation,
reports zero earlier-turn and one target HSM evaluation, finishes within 120
seconds, and stays below 8 GiB combined resident memory across the command and
all descendants. The Boundary 1 report additionally states that the executable
was reused across turns.

On failure, use the supervisor's termination reason, exit status, phase, elapsed
time, peak combined memory, peak process count, and bounded diagnostics to
distinguish timeout or memory breaches from a supervised abort, crash,
malformed or incomplete report, and leaked descendant. Future CI scheduling remains undecided.

## Live diagnostics

Hanabi.live receives the same correlated full-diagnostic payload through the
normal research command and server publication path. The unified debugger
renders all diagnosis-labelled alternatives simultaneously with no diagnosis
selector, ranking, or truncation. It keeps immutable `Used at action time`
classification separate from `Current hindsight interpretation`; loading and
failure clear stale semantic indicators. The Physical Truth Overlay is a
separately authorized display-only layer and never enters HSM evaluation,
classification, reward, cost, payload identity, or cache identity.

## Generated manifests

Capacity manifests are topology-specific for two through five players and
output-mode-specific for full-diagnostic and selected-action executables.
Full-diagnostic manifests may specialize short Replay Boundaries. The
production selected-action path uses one topology-wide fixed-capacity manifest;
the Replay Boundary changes active masks and values, not array shapes or
executable identity. The profiler currently selects the fixed two-player
manifest.

The manifests cover every compiler emission site, solver propagator site,
fixed-shape result, failure/core storage row, dtype range, and byte count.
Active-work windows and optional caches affect measured work only; materialized
diagnosis and Physical Guard bounds are correctness-bearing and identify a
distinct executable.

Regenerate both checked-in artifacts with:

```console
uv run python scripts/generate_hsm_capacity_manifests.py
git diff --exit-code -- docs/reference/hsm-capacity-manifests.json docs/reference/hsm-capacity-manifest-coverage.json
```

`ChronologicalScenario` is the normative behavioral format. It contains a
Boundary-0 game, a fixed-shape chronological transition sequence, one declared
evaluation request, and one complete expected `HSMResult`. `run_scenario`
builds the archive and records every transition only through the public
operations, then compares every result leaf. Scenarios never seed private
compiler rows, solver state, or incremental semantic memory.

## CPU release-acceptance gate

Development and release acceptance run in the repository's pinned CPU JAX
environment; no accelerator gate applies. Run the focused gate after every HSM
semantic, structural, routing, training-consumer, evaluation-adapter, or live
diagnostic change, and before a release or canonical-route change:

```console
uv run python -c "import jax; print('JAX:', jax.__version__, jax.devices())"
uv run pytest tests/obl/obl_train/conventions/h_group/test_api.py -q
uv run pytest tests/obl/obl_train/conventions/test_configuration_routes.py -q
uv run pytest tests/obl/obl_train/constraints/test_adaptive_constraint_smoke_config.py -q
uv run pytest tests/hanabi_live/test_hsm_diagnostics.py -q
uv run python -m compileall -q src tests
```

Run at most one explicitly relevant H-Group test file per pytest process; do
not collect the full H-Group directory while its resource guardrail is active.

The canonical `h-group` route is all-or-nothing. Any invalid input, grounded
inconsistency, capacity or manifest violation, unresolved exact work, or JAX
composition failure stops publication. `legacy-h-group-flat` remains available
only for explicit reproduction runs and is never a recovery path for canonical
HSM execution.
