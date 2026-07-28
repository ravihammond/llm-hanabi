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
initializes the archive without evaluating semantics. Step projects the
authority legal-action mask, evaluates exactly the acting policy's selected
action in selected-action mode, and detaches an Action-Time Classification
Record before recording the accepted Canonical Transition. Terminal
auto-reset replaces the Archive Generation without retaining diagnostic
results in rollout state.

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

`uv run hsm-profiler` runs a reproducible HSM Profiler Run. Run Seed, Game
Index, Replay Boundary, and traversal source identify the run. Policy, preset,
and manual traversal use only the authority legal-action mask and perform no
earlier HSM evaluation. At the requested boundary the runner performs exactly
one synchronized equal-boundary full-diagnostic evaluation for the next actor.

The stable report is headed `HSM PROFILER` and separates `RUN`, `TIMING`, and
`WORK`, followed by parent-owned `SUPERVISION` measurements for successful
installed-command runs. Its nested attribution distinguishes JAX/XLA
compilation from chronological and multi-root semantic compilation, then covers
archive projection, invariant and Mistaken Action work, backwards slicing,
propagation/canonicalization, exact solving, cache and matching behavior,
completed-state reuse, and result projection. Average branch time uses exact
solver dispatch-plus-synchronization elapsed time divided by the explicitly
reported Branches count. Detail mode expands those same measurements. Missing
backend measurements remain `n/a`; counter overflow is labelled as a lower
bound rather than wrapped, and typed failures retain completed privacy-safe
measurements.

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
size, and an aligned duration/peak-memory/peak-process table for startup,
preparation, lowering, JAX/XLA compilation, evaluation, synchronization, and
report materialization. Unsampled phase resources remain `n/a`.

JAX/Perfetto timeline collection is disabled by default. `--timeline` enables
it explicitly, with persistent output in `hsm-profiler-timeline` unless
`--timeline-directory` selects another location. Normal runs create no
timeline or temporary trace artifact.

### Manual Replay Boundary 0 resource acceptance

The project owner performs the first real resource acceptance only after
reviewing the completed safety and performance changes. Run each case alone
from the repository root; do not run both cases in one pytest process:

```console
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_default_two_player_boundary_zero_installed_command -q
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_four_player_boundary_zero_installed_command -q
```

The first case launches `uv run hsm-profiler --preset-actions ""`; the second
launches `uv run hsm-profiler --num-players 4 --preset-actions ""`. The empty
preset is a valid traversal source at Replay Boundary 0 and records no replay
transitions before the one canonical HSM evaluation.

Success means pytest reports one passing test after the installed command exits
zero, emits exactly one complete `HSM PROFILER` result, finishes within 120
seconds, and stays below 8 GiB combined resident memory across the command and
all descendants. The outer harness independently samples and cleans up the
process tree and has a 125-second termination ceiling, so it remains able to
stop a broken profiler supervisor.

On failure, the assertion message includes the launched command, timeout or
memory termination reason, exit status, elapsed time, peak combined memory,
peak process count, observed process IDs, orphan-cleanup result, and bounded
stdout and stderr. Use the termination reason to distinguish an outer timeout
or memory breach; otherwise use the exit status and captured streams to
distinguish a supervised abort, crash, malformed or incomplete report, and
leaked descendant. Future CI scheduling remains undecided.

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
output-mode-specific for full-diagnostic and selected-action executables. They
cover every compiler emission site, solver propagator site, fixed-shape result,
failure/core storage row, dtype range, and byte count. Active-work windows and
optional caches affect measured work only; materialized diagnosis and Physical
Guard bounds are correctness-bearing and identify a distinct executable.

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
