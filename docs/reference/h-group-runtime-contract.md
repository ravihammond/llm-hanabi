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

`uv run hsm-profiler` runs one reproducible HSM Profiler Run with an execution
size of one game. The same parameterized command accepts every standard Hanabi
topology through `--num-players {2,3,4,5}`. It initializes the
production-wrapped Hanabi environment and canonical HSM lane, replays only
explicit preset actions, and then evaluates the unchanged boundary. It does
not enter the full-diagnostic workflow.

Run Seed, Game Index, Replay Boundary, and the preset traversal actions identify
the run. The profiler accepts exactly one preset Canonical Action ID for each
earlier turn: an empty preset reaches Replay Boundary 0, while one preset
reaches Replay Boundary 1. Each ID must fit the selected topology's non-NOOP
Canonical Action range, and Replay Boundary must fit its generated maximum:

| Players | Hand size | Actions including NOOP | Greatest Replay Boundary |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 21 | 89 |
| 3 | 5 | 31 | 80 |
| 4 | 4 | 39 | 79 |
| 5 | 4 | 49 | 72 |

The preset sequence is the complete played history. After the last preset
action, the profiler does not call `env.step`, record a transition, or advance
Hanabi at the inspected boundary.

One topology-parameterized fixed-shape JAX operation contains separate runtime
branches for preset replay and read-only catalogue inspection. Replay Boundary,
active history, preset action IDs, and the branch control are runtime values
rather than executable-specializing Python choices. Every preset call takes
the replay branch with convention evaluation disabled, advances Hanabi, and
records the accepted transition. Exactly once after replay, the catalogue
branch reads the current archive and authority legal-action mask, performs
convention evaluation, and returns the state unchanged.

The production profiler calculation is pure JAX inside the unified step. It
does not use `jax.pure_callback`, create a JIT executable for each internal
region, or insert synchronization barriers between regions. One named region
contains Observer Replay Projection, Chronological Knowledge Compilation,
Multi-Root Semantic Compilation, and Exact Solving / Result Projection. These
names are profiling annotations within the real compiled execution. XLA may
fuse, reorder, or overlap the annotated operations, so region durations are
non-additive and must not be presented as sequential host tasks.

The profiler computation is a genuine all-action catalogue evaluation. Its
public operation accepts no selected action ID and produces no selected-action
outcome. Grounded/public knowledge and actual historical meanings are compiled
once. Boundary 0 therefore contains no historical semantic roots or Convention
Applications. Candidate Identity Masks stay symbolic under card-count and
matching constraints until a relevant physical predicate requires a
distinction.

Internally, the fixed action axis invokes the existing selected-action
relevance slice once for each authority-legal Canonical Action ID. Each slice
activates only that action's Counterfactual Post-Clue Projection and cannot
multiply meanings belonging to mutually exclusive candidate actions. A
request-shared exact Knowledge Frame cache retains the common grounded answer.
The per-action Follow, Violation, final classification, and explanatory
evidence rows are scattered back onto the complete fixed-shape catalogue.

The operation returns fixed-shape `HSMProfileTelemetry` from that same
calculation without running a second public evaluation, entering the
full-diagnostic route, materializing HSM Diagnosis worlds, or retaining
correlated physical or cross-action worlds. Ordinary training keeps its
selected-action program and compact result and does not publish the sidecar.
Profiler telemetry adds the authority's legal-action set, aggregate all-action
classification axes, applicable rule checks, observer-safe public game state,
and aggregate `CardNotes`. Exact-solver invocations count legal action-local
searches; per-Decision counters saturating-sum their work, their relevance mask
is a union, and peak active lanes is a maximum. Profile counters and
per-Decision rows saturate at signed 32-bit capacity and carry sticky overflow
flags. The fixed Decision-ledger capacity is 1,474 rows; additional profiler
decision work is reported as truncated rather than allocated dynamically.

No policy is constructed or sampled when `--policy-checkpoint` is omitted. The
report says `No policy supplied.`, and `policy_action_valid` is false with
`policy_action_id` set to its canonical padding value. `--model-seed` has no
effect in this mode.

When `--policy-checkpoint PATH` is supplied, the profiler loads that
safetensors ActorCritic checkpoint after reconstructing the boundary, applies
it to the unchanged observations and authority legal-action mask, and samples
the acting player's distribution exactly once using `--model-seed`. It records
the result separately as `policy_action_valid=true` and `policy_action_id`.
The proposal is never passed to the environment, never becomes a Canonical
Transition, and never selects the HSM catalogue calculation.

The stable successful report is headed `HANABI CONVENTION PROFILER` and has
exactly five major sections:

1. `RUN CONTEXT`;
2. `GAME STATE`;
3. `HSM CARD BELIEFS`;
4. `ACTIONS`; and
5. `TECHNICAL APPENDIX`.

Run context names players by game turn order as Alice, Bob, Cathy, Donald, and
Emily, identifies the complete played action sequence and inspected Replay
Boundary, and identifies the observer, current actor, and complete turn order
even when observer and actor are the same. The action context repeats
immediately above the catalogue. A separately supplied policy proposal is
labelled `POLICY WOULD CHOOSE`. `CHOSEN ACTION` is never emitted.

The catalogue always contains every action for the selected topology and
retains each Canonical Action ID. It is ordered as play actions, discard
actions, then all colour and rank clues grouped by each recipient in
actor-relative turn order. An illegal action occupies exactly one line and has
no convention calculation. Every legal action expands Sub-convention checks,
Good Touch and Save checks, Priority and allowed exceptions, and Final
convention result. Relevant checks and evidence appear individually; inactive
checks collapse to `Other rules: not applicable`. `✓ FOLLOWS` and
`✗ VIOLATES` are exact Boolean results. When both are false, the header remains
unmarked and the calculation states that neither result was established.

The technical appendix preserves the previous execution counts and groups its
same-run measurements under `HSM SEARCH`, `HSM CARD FEASIBILITY`,
`HSM REUSE AND SCHEDULING`, and `JAX/XLA TIMING`. It retains raw counts plus
Pruning, Contradiction, Semantic-cell survival, and Cache reuse rates with
their explicit numerators and denominators, as well as Backpressure count,
region attribution, and parent-owned resource measurements. Its host-observable timing
steps are:

1. Starting the game;
2. Preparing the game state;
3. Preparing executable game logic;
4. Compiling the game logic;
5. Replaying earlier actions;
6. Starting boundary inspection;
7. Waiting for boundary inspection; and
8. Building the explanation.

HSM region attribution names correspond to JAX/XLA named scopes and never
substitute host timing for unavailable device measurements. The command
reports region values as `n/a`; externally resource-controlled JAX/XLA
profilers can observe the same scopes without changing the executable.
Profiling must not add Python callbacks, separate executables, per-region
device synchronization, or other work merely to populate those rows.
Completed phase values reconcile to the authoritative report measurements
rather than retaining approximate heartbeat durations.

The structured search report deliberately has no generic “Searches” value. It
distinguishes neutral exact-solver invocations, Mistaken Action fixed-point
passes, historical multi-root invocations and roots, relevant and pruned
Decisions, choice attempts, immediate contradictions, completed residuals,
retained interpretations, semantic cells attempted and verified, Knowledge
Frame and matching work, completed-state reuse and cache behavior, and lane
scheduling/backpressure. The solver increments these values at the operations
they name. Historical passes add their shared multi-root work once; current
action-local work saturating-adds across legal actions, while peak active lanes
uses a maximum.

`GAME STATE` is produced by the same small compact renderer used by evaluator
self-play output. It is materialized from the synchronized unchanged JAXMARL
state and includes authority turn, Replay Boundary, score, clue and life
tokens, deck count, fireworks, physical discards, final-round state, current
player, Seat Order, physical hands, Literal Hints, and compact JAXMARL card
possibilities. It never renders undealt Deck Order or the legal-action
catalogue. Physical hands are explicitly authority/debug truth, including
cards hidden from their holder. The hand legend is
`slot actual-card || literal-hints|JAXMARL possibilities`; this suffix is
literal JAXMARL knowledge, not an HSM probability or correlated diagnosis.

`HSM CARD BELIEFS` explicitly names the observer. Each valid current-hand card
keeps its exact possible identities and its Play,
Ready/Waiting, Save, Prompt, Finesse, Good-Touch, and Trash reasons together.
All physical cards, fireworks, discards, and belief identities use compact
`R1`, `Y2`, `G3`, `W4`, and `B5` notation. Colour-clue action descriptions
remain words. These are exact possibilities, not neural probabilities. The report
states that possibilities for different cards may depend on one another; it
does not flatten that uncertainty or claim independent probabilities. The
profiler never materializes individual HSM Diagnosis worlds or cross-card
diagnosis tables.

`--show-search-choices` appends `DETAILED SEARCH CHOICES`. Each represented
Decision reports its plain-English kind, associated Stable Card, supporting
explanation, reconsidered turn, convention check, domain width,
needed/not-needed status, attempted values, possible and contradictory
continuations, and completed remaining paths. The report states whether rows
or counters reached their fixed display limit. The older
`--hsm-detail decisions` spelling remains a hidden compatibility alias and is
not advertised in command help. No per-event search stream is supported.

The live terminal uses blue `: `, `˙˙`, ` :`, and `..` frames for the active
task; green `OK` for a completed task; red `!!` for a failed task; and dim `--`
for a waiting task. Each task keeps its indicator, plain-English label,
optional detail, and aligned timer on one physical line. During
`Analyzing conventions`, elapsed time, combined memory, and process count
continue to update while calculation totals remain pending. JAX dispatch
returns future values, so the host does not inspect those totals before
`block_until_ready`; the worker publishes them atomically with the synchronized
result.

The completed interactive report uses one thin Unicode panel per major
section. Blue is reserved for structure and context, green for follows, red
for violations, dim gray for metadata, illegal actions, and non-applicable
checks, and bold white for section titles and important values. Compact card
symbols use bold red, yellow, green, bright white, and blue respectively.
Symbols and
text labels carry the meaning independently of colour. Rows are wrapped before
ANSI styling, fit within 80 columns, and use the available width on wider
terminals. Interactive redraw and styled panels are used only when terminal
control is available. Redirected output, CI, `TERM=dumb`, and `NO_COLOR` remain
line-oriented and use the same plain-English vocabulary.

Every successful `ProfileRun` retains a versioned JSON-ready comparison
artifact. `--json-output PATH` publishes it without parsing the human report.
The artifact includes run coordinates, complete HSM program/search counts,
derived rate records with numerator and denominator, capacity usage, host and
JAX/XLA timing coordinates, and an optional unplayed policy proposal.

Ordinary H-Group evaluation may opt into `HSM_EVAL_PERFORMANCE` (or
`eval_folder.py --hsm-performance`). The wrapper then projects a small
selected-action performance sidecar from the same profiled calculation already
needed for that selected action. Evaluation reduces those sidecars additively
and retains the structured result on `EvalSummary`; it does not run full
diagnostics or a second HSM calculation and cannot change policy inference,
action selection, authority legality, reward, transition, reset, or partner
behaviour. Literal HSM Diagnosis trees remain exclusive to full-diagnostic
workflows, and scheduler-window comparisons remain separate static executable
benchmarks rather than default profiler or accumulator behavior.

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

`RESOURCE SAFETY` reports configured memory and time limits, whole-command
elapsed time, highest combined memory, and the most calculation processes
running at once. `RESOURCES BY STEP` retains aligned duration, peak-memory, and
peak-process measurements for the same eight steps. Unsampled resources remain
`n/a`. The worker protocol carries step changes and the final result with its
authoritative post-synchronization calculation totals; internal named-region
boundaries do not cross the parent-process boundary as artificial lifecycle
events. A successful terminal result is valid only after all eight steps have
appeared in order and carries all eight finite authoritative timings. A typed
failure may carry partial timings, including `n/a` for work that never began.

All completed failures use `RUN CONTEXT`, `WHAT HAPPENED`, and
`TECHNICAL APPENDIX`. No failure publishes a card belief or action
classification as valid output. A convention-evaluation failure translates its
phase and category into ordinary language and places retained counters under
`PARTIAL CALCULATION WORK`, explicitly stating that card beliefs and action
results were not published. Resource, malformed-progress, startup, and
unexpected-process failures use the same hierarchy; private messages and
tracebacks remain withheld while byte counts, cleanup actions, timing, memory,
process counts, and per-step measurements remain available.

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

### Manual resource acceptance

The project owner performs the first real resource acceptance only after
reviewing the completed safety and performance changes. Run each case alone
from the repository root:

```console
uv run hsm-profiler --num-players 2 --replay-boundary 0 --preset-actions ""
uv run hsm-profiler --num-players 3 --replay-boundary 0 --preset-actions ""
uv run hsm-profiler --num-players 4 --replay-boundary 0 --preset-actions ""
uv run hsm-profiler --num-players 5 --replay-boundary 0 --preset-actions ""
uv run hsm-profiler --num-players 2 --replay-boundary 1 --preset-actions "5"
uv run hsm-profiler --preset-actions "" --show-search-choices
uv run hsm-profiler --preset-actions "" --policy-checkpoint path/to/policy.safetensors
```

The first four commands inspect Replay Boundary 0 for every supported player
count. The next command advances one earlier two-player turn with convention
evaluation disabled, reuses the compiled executable, and inspects the unchanged
state at Replay Boundary 1. The search-choice command requests the bounded
Decision list in addition to the default aggregate telemetry, card beliefs,
and action explanations. The policy command samples one separately supplied
proposal at Replay Boundary 0 without playing it.

The external process-tree acceptance harness is owner-run and requires an
explicit opt-in. Run exactly one resource case at a time:

```console
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_default_two_player_boundary_zero_installed_command -q
HSM_PROFILER_RESOURCE_REGRESSION=1 uv run pytest tests/obl/obl_train/conventions/h_group/test_profile_resource_regression.py::test_two_player_boundary_one_installed_command -q
```

Success means each installed command exits zero, emits exactly one complete
`HANABI CONVENTION PROFILER` result, reports exactly one compiled step program,
reports zero earlier-turn and one current convention evaluation, shows every
action for the selected topology, finishes within 120 seconds, and stays below
8 GiB combined resident memory across the command and all descendants. The
Boundary 1 report additionally states that the compiled step was reused across
turns.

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
Full-diagnostic manifests specialize the reviewed short-history family through
Replay Boundary 9; longer histories retain topology-wide capacity. The
production selected-action path uses one topology-wide fixed-capacity
manifest; the Replay Boundary changes active masks and values, not array shapes
or executable identity. The profiler selects the fixed profile-catalogue
manifest for its configured two-, three-, four-, or five-player topology:
complete action-program compiler capacity with the compact, diagnosis-free
selected-output contract. This gives each profiler topology a distinct
generated manifest identity without introducing a diagnostic output mode or
changing ordinary training capacity.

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
