# H-Group issue #228 final replay-preparation inventory

This is the final architecture evidence for PRD #227 vertical slice 1. Selected
training through `HGroupRuntime.wrap_environment` and the installed
`hsm-profiler` command remain the only supported runtime pathways. Private
compiler, solver, replay, and lane objects are implementation details.

## Final affected folder tree

```text
h_group/
  __init__.py
  config.py
  history/__init__.py
  history/card_notes.py
  history/chronology.py
  history/knowledge.py
  history/mistaken.py
  history/program_schema.py
  history/semantic_tape.py
  history/source_projection.py
  outcomes.py
  profiling/__init__.py
  profiling/command.py
  profiling/configuration.py
  profiling/execution.py
  profiling/live_progress.py
  profiling/model.py
  profiling/process_cleanup.py
  profiling/protocol.py
  profiling/rendering.py
  profiling/replay_execution.py
  profiling/reporting.py
  profiling/supervision.py
  profiling/supervision_models.py
  profiling/supervision_protocol.py
  profiling/supervision_reports.py
  profiling/worker.py
  projections/__init__.py
  projections/action_context.py
  projections/action_semantics.py
  projections/evaluation.py
  projections/knowledge.py
  projections/output_metadata.py
  projections/output_rows.py
  projections/profile_result.py
  projections/program_schema.py
  projections/relationship_rows.py
  projections/row_packing.py
  projections/selected.py
  projections/semantic.py
  projections/work.py
  replay/__init__.py
  replay/archive.py
  replay/copy_evidence.py
  replay/hand_geometry.py
  replay/limits.py
  replay/normalization.py
  replay/preparation.py
  replay/projection.py
  replay/state.py
  rules/__init__.py
  rules/canonical.py
  rules/clues/__init__.py
  rules/clues/physical.py
  rules/clues/post_clue.py
  rules/evidence.py
  rules/meaning.py
  rules/play_discard/__init__.py
  rules/play_discard/clue_license_context.py
  rules/play_discard/current_actions.py
  rules/play_discard/early_game.py
  rules/play_discard/licenses.py
  rules/relationships/__init__.py
  rules/relationships/conditional.py
  rules/relationships/connections.py
  rules/relationships/guarded.py
  rules/relationships/historical.py
  rules/relationships/license_packing.py
  rules/relationships/licenses.py
  rules/relationships/program_schema.py
  rules/relationships/projection.py
  rules/relationships/state.py
  runtime.py
  solver/__init__.py
  solver/action_licenses.py
  solver/action_plan.py
  solver/activation.py
  solver/cache.py
  solver/capacities.py
  solver/cardinality.py
  solver/catalogue.py
  solver/copy_matching.py
  solver/decision_schema.py
  solver/decisions.py
  solver/diagnostics.py
  solver/domains.py
  solver/executable.py
  solver/hierarchy.py
  solver/historical.py
  solver/knowledge.py
  solver/knowledge_plan.py
  solver/knowledge_schema.py
  solver/license_opportunities.py
  solver/license_schema.py
  solver/limits.py
  solver/matching.py
  solver/physical_predicates.py
  solver/predicate_schema.py
  solver/predicates.py
  solver/program_initialization.py
  solver/relations.py
  solver/results.py
  solver/selected.py
  solver/semantic_cells.py
  solver/source_formulas.py
  solver/state.py
  solver/vocabulary.py
  solver/work.py
  solver/world_fold.py
  training.py
  wrapper.py
```

The displaced root `compiler.py`, `contract.py`, `solver.py`,
`canonical_semantics.py`, `physical_semantics.py`, and `pipeline.py` are
deleted. Their final owners appear in the tree above.
The non-normative `solving/` directory is deleted. Package `__init__.py` files
are identity-only; they do not forward or re-export implementations.

## Responsibility and durable interface map

The generated
[`h-group-issue-228-module-map.md`](h-group-issue-228-module-map.md) records the
primary responsibility, declared interface, owning PRD slice, and every direct
internal dependency for every final production module. The compact table below
highlights the end-to-end durable boundaries.

| Responsibility | Final owner and interface |
|---|---|
| Canonical replay boundary | `replay.CanonicalReplay`: authority normalization, accepted chronology, Stable Card identity, terminal/reset ordering, Grounded Repair admission, generation-scoped inspection, and observer preparation |
| Private accepted-transition reduction | `replay.archive.ArchiveReplay`, reachable by runtime composition only through `CanonicalReplay` |
| Evidence suffix masking and observer projection | private `replay.projection.build_observer_projection`, invoked by `CanonicalReplay.prepare` |
| Current and historical actor preparation | private `replay.preparation.prepare_observer_boundary`, invoked by `CanonicalReplay.prepare` |
| Grounded physical domains | `replay.copy_evidence` and `solver.domains` |
| Chronological Sources and mistaken actions | `history.chronology`, `history.source_projection`, `history.semantic_tape` |
| Clue, Play/Discard, and relationship meaning | modules beneath `rules/` |
| Historical clue-license rule context | `rules.play_discard.clue_license_context.HistoricalClueLicenseContext`; consumes actor hands, Candidate Identity Masks, copy multiplicity, and Trash from `PreparedActorBoundaries` and owns only clue-rule interpretation |
| Exact copy/world/Knowledge solving | modules beneath `solver/` |
| Semantic output metadata and references | `projections.output_metadata`, `projections.output_rows` |
| Width-one selected projection | `rules.play_discard.current_actions.select_action_semantics` |
| Selected runtime composition | `projections.evaluation.evaluate_selected_action_jax` |
| Catalogue runtime composition | `projections.evaluation.evaluate_profiled_catalogue_jax` |
| Supported selected-training seam | public `training.HGroupRuntime.wrap_environment` |
| Supported diagnostic seam | installed `hsm-profiler` command |

The package root exports only `HGroupRuntime` and `FollowViolation`. Cross-owner
imports use named interfaces; an audit of the affected graph finds no import of
an underscore-prefixed implementation across owner boundaries.

## Permitted dependency direction

Dependency direction is defined by behavioral module, not by a catch-all root
facade. The final module graph is acyclic and follows this composition order:

```text
replay schemas/limits
  → archive and authority normalization
  → observer projection and boundary preparation
  → chronological history and rule-family projections
  → exact domains, relations, decisions, and world folds
  → selected/catalogue result projections
  → workflow projection composition
  → root semantic composition
  → supported wrapper or installed profiler
```

Schema and capacity modules are imported by their behavioral consumers. The
selected completed-state schema now lives with `solver.cache`, so the solver
result/cache edge is directional. Profiler command composition supplies its
worker command to supervision, removing the former lazy command/supervision
cycle. The complete runtime import graph has zero cycles. The root contains no
pipeline implementation. `projections/evaluation.py` composes named operations
but owns no replay, rule, contract, or exact-solver state machine. In
particular, `history/chronology.py` imports
solver-owned result/work interfaces and catalogue solving directly; it does not
reach through a root solver facade. Static import analysis reports no cycle in
the affected module graph. The separately retained profiler process modules are
not part of this replay-preparation dependency slice.

The final import cleanup removed 352 unused imports reported by
`uv run flake8 src/obl/obl_train/conventions/h_group --select F401`; the same
command now reports zero. Profiler configuration and reporting have no replay,
runtime, rule, or solver edge; rendering has only rule/output-schema
dependencies; and `profiling/replay_execution.py` is the sole profiler
composition owner that uses `CanonicalReplay`. It imports no normalization or
archive implementation. `ProtocolState` and
`TreeSample` are documented transport/resource contracts owned by
`profiling.supervision_models`.

## Exhaustive pre-refactor and transitional disposition

This table enumerates every production module present at the immutable
`hgroup-ravi` fixed point `2f0c002a81a0edbe6f3d6c976a06e19277625831`.
“Moved” means the old path is absent and the named final owner is the sole
implementation; “deleted” means no old import or forwarding module remains.

| Pre-refactor module | Itemized final disposition |
|---|---|
| `__init__.py` | Retained only as the two-symbol public interface; former private exports deleted |
| `_runtime_shapes.py` | Moved to `solver/capacities.py`; old module/import deleted |
| `_shared_core/__init__.py` | Deleted with transitional package identity; no forwarding package |
| `_shared_core/analyzer.py` | Moved to `rules/play_discard/current_actions.py`; duplicate analyzer deleted |
| `_shared_core/connections.py` | Moved to `rules/relationships/connections.py`; transitional route deleted |
| `_shared_core/hierarchy.py` | Moved to `solver/hierarchy.py`; transitional route deleted |
| `_shared_core/history.py` | Moved to `history/chronology.py`; transitional route deleted |
| `_shared_core/physical.py` | Moved to `solver/copy_matching.py`; transitional route deleted |
| `_shared_core/plan.py` | Moved to `solver/action_plan.py`; transitional route deleted |
| `_shared_core/solver.py` | Moved to `solver/world_fold.py`; transitional solver deleted |
| `canonical_semantics.py` | Moved to `rules/canonical.py`; root implementation and import deleted |
| `compiler.py` | Deleted; history, rule, projection, knowledge-plan, and formula responsibilities moved to named owners |
| `config.py` | Retained solely for static H-Group configuration |
| `contract.py` | Deleted; every schema/enum/capacity family is itemized below |
| `focused_clues.py` | Moved to `replay/hand_geometry.py`; old import deleted |
| `outcomes.py` | Retained as privacy-safe outcome projection only |
| `physical_semantics.py` | Moved to `solver/physical_predicates.py`; root implementation and import deleted |
| `pipeline.py` | Moved to `projections/evaluation.py`; root implementation and import deleted |
| `profile.py` | Deleted; configuration, replay, models, reporting, rendering, execution, progress, and command moved under `profiling/` |
| `profile_protocol.py` | Moved to `profiling/protocol.py`; root import deleted |
| `profile_supervisor.py` | Deleted; validation, supervision, cleanup, reports, and models moved to named owners |
| `profile_worker.py` | Moved to `profiling/worker.py`; root import deleted |
| `program.py` | Decomposed into owner-local decision, knowledge, relationship, history, output, license, and predicate schemas; `solver/executable.py` composes the final record and the old module is deleted |
| `replay/__init__.py` | Retained as the implemented `CanonicalReplay` durable interface, not a forwarding facade |
| `replay/archive.py` | Retained sole transition reducer and Stable Card Registry owner |
| `replay/normalization.py` | Narrowed to retained real authority adapter/conversion; obsolete adapters below deleted |
| `replay/preparation.py` | Retained sole current/historical/boundary-zero prepared-boundary owner |
| `replay/projection.py` | Retained sole Observer Replay Projection/privacy-suffix owner |
| `replay/state.py` | Retained replay-owned states/enums only; semantic/profiler schemas removed |
| `runtime.py` | Retained semantic evaluation composition only; all replay choreography is behind `CanonicalReplay` |
| `solver.py` | Deleted; exact responsibilities moved to cohesive `solver/` owners |
| `training.py` | Retained narrow `HGroupRuntime.wrap_environment` entry point |
| `wrapper.py` | Retained selected-action authority wrapper publishing only durable observations |

### Adapter and normalization surfaces

| Prior/transitional surface | Disposition |
|---|---|
| `JAXMARLHSMAdapter` | Retained real Game Authority adapter; sole normalization used by both pathways |
| `boundary_zero_from_jaxmarl_state` | Retained real Boundary-zero normalization |
| `canonical_transition_from_action_id` | Retained sole Canonical Action ID conversion |
| `_AuthorityAdapter` | Deleted abstract compatibility adapter |
| `HanabiLiveHSMAdapter` | Deleted obsolete live-debug adapter; normal live remains HSM-free |
| `JAXMARLStepNormalization` | Deleted transitional carrier |
| `NormalizedHSMHistory` | Deleted compatibility history wrapper |
| normalization-owned `ArchiveProvenance` | Deleted from replay semantics |
| `boundary_zero_from_deck_order` | Deleted synthetic/test production adapter |
| live action conversion helpers | Deleted with live compatibility route |
| fixed-mask/geometry/transition compatibility helpers | Deleted with obsolete adapter routes |

### Schemas, capacities, imports, and compatibility surfaces

| Pre-refactor family | Canonical owner or deletion |
|---|---|
| Replay schemas and enums | `replay/state.py` |
| Observer request/projection schemas | `replay/projection.py` |
| Prepared actor/boundary schemas | `replay/preparation.py` |
| Replay capacities, copy counts, and null sentinels | `replay/limits.py` |
| `SelectedActionMode` | Deleted generic mode |
| `FollowViolation` | `projections/selected.py`; one of two root exports |
| Classifier, focused-meaning, evidence, and application enums | `rules/meaning.py` and `rules/evidence.py` |
| `ObligationKind` | `rules/relationships/state.py` |
| Card notes, connections, obligations, and mistaken-action schemas | `history/` and relationship owners |
| Beliefs, profile counters/telemetry/search, failure phase/category | `projections/profile_result.py` |
| Generic public/shared result, failure, unsatisfiable-core, and catalogue DTOs | Deleted; private workflow records live with their owners |
| Solver/capacity diagnostics | `solver/diagnostics.py` |
| Topology/history/compiler/cache/runtime shapes, retained projection, program-table enum | `solver/capacities.py`; `_runtime_shapes.py` deleted |
| Physical predicate limits | `solver/limits.py` |
| Relationship/profile-decision capacities | Colocated with relationship/profiler projection owners |
| Empty program allocator | `solver/program_initialization.py`; no allocator facade |
| Selected/historical caches and completed indexes | `solver/cache.py`; no detached cache schema |
| Stable Card Registry private arrays | Retained only inside replay ownership; tests observe `CanonicalReplay.hand`, `card_location`, and `accepted_action_ids` instead of array layouts |
| Deleted-root and `_shared_core` imports | Zero matches; no forwarding or lazy compatibility route |

The generated
[`h-group-issue-228-zero-residue.md`](h-group-issue-228-zero-residue.md)
individually disposes 7,118 committed module, definition, method, local helper,
schema field, private definition, assignment, capacity, adapter, import, and
test identities by Git object identity. This includes 990 underscore-prefixed
identities and 4,515 surfaces first introduced in intermediate branch commits.
It explicitly tags the
retained real authority adapter and distinguishes the independent physical
oracle and reproduction verifier from canonical runtime code.

## Observer privacy provenance

`build_observer_projection` masks checkpoint rows and transition rows after the
request evidence boundary, including Stable Card births unavailable at that
boundary. `prepare_observer_boundary` accepts only the projection and request;
it has no input for convention compliance, convention-derived effective masks,
later evidence, or Physical Truth Overlay. An actor's own hidden cards use only
literal observer knowledge, while cards visible to that actor are bounded by
the selected outer observer's evidence.

Supported-seam privacy scenarios vary the current actor's hidden identities,
future draw order, and historical-actor hidden truth while observing only
wrapper-published Follow/Violation values. The offline replay-boundary scenario
injects hidden Physical Card Identities, later-evidence metadata, assumed
convention compliance, convention-derived assumptions, and Physical Truth
Overlay before authority normalization and preparation, then compares every
prepared observer-relative leaf. A visible-hand control changes the prepared
boundary, proving the comparison is sensitive to legal evidence while every
forbidden coordinate remains inert.

Physical Truth Overlay remains a profiler presentation constructed after the
solve. Grounded Facts and Repairs enter through replay-owned, generation- and
boundary-scoped admission and are intersected with observer evidence; invalid
or physically empty repairs are rejected.

## Preserved behavior evidence

`test_workflow_scenarios.py` now observes only durable pathways:

- Boundary-zero blind Play classification through the selected wrapper;
- recorded-action chronology through repeated wrapper steps;
- current-actor hidden-truth invariance through a test-owned authority adapter;
- future-evidence and historical-actor invariance through a physically valid
  preset-deck authority;
- independent chronology when two wrapped game lanes are interleaved;
- terminal generation identity before automatic reset through wrapper info;
- independent duplicate-copy physical oracle outcomes; and
- installed-profiler parity and compaction chronology.

`test_workflow_adapters.py` imports only public `HGroupRuntime`. It covers
eager/JIT wrapper normalization, hand-compaction chronology, and completed
Archive Generation identity through published wrapper information. It imports
no replay/state implementation and asserts no private replay table layout.

The former `test_replay_boundary.py` and `replay_fixtures.py` are deleted. They
constructed private archive carriers and inspected replay choreography already
covered through supported workflows. Stable Card compaction chronology, lane
independence, terminal generation identity, and privacy are observed through
the selected wrapper and installed profiler. Grounded Repair admission remains
owned and validated by `CanonicalReplay.admit_grounded_repair`; no test-only
archive carrier or compatibility route remains.

The restored wrapper corpus additionally covers all supported 2–5 player
topologies, dead suits, duplicate Trash, Early Game, static MCVP, Prompt
ownership Meaning Constraints, ordered Prompt responses, Finesse Sources and
Justifications, and failed-prerequisite retraction. Existing installed-profiler
parity nodes retain Prompt/Finesse/connection and chronology coverage; the
independent physical oracle retains duplicate/copy-multiplicity evidence.

These tests assert chronology, privacy, identity, terminal behavior, and
supported observations. They do not preserve private table layout, helper
ordering, compiler choreography, or lane state.

### Exact repair validation results

Every command below ran as its own pytest process under the one-file/one-process
H-Group guardrail. Only completed processes are counted as passing evidence.

| Command | Exact result |
|---|---|
| `uv run python -c "import jax; print('JAX:', jax.__version__)"` | `JAX: 0.4.33` |
| `uv run pytest tests/obl/obl_train/conventions/h_group/test_replay_architecture.py -q` | `9 passed` |
| `uv run pytest tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_historical_actor_preparation_does_not_gain_hidden_truth -q` | `1 passed` |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest 'tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_early_game_and_mcvp_preserve_selected_workflows[tempo-mcvp]' -q` | `1 passed` |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run pytest tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_unavailable_later_evidence_cannot_affect_observer_preparation -q` | `1 passed` |
| `uv run pytest tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py::test_boundary_zero_duplicate_copy_case_is_oracle_infeasible -q` | `1 passed` |

The dead-suit/duplicate-Trash combined node and the Prompt corpus node exceeded
the Sandcastle short-test resource window and exited 137 without assertion
output. The split dead-suit case likewise exited 137. They are exact validation
gaps, not passing evidence. Finesse and installed-profiler parity were not rerun
after these nodes demonstrated that their compilation class is not short in
this environment. PRD #227 explicitly directs long-running JAX validation to
be reported as a gap rather than run in Sandcastle. Existing committed
supported-seam expectations remain unchanged for dead suit, duplicate Trash,
Prompt, Finesse, later evidence, and profiler parity.

## Reproducible absence and residue checks

```bash
uv run pytest tests/obl/obl_train/conventions/h_group/test_replay_architecture.py -q
uv run flake8 src/obl/obl_train/conventions/h_group --select F401
uv run python scripts/generate_h_group_issue_228_line_report.py
rg -n 'h_group\.(compiler|contract|profile_(supervisor|protocol|worker))|_runtime_shapes|_shared_core' src tests
rg -n 'hand_card_ids|card_zone|card_valid|transition_card_id' tests/obl/obl_train/conventions/h_group/test_workflow_adapters.py
git diff --raw 2f0c002a81a0edbe6f3d6c976a06e19277625831...HEAD | awk '$2 == "160000" || $3 == "160000"'
```

The offline nodes prove privacy schema/dataflow, forbidden replay reach-through
absence, responsibility-specific profiler dependencies, acyclic imports, and
the exact two-symbol root export. Both residue searches return no matches. The
unused-import audit returns no findings. Together these establish that no
forwarding facade or unused dependency constellation distributes the former
state machine.

## Physical architecture evidence

The companion
[`h-group-issue-228-physical-line-report.md`](h-group-issue-228-physical-line-report.md)
lists every affected handwritten production file and every function/method,
counts comments and docstrings, and records explicit cohesion review for every
callable over 200 physical lines. It reports zero files over 1,000 and zero
callables over the unwaivable 300-line maximum.

Together, this inventory, the physical report, the deleted-file history, the
two durable public exports, the static import audit, and the supported-seam
tests are affirmative completion evidence for the unchecked architecture and
behavior criteria; they do not alter the issue's acceptance markers or grant
merge authority.
