# H-Group issue #228 final replay-preparation inventory

This is the final architecture evidence for PRD #227 vertical slice 1. Selected
training through `HGroupRuntime.wrap_environment` and the installed
`hsm-profiler` command remain the only supported runtime pathways. Private
compiler, solver, replay, and lane objects are implementation details.

## Final affected folder tree

```text
h_group/
  __init__.py
  canonical_semantics.py
  config.py
  history/__init__.py
  history/card_notes.py
  history/chronology.py
  history/knowledge.py
  history/mistaken.py
  history/semantic_tape.py
  history/source_projection.py
  outcomes.py
  physical_semantics.py
  pipeline.py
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
  projections/knowledge.py
  projections/output_metadata.py
  projections/output_rows.py
  projections/profile_result.py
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
  solver/decisions.py
  solver/diagnostics.py
  solver/domains.py
  solver/hierarchy.py
  solver/historical.py
  solver/knowledge.py
  solver/knowledge_plan.py
  solver/license_opportunities.py
  solver/limits.py
  solver/matching.py
  solver/predicates.py
  solver/program.py
  solver/program_initialization.py
  solver/relations.py
  solver/results.py
  solver/selected.py
  solver/semantic_cells.py
  solver/source_formulas.py
  solver/state.py
  solver/work.py
  solver/world_fold.py
  training.py
  wrapper.py
```

The displaced root `compiler.py`, `contract.py`, and `solver.py` are deleted.
The non-normative `solving/` directory is deleted. Package `__init__.py` files
are identity-only; they do not forward or re-export implementations.

## Responsibility and durable interface map

| Responsibility | Final owner and interface |
|---|---|
| Real authority Boundary zero and Canonical Action normalization | `replay.normalization.JAXMARLHSMAdapter`, `canonical_transition_from_action_id` |
| Accepted chronology and Stable Card identity | `replay.archive.ArchiveReplay` |
| Evidence suffix masking and observer projection | `replay.projection.build_observer_projection` |
| Current and historical actor preparation | `replay.preparation.prepare_observer_boundary` and `PreparedActorBoundaries` |
| Grounded physical domains | `replay.copy_evidence` and `solver.domains` |
| Chronological Sources and mistaken actions | `history.chronology`, `history.source_projection`, `history.semantic_tape` |
| Clue, Play/Discard, and relationship meaning | modules beneath `rules/` |
| Historical clue-license physical context | `rules.play_discard.clue_license_context` |
| Exact copy/world/Knowledge solving | modules beneath `solver/` |
| Semantic output metadata and references | `projections.output_metadata`, `projections.output_rows` |
| Width-one selected projection | `rules.play_discard.current_actions.select_action_semantics` |
| Selected runtime composition | `pipeline.evaluate_selected_action_jax` |
| Catalogue runtime composition | `pipeline.evaluate_profiled_catalogue_jax` |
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
  → pipeline composition
  → private runtime lane
  → supported wrapper or installed profiler
```

Schema and capacity modules are imported by their behavioral consumers. The
selected completed-state schema now lives with `solver.cache`, so the solver
result/cache edge is directional. Profiler command composition supplies its
worker command to supervision, removing the former lazy command/supervision
cycle. The complete 103-module runtime import graph has zero cycles. The
root pipeline composes named operations but owns no replay, rule, contract, or
exact-solver state machine. In particular, `history/chronology.py` imports
solver-owned result/work interfaces and catalogue solving directly; it does not
reach through a root solver facade. Static import analysis reports no cycle in
the affected module graph. The separately retained profiler process modules are
not part of this replay-preparation dependency slice.

## Observer privacy provenance

`build_observer_projection` masks checkpoint rows and transition rows after the
request evidence boundary, including Stable Card births unavailable at that
boundary. `prepare_observer_boundary` accepts only the projection and request;
it has no input for convention compliance, convention-derived effective masks,
later evidence, or Physical Truth Overlay. An actor's own hidden cards use only
literal observer knowledge, while cards visible to that actor are bounded by
the selected outer observer's evidence.

Supported-seam privacy scenarios vary the current actor's hidden identities,
future draw order, historical-actor hidden truth, and forbidden authority-side
decoys for assumed compliance, convention-derived assumptions, and Physical
Truth Overlay. They observe only wrapper-published Follow/Violation values.
The discriminating visible-clue control changes classification, proving the
test is sensitive to legal visible evidence while the forbidden coordinates
remain inert. These tests do not import archive, projection, preparation, or
solver internals.

Physical Truth Overlay remains a profiler presentation constructed after the
solve. Grounded Facts and Repairs enter through replay-owned, generation- and
boundary-scoped admission and are intersected with observer evidence; invalid
or physically empty repairs are rejected.

## Preserved behavior evidence

`test_workflow_scenarios.py` now observes only durable pathways:

- Boundary-zero blind Play classification through the selected wrapper;
- recorded-action chronology through repeated wrapper steps;
- current-actor hidden-truth invariance through a test-owned authority adapter;
- future-evidence, historical-actor, semantic-assumption, and truth-overlay
  invariance through a physically valid preset-deck authority;
- independent chronology when two wrapped game lanes are interleaved;
- terminal generation identity before automatic reset through wrapper info;
- independent duplicate-copy physical oracle outcomes; and
- installed-profiler parity and compaction chronology.

`test_workflow_adapters.py` separately covers eager/JIT Canonical Action
normalization, Stable Card Registry identity across slots and zones, and
generation-scoped Grounded Repair admission through replay-owned methods. It no
longer calls the private selected evaluator.

These tests assert chronology, privacy, identity, terminal behavior, and
supported observations. They do not preserve private table layout, helper
ordering, compiler choreography, or lane state.

Targeted Sandcastle validation passed the complete workflow-adapter file, the
complete capacity-proof file, the short selected-training Boundary-zero node,
the bounded profiler-supervisor success envelope, module import for all 102
H-Group modules, and `compileall` over `src` and `tests`. The new multi-world
privacy nodes require repeated long JAX compilation; one was stopped during
its second compilation under the explicit short-JAX guardrail. Their exact
execution remains a reviewer/host gap rather than an unreported Sandcastle run.

## Deleted legacy regions and absence checks

| Displaced container or region | Final disposition |
|---|---|
| root `compiler.py` | Deleted; history/rule/projection responsibilities moved to named owners |
| root `solver.py` | Deleted; exact behaviors and results moved beneath `solver/` |
| root `contract.py` | Deleted; schemas, capacities, diagnostics, and results live with behavioral owners |
| `solving/` | Deleted; canonical exact owner is `solver/` |
| root replay reducer/projection/preparation | Deleted by this slice; sole owners are beneath `replay/` |
| compiler-owned historical hand reconstruction | Deleted; preparation owns actor-relative inputs |
| private-runtime workflow-scenario acceptance evidence | Deleted; supported wrapper/profiler evidence replaces it |
| duplicated current-action classifier row updates | Replaced by one shared row specification/helper |
| suffix-masking lambdas named as nouns | Replaced by direct verb-named masking helpers |
| root `_runtime_shapes.py` | Deleted; capacities and retained shapes live with `solver.capacities` |
| root profiler modules and catch-alls | Deleted; command, execution, rendering, protocol, reporting, and supervision live beneath `profiling/` |

Search and import-graph audits establish that no source or acceptance test
imports `h_group.compiler`, `h_group.contract`, root `h_group.solver`, old
`solving`, `_runtime_shapes`, root profiler modules, or moved root rule modules. No compatibility module, forwarding
facade, generic helper/common/core module, or root catch-all was added.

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
