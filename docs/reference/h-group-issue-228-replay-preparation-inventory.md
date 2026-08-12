# H-Group issue #228 final replay-preparation inventory

This is the final architecture evidence for PRD #227 vertical slice 1. Selected
training through `HGroupRuntime.wrap_environment` and the installed
`hsm-profiler` command remain the only supported runtime pathways. Private
compiler, solver, replay, and lane objects are implementation details.

## Final affected folder tree

```text
h_group/
├── history/
│   ├── chronology.py          mistaken-action chronology
│   ├── source_projection.py   boundary-scoped historical Sources
│   ├── semantic_tape.py       chronological semantic tape
│   ├── card_notes.py          observer/historical card notes
│   └── knowledge.py           historical and multi-root compilation
├── projections/
│   ├── knowledge.py           base Knowledge projection
│   ├── action_semantics.py    rule-family semantic aggregation
│   ├── profile_result.py      privacy-safe profiler result schemas
│   ├── semantic.py            semantic projection schemas
│   ├── work.py                Knowledge-work projection
│   └── selected.py            selected Follow/Violation value
├── replay/
│   ├── state.py               archive-owned state and registry schemas
│   ├── limits.py              replay capacities
│   ├── archive.py             chronology and Stable Card Registry reducer
│   ├── normalization.py       real-authority action normalization
│   ├── projection.py          evidence-bounded observer projection
│   ├── preparation.py         observer-relative prepared boundaries
│   ├── hand_geometry.py       literal hand/focus/chop geometry
│   └── copy_evidence.py       grounded copy evidence
├── rules/
│   ├── meaning.py             rule meaning schemas
│   ├── evidence.py            evidence/repair schemas
│   ├── clues/                 clue and post-clue projections
│   ├── play_discard/          current action and license rules
│   └── relationships/         Prompt/Finesse/conditional relationships
├── solver/
│   ├── domains.py             exact physical domains
│   ├── copy_matching.py       copy-capacity matching
│   ├── world_fold.py          feasible-world fold
│   ├── action_plan.py         action-local plan lowering
│   ├── predicates.py          predicate truth
│   ├── relations.py           relation propagation
│   ├── decisions.py           bounded decision search
│   ├── knowledge.py           Knowledge Frame solving
│   ├── selected.py            selected exact enumeration
│   ├── historical.py          multi-root exact enumeration
│   ├── catalogue.py           catalogue solve composition
│   └── results.py             exact solve results and diagnostics
├── pipeline.py                narrow composition of final owners
├── runtime.py                 private lane integration
└── wrapper.py                 supported selected-training adapter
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
| Exact copy/world/Knowledge solving | modules beneath `solver/` |
| Width-one selected projection | `rules.play_discard.current_actions.select_action_semantics` |
| Selected runtime composition | `pipeline.evaluate_selected_action_jax` |
| Catalogue runtime composition | `pipeline.evaluate_profiled_catalogue_jax` |
| Supported selected-training seam | public `HGroupRuntime.wrap_environment` |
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

The short current-actor privacy test varies hidden physical identities in a
test-owned real-authority adapter and observes only the supported wrapper's
`h_group_follows`/`h_group_violates` information. Both worlds produce the same
classification. It does not import lane, archive, compiler, contract, replay
projection, or solver types and does not invoke the private evaluator. This is
the missing supported-seam evidence for acceptance criteria 7, 10, and 14.

Physical Truth Overlay remains a profiler presentation constructed after the
solve. Grounded Facts and Repairs enter through replay-owned, generation- and
boundary-scoped admission and are intersected with observer evidence; invalid
or physically empty repairs are rejected.

## Preserved behavior evidence

`test_workflow_scenarios.py` now observes only durable pathways:

- Boundary-zero blind Play classification through the selected wrapper;
- recorded-action chronology through repeated wrapper steps;
- current-actor hidden-truth invariance through a test-owned authority adapter;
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

Search and import-graph audits establish that no source or acceptance test
imports `h_group.compiler`, `h_group.contract`, root `h_group.solver`, old
`solving`, or the moved root rule modules. No compatibility module, forwarding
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
