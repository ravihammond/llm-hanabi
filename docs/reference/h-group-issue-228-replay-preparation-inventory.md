# H-Group issue #228 replay and preparation inventory

This inventory describes the repaired tree for PRD #227 vertical slice 1. The
selected-action training API and the installed `hsm-profiler` command remain
the only supported runtime pathways.

## Final affected folder tree

```text
h_group/
├── history/
│   └── chronology.py       chronological Source program construction
├── projections/
│   └── hierarchy.py        Follow/Violation hierarchy projection
├── replay/
│   ├── archive.py          accepted-transition reduction and registry state
│   ├── copy_evidence.py    public copy reachability and known multiplicity
│   ├── hand_geometry.py    HSM Hand Slot, focus, chop, and finesse geometry
│   ├── normalization.py    retained real JAXMARL authority normalization
│   ├── preparation.py      sole observer-relative prepared boundary
│   ├── projection.py       evidence-bound Observer Replay Projection
│   └── state.py            replay-owned schemas, capacities, and sentinels
├── rules/
│   ├── connections.py      Prompt/Finesse connection and obligation geometry
│   ├── current_actions.py  shared current Play/Discard rule projection
│   └── early_game.py       downstream Early Game history classification
└── solving/
    ├── action_plan.py      action-local SolverPlan lowering
    ├── copy_matching.py    exact copy-capacity matching and support
    └── world_fold.py       selected/profiler exact physical world folds
```

Every package `__init__.py` is package identity only and exports nothing. The
transitional `_shared_core/` package and the replay-owned `domains.py` physical
solver are deleted; callers import the cohesive owner directly.

## Responsibility and interface map

| Responsibility | Sole owner and durable input |
| --- | --- |
| JAXMARL Boundary zero | `replay.normalization.boundary_zero_from_jaxmarl_state(state)` |
| Accepted Canonical Action ID | `replay.normalization.canonical_transition_from_action_id(archive, action_id)` |
| Profiler authority mask | `replay.normalization.JAXMARLHSMAdapter.project_legal_actions_archive` |
| Archive chronology and identity | `replay.archive.ArchiveReplay` over schemas in `replay.state` |
| Observer Replay Projection | private construction in `replay.projection` |
| Prepared Replay Boundary | `replay.preparation.prepare_observer_boundary(archive, request)` |
| Exact copy support | `solving.copy_matching`; never imported by `replay/` |
| Early Game physical classification | `rules.early_game.is_early_game(projection, target)` |
| Current action fold | `rules.current_actions`, using `solving.action_plan` and `solving.world_fold` |
| Final hierarchy | `projections.hierarchy` |

Both runtime compositions call `prepare_observer_boundary` once. The pipeline
then evaluates Early Game and physical semantics downstream from that prepared
value. Selected training retains one authority-legal action; profiling uses the
same replay/preparation ownership for each authority-legal candidate.

## Canonical normalization

`canonical_transition_from_action_id` has one action-geometry implementation:
`_normalize_action_geometry`. Eager execution adds authority validation before
calling that kernel; transformed execution calls the same kernel and represents
padding with a sentinel that the adapter does not replay. The action blocks,
HSM Hand Slot selection, relative clue target, clue value, Canonical Action ID,
and fixed scalar dtypes therefore cannot drift between eager and JIT execution.
The focused eager/JIT equivalence test covers Discard, Play, color clue, and
rank clue representatives.

## Privacy and behavior provenance

The projection clears every fixed-capacity checkpoint and transition suffix
after the request's evidence boundary and clears Stable Card births unavailable
at that boundary. Prepared values are consequently invariant to history added
later to the same archive.

Historical visible-card reconstruction is a mechanical movement of the mature
compiler's former `_source_observer_identity_domains` rule: an actor's own cards
use that actor's literal domains, while cards visible to the actor use only the
selected outer observer's Candidate Identity Mask. It does not forward the
archive's omniscient per-player remembered identities. This replaces the
unproven outer-observer singleton shortcut introduced by the first #228 pass.

Supported-seam tests prove that prepared values are invariant to still-hidden
Physical Card Identities, unavailable later evidence, and downstream convention
configuration. The preparation call rejects assumed convention compliance,
convention-derived assumptions, and Physical Truth Overlay as unsupported
inputs. The overlay remains profiler presentation data added after calculation.

## Permitted dependency direction

```text
real Game Authority
        ↓
replay.normalization → replay.archive → replay.projection → replay.preparation
                                                            ↓
                    history/rules compilation → solving → hierarchy projection
                                                            ↓
                                      selected | profiler projection
                                                            ↓
                              profiler report and supervision (profiler only)
```

The verified top-level import graph for the affected domain folders has no
runtime cycle. Its direct edges are:

```text
replay.state -> none
replay.hand_geometry -> contract
replay.archive -> contract, replay.hand_geometry, replay.state
replay.normalization -> contract, replay.archive, replay.state
replay.projection -> contract, replay.state
replay.copy_evidence -> contract, replay.projection
replay.preparation -> contract, replay.copy_evidence,
                      replay.projection, replay.state

solving.copy_matching -> contract
solving.action_plan -> contract, replay.preparation,
                       replay.projection, replay.state
solving.world_fold -> contract, replay.state,
                      solving.action_plan, solving.copy_matching

rules.early_game -> replay preparation/projection/evidence/geometry/state,
                    solving.copy_matching, contract
rules.connections -> contract
rules.current_actions -> compiler, contract, projections.hierarchy,
                         replay preparation/projection/state,
                         rules.connections, solving action-plan/world-fold
projections.hierarchy -> contract
history.chronology -> contract, program, replay.projection, solver
```

The graph was generated from the actual Python AST and reported 32 production
modules, 103 top-level internal edges, and zero runtime cycles. Type-checking
imports are excluded; there is no replay-owned local/lazy import into semantic
execution.

## Zero-residue disposition

| Pre-refactor or transitional surface | Final disposition |
| --- | --- |
| `_shared_core/physical.py` and replay `domains.py` | Deleted; exact matching is `solving.copy_matching`. |
| `_shared_core/plan.py` | Deleted; action lowering is `solving.action_plan`. |
| `_shared_core/solver.py` and its deleted `.physical` import | Deleted; world folds are `solving.world_fold` with a direct canonical matching import. |
| `_shared_core/analyzer.py` | Deleted; current rules are `rules.current_actions`. |
| `_shared_core/connections.py` | Deleted; connection geometry is `rules.connections`. |
| `_shared_core/history.py` | Deleted; chronology is `history.chronology`. |
| `_shared_core/hierarchy.py` | Deleted; final reduction is `projections.hierarchy`. |
| Root `focused_clues.py` | Deleted; literal geometry is `replay.hand_geometry`. |
| Root archive/preparation/workflow adapter owners | Deleted by the earlier #228 movement and remain absent. |
| Eager-only production history/scenario builders | Deleted; explicit Deck Order arrangement is test-owned `ReplayScenarioBuilder`. |
| Deleted production type aliases in workflow tests | Deleted; tests use `ReplayHistory` and `ReplayScenarioBuilder` by their real names. |
| Hanabi.live and synthetic HSM authority adapters | Deleted; not retained workflows under ADR 0023. |
| Retained JAXMARL adapters | Explicitly retained real Game Authority normalization for training/profiling only. |
| Reproduction verifier and physical oracle | Test-owned independent evidence; never a canonical runtime import. |

Searches of the actual tree find no `_shared_core`, deleted `.physical`,
`NormalizedHSMHistory`, or production `JAXMARLHSMAdapter` compatibility alias in
the repaired tests or production imports.

## Public exports

The H-Group package root exports only `HGroupRuntime` and `FollowViolation`.
The domain subpackage `__init__.py` files have no forwarding or re-export
behavior. The installed `hsm-profiler` command and its versioned structured
output remain the profiler process seam; private plans, folds, projections,
workers, and report models are not exported.

## Physical line report

Counts include comments and docstrings. The replay slice and newly moved
cohesive owners are:

| File | Physical lines | Longest function/method |
| --- | ---: | ---: |
| `replay/archive.py` | 904 | `initialize_archive`, 223 |
| `replay/copy_evidence.py` | 107 | `known_duplicate_identity_mask`, 46 |
| `replay/hand_geometry.py` | 91 | `select_focus_slot`, 41 |
| `replay/normalization.py` | 276 | `boundary_zero_from_jaxmarl_state`, 66 |
| `replay/preparation.py` | 253 | `_prepare_projected_boundary`, 94 |
| `replay/projection.py` | 348 | `build_observer_projection`, 99 |
| `replay/state.py` | 300 | `generation_id_from_game_seed_key`, 27 |
| `history/chronology.py` | 263 | `resolve_mistaken_actions`, 144 |
| `projections/hierarchy.py` | 68 | `project_action_hierarchy`, 27 |
| `rules/connections.py` | 404 | `compile_prompt_connections`, 124 |
| `rules/current_actions.py` | 656 | `_classify_action`, 135 |
| `rules/early_game.py` | 147 | `is_early_game`, 105 |
| `solving/action_plan.py` | 172 | `compile_action`, 73 |
| `solving/copy_matching.py` | 216 | `_matching_reachability`, 75 |
| `solving/world_fold.py` | 549 | `_fold_feasible_worlds`, 248 |
| `pipeline.py` | 605 | `_profile_telemetry_from_result`, 277 |
| `runtime.py` | 284 | `h_group_constraint_info`, 63 |
| `canonical_semantics.py` | 993 | `canonical_gtp`, 152 |

`replay/archive.py` has the only affected replay methods above 200 lines:
`initialize_archive` (223) is one Boundary-zero validation/allocation
transaction, and `_record_card_jax` (208) is one JAX-traceable atomic card
transition. `solving/world_fold.py::_fold_feasible_worlds` (248) is the shared
fixed-shape fold transaction over one action-local plan, and
`pipeline.py::_profile_telemetry_from_result` (277) is the profiler's single
same-solve telemetry projection. All four received cohesion review and remain
below the 300-line maximum.

The complete branch-level affected-file audit also reports two pre-existing
root semantic owners that remain outside the hard gate:

| File | Physical lines | Functions above 300 lines |
| --- | ---: | --- |
| `compiler.py` | 10,425 | 9 functions; maximum `_aggregate_projected_action_semantics`, 2,124 |
| `solver.py` | 7,513 | 3 functions; maximum `_enumerate_selected_program_with_work`, 635 |

These root owners are reported rather than omitted. Their semantic compilation
and exact-solver decomposition belongs to later PRD #227 vertical slices, but
their import rewiring makes the branch-level #228 hard physical-size criterion
not yet numerically satisfied.

## Validation evidence

- `test_workflow_adapters.py`: 15 passed, covering normalization equivalence,
  replay chronology/identity, Grounded Repairs, terminal state, and all privacy
  clauses.
- Short selected-action node:
  `test_boundary_zero_blind_play_violates_in_selected_action_training` passed.
- Installed-profiler node:
  `test_compaction_chronology_blind_play_violates_in_installed_profiler` passed
  against schema version 5.
- The combined profiler-plus-all-legal-selected parity node completed its
  profiler command but the pytest process was terminated by Sandcastle memory
  pressure with exit 137; it was not rerun again as an unsafe aggregate-like
  workload.
