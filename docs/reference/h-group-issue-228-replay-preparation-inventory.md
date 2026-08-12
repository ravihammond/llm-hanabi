# H-Group issue #228 replay and preparation inventory

This inventory describes the current repair tree for PRD #227 vertical slice 1. The
selected-action training API and the installed `hsm-profiler` command remain
the only supported runtime pathways.

## Current affected folder tree

```text
h_group/
├── history/
│   └── chronology.py       chronological Source program construction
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
│   ├── early_game.py       downstream Early Game history classification
│   └── hierarchy.py        rule-owned Follow/Violation hierarchy reduction
└── solving/
    ├── action_plan.py      action-local SolverPlan lowering
    ├── copy_matching.py    exact copy-capacity matching and support
    ├── domains.py          solver-owned domains and cardinality relations
    └── world_fold.py       selected/profiler exact physical world folds
```

Every package `__init__.py` is package identity only and exports nothing. The
transitional `_shared_core/` package and the replay-owned `domains.py` physical
solver are deleted; callers import the cohesive owner directly.

The tree is not the parent PRD's final architecture while the explicitly listed
root owners and dependency-direction violations remain.

## Responsibility and interface map

| Responsibility | Sole owner and durable input |
| --- | --- |
| JAXMARL Boundary zero | `replay.normalization.boundary_zero_from_jaxmarl_state(state)` |
| Accepted Canonical Action ID | `replay.normalization.canonical_transition_from_action_id(archive, action_id)` |
| Profiler authority mask | `replay.normalization.JAXMARLHSMAdapter.project_legal_actions_archive` |
| Archive chronology and identity | `replay.archive.ArchiveReplay` over schemas in `replay.state` |
| Observer Replay Projection | private construction in `replay.projection` |
| Prepared Replay Boundary | `replay.preparation.prepare_observer_boundary(archive, request)`, including current and historical actor rows |
| Solver domain relations | `solving.domains.physical_domains_from_boundary(boundary)` |
| Exact copy support | `solving.copy_matching`; never imported by `replay/` |
| Early Game physical classification | `rules.early_game.is_early_game(boundary, target)` consumes prepared historical rows |
| Width-one Play/Discard semantic projection | `rules.current_actions.select_action_semantics(result, action_id)`; the root compiler no longer owns or exports this rule schema |
| Selected terminal/reset transition | `runtime.advance_h_group_lane_with_reset(...)` retains the completed lane before activating replacement Boundary zero |
| Current action fold | `rules.current_actions`, using `solving.action_plan` and `solving.world_fold` |
| Final hierarchy | `rules.hierarchy` |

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
compiler's former `_source_observer_identity_domains` rule. Projection now
materializes `observer_identity_mask_by_boundary` for every boundary and seat;
preparation turns those masks into actor hand geometry, Candidate Identity
Masks, Literal Facts, Grounded Facts, copy multiplicities, and Trash evidence.
An actor's own cards use that actor's literal domains, while cards visible to
the actor use only the selected outer observer's Candidate Identity Mask. The
compiler helper and Early Game reconstruction were deleted. Convention-derived
effective masks remain a later semantic overlay and are not replay evidence.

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
                       replay.projection, replay.state, solving.domains
solving.domains -> contract, replay.preparation
solving.world_fold -> contract, replay.state,
                      solving.action_plan, solving.copy_matching

rules.early_game -> replay preparation/geometry/state,
                    solving.copy_matching, contract
rules.connections -> contract
rules.current_actions -> contract, rules.hierarchy,
                         replay preparation/projection/state,
                         rules.connections, solving action-plan/world-fold
rules.hierarchy -> contract
history.chronology -> contract, program, replay.projection, solver
```

The graph was generated from the actual Python AST and reported 33 production
modules, 104 top-level internal edges, and zero top-level runtime cycles. Type-checking
imports are excluded; there is no replay-owned local/lazy import into semantic
execution.

This is not yet affirmative dependency-direction evidence for the parent PRD.
The implemented graph still has two named structural violations:

- `history/chronology.py` imports exact-solving implementation from root
  `solver.py`;
- the transitional `solving/` folder does not match PRD #227's normative
  `solver/` owner and cannot be renamed while root `solver.py` remains.

Removing those edges requires the cohesive compiler/solver/contract
decomposition described below. Acyclicity alone does not waive direction,
ownership, or private reach-through requirements.

## Itemized zero-residue disposition

| Pre-refactor or transitional surface | Final disposition |
| --- | --- |
| Transitional `_shared_core/physical.py` | Deleted; exact matching is `solving.copy_matching`. |
| Transitional replay-owned solver `domains.py` | Deleted; the new `solving/domains.py` owns only the retained solver schemas and lowering, not replay behavior. |
| `_shared_core/plan.py` | Deleted; action lowering is `solving.action_plan`. |
| `_shared_core/solver.py` and its deleted `.physical` import | Deleted; world folds are `solving.world_fold` with a direct canonical matching import. |
| `_shared_core/analyzer.py` | Deleted; current rules are `rules.current_actions`. |
| `_shared_core/connections.py` | Deleted; connection geometry is `rules.connections`. |
| `_shared_core/history.py` | Deleted; chronology is `history.chronology`. |
| `_shared_core/hierarchy.py` | Deleted; final reduction is `rules.hierarchy`; the transitional `projections/` package is also deleted. |
| Root `focused_clues.py` | Deleted; literal geometry is `replay.hand_geometry`. |
| Root archive reducer | Deleted by the earlier #228 movement; sole owner is `replay/archive.py`. |
| Root Observer Replay Projection | Deleted by the earlier #228 movement; sole owner is `replay/projection.py`. |
| Root current-observer preparation | Deleted by the earlier #228 movement; sole owner is `replay/preparation.py`. |
| Root historical `_source_observer_identity_domains` | Deleted in this repair; its mature observer rule moved to `replay/projection.py`. |
| `rules/early_game.py` historical hand/domain/copy reconstruction | Deleted; it consumes `PreparedActorBoundaries`. |
| Compiler historical root hand geometry reconstruction | Deleted; chronological compilation consumes `PreparedActorBoundaries`. Exact Knowledge Frame solving remains solver-owned downstream. |
| Root selected-action semantic narrowing | Deleted; `rules.current_actions` owns the width-one schema and projection used by current Play/Discard classification. |
| Boundary-zero preparation route | Deleted earlier; boundary zero is row zero of `PreparedActorBoundaries`. |
| Eager-only production history/scenario builders | Deleted; explicit Deck Order arrangement is test-owned `ReplayScenarioBuilder`. |
| Deleted production type aliases in workflow tests | Deleted; tests use `ReplayHistory` and `ReplayScenarioBuilder` by their real names. |
| Hanabi.live and synthetic HSM authority adapters | Deleted; not retained workflows under ADR 0023. |
| Retained JAXMARL adapters | Explicitly retained real Game Authority normalization for training/profiling only. |
| Reproduction verifier and physical oracle | Test-owned independent evidence; never a canonical runtime import. |
| Replay-owned `CardinalityRelations` schema | Relocated to `solving/domains.py`. |
| Replay-owned `PhysicalDomains` schema | Relocated to `solving/domains.py`. |
| Solver cardinality allocator | `physical_domains_from_boundary`; constructed only when action-local solving lowers prepared evidence. |
| Deleted preparation diagnostics/caches/proof rows | None existed on this branch; searches find no preparation-owned diagnostic, cache, allocator, or proof-row carrier. |
| Deleted adapter compatibility imports | `NormalizedHSMHistory`, live/synthetic production adapters, and workflow aliases remain absent. |
| Workflow test `_record_compiled` choreography | Deleted; JIT normalization/replay uses retained `JAXMARLHSMAdapter.record_action_archive`. |
| Workflow private preparation-layout assertions | Deleted; Stable Card Registry evidence now resolves generation-scoped Replay Boundaries through `ArchiveReplay.replay_boundary` and observes one ID across Hand, Firework, Discard, and unborn-deck states. |
| Former manual unrelated-generation terminal test | Replaced by `advance_h_group_lane_with_reset` evidence over the completed and active selected-runtime lanes. |

Searches of the actual tree find no `_shared_core`, deleted `.physical`,
`NormalizedHSMHistory`, `_source_observer_identity_domains`, or duplicate
historical preparation in rules. `JAXMARLHSMAdapter` is retained as the real
JAXMARL normalization adapter, not as a compatibility alias.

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
| `replay/preparation.py` | 309 | `_prepare_projected_boundary`, 141 |
| `replay/projection.py` | 348 | `build_observer_projection`, 119 |
| `replay/state.py` | 300 | `generation_id_from_game_seed_key`, 27 |
| `history/chronology.py` | 263 | `resolve_mistaken_actions`, 144 |
| `rules/hierarchy.py` | 68 | `project_action_hierarchy`, 27 |
| `rules/connections.py` | 404 | `compile_prompt_connections`, 124 |
| `rules/current_actions.py` | 735 | `_classify_action`, 134 |
| `rules/early_game.py` | 127 | `is_early_game`, 90 |
| `solving/action_plan.py` | 173 | `compile_action`, 73 |
| `solving/copy_matching.py` | 216 | `_matching_reachability`, 75 |
| `solving/domains.py` | 93 | `physical_domains_from_boundary`, 38 |
| `solving/world_fold.py` | 549 | `_fold_feasible_worlds`, 248 |
| `pipeline.py` | 621 | `_profile_telemetry_from_result`, 277 |
| `runtime.py` | 361 | `advance_h_group_lane_with_reset`, 61 |
| `wrapper.py` | 236 | `HGroupWrapper.step`, 87 |
| `canonical_semantics.py` | 993 | `canonical_gtp`, 152 |

`replay/archive.py` has the only affected replay methods above 200 lines:
`initialize_archive` (223) is one Boundary-zero validation/allocation
transaction, and `_record_card_jax` (208) is one JAX-traceable atomic card
transition. `solving/world_fold.py::_fold_feasible_worlds` (248) is the shared
fixed-shape fold transaction over one action-local plan, and
`pipeline.py::_profile_telemetry_from_result` (277) is the profiler's single
same-solve telemetry projection. All four received cohesion review and remain
below the 300-line maximum.

The companion
[`h-group-issue-228-physical-line-report.md`](h-group-issue-228-physical-line-report.md)
lists every function, nested function, and method in every affected production
file, including the unresolved root owners. It supersedes the former
longest-symbol-only evidence.

The complete branch-level affected-file audit also reports two pre-existing
root semantic owners that remain outside the hard gate:

| File | Physical lines | Functions above 300 lines |
| --- | ---: | --- |
| `compiler.py` | 10,308 | 9 functions; maximum `_aggregate_projected_action_semantics`, 2,124 |
| `solver.py` | 7,513 | 3 functions; maximum `_enumerate_selected_program_with_work`, 635 |
| `contract.py` | 1,121 | no function above 300; maximum `empty_hsm_profile_telemetry`, 216 |

These root owners are reported rather than omitted. They remain unresolved
against #228's retroactive physical architecture gate: `compiler.py`,
`solver.py`, and `contract.py` exceed 1,000 lines, and compiler/solver contain
functions above 300. Safely decomposing the mature semantic compiler, exact
solver, and omnibus contract requires the later behavioral slices of PRD #227;
an arbitrary line split in this repair would violate the same acceptance
contract. This is the residual architectural blocker, not a claim of
compliance.

## Supported-seam preservation corpus

Behavioral preservation is attached to the two PRD-approved seams rather than
the private `PreparedActorBoundaries` table. The former
`test_prepared_boundary_contains_historical_actor_relative_rows` field/index
test is deleted. Historical actors are observed through selected classification
and the installed profiler's structured classifications in the Prompt, Finesse,
retraction, and compaction scenarios.

| Preserved clause | Supported-seam evidence |
| --- | --- |
| 2–5 players and Boundary zero | `test_supported_topologies_preserve_boundary_zero_selected_classification` |
| Follow-only | matching-supported Play, post-opening chop Discard, dead-suit and duplicate-copy Trash, direct Play/Save clues, Prompt/Finesse responses |
| Violation-only | blind Play, Early Game clue veto, failed Prompt prerequisite, retracted Finesse, Bad Touch, static MCVP veto |
| Neither | the checked-in two-seam semantic anchor `unclassified-legal-action-is-neither`; no non-acting row is misrepresented as an action classification |
| Impossible both | `_evaluate_selected_action` rejects both for every selected scenario; installed-profiler catalogue checks also reject both |
| Chronology and historical actors | compaction privacy, Prompt/Finesse prerequisites and responses, effective-gotten, fixed-point retraction, and selected/profiler parity scenarios |
| Observer privacy | hidden current-actor truth, clue-giver truth, unrelated Finesse-owner truth, later-evidence suffix masking, downstream convention configuration, and display-only overlay rejection |
| Replay identity and Stable Card Registry | generation-scoped Replay Boundary lookup observes Stable Card IDs across Hand, Firework, Discard, slot compaction, and unborn deck state; canonical transition identity, untouched-lane archive equality, terminal pre-reset retention, and generation-scoped repairs |
| Grounded Facts and Grounded Repairs | physically consistent admission/rejection and selected matching-supported Play |
| Rule/history corpus | Play, waiting Play, Discard, Trash, chop, dead suit, duplicate copies, Early Game, direct clues, focused Saves, Good Touch, Save Principle, Tempo/MCVP, Prompt/Finesse, Connections/Obligations, readiness/response, effective-gotten, chronological Sources, and Mistaken Action retraction |

The independent physical oracle retains explicit infeasible-copy, cardinality,
matching, supported-witness, and query cases. The deleted selected-workflow
fixture attempted to create an infeasible state by admitting a Grounded Repair
that excluded authority-validated Physical Card Identity; replay correctly
rejects that arrangement, so it was not valid supported-seam evidence.

## Executed validation

- `test_workflow_adapters.py`: six focused cases pass, covering eager/JIT
  normalization, generation-scoped Replay Boundary identity, Stable Card
  Registry zones and slot movement, and Grounded Repair admission without
  importing private preparation/request types or asserting prepared tables.
- `test_selected_action_training_keeps_multiple_games_independent`: passed as a
  bounded deterministic two-lane selected-action test. Advancing one lane does
  not alter the other lane's width-one Follow/Violation result; no outer
  environment `vmap` or long compilation is required.
- `test_selected_runtime_reports_terminal_generation_before_reset`: passed
  through the supported wrapper `info` output. Its RED exposed eager
  initialization of a replacement archive on nonterminal steps; GREEN confines
  initialization to the reset branch and reports the retained three-transition
  terminal generation before replacement.
- `test_recorded_action_chronology_reaches_selected_action_training` and
  `test_boundary_zero_grounded_selected_card_remains_physically_feasible`
  passed independently on current HEAD.
- `test_supported_topologies_preserve_boundary_zero_selected_classification`
  passed on current HEAD as four independent short invocations for 2, 3, 4,
  and 5 players.
- A current-HEAD installed `hsm-profiler` Boundary-zero command completed
  successfully with 12 legal classifications and no both-true row. The prior
  committed three-transition command evidence remains unchanged.
- The former outer-`vmap` multi-game node and its non-acting-row assertion were
  deleted because non-acting rows are not selected-action classifications. The
  bounded two-lane replacement above supplies lane-independence evidence at the
  approved selected-action seam.
- `test_compaction_chronology_does_not_expose_current_actors_hidden_truth`
  exceeded the 90-second short-JAX window and was terminated without a result.
  This exact current-HEAD privacy node remains the necessarily long JAX gap;
  no aggregate or expensive replacement was run.
