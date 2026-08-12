# H-Group issue #228 replay and preparation inventory

This is the final architecture and zero-residue evidence for PRD #227,
vertical slice 1. Selected-action training and the installed `hsm-profiler`
command remain the only supported runtime pathways.

## Final folder tree and module map

```text
h_group/replay/
├── __init__.py        package identity only; no forwarding exports
├── archive.py         accepted-transition reduction, registry, terminal state, repairs
├── copy_evidence.py   public copy reachability and observer-known multiplicity evidence
├── domains.py         Candidate Identity Masks, copy capacities, and exact support
├── hand_geometry.py   HSM Hand Slot, chop, finesse-position, and literal focus geometry
├── normalization.py   retained JAXMARL reset, action, and legal-mask normalization
├── preparation.py     sole archive-to-Prepared Replay Boundary operation
├── projection.py      private Observer Replay Projection and privacy pruning
└── state.py           generation, transition, registry, boundary, and archive schemas
```

The small semantic-consumer interface is
`preparation.prepare_observer_boundary(archive, request)`. It privately creates
the Observer Replay Projection and the prepared boundary; the projected-only
builder and projection builder are private and have no parallel caller. Both
training and profiling call this operation in `runtime.py` before semantic
execution. Boundary zero reaches it with the same request and an empty accepted
transition prefix.

`ArchiveReplay` is the only accepted-transition, Stable Card Registry,
terminal-state, Replay Boundary, and Grounded Repair reducer. The retained
`JAXMARLHSMAdapter` only normalizes supported profiler authority inputs and
delegates reduction to that owner. Selected training calls the same
`canonical_transition_from_action_id` normalizer and `ArchiveReplay` reducer.

Permitted dependency direction is:

```text
state + fixed HSM contract
    -> hand_geometry
    -> archive
    -> normalization

state -> projection -> copy_evidence -> preparation
                         domains ------^
archive -------------------------------> preparation composition
preparation -> chronological/action compilation -> exact solving -> projection
```

Preparation owns the moved exact copy-support kernel required to prepare
Candidate Identity Masks; archive and normalization do
not import or invoke compilation, physical or semantic solving, hierarchy,
profiling, supervision, or presentation. Replay has no import back from
`canonical_semantics`, no lazy imports, and no dependency cycle. Semantic code
can receive `ObserverReplayProjection` only inside `PreparedReplayBoundary`;
it cannot construct a projection from `HSMArchiveState`.

## Canonical owners and deleted residue

| Surface | Final disposition |
| --- | --- |
| JAXMARL reset state | Sole retained real authority adapter in `replay.normalization.boundary_zero_from_jaxmarl_state`. |
| Accepted JAXMARL/Canonical Action ID | Sole normalizer `canonical_transition_from_action_id`; eager and traced bodies implement the same geometry for their execution contexts. |
| Profiler legal actions | Retained `JAXMARLHSMAdapter.project_legal_actions_archive`, which pads the real authority mask without inferring legality. |
| Hanabi.live HSM adapter | Deleted. Hanabi.live is not one of ADR 0023's HSM pathways, so its event buffer, suit/rank translator, provenance carrier, lifecycle state, legal-action translator, and dependency on `hanabi_live` were obsolete production residue. |
| Synthetic/test history adapter | Deleted from production. Explicit Deck Order construction and the convenience history carrier now live in `tests/.../replay_fixtures.py`. |
| Archive Generation and Stable Card Registry | Sole schemas in `replay.state`; sole reducer in `replay.archive.ArchiveReplay`. |
| Literal clue facts and hand geometry | Sole owners `archive.py` and `hand_geometry.py`; the displaced root `focused_clues.py` is deleted. |
| Public copy reachability and duplicate evidence | Moved without formula changes from `canonical_semantics.py` to `copy_evidence.py`; the duplicate semantic owner is deleted. |
| Candidate domains and exact copy support | Moved without algorithm changes from transitional `_shared_core/physical.py` to `domains.py`; the displaced shared-core owner is deleted. |
| Observer Replay Projection | Private construction in `projection.py`; draw order and scalar Physical Card Identity are absent. Per-seat remembered identities are pruned unless the outer observer independently has singleton evidence at the same checkpoint. |
| Prepared Replay Boundary | Sole callable path `prepare_observer_boundary`; current observers, historical actors, and boundary zero share its private projected-boundary implementation. |
| Physical Truth Overlay | Profiler host presentation only; absent from archive-to-semantic schemas and preparation inputs. |
| Reproduction verifier and physical oracle | Test-owned independent evidence only; never imported by canonical runtime. |

Previously deleted root owners remain deleted: `archive.py`,
`observer_preparation.py`, and `workflow_adapters.py`. This pass additionally
deletes `focused_clues.py`, the Hanabi.live normalization route, production
`ArchiveProvenance`, `NormalizedHSMHistory`, `JAXMARLStepNormalization`, the
explicit-Deck-Order production builder, live-event buffering, live legal-mask
translation, test-only eager action/history methods, and the public
projected-only preparation route. No fallback, translator, comparison route,
compatibility alias, dormant adapter, or alternate boundary-zero carrier
remains.

## Public exports and structural checks

The durable external H-Group package exports remain exactly `HGroupRuntime`
and `FollowViolation`. `replay/__init__.py` exports nothing and cannot serve as
a forwarding facade. Callers import the cohesive owner they compose; no module
imports another module's underscored implementation. There is no `core`,
`common`, `helpers`, `utils`, `models`, `engine`, or replay aggregate, and the
folder contains no arbitrary line-range shards or re-export chain.

## Physical line report

Counts include comments and docstrings. Every affected handwritten production
file is below 1,000 physical lines.

| File | Lines |
| --- | ---: |
| `replay/__init__.py` | 1 |
| `replay/hand_geometry.py` | 91 |
| `replay/copy_evidence.py` | 107 |
| `replay/domains.py` | 263 |
| `replay/normalization.py` | 268 |
| `replay/projection.py` | 279 |
| `replay/state.py` | 300 |
| `replay/preparation.py` | 364 |
| `replay/archive.py` | 904 |

Every function and method is listed below by physical span (decorators are not
present on these functions). Nested JAX bodies are reported independently.

| Module | Function or method | Lines |
| --- | --- | ---: |
| `archive` | `ArchiveReplay.initialize_archive` | 223 |
| `archive` | `ArchiveReplay._record_card_jax` | 208 |
| `archive` | `ArchiveReplay.admit_grounded_repair` | 157 |
| `archive` | `ArchiveReplay._record_clue_jax` | 150 |
| `archive` | `ArchiveReplay.replay_boundary` | 60 |
| `archive` | `ArchiveReplay.grounded_identity_domain` | 33 |
| `archive` | `ArchiveReplay.record_transition` | 28 |
| `copy_evidence` | `known_duplicate_identity_mask` | 46 |
| `copy_evidence` | `unreachable_identity_mask` | 39 |
| `domains` | `_matching_reachability` | 75 |
| `domains` | `matching_solution` | 61 |
| `domains` | `copy_supported_identity_membership` | 38 |
| `domains` | `matching_feasible` | 22 |
| `domains` | nested `support_cell` | 17 |
| `domains` | nested `support_identity` | 12 |
| `domains` | nested `assign_identity` | 18 |
| `domains` | nested `recover_identity` | 25 |
| `hand_geometry` | `select_focus_slot` | 41 |
| `hand_geometry` | `select_chop_slot` | 20 |
| `hand_geometry` | `select_finesse_position_slot` | 17 |
| `normalization` | `boundary_zero_from_jaxmarl_state` | 66 |
| `normalization` | `canonical_transition_from_action_id` | 56 |
| `normalization` | `_canonical_transition_from_action_id_jax` | 50 |
| `normalization` | `JAXMARLHSMAdapter.project_legal_actions_archive` | 22 |
| `normalization` | `JAXMARLHSMAdapter.record_action_archive` | 20 |
| `normalization` | `_transition` | 19 |
| `normalization` | `JAXMARLHSMAdapter.__init__` | 2 |
| `preparation` | `_is_early_game` | 119 |
| `preparation` | nested `classify_prior` | 94 |
| `preparation` | `_prepare_projected_boundary` | 94 |
| `preparation` | nested `classify_discard` | 81 |
| `preparation` | `_remaining_identity_counts` | 41 |
| `preparation` | `prepare_observer_boundary` | 16 |
| `preparation` | `_known_trash` | 15 |
| `projection` | `build_observer_projection` | 74 |
| `projection` | `observer_identity_domains` | 45 |
| `projection` | `_observer_identity_domains_by_boundary` | 26 |
| `state` | `generation_id_from_game_seed_key` | 27 |

The two methods over 200 lines received cohesion review. `initialize_archive`
is one atomic Boundary-zero validation/allocation transaction: exposing a
partial allocator would create an invalid archive state. `_record_card_jax` is
one JAX-traceable play/discard reduction whose hand, registry, token, draw,
terminal, memory, and chronology updates must commit together. Both are below
the unwaivable 300-line maximum; every other function is below 200 lines.

## Behavioral evidence

`test_workflow_adapters.py` validates traced Canonical Action normalization,
chronology, Stable Card movement, Grounded Repair admission, terminal identity,
and the outer-observer hidden-identity privacy invariant. The latter uses two
physical Deck Orders that differ only in still-hidden truth and requires the
entire prepared boundary pytrees to remain equal. Existing selected-action and
installed-profiler scenarios remain the supported semantic acceptance seams;
the test-owned replay builder only arranges explicit histories through the
canonical normalizer and reducer.
