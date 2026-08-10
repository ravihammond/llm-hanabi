# H-Group issue #228 replay and preparation inventory

This inventory records the canonical owners and deleted residue for PRD #227,
vertical slice 1. The two supported acceptance seams remain selected-action
training and the installed `hsm-profiler` command.

## Final folder tree and responsibilities

```text
h_group/replay/
├── __init__.py       package identity only; no forwarding exports
├── archive.py        accepted-transition reduction, terminal state, repairs
├── normalization.py  retained JAXMARL and Hanabi.live authority adapters
├── preparation.py    one observer-relative prepared-boundary operation
├── projection.py     Observer Replay Projection and legal evidence domains
└── state.py          archive identity, registry, transition, and state schemas
```

`state` is the leaf schema owner. `archive` depends on `state`;
`normalization` depends on `archive` and `state`; `projection` depends on
`state`; and `preparation` depends on `projection`. Semantic composition may
import `projection` and `preparation`. No archive or normalization module
imports runtime, compilation, solving, hierarchy, profiling, supervision, or
presentation. The resulting module graph is directional and has no lazy import.

The durable external H-Group package exports remain exactly `HGroupRuntime` and
`FollowViolation`. The replay package deliberately has no forwarding exports;
internal composition and focused tests import the owning module directly.

## Canonical owners and deleted residue

| Surface | Resolution |
| --- | --- |
| JAXMARL accepted actions | Retained in `replay.normalization.JAXMARLHSMAdapter` as a real Game Authority adapter. It normalizes an authority-legal action once to a Canonical Action ID and Canonical Transition. |
| Hanabi.live accepted actions | Retained in `replay.normalization.HanabiLiveHSMAdapter` as a real Game Authority adapter. Transport-specific seats, card IDs, suits, and ranks normalize onto the same canonical action geometry before replay. |
| Synthetic or test-only production authority adapters | Deleted by the earlier workflow contraction; none is retained by this slice. |
| Canonical Action ID chronology | Retained as `replay.state.CanonicalTransition.action_id` and `HSMArchiveState.transition_action_id`. Historical semantics consume this normalized fact directly. |
| Archive Generation and Stable Card Registry | Retained in `replay.state`; the registry remains embedded in the fixed-shape `HSMArchiveState` rather than duplicated in a parallel carrier. |
| Replay Boundary, accepted-transition reduction, Grounded Repair admission, and terminal state | Retained solely by `replay.archive.ArchiveReplay`. It has no compiler, solver, hierarchy, profiler, or presentation method or import. |
| Observer Replay Projection | Retained in `replay.projection` as the only archive-derived semantic input. It omits draw order and scalar Physical Card Identity. `observer_identity_domains` is the single Observer-Legal Evidence operation used for outer observers and historical actors. |
| Observer-relative Replay Boundary preparation | Retained by `replay.preparation.prepare_replay_boundary`, producing `PreparedReplayBoundary` for both runtime compositions. Historical preparation uses the same replay-maintained literal domains and visible-copy calculation. |
| Boundary zero | Retained as `target_boundary == 0` through ordinary projection and preparation. There is no separate Boundary-zero compiler, result, capacity, or adapter. |
| Replay-to-semantic ownership cycle | Deleted. Runtime and pipeline compose replay with semantics; replay archive ownership never invokes semantic execution. Imports are direct rather than lazy workarounds. |
| Current and historical compilation | Retained downstream of `PreparedReplayBoundary` and `ObserverReplayProjection`; neither receives `HSMArchiveState` or Physical Truth Overlay. |
| Physical Truth Overlay | Retained only in profiler host report construction after observer-relative calculation; it is absent from replay projection and prepared-boundary schemas. |
| Reproduction-only verifier and independent physical oracle | Retained outside canonical runtime ownership and never imported as a production fallback. |

The displaced root files `archive.py`, `observer_preparation.py`, and
`workflow_adapters.py` are deleted. Replay-owned `BoundaryZeroGame`,
`CanonicalTransition`, `GroundedRepair`, `HSMArchiveState`, Replay Boundary,
and Observer Replay Projection schemas no longer live in the root contract or
a detached shared bucket. No compatibility alias, re-export facade, translator,
fallback, comparison route, synthetic adapter, or dormant backup is retained.

## Physical size report

Counts include comments and docstrings.

| File | Physical lines |
| --- | ---: |
| `replay/__init__.py` | 1 |
| `replay/archive.py` | 904 |
| `replay/normalization.py` | 789 |
| `replay/preparation.py` | 348 |
| `replay/projection.py` | 157 |
| `replay/state.py` | 193 |

No function or method exceeds 300 physical lines. Two methods exceed 200 lines:

- `ArchiveReplay.initialize_archive` is 223 lines. It is one atomic Boundary-zero
  validation and fixed-shape allocation transaction; splitting allocation from
  validation would create an independently callable partial archive state.
- `ArchiveReplay._record_card_jax` is 208 lines. It is one JAX-traceable physical
  play/discard reduction whose updates must remain one synchronized archive
  transaction; its clue counterpart is already independently decomposed.

## Behavioral evidence

`test_workflow_adapters.py` exercises cross-authority normalization parity,
compiled Canonical Action ID chronology, Stable Card movement, clue facts,
terminal behavior, and Grounded Repair admission through the retained adapter
seam. Observer privacy evidence remains at supported selected-action seams in
`test_compaction_chronology_does_not_expose_current_actors_hidden_truth`,
`test_ready_play_is_independent_of_hidden_focus_truth_in_selected_training`,
`test_prompt_ownership_ignores_clue_giver_hidden_truth`, and
`test_finesse_response_ignores_unrelated_owner_hidden_truth`. Physical Truth
Overlay construction remains host-side after semantic calculation and has no
field in either replay semantic input.
