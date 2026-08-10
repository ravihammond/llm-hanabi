# H-Group issue #228 replay and preparation inventory

This inventory records the canonical owners and deleted residue for PRD #227,
vertical slice 1. The two supported acceptance seams remain selected-action
training and the installed `hsm-profiler` command.

| Surface | Resolution |
| --- | --- |
| JAXMARL accepted actions | Retained in `workflow_adapters.JAXMARLHSMAdapter` as a real Game Authority adapter. It normalizes an authority-legal action once to a Canonical Action ID and Canonical Transition. |
| Hanabi.live accepted actions | Retained in `workflow_adapters.HanabiLiveHSMAdapter` as a real Game Authority adapter. Transport-specific seats, card IDs, suits, and ranks normalize onto the same canonical action geometry before replay. |
| Synthetic or test-only production authority adapters | Deleted by the earlier workflow contraction; none is retained by this slice. |
| Canonical Action ID chronology | Retained as `CanonicalTransition.action_id` and `HSMArchiveState.transition_action_id`. Historical semantics consume this normalized fact directly. The displaced transition-to-action inverse was deleted. |
| Archive Generation, Replay Boundary, Stable Card Registry, accepted-transition reduction, Grounded Repair admission, and terminal state | Retained solely by `archive.ArchiveReplay` and `HSMArchiveState`. `ArchiveReplay` has no compiler, solver, hierarchy, profiler, or presentation method or import. |
| Observer Replay Projection | Retained as the only archive-derived semantic input. It omits draw order and scalar Physical Card Identity and exposes evidence-pruned Candidate Identity Masks. |
| Observer-relative Replay Boundary preparation | Retained solely by `observer_preparation.prepare_replay_boundary`, producing `PreparedReplayBoundary` for both runtime compositions. The implementation was moved out of the transitional `_shared_core` package. |
| Boundary zero | Retained as `target_boundary == 0` through ordinary projection, preparation, chronological compilation, and semantic projection. Dedicated Boundary-zero frame, cardinality, chronological, semantic, action-license, and result-projection functions and flags were deleted. |
| Replay-to-semantic ownership cycle | Deleted. Semantic composition lives in `runtime`/`pipeline`; replay no longer stores static semantic shapes or calls selected/profiler evaluation. Pipeline imports are direct rather than lazy cycle workarounds. |
| Current and historical compilation | Retained downstream of `PreparedReplayBoundary` and `ObserverReplayProjection`; neither receives `HSMArchiveState` or Physical Truth Overlay. |
| Physical Truth Overlay | Retained only in profiler host report construction after observer-relative calculation; it is absent from replay projection and prepared-boundary schemas. |
| Reproduction-only verifier and independent physical oracle | Retained outside canonical runtime ownership and never imported as a production fallback. |

No compatibility alias for `ArchiveReplaySpine`, displaced Boundary-zero entry
point, translator, fallback, comparison route, or dormant backup is retained.
