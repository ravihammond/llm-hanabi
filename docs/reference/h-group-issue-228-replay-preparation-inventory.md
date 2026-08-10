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
| Observer Replay Projection | Retained as the only archive-derived semantic input. It omits draw order and scalar Physical Card Identity. `archive.observer_identity_domains` is the single Observer-Legal Evidence operation used for both the outer observer and historical actors. |
| Observer-relative Replay Boundary preparation | Retained by `observer_preparation.prepare_replay_boundary`, producing `PreparedReplayBoundary` for both runtime compositions. Historical preparation selects the same replay-maintained literal domains and shared visible-copy calculation instead of reconstructing clue history or copy evidence. The implementation was moved out of the transitional `_shared_core` package. |
| Boundary zero | Retained as `target_boundary == 0` through ordinary projection, preparation, chronological compilation, and semantic projection. Dedicated Boundary-zero frame, cardinality, chronological, semantic, action-license, and result-projection functions and flags were deleted. |
| Replay-to-semantic ownership cycle | Deleted. Semantic composition lives in `runtime`/`pipeline`; replay no longer stores static semantic shapes or calls selected/profiler evaluation. Pipeline imports are direct rather than lazy cycle workarounds. |
| Current and historical compilation | Retained downstream of `PreparedReplayBoundary` and `ObserverReplayProjection`; neither receives `HSMArchiveState` or Physical Truth Overlay. |
| Physical Truth Overlay | Retained only in profiler host report construction after observer-relative calculation; it is absent from replay projection and prepared-boundary schemas. |
| Reproduction-only verifier and independent physical oracle | Retained outside canonical runtime ownership and never imported as a production fallback. |

No compatibility alias for `ArchiveReplaySpine`, displaced Boundary-zero entry
point, translator, fallback, comparison route, or dormant backup is retained.

Privacy evidence crosses the supported selected-action seam in
`test_compaction_chronology_does_not_expose_current_actors_hidden_truth`,
`test_ready_play_is_independent_of_hidden_focus_truth_in_selected_training`,
`test_prompt_ownership_ignores_clue_giver_hidden_truth`, and
`test_finesse_response_ignores_unrelated_owner_hidden_truth`. Grounded evidence
availability and exact Candidate Identity Masks are independently checked by
`test_selected_action_training_matches_bounded_physical_oracle`. Physical Truth
Overlay construction remains host-side in profiler report construction after
the semantic result has synchronized and has no field in either semantic input.
