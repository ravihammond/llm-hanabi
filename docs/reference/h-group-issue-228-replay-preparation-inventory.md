# H-Group issue #228 final replay and preparation inventory

Generated from immutable branch point c1bb4772f9657738bb0c91b5732467bfe7e7b753. The architecture, line, and zero-residue generators are executable hard gates; this document summarizes their final factual inventories without substituting report shape for behavioral tests.

## Final production tree

    h_group/
      __init__.py
      _runtime_shapes.py
      _shared_core/__init__.py
      _shared_core/analyzer.py
      _shared_core/clue_availability.py
      _shared_core/connections.py
      _shared_core/hierarchy.py
      _shared_core/history.py
      _shared_core/physical.py
      _shared_core/plan.py
      _shared_core/solver.py
      canonical_semantics.py
      compiler.py
      config.py
      contract.py
      focused_clues.py
      outcomes.py
      physical_semantics.py
      pipeline.py
      profile.py
      profile_protocol.py
      profile_supervisor.py
      profile_worker.py
      profiler/__init__.py
      profiler/catalogue.py
      profiler/inspection.py
      profiler/report.py
      profiler/run.py
      profiler/structured.py
      profiler/terminal.py
      program.py
      replay/__init__.py
      replay/archive.py
      replay/copy_evidence.py
      replay/hand_geometry.py
      replay/limits.py
      replay/normalization.py
      replay/preparation.py
      replay/projection.py
      replay/state.py
      runtime.py
      solver.py
      training.py
      wrapper.py

## Exact affected production scope

- src/obl/obl_train/conventions/h_group/_runtime_shapes.py
- src/obl/obl_train/conventions/h_group/_shared_core/analyzer.py
- src/obl/obl_train/conventions/h_group/_shared_core/clue_availability.py
- src/obl/obl_train/conventions/h_group/_shared_core/history.py
- src/obl/obl_train/conventions/h_group/_shared_core/physical.py
- src/obl/obl_train/conventions/h_group/_shared_core/plan.py
- src/obl/obl_train/conventions/h_group/_shared_core/solver.py
- src/obl/obl_train/conventions/h_group/canonical_semantics.py
- src/obl/obl_train/conventions/h_group/compiler.py
- src/obl/obl_train/conventions/h_group/contract.py
- src/obl/obl_train/conventions/h_group/focused_clues.py
- src/obl/obl_train/conventions/h_group/outcomes.py
- src/obl/obl_train/conventions/h_group/pipeline.py
- src/obl/obl_train/conventions/h_group/profile.py
- src/obl/obl_train/conventions/h_group/profile_worker.py
- src/obl/obl_train/conventions/h_group/profiler/__init__.py
- src/obl/obl_train/conventions/h_group/profiler/catalogue.py
- src/obl/obl_train/conventions/h_group/profiler/inspection.py
- src/obl/obl_train/conventions/h_group/profiler/report.py
- src/obl/obl_train/conventions/h_group/profiler/run.py
- src/obl/obl_train/conventions/h_group/profiler/structured.py
- src/obl/obl_train/conventions/h_group/profiler/terminal.py
- src/obl/obl_train/conventions/h_group/replay/__init__.py
- src/obl/obl_train/conventions/h_group/replay/archive.py
- src/obl/obl_train/conventions/h_group/replay/copy_evidence.py
- src/obl/obl_train/conventions/h_group/replay/hand_geometry.py
- src/obl/obl_train/conventions/h_group/replay/limits.py
- src/obl/obl_train/conventions/h_group/replay/normalization.py
- src/obl/obl_train/conventions/h_group/replay/preparation.py
- src/obl/obl_train/conventions/h_group/replay/projection.py
- src/obl/obl_train/conventions/h_group/runtime.py
- src/obl/obl_train/conventions/h_group/wrapper.py

Every history, profiling, projections, rules, and solver package created by the abandoned broad rewrite is absent. Byte-for-byte retained pre-refactor algorithms remain in their branch-point modules for tickets #229 through #237. The architecture map records source and disposition for every final module.

## Cohesive replay ownership

| Behavior | Sole durable owner / consumer seam |
|---|---|
| Authority reset normalization | CanonicalReplay.initialize_from_authority via the real JAXMARLHSMAdapter |
| Accepted action normalization and archive reduction | CanonicalReplay.advance |
| Archive Generation, Stable Card Registry, chronology, and terminal boundary | CanonicalReplay over replay.archive |
| Observer privacy projection | CanonicalReplay.prepare over replay.projection |
| Boundary-zero, current, and historical actor preparation | replay.preparation.PreparedReplayBoundary |
| Grounded Repair admission and Grounded Fact application | CanonicalReplay.admit_grounded_repair and prepare |
| Selected authority-legal action | runtime.evaluate_h_group_selected_action |
| Installed profiler authority-legal catalogue | runtime.evaluate_h_group_profiled_catalogue |

The selected and profiler runtime functions each call the same canonical prepare owner exactly once. The real JAXMARL adapter remains private to CanonicalReplay, which exposes its initialization, advancement, generation identity, and legal-action projection behavior to the profiler. The architecture gate rejects every cross-owner private replay import without exceptions.

## Final exports

- H-Group package: FollowViolation, HGroupRuntime
- Replay contract: ActionKind, BoundaryZeroGame, CardZone, CanonicalReplay, GroundedRepair, HGroupAdvanceResult, HGroupLaneState, HSMArchiveState, HSMEvaluationRequest, ObserverReplayProjection, PreparedReplayBoundary, ReplayBoundaryRef, select_chop_slot, select_focus_slot, StableCardLocation

## Evidence map

- h-group-issue-228-module-map.md: final tree, responsibility/interface map, authoritative pre-refactor source and disposition, import-time module DAG, contracted PRD domain DAG, public exports, replay import boundary, adapter distinction, carrier and duplicate audits.
- h-group-issue-228-physical-line-report.md: independent affected-file and callable physical counts with executable 1,000/300 limits and callable-specific reviews over 200 lines.
- h-group-issue-228-zero-residue.md: every committed module, import, top-level definition, schema field, capacity/constant, adapter, and behavioral test; every replay-slice surface is disposed as canonical or deleted.

## Behavioral validation commands

- uv run python -c import-jax preflight (see issue verification record)
- test_canonical_replay.py for replay identity, chronology, privacy, Grounded Facts/Repairs, terminal behavior, and lane isolation
- selected short nodes in test_workflow_scenarios.py for Level-1 Play, Trash/chop, Early Game, focused saves, Good Touch, Save Principle, Prompt/Finesse connections, obligations, effectively-gotten behavior, Mistaken Action dependencies, and hidden-truth invariance
- test_post_opening_chop_discard_follows_in_selected_action_training for the real selected-action semantic result, followed by test_post_opening_chop_discard_matches_installed_profiler for the real installed command and the matching selected authority-legal candidate's shared replay/preparation request (without repeating JAX lowering)
- test_replay_architecture.py and test_h_group_issue_228_evidence.py for executable structural and deterministic-report evidence
