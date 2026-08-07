# Issue #209 selected-action training cutover audit

This record accompanies the width-one selected-action training cutover from
`hgroup-ravi` to `sandcastle/issue-209`. It records reviewable structural
evidence separately from performance measurements that this Sandcastle phase
prohibits.

## Structural acceptance

- `ArchiveReplaySpine.evaluate_selected(archive, selected_action_id)` is the
  training implementation contract. The runtime adapter returns
  `FollowViolation`, whose public pytree contains only scalar Boolean `follows`
  and `violates` leaves.
- The selected compiler boundary narrows its internal solve to
  `SelectedActionSemantics`. That state contains the selected action's two
  per-classifier vectors and the historical Play Connection and obligation
  facts required by current-action reduction. It contains no action catalogue,
  profiler telemetry, collector counters, decision ledger, diagnostic capacity,
  rich failure, belief report, or generic result union.
- `HGroupLaneState` carries only the HSM Archive State. Training step info adds
  only acting-player ownership, `hsm_follow`, `hsm_violation`, and generation
  reset state; the RCPO route consumes `hsm_violation` for the acting player.
- Constructing the selected-action implementation creates only the selected
  static-topology manifest. The detailed catalogue manifest is constructed
  lazily by the profiler method and is not training-owned state.
- Production has no runtime evaluation switch, batch-wide validity gate,
  special one-lane branch, fabricated convention-action mask, or HSM-specific
  action-masking loss.

The completed behavior-focused checks for this review are:

```text
uv run pytest tests/obl/obl_train/conventions/h_group/test_runtime.py -q -m "not jax"
uv run pytest tests/obl/obl_train/test_production_step.py -q
uv run pytest tests/obl/obl_train/constraints/test_adaptive_training_wiring.py::test_rcpo_update_consumes_acting_agent_hsm_violation tests/obl/obl_train/constraints/test_adaptive_training_wiring.py::test_shared_cost_advantage_helper_uses_detached_hsm_costs -q
uv run python -m compileall -q src tests
```

They passed with six, two, and two pytest cases respectively; compileall also
passed. The tiny one-update H-Group smoke did not complete within two minutes
and was interrupted under the fast-test guardrail, so it is not counted as
validation evidence.

The unchanged baseline manifest check
`test_fixed_selected_manifest_models_only_selected_output_work` remains red:
the selected manifest has eight output-contribution rows against a hand-size
limit of five and totals 7,517,929 fixed bytes against its 6 MiB assertion.
Neither that test nor `manifests.py` differs from `hgroup-ravi`, so this is a
pre-existing capacity-baseline gap rather than evidence introduced by the
issue #209 cutover.

The real semantic evaluator remains covered by the marked selected-action test
`test_boundary_zero_blind_play_violates_in_selected_action_training`, which now
reaches the durable runtime adapter and asserts the exact two-leaf result. This
review phase did not execute that marked, known-expensive node.

## Required durable-host measurement gap

Commit `a48def2` reports that closed JAXPR and lowered StableHLO were inspected,
but it retained no raw lowered-program or XLA memory output. This review does
not recreate or claim that evidence: its instructions prohibit JAX-marked
tests, known multi-minute H-Group nodes, performance benchmarks, and full
training jobs.

The baseline itself also has no raw timing or resource samples. As documented
in `h-group-performance-baseline.md`, the durable host must first capture the
fixed corpus before a baseline-relative issue #209 comparison can be made. The
remaining host audit is therefore:

1. run the fixed corpus through the real selected-action training adapter;
2. retain closed-JAXPR carry/result and lowered StableHLO type inspection;
3. retain XLA output, temporary, and alias memory analysis;
4. record compile time, five synchronized warm samples, trajectory/result and
   host-transfer bytes, dispatch count, and sampled process-tree RSS; and
5. vary traced selected actions and legal-mask values to record executable-cache
   reuse without adding a durable compiler-structure test.

No estimate, fake evaluator, or unsynchronized sample substitutes for that
durable-host evidence.
