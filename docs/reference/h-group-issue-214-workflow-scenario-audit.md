# H-Group issue #214 workflow-scenario audit

At the time of issue #214, the retained semantic scenarios moved to the two
runtime pathways accepted by PRD #185. ADR 0024 now governs three workflows
through two semantic operations. The selected-action cases now call
`evaluate_h_group_selected_action`; profiler cases continue to invoke the
installed `hsm-profiler` command and compare its structured output with the
same selected-action workflow. Test-owned Deck Orders, preset actions,
Grounded Repairs, bounded physical oracles, and worked Follow/Violation
literals remain in `test_workflow_scenarios.py` and
`test_physical_csp_oracle.py`.

The old `test_shared_core_tracer.py` corpus initially failed before reaching
semantics because it imported the already-removed package-root adapter facade.
The migrated corpus constructs authority histories through
`JAXMARLHSMAdapter`, replays accepted actions, and classifies only through the
width-one training adapter. The obsolete hindsight assertion was deleted: it
requested a historical target with later evidence, which was not one of the
then-supported pathways under ADR 0023. This is historical migration evidence,
not current architecture authority.

## Production contraction

Production Python moved from test-owned concerns by 473 lines:

- 172 lines of scenario DTO, padding, and result-comparison code were deleted
  with `scenarios.py`;
- 268 lines of maximum-capacity private-program construction were deleted from
  `program.py`; and
- 33 lines of archive-equality assertion code were deleted from
  `workflow_adapters.py`.

The associated maximum-program and malformed-synthetic-plan tests contracted
by 339 lines. Across all changed H-Group tests, 200 lines were added and 559
were removed. Production imports of the selected training runtime and profiler
were checked with no `tests` module loaded.

## Fast Sandcastle validation

- JAX 0.4.33 import verification passed.
- 20 targeted tests passed: reusable bounded-oracle scenarios, authority
  adapters, retained empty-program behavior, physical-oracle inputs, compiled
  selected-action routing, and supervised installed-command output.
- `uv run python -m compileall -q src tests` passed.
- `uv run hsm-profiler --help` and explicit production-only import checks
  passed.
- `git diff --check` passed.

One real selected-action semantic node was stopped during XLA compilation
after roughly 90 seconds to honor the Sandcastle fast-test guardrail. It had
not produced an assertion failure. The host should run the existing
`test_workflow_scenarios.py` semantic nodes and the real installed-profiler
corpus under its normal compilation cache and resource budget.
