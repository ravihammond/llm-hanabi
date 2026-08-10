# H-Group issue #210 public API audit

Issue #210 implements the public-surface contraction in PRD #185. The package
root exports only `HGroupRuntime` and `FollowViolation`. Training imports its
owners through the training runtime, which exposes only environment wrapping and
labels; the installed profiler imports its archive, runtime, protocol, and report
owners directly. Canonical training configuration exposes MCVP as one static
default-off option without a semantic profile name or identifier.

## Call-graph result

As amended by issue #228, production exposes two semantic compositions:

1. `runtime.evaluate_h_group_selected_action` returns the width-one training
   `FollowViolation` result.
2. `runtime.evaluate_h_group_profiled_catalogue` returns the private
   profiler catalogue computation consumed by `hsm-profiler`.

`ArchiveReplay` owns physical chronology only and has no semantic method.

The generic API module, generic evaluator, mode-selected overloads, adapter
evaluation facades, scenario execution route, and profiler implementation
injection were removed. Full-diagnostic compiler and materialization internals
remain disconnected for their explicit deletion in issue #212.

## Fast Sandcastle evidence

- Clean package-root import through `uv run python`: 0.79 seconds wall time.
- Package-root and configuration-route tests: 27 passed.
- Selected-action runtime tests: 7 passed.
- Direct archive initialization/play checks: 2 passed.
- Installed-command help and supervised-success checks: 3 passed.
- `uv run python -m compileall -q src tests`: passed.

The fixed training compile/memory/specialization evidence remains recorded in
`h-group-issue-209-training-cutover-audit.md`; this contraction adds no traced
selector, result leaf, catalogue dispatch, or training state. The real
multi-minute profiler corpus, warm latency, result-byte, and compilation-count
reruns were intentionally not executed under the Sandcastle fast-validation
guardrail. Host validation should rerun those existing budgets before final
acceptance.
