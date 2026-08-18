# H-Group issue #210 public API audit

ADR 0024 now governs one engine, two semantic operations, three workflows, and
two external interfaces. It preserves the package-root contraction recorded
here, shares `evaluate_selected_action` between selected-action training and
Selected Rollout Timing, and reserves `evaluate_profiled_catalogue` for
Boundary Catalogue Inspection. This is historical migration evidence, not
current architecture authority.

Issue #210 implements the public-surface contraction in PRD #185. The package
root exports only `HGroupRuntime` and `FollowViolation`. `HGroupRuntime` owns
selected-action training configuration and environment wrapping; it exposes
MCVP as one static default-off option and rejects the removed
`HSM_SEMANTIC_PROFILE` selector. The installed `hsm-profiler` command remains
an independent process interface with versioned command-owned structured
output.

## Compile-time projection result

Production has exactly two concrete semantic compositions:

1. `projections.selected.evaluate_selected_action` owns width-one training and
   returns only `FollowViolation`.
2. `projections.profiler.evaluate_profiled_catalogue` owns the private
   all-legal-action computation reached directly by profiler boundary
   inspection.

The training wrapper imports the selected owner directly. Profiler inspection
imports the catalogue owner directly, while the installed command imports its
configuration, report, structured-output, supervision, presentation, and
worker owners from the private profiler package. The concrete Python owner is
therefore selected before JIT. `HSMEvaluationRequest.mcvp_enabled` is static
PyTree metadata rather than a traced projection selector.

Both compositions share observer-relative replay preparation, chronological
history, rule compilation, exact physical traversal, and hierarchy reduction.
Accepted historical-action proof is an internal step used by both
compositions, not a constructible third projection. The generic evaluator,
mode/result unions, full and selected-profiler variants, overloads,
compatibility facades, public profile/program identities, live adapters,
scenarios, assertions, and diagnostic exports have no package-root route.
Full-diagnostic runtime implementation was subsequently deleted by issue
#212; no old/new pair remains.

## RED and GREEN evidence

- Running the supported root-import assertions against the pre-contraction Git
  object `cb5b710b^` fails because the root contains generic modes, evaluator
  facades, result unions, diagnostics, scenarios, and profile/program
  identities.
- A current-tree supported training test failed because
  `HGroupRuntime.from_config` silently accepted `HSM_SEMANTIC_PROFILE`; the
  production host-seam validator now rejects that removed compatibility field.
- Nine targeted configuration and public-interface cases pass, covering the
  exact root exports, installed command, training route, absence of a runtime
  profiler owner, static default-off MCVP, removed profile rejection, the
  canonical checked-in configuration, the repository configuration audit, and
  training entry-point construction.
- Three focused MCVP configuration cases pass.
- Two installed-command cases pass for schema-versioned text/JSON projection
  and the supported help surface.
- Shared selected/profiler observer preparation and Follow/Violation hierarchy
  cases pass individually.
- With JAX 0.4.33, the selected closed-JAXPR acceptance node passes and finds no
  action-catalogue axis in the width-one training composition.
- `uv run python -m compileall -q src tests` passes.

The final implementation delta is confined to host-side configuration
validation, its supported-interface test, and this audit. It changes no replay,
projection, solver, JIT, profiler dispatch, structured-result, or storage code;
the fixed #208/#209 behavior and performance evidence therefore remains the
applicable regression baseline without adding compilation, dispatch, or padded
result storage.
