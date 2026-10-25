---
status: accepted
amends:
  - "0025"
  - "0027"
  - "0029"
amended_by:
  - "0032"
---

# HSM Forbids Combinatorial Runtime Search

The HSM must support thousands of parallel games on GPUs and development CPUs.
Predictable, non-combinatorial worst-case work is an overriding requirement.
[ADR 0032](0032-hsm-uses-a-small-jax-convention-tracker.md) defines the canonical
array tracker and its current work budgets. This decision records the execution
constraint that continues to apply to that implementation.

Every production reasoning operation has a declared non-combinatorial bound
over its explicit input dimensions. Charge the complete turn, including
observer knowledge, rule-required alternative actions, conditional inference,
public lifecycle, cleanup and propagation. Bounds must hold when every game
needs every scheduled operation and nothing is pruned. A small output bank,
stack, arena or timeout is not a work bound.

Ordinary physical support uses exact polynomial matching and residual support
calculations, sharing constraints and prepared calculations between questions.
Graph reachability and bounded flow augmentation are permitted. They do not
enumerate hidden hands or products of interpretations.

Do not enumerate complete hands, retained Route combinations, conditional guard
assignments or dependent prefix outcomes. Do not replace traversal with an
exponentially growing table or factor-elimination intermediate. There is no
recursive branch search, streaming/spill search, slower exact fallback or
permanent alternative production solver. Fixed nonrecursive assumption checks
may prove local consequences but cannot spawn further assumption checks or
traverse combinations of their answers. Reading an existing bounded relation
word differs from constructing a table of joint assignments; joining records
must not create one.

Speed and predictable work take priority over complete inference for interacting
clues, suppliers and conditional relationships. Apply explicit bounded deduction
rules while preserving original correlations and observer scopes. Unsettled
alternatives remain possible without becoming facts or obligations. Failure to
find a useful-copy witness is not proof of Duplication. Contradictory convention
assumptions undergo the bounded scope simplification in ADR 0032; existing
action rules classify the resulting knowledge. Original relationships remain
available for reconsideration rather than being deleted by simplification.

Simplification reuses already-computed Grounded support and the existing fixed
passes. It adds no matching jobs, retries, per-target repair searches or products
of local alternatives. Temporary scope markers also sanitize cached stages and
imported evidence before they can restore a withdrawn assumption. Semantic
contradiction cannot make a physically valid game globally unresolved; genuine
physical-input inconsistency and required storage exhaustion remain operational
failures.

This incompleteness applies to conditional inference. Preserve exact ordinary
card counts, Grounded, public Trash, independent duplicate rules, established
obligations and discard priorities. Freeze the original verdict before learning
from an action. Public reveals condition original Stable Card IDs before
removal; replacement draws inherit no evidence. Four bounded deduction passes
do not certify a fixed point or complete joint compatibility. Optional inference
allocation failure cannot manufacture a semantic fact or obligation.

Single-game execution, training and replay use the same operators. Seeds,
cards, seating, histories and selected actions are runtime inputs. Only
structural dimensions and operation/result profiles select compilation. Use
bounded active-worker tiles, reusable workspace and compact consumed outputs.
Private proof information stays within the calculation. Diagnostic inspection
is separate from training; alternative actions required by rules remain part
of production reasoning. The whole schedule must be reviewable, including
repeated work beneath a cheap primitive.

Measure CPU/GPU execution, full-batch latency, cold compilation, retained state,
temporary workspace and whole-process memory separately. Never infer
single-game latency by dividing a long batch duration by its width. Report the
host and settings; one host establishes no hardware-independent result. Cold
initialization, selected update and inspection must compile in less than 40
seconds in total, including trace/lower/backend with persistent cache reuse
disabled. Finish actual five-player games carrying returned selected-update
state and report mean and raw maximum turn durations. ADR 0032 makes the
original 30 ms blocking deadline a later optimization goal; it remains unmet.
The [benchmark guide](../../tests/support/hgroup_benchmark/README.md) owns the
accepted current timing, memory and before/after comparison contract.

Approved games, the protected verifier and comparator remain unchanged. Compare
every discovered approved game in full, without ignored fields or regenerated
expectations. Record baseline and final differences and replay errors explicitly.

This decision replaces ADR 0025's complete-support cleanup, ADR 0027's complete
guard exploration and ADR 0029's unrestricted exact joint repair wherever they
require forbidden traversal. Their semantic distinctions, observer protections,
lifecycle rules and shared production interfaces continue to apply as amended
by ADR 0032.
