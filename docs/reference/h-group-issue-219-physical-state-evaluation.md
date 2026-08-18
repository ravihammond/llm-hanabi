# H-Group issue #219 physical-state evaluation

Issue #219 compares packed physical Candidate Identity Masks and predicates
with a direct Boolean identity-membership representation. The choice is private
to the shared physical CSP; selected-action training and the installed
`hsm-profiler` remain the two external interface seams. ADR 0024 assigns three
workflows across those interfaces.

## Decision

The packed candidate is not adopted. The shared CSP retains one Boolean array
whose final axis is normalized Physical Card Identity. Candidate domains,
cardinality predicates, action predicates, propagated support, and streamed
world support all use that representation. Structural cell validity remains a
separate Boolean axis, and indistinguishable copies remain one exact count per
identity. There is no runtime selector or second retained CSP representation.

The packed candidate has a smaller logical plan-input payload. At the current
fixed capacities, its five card domains, twenty-five cardinality predicates,
and one action predicate require 124 logical bytes as `uint32` words. The
corresponding Boolean membership arrays require 775 logical bytes. These values
exclude propagated outputs and scratch and describe array elements only; they
are not XLA allocation or process-memory measurements.

That static reduction is insufficient for the issue's evidence gate. Adoption
also requires measured improvements in XLA output, temporary, and alias bytes
and sampled process-tree RSS, with no warm-latency regression on the fixed
corpus. No durable raw baseline samples exist, and this Sandcastle phase
prohibits the required performance runs. A smaller source-level payload cannot
truthfully establish those device and process results, so the evidence gate
falls back to the simpler exact representation.

## Exactness retained

- Valid cells have at least one true identity member; padding is represented
  only by structural cell validity.
- Positive and negative predicates use intersection and complement over the
  same identity axis. Membership, singleton/emptiness, and subset checks do not
  assign semantic meaning to padding.
- Remaining-copy counts and exact cardinality bounds are unchanged. Matching
  still ranges over normalized identities, never distinguishable copies.
- The canonical feasible-world fold still emits the same deterministic witness
  coordinates and streams support into the selected and profiler projections.
- Archive and canonical-semantic packed masks are normalized once when they
  enter or leave this private CSP; no packed CSP state, compatibility mode, or
  conversion-backed dual solver survives.

## Validation gap

The fast non-JAX bounded oracle checks cover multiplicities, signed
restrictions, knowledge-query truth, matching support, and unsatisfiable cases.
The task guardrail prohibits running their JAX-marked selected-action and
installed-profiler counterparts here. The durable host must run those exact
workflow gates for two- through five-player topologies and the fixed-corpus
procedure in
[`h-group-performance-baseline.md`](h-group-performance-baseline.md).

If a future ticket reconsiders packing, it needs a new before/after experiment
against this retained representation and must satisfy every #219 resource and
latency gate; the rejected candidate is not retained as production code.
