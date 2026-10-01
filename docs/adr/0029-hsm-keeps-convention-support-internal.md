---
status: accepted
amends:
  - "0028"
---

# HSM Keeps Convention Support Internal

The HSM separates literal knowledge from trusted convention inference.
`Grounded` contains exactly the identities supported by literal clues, negative
clues, public facts, and physical copy capacities. Accepted H-Group meanings
further restrict a transient exact joint assignment used only by semantic
rules.

One Observer Variant is a conjunction of trusted meanings; the live variant
set is their disjunction. The HSM retains every variant with a joint witness
and removes one only when observer-safe facts prove it impossible. It does not
rank variants, intersect alternatives, or reserve an identity in one variant
on behalf of another.

Positive identity information and a useful-copy commitment are separate.
Every applicable Good Touch record restricts its card's supported identities;
its strength flag determines whether it also requires a distinct useful copy.
Clean clues retain their existing strong guarantees. An accepted clue with a
bad side touch can retain weaker positive information without manufacturing
that guarantee. Route records retain their existing strength.

An unconditional weak touch fact requires the recipient's compatible support,
after literal repair and the independent focus interpretation, already to
exclude public Trash. An accepted exception cannot discard a public-dead
possibility merely to create useful-only positive information. If such a
possibility remains, no weak fact is added for that touch. This decision uses
recipient support, without copying the giver's private card identification.

Within a variant, strongly promised cards share a capacity of one per identity
in addition to physical copy capacities. This joint constraint carries duplicate
exclusions between cards without a persistent card-to-card matrix. Positive
meanings such as Good Touch and Play are existential across surviving variants.
Thus two promised cards may each retain marginal `{R2,Y2}` while every joint
witness assigns them different identities. An additional unpromised card is
redundant if it is R2 or Y2, even though neither supporting card is individually
identified.

Convention Trash is established by other cards' independent positive evidence,
including weak Good Touch information. For each target, a comparison
reconstructs literal domains and retained records while
omitting the target's local Good Touch, Play, Save, and Finesse restrictions
and semantic guard component. It preserves other cards' records, guards,
useful-promise status, public facts, and physical capacities.

A Prompt group containing the target contributes neither its minimum nor its
eligibility restrictions to this comparison; other candidates retain their
usefulness. Remaining groups are recompiled from records because overlapping
minimums combine through a maximum. Unrelated groups remain enforced, and
promoting the target cannot make it satisfy their obligations.

For target card `c` and identity `i`, a complete compatible explanation with
`c=i` must exist. Redundancy additionally requires that no complete explanation
with `c=i` exists in which every other independently positive card differs from
`i`. Mere overlap of positive masks is insufficient. Shared identity-exclusion
preparation serves both Good Touch coverage and this comparison, preserving
physical capacities, strong useful-copy constraints, visible evidence, and
complete conditional Route choices.

Where every relevant positive source has a strong guarantee, the shared
matching implementation retains its proven residual shortcut. It repairs the
ordinary counterfactual frame once, then projects physical-copy and
additional-useful-copy support from the same exact residual graph. Convention
Trash is the first support minus the second. This equivalence uses the
zero-or-one useful-copy capacities and excludes remaining positive-minimum
identities from an unpromised
target's useful eligibility. Promotion cannot make an infeasible ordinary
frame feasible by satisfying an unrelated Prompt obligation. Starting from
literal domains, rather than already narrowed semantic marginals, removes
consequences of the target's own meaning consistently for direct Play, Prompt,
and Finesse. A supporting card never makes itself redundant; physical
impossibility alone establishes no duplicate deduction.

For weak positive sources, pin the target identity and exclude that identity
from every other applicable positive source before checking a complete
assignment. An incomplete search cannot prove redundancy. Across compatible
complete choices and surviving variants, union ordinary support and union
absence support separately before taking their difference. An impossible
comparison variant contributes no counterexample; a possible absence variant
vetoes Trash. An identity impossible in every comparison gains no duplicate deduction.
Public or literal Trash remains independently reportable. Comparison masks
leave Grounded and actual positive meanings unchanged, cannot prune Observer
Variants, and are recomputed when cards or meanings change. Positive meanings
may therefore coexist with identity-conditional Trash. Known Trash still
requires every supported identity to be Trash. Neither clue order nor record
order designates a permanent surviving copy. Normal stable-card removal and
the next shared projection handle either discard order; playing either copy
instead makes the remaining copy public Trash. Public-obsolescence handling
continues to retire obsolete positive evidence.

This decision amends its original otherwise-eligible baseline and prohibition
on additional matching passes. A fixed loop over hand slots reconstructs each
target's counterfactual frame and batches owners and variants through one
repair. The shared residual graph supplies both comparison supports for strong
guarantees; weaker evidence requires bounded identity-exclusion checks within
the same semantic projection. No persistent matching state is added.
Runtime and peak memory must be measured; the extra work is not assumed
negligible. The profiler still makes one classification call and
does not perform its own belief calculation.

Grounded masks, semantic support, matching witnesses, and correlation
constraints are transient outputs of one authority-safe projection. Runtime
semantics consume that projection directly. The profiler publishes Grounded
and concrete convention notes, not a generic convention-conditioned belief.
`HSMState` gains no belief, world, matching-cache, or correlation storage.

Execution uses the stored width of 32 Observer Variants and fixed-shape JAX
arrays. There is no data-dependent 10/32 dispatch; inactive rows remain masked.
Matching and alternative-action loops have fixed bounds. Conditional guard
exploration still uses a pending-work loop: the 32 retained-variant limit does
not bound how many rejected interpretations may be examined. Consequently,
fixed-bound execution of the entire update remains an unresolved limitation.

Guard exploration preserves each parent's traversal order while validating
independent outer observers together. Each observer retains its complete
same-observer variant bank during validation. Shared capacity accounting and
atomic overflow handling remain unchanged; scheduling does not truncate search
or change complete-meaning acceptance.

Streamed guard validation prepares ordinary and omitted-target raw promises
once, using the shared promise compiler. Those constraints depend on hands,
record memberships and Route cursors, which remain unchanged during that
search. Guard-dependent grounding and redundancy support are still recomputed.
The prepared bank is transient; allocated children and final projections
compile fresh constraints after record memberships may have changed.

Boundary output uses `hsm-profiler-boundary-v11`: `Grounded` keeps its
literal/copy-only meaning, and `result.snapshot` publishes explicit identity
sets for Grounded and the eight concrete convention meanings. The internal
note tensor is not serialized. Empty card meanings remain explicit, and no
compatibility alias or legacy schema path is retained.
