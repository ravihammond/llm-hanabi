# Independent source review: direct current ONTIC physical context

Date: 2026-08-26

Reviewer: `/root/formulations_semantic_review`

Execution: source inspection only; no Python, JAX, tests, or benchmarks

Candidate approval: none

## Verdict

**PASS, conditional on a trusted current-writer certificate.** For a supported
five-player selected-action call at boundary `B`, with outer observer `o` equal
to the current actor and frame `(B,o,ONTIC)`, the physical context used by the
integrated dense candidate can be constructed exactly from:

1. the birth-masked, low-25-bit
   `boundary.replay.card_identity_mask`;
2. standard-deck copy multiplicities; and
3. an exact residual-capacity support DP over at most four nonsingleton cards.

Under the premises stated below, this produces the same `card_valid`, exact
supported `identity_domains`, `satisfiable`, canonical frontier, residual
counts, packed physical relation, and `frame_id` as
`build_dense_physical_context(history.plan, frame_id)`, without calling
`solve_knowledge_frame_fast`.

This is **not** an unconditional theorem over arbitrary `ActionLocalPlan`
values. A boundary-only public function cannot authenticate the absence of an
extra unguarded ONTIC restriction or a nonstandard Cardinality row. Two plans
can share the same replay boundary while producing different protected frame
solutions. A direct constructor therefore needs a private integration seam tied
to trusted compiler output, or complete fieldwise validation of the relevant
writer fragment. `plan_all_false_certificate` alone is not enough because it
does not prove that every unguarded restriction and Cardinality row is the
canonical literal row described here.

No latency, device-memory, lowering, batch-scaling, or end-to-end claim follows
from this review.

## 1. Scope and sources inspected

`AUDIT` means `docs/reference/hsm-runtime-complexity-audit.md`. I reconciled the
claim with `AUDIT` sections 7.1-7.3, 7.8, 8.7, 10.1-10.3, 11, 12, and 13. In
particular, `AUDIT` establishes the observer projection boundary, full generic
Knowledge-domain preparation, history-dependent Cardinality scan, exact-copy
support matching, fixed capacities, and the distinction between scalar work and
XLA behavior.

The decisive repository sources were:

- `replay/__init__.py:195-220,240-260` and
  `projections/selected.py:99-149` for the selected request coordinate;
- `replay/projection.py:132-181,228-358` and
  `replay/archive.py:140-197,380-498,573-724` for privacy, memory, literal
  domains, births, and observer-relative domains;
- `replay/preparation.py:156-193,196-378` for prepared actor coordinates and the
  hand-specific `remaining_identity_counts` field;
- `solver/plan_compilation.py:35-46,63-71,76-159,162-267` for frame IDs, literal
  ONTIC restrictions, Identity Decisions, and copy rows;
- `history/interpretation.py:161-436` and
  `rules/clues/action_plan.py:59-280` for literal-plan ownership and accepted
  convention append order;
- `rules/clues/branch.py:17-136` and
  `rules/relationships/emission.py:27-289,292-519,772-972` for the sole Guard
  writer and guarded relationship packages;
- `solver/state.py:41-110`, `solver/predicates.py:28-68`,
  `solver/propagation.py:49-184,236-551`, and
  `solver/cardinality.py:20-116` for exact activation and narrowing;
- `solver/matching.py:150-288` for exact copy feasibility and identity support;
- `candidates/integrated-dense-engine/frame_solver.py:62-166` and
  `selected_classifier.py:77-165` for the current candidate path under review;
- `candidates/frontier-subset-dp/frontier_dp.py:44-320` for one existing exact
  forward/backward residual-support construction; and
- `candidates/dense-physical-mask/dense_mask.py:10-108` for the final dense
  relation geometry and packing.

I also reread the independently reviewed
`frontier-cardinality-lemma.md`,
`frontier-cardinality-proof-review.md`,
`all-false-decision-quotient-lemma.md`,
`decision-source-collapse-review.md`, and
`accepted-history-fit-certificate-review.md`. The proof below was checked
against the owning source rather than accepted from those notes on authority.

## 2. Exact coordinate and definitions

For the selected-action path:

```text
B = lane.archive.transition_count
o = lane.archive.current_player[B]
request.target_boundary   = B
request.evidence_boundary = B
request.perspective_player = o
f = knowledge_frame_id(B, o, 5, ONTIC)
```

`SOURCE FACT`: `selected_evaluation_request` makes target and evidence equal
(`replay/__init__.py:204-220`), and production selected evaluation passes the
current player as perspective (`projections/selected.py:125-149`). The integrated
candidate constructs exactly `f` and calls `build_dense_physical_context` on the
accepted-history plan before Mistaken Action resolution
(`selected_path.py:60-100`). This coordinate restriction matters: the theorem is
not stated for a historical boundary, another observer, a `CURRENT_ACTOR` frame,
or an evaluation with later evidence.

Let:

```text
LOW25       = (1 << 25) - 1
born[c]     = 0 <= replay.card_birth_boundary[c] <= B
E[c]        = replay.card_identity_mask[c] & LOW25, if born[c], else 0
copy[x]     = standard Hanabi multiplicity of identity x
World(E)    = all assignments q from born cards to identities such that
              bit(q[c]) is in E[c] and count_q[x] <= copy[x] for every x
Supp[c]     = OR of bit(q[c]) over every q in World(E), or 0 if World(E) empty
```

`World(E)` is a correlated relation. It is not the Cartesian product of the
per-card masks.

## 3. Required premises

The direct theorem requires all of the following. They are true for the current
source-produced, capacity-supported selected fragment, but several are not
enforced by the general schemas.

### P1. Trusted selected replay coordinate

- The boundary is the privacy-safe projection returned by `CanonicalReplay` for
  the exact selected request above.
- Births, card ownership, remembered identities, literal identities, and
  Grounded Repairs satisfy the canonical archive writers.
- Every born mask uses only the low 25 bits. A born zero mask is permitted as an
  inconsistent input and must make `satisfiable=false`; it must not be dropped
  from `card_valid`.

### P2. Authenticated literal frame package

The plan is produced from that same projection/request by
`compile_action_local_plan`, without mutation of its literal rows. For `f` this
means:

- exactly one unguarded, Source-free Identity Restriction for every born Stable
  Card and no other unguarded restriction for `f`;
- exactly 25 unguarded, Source-free Cardinality rows, one per identity, each
  with minimum zero, standard-copy maximum, singleton identity mask, and every
  evidence-born card as its member set; and
- the canonical frame row `(B,o,ONTIC)` exists and is Source-free.

The current writer establishes this in
`plan_compilation.py:76-159,162-267`; empty-table Guard/Source references start
at `-1` (`plan_storage.py:51-104`). The schemas themselves allow many other row
families (`knowledge_schema.py:28-77`), so source provenance or fieldwise
validation is mandatory.

### P3. Complete and safe convention append

Every active writer fit, and every accepted/current relationship package is
owned by its canonical true-only clue Guard. Every valid clue Branch Decision
has domain `0b11`; every Guard accepts only `0b10`; no false-accepting Guard or
unguarded relationship feasibility row is present; no current Predicate Formula
introduces another feasibility factor.

Use the reviewed distinction:

```text
A_safe     stored-plan structural theorem premises hold
A_complete every semantically demanded active writer fit
```

Do **not** substitute `history.within_capacity`: it is false after an ordinary
Play/Discard because the inactive clue branch writer returns false, even when
all demanded rows fit. Conversely, an active clue branch overflow can leave an
unguarded historical relationship package. These source facts and the minimum
certificate are established in
`accepted-history-fit-certificate-review.md:148-286,324-420`.

### P4. All-false physical quotient and no assumptions

The context is the all-false branch projection used by
`build_dense_physical_context`, not an arbitrary Decision state. No
`assumed_card_id`, `assumed_identity_mask`, or all-card assumed domains are
supplied. `build_dense_physical_context` calls the fast solver with default
assumptions (`selected_classifier.py:130-155`; `frame_solver.py:102-140`).

All valid non-BRANCH Decisions must be nonempty. Under current writers,
relationship Decisions are one-hot; an empty base Identity Decision comes from
the same empty evidence mask and therefore also empties `World(E)`.

### P5. Five-player frontier and static capacities

The topology is five-player standard Hanabi: live hand size four, 25 identities,
50 Stable Card slots, and standard copy counts `(3,2,2,2,1)` per color
(`replay/limits.py:5-12`; `solver/capacities.py:110-115`). The current compiler
and archive capacities have not truncated a required row or card.

## 4. Domain equality proof

### Lemma 1: the current ONTIC literal restriction equals `E`

`PROVED BOUND, source-scoped.` For every born card `c`, the literal restriction
compiled for `f=(B,o,ONTIC)` is exactly `E[c]`.

The compiler computes an ONTIC allowed mask as:

```text
replay.card_identity_mask[c]
AND replay.observer_identity_mask_by_boundary[B,o,c]
```

and admits every card born by evidence boundary `B`
(`plan_compilation.py:187-235`). The first factor is the selected outer
observer's evidence-`B` domain, already intersected with Grounded Repairs
(`projection.py:132-181,242-265,299-325`).

For a card visible to `o`, the historical-observer projection at `(B,o)` selects
that same outer domain. If the outer domain is nonzero, the second factor equals
it; if it is zero, the intersection remains zero. For a card currently owned by
`o`, the second factor uses `o`'s literal domain. Canonical archive construction
sets remembered identity to zero for an initial owner and for the drawing player,
copies that zero across clues, and cards never transfer between hands
(`archive.py:158-197,388-498,573-724`). Thus the outer domain of a current own
card is also its literal domain, after the same Grounded Repair intersection.
Consequently the second factor never narrows the first at `(B,o)`, and the
compiled mask is `E[c]`.

This equality is coordinate-specific. At `(r,a,ONTIC)` with `r<B` or `a!=o`,
the second factor can be a different actor-relative domain and can narrow the
outer evidence mask.

### Lemma 2: the valid-card set is exactly `born`

`SOURCE FACT`: `prepare_knowledge_frame_domains` starts every card invalid and
marks a card valid when a matching Identity Restriction applies
(`propagation.py:484-528`). By P2 and Lemma 1, the restrictions matching `f` are
exactly one per evidence-born card. No optional assumption adds another card.
Therefore its `card_valid` is exactly `born`, including a born card whose domain
is zero.

### Lemma 3: convention-derived feasibility cannot change `E` at all-false

`PROVED BOUND, current-writer scope.` `append_clue_branch` is the sole Guard
writer. It emits a `BRANCH` domain `0b11` and a Guard accepting only true bit
`0b10` (`branch.py:33-80`). `_all_false_state` replaces every Branch domain with
false bit `0b01` (`selected_classifier.py:77-93`), so `guard_is_true` is false
for every such Guard (`predicates.py:28-45`).

Counterfactual Post-Clue restrictions carry that Guard and target a
`COUNTERFACTUAL_POST_CLUE` frame, not `f` (`branch.py:82-127`). Every current
Connection, Prerequisite, Witness, Obligation, and Progress package receives the
same Guard from `append_clue_relationship_rows`
(`action_plan.py:205-223`; `relationships/emission.py:860-970`). The only
relationship consumers that can narrow physical domains activate through that
Guard (`propagation.py:236-481`). Under P3, they are all inactive.

`_all_false_state` leaves non-BRANCH Decision domains in the solver state, but
no remaining current-frame feasibility consumer reads their values once the
relationships are inactive. The state-level consistency reduction still sees
them. Current relationship Decisions are emitted one-hot; if a base Identity
Decision is empty, its source replay mask `E[c]` and literal ONTIC restriction
are empty too, so both the generic solve and `World(E)` are unsatisfiable. The
direct path is therefore a quotient of this Decision axis, not an assumption
that symbolic Identity Decisions are generally identical to physical variables.

Thus domain preparation at all-false has no active convention-derived
restriction or relationship factor. It returns the literal `E` and `born`
before Cardinality/copy feasibility. This is also why the context is independent
of the preliminary or final Mistaken-Action Source cut: the potentially
Source-owned physical rows are already disabled by false Guards. This statement
does not apply to rich Output collection or to an unguarded orphan relationship.

Chronological `CURRENT_ACTOR` solves remain semantically relevant elsewhere.
`compile_chronological_knowledge` solves them to obtain exact actor hand masks,
and accepted clue/play-discard compilers consume those masks when deciding which
licenses, outputs, and relationship rows to emit
(`history/interpretation.py:161-314,352-402`). The direct theorem does not replace
that work or substitute `E` for those actor-relative masks. It proves only that
the already emitted relationship feasibility rows cannot alter this all-false
current ONTIC base. License physical predicates are still evaluated against the
exact correlated context produced below.

### Lemma 4: the remaining joint factor is exactly standard copy capacity

`SOURCE FACT`: `_compile_copy_cardinalities` is the sole nonempty Cardinality
writer at this snapshot. For every boundary `b<=B` and identity `x`, it emits
one row owned by `(b,o,ONTIC)` with all evidence-born cards, minimum zero, and
maximum `copy[x]` (`plan_compilation.py:104-159`). Exactly 25 rows match `f`;
the other logical rows have different frame IDs. The exact matcher assigns every
valid card injectively to the 50 labeled standard-deck copy slots and returns
precisely the identity edges participating in at least one complete matching
(`matching.py:150-288`).

For this row family, both Cardinality propagation and matching describe
`World(E)`. Minimum zero never forces a nontrivial inclusion. When a maximum is
filled by definite cards, propagation deletes only identity edges absent from
every world. Conversely, every assignment in `World(E)` can label its identical
copies to form a complete matching, and every complete matching projects to one
assignment in `World(E)`. Exact residual-capacity support therefore subsumes
both the current Cardinality fixed point and matching support. This equivalence
does not extend to the general Cardinality schema.

### Lemma 5: at most four cards enter the residual DP

`PROVED BOUND, source-scoped.` At evidence boundary `B`, every born card outside
the outer observer's current hand is either visible in another hand or publicly
revealed after leaving a hand. Its outer domain is singleton or empty. Only
`o`'s live hand can retain a nonsingleton domain, and five-player live hand size
is four. Grounded/literal updates and exact support only narrow. Hence:

```text
n = count(c where born[c] and popcount(E[c]) > 1) <= 4.
```

The complete archive/projection proof and its independent red-team are recorded
in `frontier-cardinality-lemma.md:81-177` and
`frontier-cardinality-proof-review.md:70-198`.

## 5. Direct-context theorem

`PROVED BOUND, conditional on P1-P5.` Let an exact forward/backward subset DP
compute `World(E)` feasibility and every supported edge `Supp[c]`:

```text
fixed0[x]    = number of singleton E[c] equal to bit(x)
residual0[x] = copy[x] - fixed0[x]

DP[x,S] = whether exactly ambiguous-card subset S can be assigned using
          identities 0..x-1 within residual0
```

Classify an empty born domain or negative `residual0` as **infeasible**, not as a
malformed-input failure. A DP path partitions the ambiguous cards by assigned
identity; it is therefore bijective, up to labels on identical copies, with
`World(E)`. Forward and reverse tables mark edge `(c,x)` supported exactly when
some complete path assigns `x` to `c`.

Use `Supp`, not merely `E`, to reproduce the current context's canonical
frontier:

```text
fixed1[x]    = number of singleton Supp[c] equal to bit(x)
residual1[x] = copy[x] - fixed1[x]
frontier     = born cards with popcount(Supp[c]) > 1, in Stable Card order
base_words   = build_physical_base(frontier, Supp, residual1, satisfiable)
```

The second residual is intentional. Exact support can collapse a formerly
ambiguous card to a singleton; `_frontier_and_residual` subtracts that card
before building the dense base (`selected_classifier.py:96-127`). Reusing
`residual0` at this stage would not reproduce the current coordinate axes.

If `World(E)` is empty, exact support is zero for every valid card, matching
`enforce_copy_feasibility`; `card_valid` remains `born`, `satisfiable=false`,
the frontier is empty, and `build_physical_base` returns all-zero words. Input
validity is distinct from satisfiability, as it is in the current context.

With the same low-bit validation, Stable-Card ordering, four-slot `-1` padding,
dtypes, and dense packer, the direct result is field-for-field equal to
`DensePhysicalContext`:

| Field | Current construction | Direct construction |
| --- | --- | --- |
| `card_valid` | matching frame restriction membership | `born` |
| `identity_domains` | exact matcher/DP supported edges | `Supp` |
| `satisfiable` | state, nonempty, copy rows, exact matching | `World(E) != empty` |
| `frontier_*` | ascending nonsingleton `Supp` rows | same |
| `base_words` | exact `25^4` pack over post-support frontier | same packer/input |
| `frame_id` | caller's `(B,o,ONTIC)` | same computed coordinate |
| `valid_input` | canonical branches, low bits, bound, residual | same certified facts |

The internal `FrameSolution` work counters are not fields of
`DensePhysicalContext` and are not covered.

The `valid_input` equality is asserted on P1-P5, where authentication succeeds.
Off-fragment, the direct integration should fail closed through its outer
specialization gate; it need not emulate the current function's internal fields
for a malformed plan that the theorem explicitly rejects.

## 6. Patch-ready static algorithm

```text
DIRECT_CURRENT_ONTIC_CONTEXT(boundary, trusted_certificate):
    B := boundary.replay.target_boundary
    o := boundary.replay.perspective_player
    require selected coordinate: target=evidence=B, actor[B]=o, players=5
    require trusted_certificate proves P2-P4 and A_safe/A_complete

    born[c] := 0 <= birth[c] <= B
    E[c]    := born[c] ? (card_identity_mask[c] & LOW25) : 0
    input_ok := certificate AND all born masks have no high bits

    (sat, Supp) := EXACT_RESIDUAL_SUPPORT_DP(E, born, standard_copy_counts)
    # DP returns Supp=0 on infeasibility and retains born as card_valid.

    frontier := first four born rows with popcount(Supp)>1, ascending card ID
    residual1 := standard_copy_counts - counts_of_singleton(Supp, born)
    context_ok := input_ok AND frontier_count<=4 AND all residual1>=0
    base := BUILD_PHYSICAL_BASE(
        frontier.valid, Supp[frontier.cards], residual1, context_ok AND sat
    )
    return DensePhysicalContext(
        context_ok, base, Supp, born, frontier.valid, frontier.cards,
        sat, knowledge_frame_id(B,o,5,ONTIC)
    )
```

The certificate must be produced/consumed in one trusted selected integration
surface. Accepting an arbitrary caller-supplied Boolean does not authenticate
the plan. A fieldwise alternative must validate the complete current-frame
literal/cardinality package and the all-false relationship writer census. Hashes
or unchecked cache keys are not an exactness argument.

## 7. Counterexamples and non-transferable shortcuts

### C1. Boundary data alone cannot cover arbitrary plans

Start with a current emitted plan whose current card `c` permits identities
`{x,y}`. Append a valid, Source-free, unguarded Identity Restriction for `f`
with mask `{x}`. The general schema permits it and
`prepare_knowledge_frame_domains` intersects it. `build_dense_physical_context`
returns `{x}` for that card, while any function of the unchanged replay boundary
and standard copy counts still starts from `{x,y}`. Therefore an unconditional
boundary-only theorem is impossible.

The same indistinguishability argument applies to an extra lower-bounded,
multi-identity, or proper-subset Cardinality row. No boundary-only validation can
detect either mutation.

### C2. `plan_all_false_certificate` is necessary but not sufficient here

The current certificate requires canonical true Guards for sourced constraints
and relationship rows, but an arbitrary Source-free, unguarded Identity
Restriction or standard-schema-divergent Cardinality row can pass those checks.
The direct seam needs authenticated literal row ownership/schema in addition to
the all-false certificate.

### C3. Another frame coordinate can have a different base domain

For `(r,a,ONTIC)`, the compiler uses outer evidence-`B` domain intersected with
the actor-relative `(r,a)` domain. That second factor is not generally redundant.
Using only `card_identity_mask` is therefore not exact for arbitrary historical
or alternate-observer frames, even though their ambiguity frontier is also
bounded.

### C4. Marginal masks without exact copy correlation are unsound

In a reduced example, two valid cards each have the singleton domain of a
one-copy identity. Both marginal masks are nonempty, but there is no complete
physical assignment. More generally, Hall/copy conflicts can remove an edge
without emptying its input mask. The exact residual-support DP and packed base
are required; testing each card independently is not an exact replacement.

### C5. `boundary.remaining_identity_counts` is not this residual

`remaining_identity_counts` deliberately leaves every card in the modeled hand
inside the available multiplicity, even when that card's domain is singleton
(`preparation.py:156-193`). The dense physical base instead subtracts every
fixed singleton born card (`selected_classifier.py:111-126`). For example, an
own-hand card known to be the sole-copy rank consumes that copy before another
frontier card is assigned. The hand-specific prepared field would leave it
available. Recompute `residual0`/`residual1` from all born domains; do not reuse
the prepared hand field without a separate equality proof.

### C6. Capacity failure can falsify the writer premise

If an active clue Branch append overflows, it returns `guard_id=-1`; the later
historical relationship writer can still publish its own package if its tables
fit. That unguarded package is active at all-false and can narrow `E`. `A_safe`
must reject it, and `A_complete` must separately establish no semantic
truncation. The benign false `history.within_capacity` from an inactive clue is
not such a counterexample.

## 8. Complexity and byte bounds

Let `C=50`, `I=25`, `n<=4`, `K=4`, and `A=I^K=390,625`.

### Direct exact support

`PROVED BOUND`: birth masking, singleton counting, compaction, and reconstruction
cost `O(C+I)` with fixed-size scatter/reductions. Forward/backward subset support
costs:

```text
time  O(I * 3^n) <= 25 * 81 = 2,025 subset transitions
space O(I * 2^n) <= 25 * 16 Boolean states per direction
```

A direct source-shaped implementation can retain:

- `choice_valid[25,16]`: 400 Boolean bytes;
- `forward[26,16]`: 416 Boolean bytes;
- `backward[26,16]`: 416 Boolean bytes;

for 1,232 bytes of stored DP Boolean tables, plus small vectors. The existing
static four-card geometry contains 16 choices, three 81-entry `int32` pair
arrays, 16 `int32` popcounts, and four `uint32` card bits: 1,116 source-array
bytes. These are logical array payloads, not a measured allocator peak.

The direct support stage is independent of `B` and accepted-history length. It
removes, for this context only, the generic restriction/relationship preparation
scan, the `(B+1)*25` logical Cardinality-row traversal and fixed point, and the
generic copy matcher described by `AUDIT` sections 7.8 and 8.7. It does not
remove replay projection, accepted/current convention compilation, classifier
factor compilation, or Mistaken Action work elsewhere in the selected path.

### Dense relation construction

The existing final packer still evaluates a fixed four-axis universe. Its
source-level work is `O(K^2 * I^K)` because occurrence counting compares the
four selected axes against four chosen axes, plus `O(K*I^K)` domain/capacity
tests and `O(I^K)` packing. This is fixed with respect to history, but it remains
material work and is not included in the 2,025-transition DP count.

The packed relation has:

```text
A                    = 390,625 bits
ceil(A/32)            = 12,208 uint32 words
base_words payload    = 48,832 bytes
last-word valid mask  = 1
```

At source dtypes, the module-level `ASSIGNMENT_AXES[4,390625] int32` constant is
6,250,000 bytes. Other source-visible logical intermediates include a same-shape
`uint32` bit array (6,250,000 bytes), four-axis Boolean membership or `int8`
occurrence arrays (1,562,500 bytes each), and assignment-width Boolean
reductions (390,625 bytes each). XLA may constant-fold, fuse, alias, or rematerialize these; the
figures are neither simultaneous-live nor measured peak memory.

### Context payload

Using the declared dtypes in `DensePhysicalContext`, its logical payload is:

| Field | Shape/dtype | Bytes |
| --- | --- | ---: |
| `valid_input` | scalar bool | 1 |
| `base_words` | `[12208] uint32` | 48,832 |
| `identity_domains` | `[50] uint32` | 200 |
| `card_valid` | `[50] bool` | 50 |
| `frontier_valid` | `[4] bool` | 4 |
| `frontier_cards` | `[4] int32` | 16 |
| `satisfiable` | scalar bool | 1 |
| `frame_id` | scalar int32 | 4 |
| **Total** | | **49,108** |

The minimal replay views read by the direct constructor are 200 bytes for
`card_identity_mask[50] uint32` and 100 bytes for
`card_birth_boundary[50] int16`; the standard copy vector is 25 bytes as `int8`
or 100 bytes as `int32`. Device buffer alignment, compiler constants, retained
plan memory, and peak temporaries are outside these logical payload totals.

## 9. Comparison with `build_dense_physical_context`

| Question | Current function | Conditional direct path |
| --- | --- | --- |
| Privacy input | plan compiled from observer projection | same projection masks directly |
| Selected coordinate | caller passes current ONTIC frame | validates/derives `(B,o,ONTIC)` |
| Grounded/literal domains | rescans compiled restrictions | uses their proved exact source value `E` |
| Convention relations | evaluates generic machinery; false Guards deactivate rows | omits rows after authenticating the same premise |
| Cardinalities | scans generic table/fixed point | exact standard residual DP |
| Copy support | four-card DP or matching fallback | exact four-card forward/backward DP |
| Dense relation | `build_physical_base` | identical packer and canonical inputs |
| History dependence of this stage | generic scans grow with plan logical counts | none after trusted certificate production |
| Arbitrary-plan behavior | general schema semantics | intentionally unsupported/fail closed |
| Diagnostics | constructs `FrameSolution` counters internally | does not reproduce unused counters |

`INFERENCE`: the direct seam is algorithmically preferable for this one context
because it replaces history-sized generic scans with a bounded exact kernel. It
could also make the context independent of the Mistaken Source cut. This is not
performance evidence: the dense `25^4` base builder remains, certificate work
must stay inside the selected timed boundary, and the complete selected-action
path must still be benchmarked and reviewed.

## 10. Final disposition

The current five-player selected `(B,o,ONTIC)` physical context does **not** need
`solve_knowledge_frame_fast` as an algorithmic matter. It can be reconstructed
exactly from authenticated replay domains and standard copy limits with bounded
residual support, preserving hidden-card correlations and observer privacy.

The permitted conclusion is conditional:

```text
trusted selected coordinate
+ authenticated literal/cardinality writer package
+ A_safe and A_complete
+ exact residual support and identical packing
=> exact DensePhysicalContext without generic Knowledge Frame solving.
```

The next implementation gate, if assigned, is a private device-only direct
constructor plus differential tests against `build_dense_physical_context` on
captured early/mid/late/adversarial supported boundaries, negative mutations for
every premise above, and isolated memory/timing review. This document is source
analysis only and does not promote or approve a prototype.
