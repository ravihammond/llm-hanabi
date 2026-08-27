# Independent review: frontier-cardinality proof candidate

Review target:
`prototypes/hsm-realtime/evidence/current/frontier-cardinality-lemma.md`.

Review role: independent source/proof red-team. I did not author the candidate.
I did not edit protected source or the candidate, and I did not execute tests.

## Verdict

The important structural result survives source review, but the document does
not pass unchanged.

- **PASS, conditional:** on the supported five-player selected-action call
  graph, a non-ONTIC base frame has at most eight nonsingleton born-card
  domains, and an ONTIC frame has at most four. I found no reachable-history
  counterexample in the archive/projection writers.
- **PASS, conditional:** after rejecting empty valid domains, the proposed
  residual-identity subset DP is feasibility-equivalent to the current
  card-to-copy-slot matching problem, and an analogous forward/backward DP can
  recover its identity-level supported edges.
- **PASS, narrowly scoped:** the physical-witness DFS cannot change the
  existence Boolean for plans emitted by the current compiler, because its only
  post-cell checks are the same standard-copy upper bounds and matching. This
  is a statement about current executed behavior, not by itself a proof that
  every higher-level H-Group relation is semantically complete.
- **FAIL as written:** Lemma 3 overlooks the solver API's ability to make an
  otherwise absent card valid through optional assumptions; Theorem 1 omits the
  mandatory empty-valid-domain rejection; Lemma 4 is imprecise about which
  ONTIC observer owns the rows; and the JAX memory arithmetic is wrong by a
  factor of 25.

**Promotion verdict: retain `CONCEPTUAL` in the evidence ledger for now.** The
core is precise enough to implement and is a high-priority prototype, but this
candidate's own required differential and reachable-history falsification
steps have not run. After the corrections below and successful matching,
support-edge, witness-Boolean, and frontier-bound differential tests, promotion
to `VIABLE` is justified. Nothing in this review supports `FINALIST` status.

## Material inspected

I checked the claims directly against:

- `replay/archive.py:40-272,335-571,573-724,726-882`;
- `replay/projection.py:132-181,228-358`;
- `replay/preparation.py:138-193,196-378`;
- `solver/plan_compilation.py:35-46,76-159,162-267`;
- `rules/clues/branch.py:17-136`;
- `solver/propagation.py:49-233,236-551`;
- `solver/cardinality.py:20-116`;
- `solver/matching.py:41-288`;
- `solver/knowledge.py:34-291,294-487`;
- `solver/semantic_cells.py:389-467,469-660`;
- `solver/solve.py:452-497,567-749`;
- `history/interpretation.py:161-314,317-436`;
- `history/fixed_point.py:242-333`;
- `projections/selected.py:49-149`;
- `solver/plan_storage.py:42-104` and
  `solver/capacities.py:110-196,225-255`.

I also reconciled the review with `AUDIT` sections 1.2, 7.2, 7.3, 7.6, 7.8,
8.7-8.9, 9.4, 10.1-10.7, 13, and 14. In particular, `AUDIT` establishes that
exactness is conditional on proof-derived capacities, that selected solving
does not surface every capacity status, and that the current witness search
reruns Cardinality propagation and complete matching rather than the complete
semantic-relation pipeline.

## Claim-by-claim review

### Lemma 1: historical projected-domain frontier

**Result: PASS for supported archive states and base non-ONTIC frame
restrictions.**

The proof needs all of the following source facts, and all are present:

1. Five-player live hand size is four even though the padded HSM hand axis is
   five (`archive.py:80-116`; `capacities.py:110-115`).
2. At boundary zero, every live card is remembered as a singleton by every
   non-owner and as zero by its owner (`archive.py:158-197`).
3. On a draw, every non-drawing observer receives the new singleton identity;
   the drawer receives zero (`archive.py:420-498`).
4. On a play, successful or failed, and on a discard, every observer receives
   the revealed singleton before the next boundary (`archive.py:398-418,
   480-498`).
5. A clue copies remembered identities and intersects the recipient's literal
   domains; it never widens either (`archive.py:573-724`).
6. A Grounded Repair is accumulated by allowed-mask intersection and excluded-
   mask union, and is propagated only from its availability boundary onward
   (`archive.py:726-882`).
7. For a historical frame observer `a`, projection uses `a`'s literal domain
   when `a` owns the card and the selected outer observer's boundary domain
   otherwise (`projection.py:259-287`).
8. A non-ONTIC restriction includes only cards born by the frame boundary
   (`plan_compilation.py:187-220`).

For a born card outside `H_a(r) union H_o(r)`, the exhaustive zone split is:

- in a third player's hand: `o` was a non-owner at initial deal or a non-drawer
  at birth, so `o`'s remembered domain is singleton;
- in discard or firework: the public departure installed a singleton for every
  observer.

There is no other born-card zone (`CardZone` is UNBORN, HAND, DISCARD, or
FIREWORK). Since cards never transfer between hands, a card cannot evade this
case split by moving from `o` to a third player. Grounded and literal updates
only intersect. Thus all nonsingleton base domains are contained in the two
live hands, giving `4+4=8`; if `a=o`, the union has size at most four.

**Qualification required in the candidate:** this is a claim about base frame
restrictions compiled from a supported archive. It is not a theorem about
arbitrary inputs accepted by the low-level solver API; see the Lemma 3 failure.

### Lemma 2: ONTIC exact-action frontier

**Result: PASS for all compiler-created ONTIC frames, including historical
Mistaken-action roots.**

For an ONTIC restriction, the compiler uses

```text
projection.card_identity_mask_at_evidence_B[k]
AND observer_identity_mask_by_boundary[r,a,k]
```

and includes every card born by `B` (`plan_compilation.py:187-220`). The first
factor belongs to the outer observer at `B` (`projection.py:242-246,299-325`).
Any evidence-born card outside `H_o(B)` is either in another hand and remembered
as a singleton by `o`, or publicly revealed after leaving a hand. Intersection
with the historical factor can only retain that singleton or produce zero.
Cards born after `r` therefore do not break the bound: their historical factor
may be full, but their evidence-`B` factor is nonsingleton only if they are in
`H_o(B)`.

The current selected solve uses `(B,o,ONTIC)`
(`projections/selected.py:74-92`). Historical fixed-point roots also deliberately
use `roots.observer`, which is set to the selected outer perspective rather than
the historical actor (`interpretation.py:423-431`; `fixed_point.py:273-303`).
The stronger source statement nevertheless holds for any compiler-created
ONTIC observer `a`, because the outer-`B` intersection controls the frontier.

Repairs available after `r` do not create a counterexample. The historical
factor uses the repair checkpoint at `r`, while the outer factor uses evidence
at `B`; both are intersections. Failed plays are also covered because the same
card-transition writer reveals the acted card before the post-action boundary.

### Lemma 3: solver stages preserve the frontier

**Result: FAIL as stated; PASS after narrowing the claim to the actual selected
call graph.**

The listed relation and propagation operations are indeed intersections:

- base and clue-branch restrictions intersect masks
  (`branch.py:82-127`; `propagation.py:498-528`);
- Connection, Prerequisite, and Witness rows intersect resolved masks
  (`propagation.py:236-370`);
- disjunctive Connection packages OR alternative support and then intersect it
  with the current domains (`propagation.py:371-480`);
- Cardinality operations remove or require masks only by intersection
  (`cardinality.py:44-80`);
- matching filters to supported edges (`matching.py:256-282`);
- Semantic Cells intersect predicate-side masks
  (`semantic_cells.py:389-467`).

However, `prepare_knowledge_frame_domains` exposes two optional assumption
routes that can enlarge the **valid-card set** even though they do not widen an
already-valid domain:

```text
card_valid[safe_assumed_card] |= assumption_applies
card_valid |= (assumed_identity_domains != 0)
```

(`propagation.py:529-548`). A legal low-level call could therefore attach a
multibit assumption to a card absent from a non-ONTIC base frame and exceed the
eight-card frontier. This is a concrete counterexample to the universal wording
"every current domain operation ... cannot move ambiguity outside the base
frontier."

It does not falsify the current selected-action call graph. Direct chronological
non-ONTIC solves pass no assumptions (`interpretation.py:181-188,238-248`).
Semantic Cell verification passes an all-card assumption only after an ONTIC
base solve, and `_physical_semantic_partition` starts from the solution domains,
which are zero on invalid cards (`semantic_cells.py:494-531`; `matching.py:
271-282`). No current call site supplies `assumed_card_id`.

**Required correction:** state the call-graph invariant explicitly:

```text
For current selected execution, non-ONTIC solves receive no optional
assumptions. Every assumed-domain solve is ONTIC and its nonzero assumption
support is a subset of the preceding ONTIC solution.card_valid set.
```

Do not claim the bound for arbitrary `solve_knowledge_frame` callers unless the
implementation enforces that invariant or the theorem includes it as a checked
precondition.

### Lemma 4: current Cardinality row family

**Result: PASS with one wording correction.**

A repository-wide source search found one plan-table writer:
`_compile_copy_cardinalities` (`plan_compilation.py:104-159`). The only other
construction is the empty table (`plan_storage.py:93-104`); the cache named
"cardinalities" stores propagation results and does not mutate the plan table.
Rule compilers do not append Cardinality rows.

Each emitted row has:

- one singleton identity bit;
- minimum zero and maximum equal to the standard copy count;
- every evidence-born Stable Card as a unique member;
- no Guard or Source, because the writer preserves the empty table's `-1`
  reference columns;
- a frame ID `(b,o,ONTIC)`, where `o=request.perspective_player`.

**Required correction:** the plan contains `P` ONTIC frame rows per boundary,
but Cardinality rows are emitted only for the outer-perspective ONTIC frame.
Thus `(b,o,ONTIC)` sees exactly 25 rows; `(b,a,ONTIC)` for `a != o` sees zero.
The selected and historical exact paths both use `o`, so the operational claim
is unaffected. Replace "that boundary's ONTIC frame" and "one Knowledge Frame
sees" with this exact coordinate.

The statement is still correctly limited to the audited snapshot. The schema
can represent guarded, sourced, lower-bounded, multi-identity, and proper-subset
rows, and the DP does not cover those without a separate exact treatment.

### Theorem 1: residual-capacity feasibility

**Result: FAIL as written; proof passes after a mandatory empty-domain check.**

The counterexample is minimal. Let one valid card have domain zero. Then it is
not in the stated ambiguous set `A`. The definition `F=V-A` calls it a singleton
even though it has no identity. Depending on how `fixed` is implemented, the
card is either ignored or has no defined identity; the final state `DP[I,A]`
can be true. Current matching rejects it because the card has no compatible
copy slot (`matching.py:166-190`).

**Required correction:** before defining the partition, require and check:

```text
for every c in V:
    D[c] &= (1 << I) - 1
    if D[c] == 0: reject
A = {c in V : popcount(D[c]) > 1}
F = {c in V : popcount(D[c]) == 1}
```

The mask operation is redundant for current emitted plans but makes the DP's
input contract explicit. With nonemptiness established, `V=A disjoint_union F`
and the proof is sound:

- any DP path partitions ambiguous cards by identity, respects their domains,
  and uses at most the residual number of identical copy slots;
- arbitrarily labeling the used identical slots constructs a matching;
- any matching groups cards by slot identity and therefore gives a DP path.

Subtracting fixed singleton counts is exact because `card_valid` is a set, not
a multiset, and the current compiled member list is the same evidence-born set
for ONTIC frames. Non-ONTIC frames have no applicable Cardinality rows but the
same standard-copy-slot matching, so the same residual argument applies.

The `O(I*3^n)` transition count is correct for the displayed state/submask
recurrence: over every prefix subset `S`, all subsets of `A-S` total `3^n`.
It is a word-operation bound for `n<=8`, not an end-to-end or wall-clock bound.

One bridge should be added if the candidate intends to remove Cardinality
propagation as well as matching. For current rows, minimum zero never forces a
nontrivial inclusion, and an identity is removed after its copy maximum is
filled only when no complete matching can use that edge. Exact matching support,
and therefore exact DP support, subsumes those row effects. This implication is
not true for the general Cardinality schema.

### Theorem 2: supported domains

**Result: PASS at the identity-support level after Theorem 1's precheck, but the
output and recurrence contracts need tightening.**

Define the reverse table explicitly, for example:

```text
R[x,S] = identities x..I-1 can assign exactly ambiguous subset S.
```

Then an edge `(c,x)` is supported iff a forward prefix, an allowed identity-`x`
subset containing `c`, and a reverse suffix partition all remaining cards. This
is exactly the usual "edge belongs to some full assignment" criterion. Grouping
or labeling identical copy slots does not change the identity bit returned by
`enforce_copy_feasibility`, which OR-reduces supported slots by identity
(`matching.py:262-274`).

Required output qualifications:

- if feasibility is false, every valid-card output domain must be zero, as in
  current matching;
- a singleton card's sole edge is supported iff the whole frame is feasible;
- invalid-card output domains are zero;
- equivalence covers `satisfiable`, `card_valid`, and identity-domain support,
  not the current `FrameSolution` diagnostic counters (`matching_requests`,
  traversals, reused-result counts, and avoided-work counts). A replacement
  must define whether those diagnostics are emulated or intentionally outside
  the selected semantic contract.

If a transition updates per-card support naively, include an `n` factor in a
bit-operation model. With an eight-bit card subset represented in one machine
word, all cards in `T` can be accumulated together and the stated word-level
`O(I*3^n)` support construction is plausible. The prototype must report the
actual JAX lowering and batch memory rather than relying on this model.

### Corollary: physical-witness DFS redundancy

**Result: PASS for current emitted plans and current observable existence, with
strict scope.**

The decisive source trace is:

1. a Semantic Cell is intersected into the already matched solution domains;
2. `solve_knowledge_frame_cached` reruns restrictions, relationship-package
   propagation, current Cardinality rows, and exact matching under that
   assumption;
3. `has_feasible_frame_candidate` then branches only on the returned domains
   and reruns **only** Cardinality propagation and complete matching
   (`semantic_cells.py:520-540`; `knowledge.py:294-487`).

If the constrained solution is satisfiable, its internal complete matching is
already a full assignment. Every active current Cardinality row is a standard-
copy upper bound that every such matching satisfies. Following the identities
of that matching gives a DFS branch that cannot be pruned, so the DFS eventually
returns true. If the constrained solution is unsatisfiable, the DFS initializes
itself done and returns false. Hence, for this row family, the witness Boolean is
identical to `constrained.satisfiable`.

Connection packages, Witness relation rows, Provenance, and physical predicate
formulas do not refute this behavioral equivalence: the constrained frame solve
has already applied them, and the existing physical-witness DFS does not reapply
them as singleton choices are made. The DP replacement must preserve the
preceding relation/package and Semantic Cell computations; this corollary does
not authorize deleting them or treating their domains as independent.

There are three important non-claims:

1. This does not prove that domain-level disjunctive package propagation is a
   complete encoding of an intended cross-card package-choice semantics. It
   proves parity with what the current witness stage actually checks.
2. It does not cover any future/general Cardinality rows. Such rows need an
   exact generalized DP/CSP treatment or an exact bounded fallback.
3. It does not repair plan/license/relationship capacity overflow. `AUDIT` notes
   that exactness is conditional on proof-derived capacities, while selected
   classification discards some capacity Booleans. DP parity on a truncated
   plan is not proof of full H-Group semantic parity.

## JAX representation correction

The arithmetic in the candidate is wrong:

```text
25 * 256 * 256 = 1,638,400 booleans,
not 65,536 booleans.
```

`65,536` is one `256 x 256` identity slice. At one byte per Boolean, the full
dense tensor is about 1.56 MiB per lane before compiler temporaries; at batch
width 1,024 it is about 1.56 GiB if independently materialized. XLA may fuse or
share topology-constant data, but that must be demonstrated rather than assumed.
The prototype should prefer an implicit/submask formulation unless measured
lowering proves the dense operator is shared or eliminated.

The proposed `uint64` bit packing also requires an explicit JAX precision/
`jax_enable_x64` contract and backend measurement. A `[26,256] bool` table or
32-bit word packing avoids silently depending on unavailable 64-bit behavior.

## Required changes before prototype evidence can promote the idea

1. Add the zero-domain precheck and define `A`/`F` as a genuine partition.
2. Restrict Lemma 3 to the selected call graph or enforce assumption support as
   a subset of base `card_valid`.
3. State that Cardinality rows belong only to `(b,o,ONTIC)` and that other
   frame coordinates see zero rows.
4. Specify support output for infeasible, singleton, and invalid cards, and
   distinguish semantic fields from diagnostic work counters.
5. Add the short proof that current copy Cardinality propagation is subsumed by
   exact matching/DP support.
6. Preserve all preceding relation-package, predicate, formula, Decision,
   Guard, Source, and Semantic Cell logic; the reviewed theorem removes only
   the physical copy/witness subproblem.
7. Correct dense-memory arithmetic and measure actual compiled batch memory.
8. Execute the candidate's already listed reachable-history frontier checks,
   reduced exhaustive matching comparisons, randomized supported-edge
   comparisons, captured-plan witness Boolean comparisons, and malformed/general
   Cardinality fallback tests.

Subject to those corrections, I found no source-level reason the bounded
frontier and residual-copy DP cannot be used as an exact physical-layer
component of the larger redesign. It does not on its own address the Decision,
Semantic Cell, package-propagation, fixed-point history, or end-to-end latency
terms, so it cannot qualify the complete selected-action algorithm.

## Superseding correction verdict

Changed-passage recheck performed after the coordinator revised the candidate.
This section supersedes the earlier **FAIL as written** findings only; the
source review, scope cautions, and unexecuted-validation verdict above remain.
I rechecked only the passages changed in response to this review and did not run
tests.

All eight requested correction classes are now present and technically
consistent with the reviewed source:

1. **PASS — assumption scope.** Lemma 3 now expressly excludes arbitrary
   low-level callers, records both valid-card expansion routes, and states the
   actual selected call-graph invariant: non-ONTIC chronological solves carry
   no optional assumptions, while ONTIC Semantic Cell assumptions inherit
   nonzero support only from the preceding ONTIC solution.
2. **PASS — ONTIC row coordinate.** Lemma 4 now names `(b,o,ONTIC)` exactly,
   gives it 25 rows, gives `(b,a,ONTIC)` for `a!=o` zero rows, and notes that the
   selected and historical exact paths both use `o`.
3. **PASS — domain partition.** Theorem 1 masks to the low `I` bits, rejects
   every empty valid domain, and only then defines the singleton/ambiguous
   partition. This removes the zero-domain counterexample.
4. **PASS — copy-row subsumption.** The added bridge correctly observes that a
   zero minimum has no nontrivial inclusion effect and that maximum-filled
   identity edges removed by propagation are precisely edges excluded from all
   complete copy assignments. It also preserves the required warning that this
   does not generalize to the full Cardinality schema.
5. **PASS — supported-output boundary.** Theorem 2 now specifies infeasible,
   singleton, ambiguous, and invalid-card outputs and limits equivalence to the
   semantic `FrameSolution` fields.
6. **PASS — diagnostic boundary.** Matching work counters are explicitly
   excluded from the semantic equivalence and must be emulated separately if a
   profiler consumer requires them.
7. **PASS — dense-memory correction.** The candidate now gives
   `25*256*256=1,638,400` Boolean entries, about 1.56 MiB per independently
   materialized lane and about 1.56 GiB at width 1,024, with fusion/sharing
   treated as something to measure rather than assume.
8. **PASS — 64-bit contract.** `uint64` packing is now conditional on an
   explicit `jax_enable_x64` and backend contract, with Boolean and 32-bit
   layouts retained as alternatives.

**Superseding document verdict: PASS for source/proof screening, with no open
textual blocker from this review.** The core candidate is now implementation-
ready. Its ledger classification should nevertheless remain `CONCEPTUAL` until
the already-declared reachable-history, matching/support, captured-witness, and
general-Cardinality differential tests produce runnable evidence; those tests,
not further proof prose, are the remaining promotion gate to `VIABLE`.
