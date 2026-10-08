# Criterion 4.04: consume the actor predicate before receiver projection

Correctness investigation, 2026-10-03. Follow the strict ascending order in the
[master checklist](hgroup-tickets-4-5-checklist.md). This adds an executable
consumer for a symbolic actor predicate. It remains a dictionary-backed proof,
not production JAX, a practical allocation bound, or completion of 4.04.
The follow-up [actor residual state](hgroup-ticket4-actor-residual-state.md)
validates exact endpoint cofactors and a simpler packed actor-word key. It also
adds explicit accepted-combination checks beyond this initial prototype's
projection and representative-witness checks.

## Why the preceding count formula is insufficient by itself

The [local actor count](hgroup-ticket4-local-actor-elimination.md) is exact for
each receiver possibility X. Its zero test must also happen at that same X.
Projecting or summing different X before testing for zero changes the meaning.
Addition and multiplication modulo 2**32 cannot implement an exact Boolean
zero-test even on counts 0 and 2: polynomials preserve congruence modulo two,
whereas the requested results 1 and 0 have different parity.

Ordinary squarefree slot-polynomial multiplication does not fix this problem.
It combines disjoint position assignments; conjunction of two actor predicates
must evaluate both on the same complete receiver assignment. In particular a
full-hand squarefree monomial squares to zero, whereas an assignment indicator
must be idempotent. This rules out that shortcut, not every algebraic approach.

The new construction uses a Boolean circuit of identity-local count cuts, with
complement retained explicitly. It avoids converting actor counts into a large
scalar zero-test polynomial.

## Eliminate the actor using slot partitions

Fix one correctly prepared actor mode. Its Boolean local factor f_j(B,S) says
whether identity j can occupy actor-slot subset B when its receiver occurrence
is S. Occupied actor width M is at most five; padding must be removed first.

Every actor assignment uniquely partitions its occupied slots into nonempty
blocks of equal identity. There are 1, 1, 2, 5, 15 and 52 such partitions for
M=0 through 5. These are partitions of positions, not actor identity assignments.
For one partition with K blocks, define:

    D_b(X) = identities j with f_j(b, S_j(X)) true
    Mandatory(X) = identities j with f_j(empty, S_j(X)) false.

The blocks must be matched injectively to identities, and every mandatory
identity must be used. For every subset Q of the blocks, let N(Q) be the union
of their D_b. This matching exists exactly when both inequalities hold:

    |N(Q)| >= |Q|
    |Mandatory minus N(Q)| <= K - |Q|.

The first family is ordinary Hall feasibility. The second ensures that mandatory
identities not accessible from Q can all be supplied by the remaining blocks.
For sufficiency, add I-K dummy blocks adjacent to all optional identities, where
I is the identity count. Hall inequalities without dummies give the first family;
the strongest inequalities containing dummies give the second. A perfect matching
then covers the real blocks and every mandatory identity. I<K is already rejected
by the first family's complete-block cut. The K=0 case still rejects any forbidden
empty identity occurrence.

OR the complete partition predicates to obtain H(X). For support s=j, mark
identity j's local factor to permit only actor subsets containing s, then apply
the same formula. This retains every other identity's empty-occurrence obligation.
The maximum unshared feasibility formula has 908 inequalities across all 52 H5
partitions; the smaller widths have 2, 4, 12, 44 and 188. This counts formulas
for one mode, not support tags, all callers or receiver continuation states.

## A synchronized receiver consumer

Each cut counts identity-local Boolean predicates of S_j(X). Compile these as
threshold nodes containing a required count and each identity's packed truth
table. AND, OR and NOT nodes compose the full pointwise actor predicate.

The forward identity sweep carries `(used_receiver_positions, residual_formula)`.
At identity j, select an occurrence subset from the remaining receiver positions
whose domains permit j. Substitute that SAME subset into every Boolean branch,
subtract its contribution from each threshold, and remove the consumed terms.
Fold constants, flatten identical Boolean operators, deduplicate their children
and cancel exact complements. Reject false residuals.

Merge two prefixes only when both their used-position masks and their complete
normalized residual formulas are equal. At the same identity boundary they then
have identical allowed suffixes. Their receiver marginal provenance can be
unioned, while one whole original receiver-prefix witness is retained. Never
construct a witness from unioned marginal masks. At the end accept only a full
receiver mask with residual true.

The representative receiver prefix also carries one real partial actor assignment
for each reachable actor-slot subset in each query mode (at most 32 per mode).
The same receiver occurrence advances these witnesses through that mode's allowed
actor subsets. For each destination actor subset, retain one coherent assignment;
all future local factors depend only on the occupied subset, not which earlier
identity supplied it. When receiver states merge, keep the entire receiver and
actor-witness payload from one original state. Final full actor-subset entries
then supply real joint witnesses for precisely the modes feasible at that retained
receiver hand. Separate counterexample modes may retain different actor hands.

This is one forward identity sweep in the candidate. It does not test complete
receiver hands one at a time, build receiver-by-actor worlds, or prepare backward
families of suffix languages. However, its dictionary and expression cache have
no production allocation bound. Equal-syntax normalization is sufficient for safe
merging; it is not a proof of a small minimal semantic state space.

## Executed evidence

Root and an independent Ticket 4 agent executed the standard-library scripts
through `uv run`; only the references enumerate small complete assignments.

- `/private/tmp/hgroup-ticket4-partition-actor-cuts.py`: 240 arbitrary-factor,
  320 exhaustive-factor and 180 physical/useful/shared-cohort models, plus ten
  fixed controls. Actor widths 0–5. Feasibility, marked-factor support and
  pinned-block support all match independent complete-assignment references.
- `/private/tmp/hgroup-ticket4-receiver-cut-circuit.py`: 160 receiver projections,
  comprising 80 restricted counterexample modes and 80 independently prepared
  mode pairs. H AND NOT E feasibility, every receiver marginal and a real
  receiver witness match independent references. Every mode's paired actor
  witness or infeasibility also matches its independent complete-hand check.
  Sixty models accept; there
  are 137 equal-residual merges and an observed peak of 25 states.
- The full 25-identity, five-actor-slot, five-receiver-slot mixed-discard grammar
  compiles H AND NOT E_target AND E_earlier. One projection accepts exactly G/B
  and B/G, rejecting G/G and B/B without narrowing either supplier's marginal.
  There are 16 merges and an observed peak of 40 states.
- A separate control has two actor counterexample modes with disjoint actor
  witnesses. Both existence predicates hold at the SAME receiver possibility;
  their conjunction accepts even though intersecting their actor assignments
  would incorrectly reject. Earlier-slot priority needs this quantifier order.
  The two retained actor witnesses are explicitly checked to differ.

The mixed example models the existing production test grammar; it does not invoke
the HSM or establish a native clue history. Its useful promotion is vacuous because
all other cards are weak and useful floors are zero. The 25-identity expected
answers are four analytic cases, not an exhaustive actor-hand reference.
The additional independently prepared mode pairs show that the consumer does not
assume E implies H; they do not validate production omission preparation.

Adjacent JSON files hold results; root also saved the partition rerun as
`/private/tmp/hgroup-ticket4-partition-actor-cuts-root.json`. Frozen script hashes:

    partition: 9be6bb211e60ab4edcde89cfea2d2dc2c8ffbd6333ab33c8cc63d8247c7ee70b
    receiver:  417a55fde7195c5f2f2aa20f5e4fc44c65e9371940a1663da42b4d04c8745abb

Independent review reran the final receiver script and found no defect under its
local-mode contract. It specifically checked that equal-residual merges retain
the entire representative receiver and all of its mode witness banks together.
The output stores representative joint witnesses, not a witness for each support
bit. The fixed-revision changed-size check passed for 187 final-tree files.

The existing production test was freshly rerun separately:

    uv run pytest tests/src/rl/conventions/h_group/test_discard_actor_knowledge.py::test_discard_retains_every_live_identity_in_mixed_actor_knowledge -q

It remains RED (exit 1): expected `(False, True, True, False)` but production
returns `(True, True, True, True)`. Pre-action support, initial feasibility,
original Follow, nonviolation and no-overflow controls all pass before that
assertion. Log: `/private/tmp/hgroup-ticket4-cut-consumer-production-red.log`.
The run used JAX 0.4.33 and a writable temporary compilation cache; this was
functional validation, not a performance measurement or production GREEN.

## Production obligations still open

The production query path does not yet consume these residual formulas. The
next 4.04 step is a fixed-shape representation of the exact synchronized residuals
at the shared query seam, together with correctly prepared ordinary, omitted and
absence modes. An arbitrary state cap or silently skipped predicate is not a
valid translation. The observed peaks above are not proposed capacities or
memory/timing measurements.

Random local-factor models do not prove production provenance, observer safety,
Route membership or mode compilation. Nonlocal NAND/counters and unresolved Route
safety correlations are not scalar f_j and must not be dropped. Every applicable
receiver-only constraint must also be represented. The retained witness here is
coherent for the supplied local modes, but the production solver's frame/card
mapping and witness contract still need integration. Full discard hierarchy,
multiple original interpretations and
repeated-action retention also remain unfinished.

An optional identity-local factor backend was considered, but adding a separate
disjoint-domain producer and codec recognizer would create another guarded
fragment while leaving general residual formulas unhandled. No such producer was
added. A future exact simplifier must feed the same complete predicate consumer.
No runtime source changed and no performance gates ran during this investigation.
