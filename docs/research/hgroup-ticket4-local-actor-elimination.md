# Criterion 4.04: actor elimination with local supplier relationships

Correctness evidence, 2026-10-03. The [master checklist](hgroup-tickets-4-5-checklist.md)
still stops at 4.04. This extends the [independent copy cuts](hgroup-ticket4-symbolic-copy-cuts.md)
to arbitrary Boolean identity-local occurrence factors. It does not implement
the production actor engine, prove receiver continuation width, or open 4.05.
The follow-up [receiver cut circuit](hgroup-ticket4-receiver-cut-circuit.md)
implements an exact synchronized prototype consumer and records why modular
actor counts alone do not provide pointwise Boolean zero tests.

## Inputs and the missing relationship

Fix one properly prepared actor mode and keep receiver possibility X symbolic.
Let M be the number of occupied actor slots, at most five. Padding is excluded.
For each identity j, let S_j(X) be its receiver occurrence subset and let
f_j(B, S_j(X)) say whether actor occurrence subset B is allowed. This Boolean
factor includes domains, physical and useful counts, floors, and every applicable
identity-local relation. It must describe complete local constraints, not a sum
of alternative explanations or independent unions of Route factors.

A shared supplier clause contributes:

    visible_original_supplier
      OR (S_j(X) intersects original_receiver_cohort)
      OR (B intersects original_actor_cohort).

Several clauses at j conjoin these tests. This retains arbitrary overlapping
cohorts. Replacing them with a useful-copy floor is unsound: a weak original
supplier can satisfy coverage, and a strong card outside the cohort cannot.
`identity_relationships._include_shared_coverage` already preserves this local
geometry in its full-frame occurrence table. The new obligation is eliminating
the actor while preserving a formula over the SAME receiver possibility.

## Exact arithmetic elimination

For each actor-slot subset A define a degree-M polynomial:

    F_j,A(t; X) = sum(B subset A) f_j(B, S_j(X)) * t**|B|.

The exact number of actor assignments compatible with X is:

    C(X) = coefficient(t**M,
        sum(A subset occupied_actor)
            (-1)**(M - |A|) * product(j=0..24) F_j,A(t; X)).

Expanding a product chooses one occurrence subset B_j per identity. Summing over
A cancels every choice whose union omits an actor slot. The degree-M coefficient
requires exactly M total occurrences. Since their union contains all M slots,
the B_j must be disjoint. Each surviving term is therefore exactly one complete
assignment, without constructing or iterating those assignments in the candidate.

There are at most 32 subsets A, 25 identity factors and six coefficients per
polynomial. Truncate above degree M after each multiplication: later factors have
only nonnegative degrees, so discarded terms cannot contribute to the answer.
Coefficients of F can be prepared by popcounts of allowed-subset words intersected
with static subset/cardinality masks. This is fixed subset algebra, not a
receiver-by-actor world tensor or a sequence of complete-hand trials.

Unsigned arithmetic modulo 2**32 is sufficient. Intermediate sums/products may
wrap, but the final integer count satisfies 0 <= C <= 25**M <= 9,765,625.
Consequently its residue equals the exact count, including its zero test.
This bound assumes Boolean factors and one count per assignment. Counting
multiple Route explanations per assignment would invalidate that justification.
For M=0 the answer is simply the product of all f_j(empty, S_j(X)).

## Support and interpretation semantics

To count support for actor slot s having identity j, replace only F_j,A with:

    F_tag_j,A(t; X) = sum(B subset A, s in B) f_j(B, S_j(X)) * t**|B|.

Use the same coefficient and inclusion-exclusion formula. A nonzero result
establishes S(s,j,X); it retains one coherent assignment for every required
factor, rather than intersecting separately supported witnesses.

All identity factors can be processed in forward order. An ordinary polynomial
accumulator advances by multiplication. A tag born at identity j uses the
ordinary prefix times F_tag_j,A, then multiplies subsequent ordinary factors.
Already born tags advance independently. This describes a single forward
arithmetic construction; it does not assert that carrying every tag and mode
already meets the eventual production resource requirements. The experiment
below deliberately computes each tag separately for clarity.

Keep ordinary, omitted-target and independent-absence modes distinct. Their
local factors must be compiled from their own real domains, charges and source
exclusions. Test each mode's resulting count before applying the existing
pointwise interpretation and discard-priority formulas. Neither complementing
support after receiver union nor locally combining incompatible Route choices
is licensed by this theorem.

## Existing guarded producer and the smaller one-clause case

Source inspection finds that the current producer can retain at most one distinct
unsettled shared-coverage event from empty initialization: recipient records are
copies of that event; their public applicability makes every actor fail the
producer's no-prior-relationship guard until the event settles. This is a
limitation of current inference, not a bound for the requested complete engine.
Externally synthesized or older banks need not satisfy it.

For one clause, the independent Hall formulas already give a smaller exact
extension. Let b(X) mean a visible or receiver original supplier supplies j.
Its actor feasibility is `(b(X) AND H0(X)) OR OR_s S0(s,j,X)` over the actor
cohort. For all support tags, OR the complete support results of supplier-slot
cofactors s=j, or use the ordinary result when b(X) holds. Each cofactor fixes
one supplier but leaves every other actor slot uncertain. This uses at most
64 + 5*32 = 224 cut inequalities per H5 mode. Separately intersecting S0(t,k)
with supplier support is unsound because the witnesses can conflict.

## Executable evidence and remaining integration

Root executed `/private/tmp/hgroup-ticket4-local-actor-counts.py` through `uv run`.
The adjacent JSON records PASS for 120 arbitrary local-factor models and 150
physical/useful/cohort models; 145 models have at least one compatible actor.
Actor widths are 0–5, receiver widths 1–3, and randomized cases use three
identities. Every exact count and every actor support tag matches an independent
complete-assignment reference. The physical reference checks original cards,
capacities, useful bounds and source cohorts directly, without compiled tables.

Three literal controls verify conflicting support witnesses and both sides of
receiver-dependent clause discharge. The 25-identity unrestricted case yields
25**5 assignments and 25**4 assignments for a fixed tag; a separate integer
subtotal check confirms that the modular computation encounters a negative
intermediate value. This is correctness evidence, not timing or memory evidence.
Script SHA256:
`8d68e593e8c2be0334e8b20bf1e31751c5b582bc46135f4beaa5f4906ff8f96d`.
An independent Ticket 4 agent reviewed the proof and script and reran the same
checks successfully. Review confirmed that dead identities consume physical
copies but no useful charge, and multiple qualifying suppliers do not multiply
one assignment's count. Original-cohort provenance and padded-slot remapping
remain caller obligations, not properties established by these small models.

The remaining production gap is explicit: the shared solver currently projects
support by unioning receiver alternatives. It cannot yet retain and consume the
symbolic Boolean/arithmetic actor predicate before that union. The next 4.04
step is a synchronized receiver-formula consumer using these local factors,
with exact handling of ordinary, omitted and absence modes. Formula size alone
does not prove a practical representation for those receiver continuations.
Cross-identity NAND and conditional Route residuals also require their real
state; they are not silently covered by scalar f_j. No source implementation,
production test, benchmark or protected-verifier run occurred for this proof.
