# Criterion 4.04: exact symbolic actor copy cuts

Correctness investigation, 2026-10-03. Follow the strict ascending order in the
[master checklist](hgroup-tickets-4-5-checklist.md). This supplies a bounded
formula for part of the current actor calculation, not completion of 4.04 or
permission to begin a later criterion. It complements the
[actor-context experiments](hgroup-ticket4-actor-context-signatures.md).

This is a concrete formula for fully uncertain actor cards under independent
physical/useful-copy constraints. It does not establish a receiver-frontier
width, production integration, or general Route compilation.
The subsequent [local actor elimination](hgroup-ticket4-local-actor-elimination.md)
extends the algebra to arbitrary Boolean identity-local supplier factors; it
also records the smaller exact Hall extension for one shared supplier clause.

## Prepared mode contract

Fix one receiver interpretation and one properly prepared actor query mode.
There are M occupied actor positions, M <= H <= 5. Each actor position s has an
independent domain D_s and a fixed strong flag p_s. A publicly live identity set
L determines which strong assignments consume useful copies; dead assignments
consume only physical copies. Outside both hidden hands, visible physical and
strong charges have already been subtracted exactly once.

For identity j, let c_j be remaining physical capacity, u_j useful ceiling, and
l_j useful floor BEFORE the receiver hand is assigned. These are mode-specific:
omission must prepare its real domains, flags and floors, not reuse an ordinary
mode by assumption. Receiver slot strong flags are also mode-specific.

For a symbolic receiver assignment X define:

- n_j(X): receiver positions assigned j;
- k_j(X): receiver positions assigned j which have a strong flag AND j is live;
- C_j = c_j - n_j;
- U_j = u_j - k_j;
- L_j = max(0, l_j - k_j).

The actor feasibility problem now has independent domains and residual bounds
(C,U,L). No actual actor identities were substituted. Receiver domain/guard
validity remains a separate input condition; invalid receiver assignments are
not legalized by this formula.

## Exact two cut families

For every actor-position subset A (at most 32), form constant neighborhoods:

- V_A = union of D_s intersect live for strong s in A;
- W_A = union of each D_s after removing that slot's strong/live edges.

The occupied subset cardinality is a=|A|. There is an actor assignment iff all
bound guards hold and both inequalities hold for every A:

    sum(j in W_A) C_j
      + sum(j in V_A minus W_A) min(C_j,U_j)
      - sum(j in W_A minus V_A) L_j >= a

    sum(j outside V_A) L_j <= M-a.

The bound guards are C>=0, U>=0, L>=0, L<=C, L<=U, L<=H.
The final guard is redundant with the complete lower family but matches the
source contract. Empty actor domains and absent actor slots are handled by
neighborhoods and occupied cardinalities, not by hidden-hand cases.

These are exactly the circulation cuts used by
`grounding_support._independent_tight_cuts`. Actor-slot demand is one; weak
edges feed physical identity capacity directly; strong/live edges pass through
a useful gateway with lower/upper bound. Eliminating gateway-side choices from
Hoffman circulation cuts yields the upper and lower families above. In
particular, subtracting L on weak-only neighborhoods is necessary: those weak
cards may not consume copies reserved for useful floors elsewhere.

Thus each prepared H5 mode has at most 64 scalar cut inequalities, independently
of how many complete actor assignments its domains admit. Repeated or redundant
cuts can remain; no arbitrary truncation is involved.

## What counts as a count-cut formula

Keep the 25 shared values min(c-n,u-k) and 25 values max(0,l-k) as arithmetic
gates. Each subset cut is a fixed masked sum of these and c-n. This is a finite,
explicit arithmetic predicate over receiver occurrence counts and strong
charges, with no actor-assignment enumeration or backward language families.

It can also be written as affine threshold inequalities, but expansion can be
large. Put B=V minus W and D=W minus V. The upper inequality is equivalent to:

    sum(W) n + sum(B) max(n-c,k-u) + sum(D) max(0,l-k)
        <= sum(W) c - a.

For every selection F subset B of the physical branches and E subset D of the
nonzero floor branches, require:

    sum(W) n + sum(F) n + sum(B minus F) k - sum(E) k
       <= sum(W) c + sum(F) c + sum(B minus F) u - sum(E) l - a.

Here W and B are disjoint and E subset W. Consequently each receiver
slot/identity indicator has coefficient zero or one: E charges weak receiver
copies only, B minus F strong receiver copies only, and other named regions all
copies. These are edge-class count cuts, not necessarily plain identity-mask
counts. There may be 2**(|B|+|D|) branches per cut; the shared min/max DAG avoids
materializing them.

Similarly the lower cut is equivalent, for every E outside V, to:

    sum(E) k >= sum(E) l - (M-a).

The residual guards also have simple count forms. L<=C is equivalent to both
n<=c and n-k<=c-l. L<=U follows from k<=u and the constant prerequisite l<=u.
Keeping max gates is the smaller exact representation.

In native useful-ceiling-zero/one modes with valid bounds, min(C,U) is just
[C>=1 AND U>=1], and L is a missing-floor bit. This simplifies the arithmetic
but does not turn all cut conjunctions/complements into unary occurrence tables.
It also does not bound the number of receiver continuation states.

## All supported identities, without one matching query per assignment

One ordinary mode's cut slacks already yield every S(s,j). Let upper_A and
lower_A denote the two nonnegative slacks. For a slot s, inspect only subsets A
not containing s. A weak edge to j is forbidden by a tight upper cut when:

    j in W_A
    OR (j in V_A AND C_j<=U_j)
    OR (j outside (W_A union V_A) AND C_j=L_j).

A strong/live edge is forbidden by a tight upper cut when:

    j in V_A
    OR (j in W_A AND L_j=0)
    OR (j outside (W_A union V_A) AND min(C_j,U_j)=0).

A tight lower cut forbids every weak edge; it forbids a strong/live edge when
j in V_A OR L_j=0. Domain membership, global mode feasibility, and absence of
all these edge exclusions give exact support. These are the source's
`_tight_cut_forbidden` and `independent_identity_support` formulas with receiver
counts substituted symbolically. H and all S tags can share one cut family.
Each omitted-target mode similarly supplies all its P tags from one family.

An alternative support construction pins s=j and removes s from the actor
network. Subtract one additional physical copy at j, and one useful charge iff
the pinned edge is strong/live; reduce that identity's floor, clamped at zero.
Apply the same cuts to the other M-1 uncertain slots. This is a fixed 25-identity
support expansion, not enumeration of complete actor assignments. It requires
at most 32 subset inequalities per pinned H5 query.

## Direct independent-absence N modes

For a fixed target identity j, omission/promotion plus independent-positive
absence remains in the independent copy class:

1. Prepare the actual omitted mode; require j in its target domain and publicly
   live, and promote the target's useful charge.
2. Reject if an outside-frame independent positive source visibly supplies j.
3. Require zero j occurrences among the receiver's independent j-positive
   sources. This is a unary occurrence condition on that identity/cohort.
4. Remove j from every other actor slot which independently supplies a positive
   j; leave their other identities uncertain.
5. Pin target s=j and use the same residual copy cuts.

For H<=5 and 25 identities this gives at most 125 absence templates per prepared
interpretation, each with <=32 actor-subset inequalities after removing its
pinned slot. Such formulas are finite static templates, not an arbitrary quota
on semantic alternatives. This is not a claim that 125 production repairs must
be run: the common arithmetic nodes/neighborhoods can be compiled and shared.

Keep S, P, N separate. For nonempty ordinary semantic support, the source
category relation is S_s subset (publicTrash union (P_s minus N_s)). General
Route omission has already disproved S=>P, so any collapse requires a separate
mode-specific proof. Interpretation aggregation and slot priority must follow
the existing shared rule semantics; the cut theorem does not change them.

## Boundaries of applicability

- The formula covers all actor cards uncertain and arbitrary independent useful
  lower bounds. It is not a fixed-rest or singleton-domain inference rule.
- Original domains, role flags and bounds must be prepared without leaking the
  actual receiver hand. The algebra alone does not establish provenance.
- A retained whole-source coverage clause may, after fixing X, require j in a
  particular actor cohort. That is an extra local lower requirement, generally
  different from the existing useful gateway. Overlapping cohorts or crossing
  strong/coverage classes need an additional exact network/cut derivation; they
  cannot be silently dropped or replaced with the same useful floor.
- NAND, generic occurrence tables, or Route choice/safety correlations are not
  independent-domain copy constraints. Their residual state or a new proved
  cut representation is still necessary. The current theorem does not compile
  full Routes.
- A bounded formula size per mode is not a practical bound on receiver
  signature width or retained combinations of many mode predicates.
- No production code was changed, and no memory/performance work was done.

## Independent executable evidence

`/private/tmp/hgroup-ticket4-actor-symbolic-cuts.py` was executed with `uv run`
using only the standard library. Results are in the adjacent
JSON file: 300 random models, 3,900 mode comparisons, actor widths 1--5,
receiver widths 1--3, three identities, and 232 models with positive floors.
There are 2,700 pinned source-exclusion modes and 262 feasible checked modes.

The candidate evaluates residual cut feasibility and tight-cut support. The
independent reference enumerates actor assignments and checks the original
combined receiver+actor capacities, useful floors and ceilings directly. It
compares every supported actor identity as well as feasibility. The pinned
source-exclusion modes test that algebraic family; the experiment does not
independently validate live/visible-positive veto preparation or production
omission semantics. No JAX or production tests were executed.
Root independently inspected and reran the frozen experiment; the root log is
`/private/tmp/hgroup-ticket4-actor-symbolic-cuts-root.log`. These counts describe
the algebra experiment only, not the separate production regression work.
Script SHA256:
`c44587e6481eaf430d6d6a1c33672062f818a79f058a0e6ccd25b271e1555a15`.
