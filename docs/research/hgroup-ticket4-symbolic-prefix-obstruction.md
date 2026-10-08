# Symbolic live-prefix outcomes: exact factor and current-language obstruction

The controlled production-query baseline passes. A bounded fixed-reader
[counter implementation](hgroup-ticket4-dependent-prefix-counters.md) now preserves
this relation through shared occurrence grounding and passes all eight resource
cases. Protected replay has 8,803 freshly reviewed differences and zero replay
errors; broader readers, full closure, and a clean pass remain open. No native-history claim is made. This concerns the current weak live-prefix predicate, including its
unused padding colors; it does not replace that predicate by successful plays.

## Controlled two-stage Route

Use five colors named a,b,c,d,e and an initially empty board. One retained live
Route has these original windows and fixed connector choices:

- Stage 0 is PROMPT, required e1, original window [x,y,z,u], with u=e1.
  Only u is supplier eligible; x,y,z remain original attempted positions.
- Stage 1 is PROMPT, required e2, original window [v,w], with v=a2 and w=e2.
  Only w is supplier eligible. Both original cards are visible constants.
- The focus is a visible e3. Use an ordinary consistent positive focus and
  otherwise no positive roles on x,y,z.

Put x,y,z,u in one hidden four-card hand (or add an unrelated fifth card).
The visible hand can contain [a2,e2,e3,...]. Use another hidden hand as required
by the joint frame, with harmless fixed domains and no a1/b1/c1/d1 cards.
The incoming public/query and owner domains of x,y,z include
{a1,b1,c1,d1,e1}. Keeping e1 in owner domains is necessary for live attempted
bits: `_route_candidate_choices` tests owner compatibility with the required
connector before eligibility selects u alone. `attempt_masks` then excludes
e1, leaving the effective incidental domains {a1,b1,c1,d1}. This is a
controlled retained-grammar setup, not a claim that normal clue history creates
these exact masks or that eligibility reaches these bits in native play.

All three copies of each rank-one identity a1,b1,c1,d1 are physically available.
There are enough e1/e2/e3 copies for their listed fixed cards. The visible a2
uses a rank-two copy and therefore does not consume an a1 copy. Fill other
cards from higher ranks without reducing these four rank-one capacities.
Only the fixed connectors/focus require useful copies; x,y,z are weak.

The stage-one visible a2 card must lie outside BOTH hidden frame hands and
must have no independent direct mask excluding e2. Normal `prepare_choices`
uses FULL for an outside-frame card before intersecting independent promise
masks, while retaining its physical a2 identity separately in `stable`.
Thus FULL or a rank-two independent mask admits an e2 attempt, and the later
stage safety calculation still sees physical a2. A direct a2-only promise or
putting this card in the hidden frame would prevent the attempted prefix and
invalidate this construction. These explicit fixture premises are exercised by the passing baseline below;
no replacement implementation or optimization RED is claimed yet.

Stage 0 is paired because stage 1 exists. `_prefix_outcome` selects a color set
T of size three from {a,b,c,d}, and restricts x,y,z to its rank-one identities.
All four such sets satisfy the old per-card structural intersection check.
Stage 0 completes T together with e1 even when some colors of T are unused by
the actual weak prefix assignment. In stage 1 the visible preceding attempt a2
is playable exactly when a belongs to T. Its e2 connector is imposed normally.
Thus, writing U(X) for the colors actually used by x,y,z, the exact relation is

    exists T: U(X) subset T subset {a,b,c,d}, |T|=3, a in T.

Equivalently, |U(X) union {a}| <= 3. Exactly the six permutations of (b,c,d)
are excluded; assignments using at most two of b,c,d are admitted, with or
without a. In particular b,b,b is admitted, using the three physical b1 copies
and an outcome such as {a,b,c}. Do not add all-different: that changes the
current weak predicate.

The setup does not require a new record kind or an invented query seam. The
ordinary original-window, eligibility, visible-card and focus fields suffice.
It intentionally does not establish native lifecycle reachability.

## Why current factors on existing cards cannot express this relation

Fix the desired relation above and consider the forbidden assignment (b,c,d).
Every identity-occurrence pattern it presents occurs in an accepted assignment:

| Identity | Occurrence subset in (b,c,d) | Accepted witness |
| --- | --- | --- |
| a | empty | (b,b,b) |
| b | {x} | (b,a,a) |
| c | {y} | (a,c,a) |
| d | {z} | (a,a,d) |

Other identity subsets and fixed-card identities are unchanged. Consequently
any conjunction of arbitrary per-identity occurrence truth tables that retains
all accepted assignments must also admit these occurrence subsets together.
Physical capacities admit (b,c,d), and useful-copy constraints on the fixed
cards do not distinguish it.

Every two-card restriction of (b,c,d) also has an accepted extension: (b,c,a),
(b,a,d), and (a,c,d), respectively. Hence every binary factor on existing card
identities, including the current binary NAND language, must admit these pairs
if it preserves the accepted relation. Pairs involving fixed outside cards
have the same conclusion by extending the one queried prefix identity with a's.

Therefore conjunctions of current identity-occurrence factors and binary
card-identity factors on existing variables cannot represent this exact
relation. This is not an impossibility theorem for factors with additional
auxiliary variables, a richer continuation state, or larger-arity predicates.
It also does not establish a lower bound on every possible solver's Q.

For a production-seam negative control, keep the four-color incoming domains
unchanged and force x=b1,y=c1,z=d1 through independent retained singleton
coverage clauses consumed by the grounding solver. Those clauses must not be
folded into the decoder's incoming local masks by the test setup. The original
outcome traversal must reject. Simply narrowing the input domains first also
removes padding color a and exercises a different intensional setup; it is a
weaker test of an attempted assignment-factor replacement.

## A compact exact new factor under explicit fixed-board conditions

Suppose a single source prefix has m cards, incoming available incidental color
set A, and downstream tests impose only a fixed required-completed set M and a
fixed forbidden-completed set F. There are no downstream domain-union readers
of its restricted prefix cards, and no other outcome-dependent constraints.
Let B=A minus F. For a complete assignment X, an old outcome exists exactly if

    M union U(X) subset B,
    |M union U(X)| <= m <= |B|.

The construction extends M union U(X) to size m with arbitrary colors of B.
Conversely every witnessing old outcome establishes all three conditions.
Each assigned prefix identity must still be the stage's playable identity of
its color. Original per-card structural compatibility follows because that
assigned identity witnesses its intersection with the chosen outcome.

For the example, A={a,b,c,d}, M={a}, F=empty and m=3. This is a cardinality
constraint on distinct colors used by a named prefix, after adding mandatory
padding colors. It is not an ordinary count of cards or copies of one identity.
At a color boundary, one factor can be checked using the counter

    d = |processed colors intersect (M union U(X))|.

Its live counter values are 0..m; a transition increments once when that color
is mandatory or occurs anywhere in the prefix. Overflow rejects immediately.
Required/forbidden memberships and the static m<=|B| guard are separate. If
processing identities by color then rank, the stage's unique playable identity
is known, so this increment does not require a second counter for that color.
Support recovery must connect the same counter transitions forward and back.

This factor expresses a genuinely larger dependent live fragment, but the
fixed-board/reader premises are essential. Later Prompt playability can depend
on several previous outcomes and on changing rank boundaries. A later prefix
can read local domains left by earlier sets, not merely require or forbid a
fixed list of completed colors. Such a Route cannot be silently reduced to M,F.

## Repeated overlapping factors and the missing width proof

For J fixed factors of the preceding form, a sufficient continuation summary
is the vector of J counters. Its direct bound is product_s(m_s+1), at most
5^J for a nonempty incidental prefix before a connector in a five-card window.
This is an exact bound, not an acceptable resource bound. Multiple factors may
share cards, so independently checking each factor's supported identities and
intersecting the results loses conjunction correlations.

Duplicate factors with the same prefix subset and mandatory/forbidden masks
can be conjoined and redundant bounds removed. The ten-card limit bounds the
number of distinct subsets but does not itself bound the number of independent
residual counter combinations by 16 or 64. A substantially tighter quotient
needs a proof using the actual overlap family. No such proof follows from five
colors, small individual counters, or per-boundary literal-domain laminarity.

For the general fixed Route/connector plan, the exact decoder can instead be
written as a Boolean constraint circuit with one five-bit T_s per paired stage.
At each stage preserve the original incoming domains D_s, playable identities,
available-color union, |T_s|=m_s, every prefix intersection, local-domain
intersection updates, and completed-board updates. Historical distinctness
factors are fixed once original connectors and consumed positions are fixed.
Quantifying all T_s gives the original fixed-choice assignment relation.

An operational sufficient summary at a decoder cut is the current local mask
for every hidden frame card plus the current Route's completed identity mask.
Consumed-card geometry and historical occurrence factors are deterministic at
that cut for fixed connector choices. These summaries preserve domain readers;
discarding unused outcome colors does not. A coarse bound is 2^(25N+25), with
N<=10, before exploiting restrictions; this is deliberately not a resource
claim. Representing the same family as a decision diagram can share states,
but without a width proof it can still reproduce the original outcome product.

Finally, existential assignment equivalence alone does not discharge varying
observer/deferred certificates or candidate-provenance aggregation. Those
consumers may quantify over each outcome's support. A replacement must retain
their required partition or establish a separate quantifier-commutation proof.

The next coherent algebra is therefore a distinct-color cardinality factor
with explicit mandatory colors, followed by a proved overlap-width bound and
composition with existing NAND residuals. It is not another safe-fold query
mode. It could remove a family of genuine dependent outcomes, but this note
does not close full 4.24 or 4.25, prove native reachability, or certify memory.


## Executed production-query baseline

`tests/src/rl/conventions/h_group/test_dependent_prefix_color_relation.py`
passes all three cases on the integrated prefix-reader/self-observer source.
The log is `/private/tmp/hgroup-ticket4-dependent-color-baseline.log`.
This confirms the existing relation, not a new bounded replacement.

A proper empty-board authority and complete physical deck initialize three
hands: outer `(Y1,Y1,Y1,B1,R4)`, other hidden hand
`(Y3,G3,W3,Y4,G4)`, and visible hand `(R2,B2,B3,W4,R3)`.
The inserted Route has Prompt `[x,y,z,B1]` then Prompt `[R2,B2]`, with final
B3 focus. Only the Blue connectors are eligible. The incoming three hidden
domains retain all rank ones, including B1; visible R2 remains independently
unrestricted so its owner can consider B2.

Three distinct retained singleton-coverage clauses force the queried assignment
without narrowing the decoder's incoming domains. Their event coordinates
47,48,49 are controlled storage coordinates, not a claimed executed removal
history. `(Y1,Y1,Y1)` and `(R1,Y1,G1)` are accepted with exact full marginals,
matching, focus, and supplier support. `(Y1,G1,W1)` is rejected without overflow.
All three start from the same feasible, unchanged broad literal support.

The complete changed-size check passes for 168 final-tree files against
`92d21eab27306766ecbbb15759fffa30a67d9b66`. No runtime change followed the
fully audited prefix-reader checkpoint; its protected report remains current.
