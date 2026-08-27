# Source proof candidate: bounded physical ambiguity and subset feasibility

Status: coordinator derivation independently source/proof reviewed and passed
after the review corrections; not yet differentially tested or benchmarked.
The theorem is scoped to plans emitted by the protected current compiler at the
audited snapshot.

## Question

Can the exact physical layer be reduced from fixed 50-card matching plus an
`I^C`-ceiling witness DFS to a small exact computation without assuming cards
are independent?

The source/proof-screened answer is yes for current emitted plans, for two separate
reasons:

1. every nonsingleton frame domain is confined to at most two live hands in a
   non-ONTIC historical frame and one live hand in an ONTIC exact-action frame;
2. the only emitted Cardinality rows are identity-singleton standard-copy upper
   bounds over all born cards, which are exactly equivalent to residual
   identity capacities.

The sections below state the assumptions and proof. The independent source
falsification is recorded in `evidence/reviews/frontier-cardinality-proof-review.md`;
runnable differential falsification remains required before promotion.

## Source set

- privacy/domain construction:
  `replay/projection.py:132-181,242-287,299-325`;
- archive memory initialization and advancement:
  `replay/archive.py:180-197,480-498,647-723`;
- all-boundary actor preparation:
  `replay/preparation.py:220-313,315-373`;
- frame restrictions and copy-row compilation:
  `solver/plan_compilation.py:96-155,175-266`;
- post-clue and relationship restrictions:
  `rules/clues/branch.py:20-134` and
  `solver/propagation.py:236-481,484-550`;
- current matching and witness algorithms:
  `solver/matching.py:150-288` and
  `solver/knowledge.py:294-435`;
- current Cardinality semantics:
  `solver/cardinality.py:20-124`;
- full current solver structure and capacities: `AUDIT` §§7.8-7.14,
  §§8.10-8.14, §9.4, and §10.

Repository-wide search at this snapshot finds `_compile_copy_cardinalities` as
the only writer that populates `ActionLocalPlan.cardinalities`. Rule compilers
append other plan tables but do not replace or append Cardinality rows.

## Definitions

Let:

- `B` be the selected evidence/target boundary;
- `o` be the selected outer observer, equal to the actor at `B`;
- `r <= B` be a frame boundary;
- `a` be a frame observer at `r`;
- `H_p(r)` be player `p`'s live hand at boundary `r`;
- `D(k,a,r)` be the packed base domain of born Stable Card `k` in the
  privacy-safe projected frame for observer `a` at `r`;
- `D_ontic(k,a,r,B)` be the base domain for an ONTIC frame, which additionally
  intersects the outer observer's evidence-domain at `B`;
- `amb(D)` mean a nonzero domain with population count greater than one.

Write `K_live=4` for the live five-player hand size and reserve the audited
`K_h=5` for the fixed padded HSM slot axis. Thus
`|H_p(r)| <= K_live = 4`.

Assumptions are exactly the supported archive invariants:

1. a born card is in one live hand or has publicly left a hand by play/discard;
2. initial cards are remembered as singleton identities by every non-owner;
3. a draw is remembered as a singleton by every non-drawing player;
4. a play/discard reveal is remembered as a singleton by every player;
5. clue transitions copy memory and intersect literal clue domains;
6. Grounded Repairs intersect allowed/excluded masks and never widen a domain;
7. no caller constructs a malformed plan directly or mutates protected tables.

## Lemma 1: historical projected-domain frontier

**PROVED BOUND, source-scoped.** For every non-ONTIC frame at boundary `r`,

```text
{k : amb(D(k,a,r))} subseteq H_a(r) union H_o(r)
|{k : amb(D(k,a,r))}| <= 2*K_live = 8.
```

If `a == o`, the bound tightens to `K_live = 4`.

### Proof

`build_observer_projection` first constructs the outer observer's domain at
every boundary from that observer's remembered identity when nonzero, otherwise
their literal domain, intersected with Grounded Repairs. For a historical
observer `a`, a card visible to `a` receives this outer-observer boundary
domain; `a`'s own card receives `a`'s literal domain, again intersected with
Grounded Repairs (`projection.py:259-287`).

Consider a born card `k` at `r` outside both `H_a(r)` and `H_o(r)`:

- If it remains in another player's hand, it is visible to both `a` and `o`.
  Its identity was installed as singleton remembered evidence at initial deal
  or draw and was not widened later.
- If it left a hand, play/discard installed its revealed singleton identity for
  every observer.

Thus the outer boundary domain used on the visible branch is singleton before
or after further narrowing. A card in `H_a(r)` may use `a`'s nonsingleton
literal domain. A card in `H_o(r)` may be visible to `a` but still has the
outer owner's nonsingleton literal domain. No other born card can be
nonsingleton. Each hand contains at most four cards.

Non-ONTIC plan restrictions include only cards born by their frame boundary
(`plan_compilation.py:188-220`), so unborn full-mask padding does not enter the
valid set.

## Lemma 2: ONTIC exact-action frontier

**PROVED BOUND, source-scoped.** For every ONTIC frame at historical boundary
`r` evaluated with selected evidence boundary `B`,

```text
{k : amb(D_ontic(k,a,r,B))} subseteq H_o(B)
|{k : amb(D_ontic(k,a,r,B))}| <= K_live = 4.
```

This covers both the final current selected-action solve and every historical
Mistaken-action exact solve.

### Proof

ONTIC frame restrictions include every card born by evidence boundary `B` and
set its base domain to:

```text
outer_domain_at_B(k,o) & historical_projected_domain_at_r(k,a)
```

(`plan_compilation.py:188-220`). At `B`, any evidence-born card outside the
outer observer's current hand is either visible in a teammate hand or was
publicly revealed on leaving a hand. Its outer domain is singleton by archive
memory. Intersection cannot widen it. Only cards currently owned by `o` can
retain nonsingleton literal domains; there are at most four.

Cards born after `r` do enter an ONTIC frame, but the same outer-at-`B`
intersection applies. This closes the otherwise tempting future-birth
counterexample.

## Lemma 3: selected-call-graph stages preserve the frontier

**SOURCE FACT, selected-call-graph scope.** After base restriction construction,
every domain operation reached by current selected execution is narrowing:

- clue restrictions intersect allowed masks;
- assumptions intersect a card or all supplied domains;
- Witness/Connection/Prerequisite relations intersect masks;
- package fixed-point propagation intersects unioned compatible support;
- cardinality propagation removes or requires mask members;
- matching filters to supported edges;
- Semantic Cell assumptions intersect cells.

The relevant assignments are visible at `branch.py:74-126` and
`propagation.py:265-313,345-481,512-549`. The low-level solver API can mark an
otherwise invalid card valid through `assumed_card_id` or a nonzero
`assumed_identity_domains` row, so this is not a theorem for arbitrary direct
callers. In current selected execution, non-ONTIC chronological solves pass no
optional assumptions. Every assumed-domain solve is ONTIC, and the Semantic
Cell assumption is built from the preceding ONTIC solution, whose invalid-card
domains are zero. Its nonzero support is therefore a subset of that solution's
`card_valid` set. Under this checked call-graph invariant, later Decision values,
Sources, Guards, Provenance, and physical-cell assumptions can reduce the number
or width of ambiguous cards but cannot move ambiguity outside the base frontier.

This does not mean those semantic relations are independent. It means their
physical identity variables live on a small card set.

## Lemma 4: current Cardinality row family

**SOURCE FACT.** For each boundary `b <= B` and identity `x < I`, the compiler
emits exactly one row for the selected outer observer's frame
`(b,o,ONTIC)`:

```text
members       = every Stable Card born by evidence boundary B
identity_mask = singleton bit(x)
minimum_count = 0
maximum_count = standard_copy_count[x]
```

There are `(B+1)*I` rows. The `(b,o,ONTIC)` frame sees exactly `I=25` rows;
although the plan also creates ONTIC frames for other observers `a!=o`, those
coordinates see zero Cardinality rows. Current selected and historical exact
paths both use `o`. No current rule compiler emits a guarded, Source-dependent,
lower-bounded, multi-identity-mask, or proper-member-subset Cardinality row
(`plan_compilation.py:104-155`).

The full table schema is more general. This lemma is about current emitted
plans, not all values representable by `CardinalityTable` and not a promise
about future source changes.

## Theorem 1: residual-capacity DP equals current copy matching

Fix one solver state after all domain-relation narrowing. First normalize every
valid domain to the low `I` bits and reject if any valid card has an empty
domain:

```text
for c in V:
  domain[c] &= (1 << I) - 1
  if domain[c] == 0: reject
```

Then let `A={c in V: popcount(domain[c])>1}` and
`F={c in V: popcount(domain[c])==1}`. Nonemptiness makes
`V=A disjoint_union F`. For each identity `x`, define:

```text
fixed[x]    = number of cards in F whose singleton identity is x
residual[x] = standard_copy_count[x] - fixed[x].
```

If any residual is negative, the frame is infeasible. Otherwise define:

```text
DP[x,S] = true iff exactly the ambiguous-card subset S can be assigned using
          identities 0..x-1 without exceeding their residual capacities.

DP[0,empty] = true
DP[x+1,S union T] |= DP[x,S]
  for T subseteq (A-S),
      |T| <= residual[x],
      every card in T permits identity x.
```

The frame is feasible iff `DP[I,A]` is true.

**PROOF.** The empty-domain precheck matches the current nonempty/matching
failure condition. Each DP path partitions `A` into one subset per identity. Its domain
test gives an allowed identity to each card and its subset-size test respects
the remaining number of physical copies. Label those identical copies
arbitrarily to construct an injective card-to-copy-slot matching. Conversely,
any complete matching groups ambiguous cards by the identity of their matched
slot, yielding exactly one valid DP path. The fixed singleton cards consume the
other slots. Therefore the DP and `_complete_copy_assignment` accept precisely
the same domain matrices.

With `n=|A|`, enumerating submasks across every DP state costs
`O(I*3^n)` Boolean transitions and `O(I*2^n)` space. The audited bounds give:

```text
non-ONTIC chronological frame: n <= 8, I*3^n <= 25*6,561 = 164,025
ONTIC exact-action frame:       n <= 4, I*3^n <= 25*81    = 2,025
```

These are transition counts, not measured latency and not total HSM cost.

For the current row family, minimum zero never forces a nontrivial inclusion.
When an identity's maximum is filled, current Cardinality propagation removes
that identity from other cards; exact matching support—and therefore exact DP
support—removes exactly every edge that cannot occur in any full assignment.
Thus DP support subsumes the current copy-row propagation as well as matching.
This implication does not hold for the general Cardinality schema.

## Theorem 2: exact supported domains from the same DP

An eligible edge `(card c, identity x)` is supported exactly when there is a
DP path that places `c` in identity subset `T_x`. This can be computed with
forward and backward reachable tables:

```text
F[x,S] = prefix reachability before identity x
R[x,S] = suffix reachability after identity x for remaining subset S

support[c,x] iff exists disjoint S,T:
  F[x,S]
  c in T
  T subseteq allowed_for_identity[x] - S
  |T| <= residual[x]
  R[x+1, A-(S union T)]
```

The construction unions every edge appearing in at least one full assignment,
which is the identity-level output of `enforce_copy_feasibility`. Distinguishing
same-identity copy slots is observationally irrelevant after the current
matcher reduces slot support back to identity bits
(`matching.py:256-274`).

A simpler prototype oracle may force each eligible edge and rerun feasibility;
that has a larger `O(n*I^2*3^n)` ceiling but remains tiny for `n<=8` and is
useful for differential validation. The finalist should use shared
forward/backward work or an equally exact transform.

If the frame is infeasible, every valid-card output domain is zero. If it is
feasible, each singleton card retains its sole edge and each ambiguous card
retains exactly the supported edges above; invalid-card output domains remain
zero. This matches the semantic `satisfiable`, `card_valid`, and
`identity_domains` fields. Current diagnostic counters such as matching
requests/traversals/reused results are not part of this equivalence and must be
declared outside the selected semantic contract or emulated separately where a
profiler consumer requires them.

## Corollary: current physical-witness DFS is redundant after exact DP

For current emitted Cardinality rows, the only global physical requirement
after a Semantic Cell is domain membership plus identity copy capacity. The DP
already proves a complete joint assignment exists. Therefore a separate MRV
enumeration to a fully singleton leaf cannot change the existence answer.

More formally, `has_feasible_frame_candidate` starts from the already matched
supported domains, fixes one ambiguous card, runs current Cardinality
propagation, and checks another complete copy matching. Under Lemma 4, every
accepted DP assignment is a singleton leaf consistent with all those copy rows;
every rejected branch lacks a matching. The DFS must eventually find a leaf iff
the DP is feasible.

This corollary removes only the physical-witness search for a *fixed* semantic
state/cell. It does not by itself remove Decision enumeration, Semantic Cell
enumeration, connection-package alternatives, predicate-formula evaluation, or
the fixed-point history multiplier.

## JAX representation candidate

For `n_max=8`:

- compact ambiguous Stable Card IDs into `[8]` with validity bits;
- use a `uint8` subset index axis of length 256;
- store `F`/`R` as `[26,256] bool` or bit-pack each row into four `uint64`
  words where the backend supports them efficiently;
- precompute topology-constant submask tables `[256,256]` or generate bounded
  submasks through static loops;
- derive allowed-card subset and residual capacity per identity from the
  narrowed `[50] uint32` domains and singleton counts;
- use `lax.scan` over 25 identities and fixed vector operations over subsets;
- `vmap` independent games; no Python loop or host callback on the timed path.

The concrete best layout is a prototype question. A dense `25*256*256` mask is
1,638,400 Boolean entries, about 1.56 MiB per lane at one byte per Boolean and
about 1.56 GiB at batch width 1,024 if independently materialized. It may still
be shared, fused, or eliminated by XLA, but that must be measured rather than
assumed. Prefer an implicit/submask layout unless lowering evidence supports the
dense operator. `uint64` packing also requires an explicit `jax_enable_x64` and
backend contract; `[26,256] bool` or 32-bit packing avoids that dependency.

## Required falsification and validation

Before promotion to `VIABLE`:

1. independently re-trace every archive transition writer and frame kind;
2. construct reachable histories maximizing nonsingleton domains and assert
   the 8/4 bounds at every compiled frame;
3. include draws after historical frame boundaries and all current-outer-hand
   combinations;
4. include clues, negative literal information, plays, discards, failed plays,
   Grounded Repairs, final round, and all five outer observers;
5. search for any Cardinality table mutation after initial compilation;
6. exhaustively compare DP satisfiability and supported edges with the protected
   matching oracle on reduced and fixed-seed random domain matrices;
7. differentially compare the witness Boolean on captured real plans;
8. test malformed/general Cardinality rows separately and require an explicit
   exact fallback or declared unsupported status;
9. benchmark compilation, warm latency, batch widths, and peak memory;
10. keep all physical update, compaction, and synchronization inside the timed
    integrated selected-action boundary.

## Present verdict

`CONCEPTUAL`, independently source/proof reviewed but pending the runnable
differential prototype.

If the lemmas survive, the exact physical query is parameterized by live hidden
hand ambiguity rather than all `C=50` represented cards. This is a structural
change to the catastrophic term, not merely bit packing. It still requires a
separate exact reformulation of semantic Decisions, predicate cells, and causal
history before it can contribute to a qualifying complete algorithm.
