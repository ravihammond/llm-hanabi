# W2-1 deep analyses: incremental epistemic state, route automata, and residual caches

Date accessed: 2026-08-26. Owner: W2-1. This memo expands the nine `deep`
rows in [`w2-1-ledger.jsonl`](w2-1-ledger.jsonl). It uses the frozen common
packet's capacities and semantics. It contains no prototype result and no
latency measurement. `source-monotone-mistaken-lemma.md` and
`decision-branch-collapse-lemma.md` are unapproved falsification targets, not
premises.

Evidence labels apply throughout: inspected external definitions, theorems,
and observations are `SOURCE FACT`; stated deductions are `PROVED BOUND` only
under their local assumptions; mappings and rejection consequences are
`INFERENCE`; proposed HSM structures are `HYPOTHESIS`; no statement is
`MEASURED` here.

## Shared HSM boundary used by every analysis

The exact selected output at boundary `e` is computed over jointly feasible
worlds after hierarchy reduction:

```text
sat        = SAT(Phi)
bad_follow = SAT(Phi AND NOT final_follow)
violation  = SAT(Phi AND final_violation)
follows    = sat AND NOT bad_follow
violates   = violation
```

`Phi` includes observer-safe chronology, Stable Cards, exact remaining deck
copies, Convention Applications, Sources/provenance/retraction, Decisions,
Guards, Semantic Cells, routes, physical witnesses, licenses, and hierarchy.
Empty `Phi` returns both bits false. A representation is exact only if complete
states in it correspond both ways to complete HSM worlds and if retained state
is sufficient for every later accepted update and selected query.

The hard axes used below are `P=5`, `I=25`, `C=50`, `H=72`, fixed hand width
`K_h=5`, `S_src=72`, 50 compact Source relationships, and `L_s=181`. Current
full-plan capacities remain possible factor/state writers; a smaller retained
arena requires a proof, not an inference from a friendly trace.

## w02-a1-001 — product update for observer-relative epistemic state

**Direct inspection.** [Baltag, Moss, and
Solecki](https://ir.cwi.nl/pub/4497/04497D.pdf), §2.1 and §2.2, report
pp. 11–13, defines a finite action structure with preconditions and then the
updated model `W K`. Its worlds are exactly the feasible pairs `(w,k)` and its
agent relation is the conjunction of the old-world and action-event relations;
equation (2.2) is the edge recurrence. I also inspected the misleading/private
announcement examples because they demonstrate observer-dependent event
accessibility. The report states copyright but no reusable code licence.

**External algorithm and invariant.** Given model `M=(W,R,V)` and action model
`K=(E,Q,pre)`, construct:

```text
W'   = {(w,k) in W×E : M,w |= pre(k)}
R'i  = {((w,k),(v,l)) : w Ri v AND k Qi l}
V'   = valuation inherited/updated at feasible pairs
```

The central invariant is semantic induction: truth of the update modality at
`(w,k)` is truth in the constructed product point. Observer distinction is not
an annotation on one state; it lives in different accessibility relations.

**Bidirectional HSM mapping.** An HSM complete world maps to `w`; a bounded
accepted public/convention event with exact preconditions maps to `k`; an
observer's permitted alternatives map to `R_i`; event indistinguishability
maps to `Q_i`; literal/Grounded/remembered evidence and ontic public effects
map to valuation/pre/post fields. In reverse, every product-world coordinate
must name an HSM physical assignment and correlated explanation route, and
every product edge must be justified by the exact outer-observer/evidence-
boundary rule. An unnamed Kripke distinction cannot be silently retained as a
new HSM semantic choice.

**Complexity.** `PROVED BOUND` from the construction: `|W'| <= |W||E|`.
A direct relation build can inspect the corresponding old/action edge products.
After `e` updates, repeated products have an exponential upper envelope in
event-model size; finiteness is not a small bound. Hash-consing equal submodels
may reduce actual nodes but does not change this worst case.

**HSM counterexample.** Two outer observers have the same public archive and
the same current per-card masks. At historical boundary `b`, one observer's
checkpoint includes a teammate card identity that the other observer did not
see. A shared state keyed only by public boundary merges different `R_i`
alternatives and leaks evidence. A second counterexample gives two worlds the
same card masks but swaps which focus-identity lane owns an ordered Prompt;
unioning the masks destroys the later-play distinction.

**Update/repair and JAX consequence.** A fixed JAX arena could hold node kind,
child IDs, masks, coordinate/version, and full-equality hash-cons buckets. A
normal append can allocate feasible `(old,event)` nodes and share unchanged
children. A Repair at `b` can change preconditions and reachability throughout
the suffix; all dependent observer nodes must be rebuilt or proved unaffected.
Neither the source nor the HSM dossiers prove a bounded dirty-node count or
fixed arena below the latency gate. `CONCEPTUAL`, not a viable algorithm.

## w02-a1-002 — designated-world DEL planning update

**Direct inspection.** [Bolander and
Andersen](https://www2.compute.dtu.dk/~tobo/bolaea_epis.pdf), Definitions 8–10,
printed pp. 15–16, defines local/global actions, product update, and
applicability. Definition 9 explicitly constructs the new worlds, accessibility
relations, valuation, and designated set. Definition 10 requires every
designated old world to admit a designated applicable event. I inspected the
later decidability/complexity results only to establish their planning scope,
not as a runtime claim. No reusable code licence is stated.

**External recurrence.** For state `(M,W_d)` and action `(E,E_d)`:

```text
W'    = {(w,e) : M,w |= pre(e)}
R'i   = {((w,e),(v,f)) : w Ri v AND e Qi f}
V'    = old valuation minus explicit negative postconditions
        plus explicit positive postconditions
W'_d  = {(w,e) in W' : w in W_d AND e in E_d}
```

Applicability is universal over designated old worlds and existential over
designated events. Thus a representation that retains only one selected event
or one designated world is not equivalent.

**HSM mapping and proof obligation.** `W_d` maps to worlds compatible with the
selected outer observer at `(g,o,e)`; local actions map to perceived events for
one historical actor; valuation effects map separately to ontic state and
observer-safe evidence. The product invariant maps back only after adding all
HSM route, Source, physical-copy, and hierarchy factors. Exact HSM output then
requires the three counterexample channels over the designated feasible set,
not DEL action applicability alone.

**Complexity/history.** The same `|W'|| <= |W||E|` construction applies. The
paper's decidability results concern plan existence fragments, not per-turn
execution. Eagerly retaining all five observer states multiplies storage and
update work by up to five; lazily catching up one observer normally has four
intervening turns, but a Repair at zero can dirty all `e<=72` updates. That
ordinary rotation fact is therefore not a hard backlog bound.

**Counterexamples.** (1) If one designated old world enables event `a` and a
different designated world enables `b`, choosing only `a` incorrectly makes
the action inapplicable or removes a feasible explanation. (2) A later public
reveal must not rewrite an old hidden-card literal domain at historical
coordinate `(b,a,c)`; updating one archive-wide valuation leaks backward.
(3) A clue evaluated counterfactually must not enter `W'_d` as an accepted
event.

**Static representation.** Padded world/event pair arrays, exact valid masks,
and relation bitsets are JAX-expressible if a sufficient maximum world count is
proved. No such bound follows from `H=72`, because that only makes the enormous
finite product finite. The paper provides correctness semantics, not an HSM
state-size or batch-memory envelope. `CONCEPTUAL` supporting semantics only.

## w02-a1-005 — DELPHIC possibilities and union update

**Direct inspection.** [Burigana, Felli, and
Montali](https://arxiv.org/pdf/2307.15451v1), §3.3 Definition 19, Lemma 1,
and Theorem 1, printed pp. 9–10, defines union update and relates it to product
update. I inspected Proposition 3, the sharing example immediately after
Definition 19, the appendix update encoding, and the paper's explicit warning
that extreme cases can have the same structure as Kripke models. No reusable
code licence is stated in the paper; the separate pinned implementation in
ledger row 015 is MIT.

**External algorithm.** A possibility is a recursively shared object with
atomic values and one set of possibilities per agent. An eventuality has
precondition/postcondition values and per-agent possible eventualities.

```text
union(u,e).atom[p] = truth of e(p) at u
union(u,e).agent[i] = {
    union(v,f) : v in u(i), f in e(i), v |= pre(f)
}
Union(U,E) = {union(u,e) : u in U, e in E, u |= pre(e)}
```

Lemma 1 states correspondence with product update when the possibility and
eventuality spectra are solutions of the corresponding pointed models.
Theorem 1 lifts the correspondence to plans. The reuse example shares prior
possibilities for idle eventualities; it is an example, not a universal bound.

**HSM architecture hypothesis.** Retain a generation-tagged, observer-keyed
arena of immutable possibility/factor nodes. Atom payloads name exact literal,
Grounded, physical, route, Source, application, Guard, and hierarchy factors;
agent edges name permitted observer alternatives. Node identity is a full
structural equality, with hashes only as indexes. Append builds new roots from
old roots and bounded event templates. `QUERY` creates an ephemeral
counterfactual root and never publishes it. Repair creates a new suffix/version
rather than mutating nodes reachable from an old evidence coordinate.

**Correctness plan.** Prove by induction that each arena root's unfoldings are
bisimilar to the fresh HSM feasible-world relation at exactly `(g,o,e)`. Prove
typed factors distinguish literal, remembered, Grounded, and derived facts.
Prove exact copies and ordered routes survive sharing. Then prove the three
selected query channels on the root equal the protected output. These proofs
are absent; DELPHIC equivalence alone does not cover HSM.

**Worst case and repair.** Let `N_e` be reachable possibility nodes and `A_e`
the admissible possibility/eventuality pairs. A direct append is at least
`O(A_e)` plus edge construction; `A_e` can approach a product. Sharing makes
some repeated children constant references, but the source explicitly retains
the product-equivalent worst case. A Repair at `b` has upper work
`O(sum_{t=b}^{e-1} A_t)` for suffix rebuild absent a narrower proved cone.

**Adversarial HSM cases.** Two same-domain focus lanes with different ordered
prerequisites must be distinct nodes. An earlier Source disable can change
effective gotten/finesse geometry, so a shared child that omits Source version
is stale. An old-card Repair can widen or narrow physical worlds and invalidate
copy supports outside that card through exact multiplicities. Observer
rotation prohibits a root shared only by public physics.

**JAX/batch.** Immutable integer-ID arenas and padded child arrays are
transformable in principle; recursive pointer objects and runtime ASP are not.
A static implementation needs maximum nodes/edges, bounded exact interning,
deterministic overflow, and batch memory at the declared width. No source
establishes those bounds. Retain `A2-EPI-DAG` as `CONCEPTUAL` only.

## w02-a1-016 — copyless single-pass streaming transducers

**Direct inspection.** [Alur and
Černý](https://www.cis.upenn.edu/~alur/Popl11.pdf), §2.2, §2.5 Propositions
1–2, printed pp. 2–4, defines the state/register/string-register transducer and
derives linear output length/time from copylessness. I also inspected §5.4,
printed pp. 11–12, where small expressive extensions make verification
undecidable. The PDF carries an ACM copyright/permission notice, not a software
licence.

**External machine.** One input item chooses a mutually exclusive guarded
transition from finite state `q`; finite data registers are updated, and
copyless string-register expressions update accumulated output. Configuration
`(q,beta)` is Markov sufficient under the model. Proposition 2's `O(n)` time
depends on a fixed transducer and copyless assignments.

**HSM mapping.** Event tag maps to action kind/touch/focus/movement; data value
maps to Stable Card, identity lane, actor, or Source; finite state maps to rule
phase; registers map to focus, prerequisite card/identity, candidate cursor,
and Source; output fragments map to persistent route/provenance records.
Reverse mapping requires every HSM future-distinguishable route configuration
to have a distinct machine configuration.

**Why the linear bound does not transfer.** HSM allows several explanations
to coexist, a play can disambiguate only its owning lane, and route provenance
must persist. Determinizing those configurations takes a powerset in general;
copylessness forbids duplicating accumulated support into multiple routes.
Source disable and Grounded Repair revise old interpretations, whereas the
machine is one-pass. The paper's fixed-machine constant may itself encode a
large cross-product.

**Counterexample.** At one clue, identity lanes `r` and `s` currently produce
the same card-domain mask but have prerequisites `[x,y]` and `[y,x]`. A
deterministic configuration storing only the union mask reaches one state.
After play `x`, only the first route advances; the merged machine cannot recover
which route owned the play. Duplicating the continuation violates the premise
behind treating the source's copyless bound as applicable.

**Candidate consequence.** Use a deterministic transducer only for the
topology-constant skeleton (focus calculation, movement, bounded event decode).
Maintain an external exact padded set of correlated route configurations and
support formulas. Append cost is at least `O(R_live*T_guard)`; suffix Repair is
`O((e-b)R_peak*T_guard)`. No proved `R_peak` exists. Static transition tables
are JAX-friendly, but the full A5 path remains `CONCEPTUAL`.

## w02-a1-017 — parametric trace-slicing monitor

**Direct inspection.** [Roşu and
Chen](https://fsl.cs.illinois.edu/publications/rosu-chen-2012-lmcs.pdf), §8,
Figure 3 Algorithm `B<X>`, printed pp. 32–34, represents monitor states in a
table indexed by parameter instances and updates compatible instances for each
event. I inspected Definitions 15, 20–21 and the proof/corollary connecting
the algorithm to parametric-monitor semantics. Article p. 1 displays a Creative
Commons notice whose exact variant is not identified in the opened PDF; this
content notice does not establish a software-specific licence.

**External invariant.** For each observed parameter binding `theta`, the table
entry is exactly the base monitor state after the trace slice compatible with
`theta`. A new event binding creates/updates compatible extensions, using the
most informative pre-existing subbinding. The set is finite when each event
instantiates finitely many parameters; that statement does not make its size
constant in trace length.

**HSM route mapping.** A parameter binding maps to `(outer observer, Source,
focus Stable Card, focus identity, prerequisite/candidate Stable Cards,
owners)`. The base monitor state maps to convention phase/progress. The output
must be strengthened from one monitor verdict to exact application, route,
support, Source, and hierarchy factors consumed by the physical query.

**Complexity.** Let `Theta_e` be materialized bindings and `Compat(delta)` the
bindings compatible with a new event. Algorithmic work is at least
`O(|Compat(delta)|)` plus binding extension/lookups. With `k` independently
bound HSM entities, an upper envelope includes `C^k` assignments before rule
restrictions. `H=72` ensures finiteness but not a useful `R_peak`. Host-table
amortized lookup is not a worst-turn JAX bound.

**Repair/source counterexample.** A route binding created at boundary 5 is
advanced at 9. At 12 a Grounded Repair changes the identity evidence used by
the route's creation guard. An append-only trace slice cannot delete or replace
the boundary-5 event. Keeping the binding is stale; dropping only its terminal
state can also leave descendant bindings. Exact handling requires provenance
dependencies or replay from a checkpoint preceding 5.

**JAX/batch representation.** A fixed `[P,R_cap]` configuration arena can store
bindings, state IDs, support IDs, valid bits, and versions. A bounded all-pairs
compatibility kernel or static index can replace host maps. Heterogeneous lanes
execute to the maximum active count unless a separately exact scheduler compacts
work. Overflow cannot discard a binding. Since neither `R_cap` nor repair work
is proved under HSM, the technique remains `CONCEPTUAL`.

## w02-a1-018 — Quantified Event Automata: Towards Expressive and Efficient Runtime Monitors

**Direct inspection.** [Barringer et
al.](https://www.cs.man.ac.uk/~regerg/papers/fm12.pdf), §3.1 Definitions 2–5,
§3.2 Definitions 6–7, and §4, printed pp. 3–8, defines parameterized events,
bindings, guards, assignments, nondeterministic event-automaton runs, and
quantified aggregation. I checked the examples because they show that data
bindings and guards distinguish otherwise identical control states. No
reusable code licence is stated.

**External configuration.** An EA configuration is `(q,binding)`; transitions
match a ground event, extend a binding, test a guard, apply an assignment, and
enter a new state. Nondeterminism retains all runs. QEA quantifies over selected
variables and combines instance verdicts according to the quantifier prefix.

**HSM mapping and invariant.** One QEA instance maps to one correlated HSM
route, not one identity mask. A quantified Stable-Card/identity binding maps to
the route's card ownership and identity lane; guards map to exact HSM rule
prerequisites; assignments advance route cursors. Preserve the invariant:
after prefix `0..e-1`, the active configuration multiset is exactly the set of
rule routes that fresh HSM compilation would retain at boundary `e`, including
support/provenance and maximal/final Source view.

**Missing semantics.** QEA acceptance has no joint deck-copy witness, Decision
or Semantic Cell factors, HSM hierarchy, or Counterfactual Post-Clue isolation.
Quantifier aggregation cannot be reused for Follow/Violation unless the exact
world relation and within-world violation precedence are integrated. Standard
QEA is append-only; DISABLE and REPAIR are new operations.

**Active-configuration bound.** If a rule has `k` live data variables, the
naive binding universe is a product of their value domains. HSM values include
up to `C=50` Stable Cards and `I=25` identities. Current writer capacities such
as 288 connections or 576 obligations are implementation ceilings, not a
proof that all exact QEA configurations fit them. Nondeterminism can multiply
states per binding.

**Counterexamples.** Identical `(q,focus-domain)` configurations with different
Source/provenance cannot merge: disabling one Source must delete only its
route. A query clue takes a noncommitting transition and then is rejected; if
the machine publishes that state, a future turn observes nonexistent history.
A played Stable Card shifts slots; a route keyed by slot rather than Stable
Card silently transfers an obligation.

**Implementation consequence.** Precompile rule schemas to static transition
tables, but retain exact binding/configuration rows, support DAG IDs, Source
versions, and separate committed/query outputs. A5 still needs an exact
physical query engine. No hard route bound or complete HSM compilation exists,
so `A5-ROUTE-QEA` is `CONCEPTUAL`, not `VIABLE`.

## w02-a1-032 — context-minimal AND/OR caching

**Direct inspection.** [Dechter, Lelis, and
Otten](https://ics.uci.edu/~dechter/publications/r218.pdf), Definition 1 and
Definition 2, printed pp. 1–2, defines a variable context as the ancestor set
that separates the descendant subproblem. Propositions 1–2, printed pp. 2–3,
identify dead and active caches; I inspected the empirical cache-effectiveness
discussion on pp. 3–4. The paper is © 2015 AAAI, all rights reserved, and
states no open reuse licence.

**External sufficiency theorem shape.** Given a factor graph and pseudo-tree,
an assignment to a variable's context determines the entire subproblem below;
therefore identical context instantiations can share a cached result. This is a
semantic separator proof, not merely a hash-key heuristic. Dead contexts have
only one incoming search path and cannot provide a hit.

**C4 HSM key mapping.** The HSM analogue of a context is the complete
propagated residual descriptor:

```text
(generation, outer_observer, evidence_boundary, root/history coordinate,
 remaining variables and domains, exact residual copy counts,
 active Sources/provenance, Decisions/Guards/applications,
 ordered route states, formulas/Semantic Cells/predicates,
 hierarchy/query channel, capacity/phase/repair versions,
 every unresolved factor in canonical structural order)
```

If propagation is proved confluent to one closure, trail/order data may be
omitted; otherwise future-relevant scheduler/phase state belongs in the key.
Every external context field must map back to one listed HSM dependency, and
every HSM dependency must occur in the residual or be proved irrelevant.

**Dynamic-order distinction.** C4 may select a new branch variable after each
propagation step. It therefore cannot use only a fixed pseudo-tree context. It
normalizes the complete residual and reuses only full-equal descriptors. The
source supplies the separator proof pattern, not C4's dynamic normalization
algorithm.

**Worst case.** Let `N_tree` be reached residual nodes, `K_key` normalized key
words, and `N_hit` true repeats. Key construction/equality can cost
`O(N_tree*K_key)`; space is `O(min(N_tree,N_cap)*(K_key+summary))`. A graph can
make every cache dead or every propagated residual distinct, so no hit-rate
lower bound follows. Exact overflow recomputation retains the original search
tree risk.

**Counterexample.** Two residuals have the same four current physical-card
domains and residual copy counts. One has an active Source supporting Follow;
the other has that Source disabled and a different surviving Guard. A key
containing only domains/context assignments collides semantically. Returning
the first summary changes both `bad_follow` and later provenance behavior.

**JAX consequence.** Static open addressing with bounded probes and full key
comparison is representable, but immutable functional updates and large keys
are costly; eviction must trigger exact bounded recomputation. The paper does
not rule out no-sharing adversaries or establish HSM latency. C4 remains
`CONCEPTUAL`.

## w02-a1-035 — dynamic model-counting cache across modifications

**Direct inspection.** [Wei et
al.](https://cs.uwaterloo.ca/~vanbeek/Publications/aaai06.pdf), Dynamic
Decomposition and component caching, printed pp. 2–4, defines components of
the unit-propagated residual formula and recursively caches their counts. I
inspected Experiments 2–3, pp. 5–6, including local/global edge modifications,
cache overhead, and the reported `10x10` grid case where DynaMC was slower than
Cachet. No reusable code licence is stated.

**External update idea.** Preserve learned clauses/component counts from one
CNF instance, modify a small part of the encoded Bayesian network, propagate,
decompose the new residual, and reuse an exactly matching cached component.
Dynamic decomposition can reveal different components under different branch
assignments.

**HSM proposal.** A C4 entry stores full normalized component/residual payload,
`sat`, `bad_follow`, `violation`, requested supported edges, and exact
dependency versions. A normal append or Repair produces new base factors. A
cache entry is reusable only if all its residual factors and root coordinates
are full-equal after propagation. A global generation/semantic-version bump is
safe but may discard all cross-turn reuse; narrower invalidation needs a proved
dependency closure.

**What the evidence does not establish.** The source's speedups are measured
for its encodings and include negative/variable cases. They are neither a
worst-case improvement nor evidence that HSM appends are local in the semantic
factor graph. HSM exact-copy constraints, Source retraction, observer evidence
growth, and hierarchy can connect apparently local changes globally.

**Ordinary-append falsification.** At `e+1`, the selected outer observer changes
and the evidence boundary grows. A teammate card newly visible/revealed may
change checkpoint factors used by historical compilation; a new action may
change Source-derived gotten/finesse geometry. Thus a residual rooted at
`(o,e)` cannot be relabelled `(o',e+1)` merely because the physical four-card
domains match. The unapproved source-monotone note, even if its writer-scoped
claim survives review, would not prove this whole-residual equality.

**Complexity/JAX.** With `U` unique propagated residuals and `K` key words,
normalization/hashing is `O(UK)` before search work; exact equality adds bounded
probe-chain comparisons. Static capacity `N_cap` gives predictable memory but
not predictable recomputation after churn. Per-game tables avoid cross-lane
races but multiply memory by batch width; a shared cross-game table needs exact
lane-independent keys and pure conflict resolution. No source proves either
path sub-second. `CONCEPTUAL`.

## w02-a1-037 — component caching, learned constraints, and invalidation

**Direct inspection.** [Sang et
al.](https://homes.cs.washington.edu/~beame/papers/cachet.pdf), Table 1 and the
component definition, printed pp. 21–22, gives the recursive component-cache
algorithm. Lemma 1 and Theorem 1, pp. 23–24, construct and analyze a stale
component value caused by a learned clause. Tables 3–4 and Theorem 2,
pp. 24–25, add sibling/descendant removal; §4, p. 25, describes component keys,
separate-chaining lookup, cache growth, aging, and recomputation after eviction.
No reusable code licence is stated.

**External recurrence and invariant.** Reduce one residual component under
both values of a branch variable, dynamically split each child into independent
components, recursively count/cache the children, and combine their values.
The residual components must remain variable-disjoint. Learned clauses are
entailed globally, but a component value computed in an unsatisfiable sibling
subtree need not be the component's standalone value. Theorem 2 restores exact
counting by removing cached siblings and descendants when the stated zero
component case occurs.

**Concrete stale-cache construction.** Lemma 1 gives `F=A AND B`, an entailed
clause `C`, and partial assignment `pi` such that `A|pi` and `B|pi` are disjoint
but `Pr(A|pi)=7/8` while `Pr(A|pi AND C|pi)=5/8`. If the pruned value `5/8` is
stored as the value of `A|pi` and that component reappears in a satisfiable
context, the later total is corrupted. Equality of the visible base component
was therefore insufficient once the learned-clause/search context was omitted.

**HSM mapping.** An HSM cached residual must include or dependency-version every
constraint that can affect a continuation: Stable-Card domains/copies,
observer/root coordinate, active Sources and provenance, Decisions/Guards,
ordered route state, formulas/Semantic Cells, hierarchy, query channel, and
phase. A derived constraint produced under Source `s` cannot remain hidden from
the key after `s` is disabled. Unlike the paper's learned clauses, a Grounded
Repair or Source change need not be an entailed strengthening of the old HSM
relation, so Theorem 2 cannot be copied as a complete invalidation theorem.

**Space and worst-case evidence.** The paper cites a branch-width-parameterized
component-cache bound rather than a polynomial universal bound. Its
implementation section reports more than nine million components on one
75-variable case while 2 GB held about 2.5 million entries, motivating aging
and later recomputation. Those are source-specific observations, not HSM
measurements, but they refute treating a bounded table as a free safety net.

**Conditional `25^4` stress target.** The unapproved branch-collapse note would
give `25^4=390,625` assignments, `12,208` `uint32` words, and `48,832` bytes per
complete-assignment bitset. At 181 guarded queries, materializing one bitset per
query costs `8,838,592` bytes per game; with a base relation, 182 bitsets cost
`8,887,424` bytes. These are arithmetic bounds, not proof that four variables
are complete and not latency estimates. A residual key must still include all
semantic factors/versions; hashing only the physical bitset is incomplete.

**Collision, JAX, and verdict.** Cachet uses a host hash table and exact
component representations; C4 must additionally compare the entire normalized
payload after every fingerprint match. Fixed JAX capacity makes memory
predictable but forces exact recomputation on saturation. Every residual may be
unique, so key construction plus the original tree remains the hard envelope.
The source provides a decisive invalidation counterexample, not a complete HSM
cache. `C4-FULL-RESIDUAL-TT` remains `CONCEPTUAL`.

## Cross-source synthesis and promotion gate

The deep A2 sources support exact event update and DAG sharing, but explicitly
or structurally retain a product-size worst case and do not define HSM Repair.
The deep A5 sources support compiled event machines with bindings and
nondeterministic configurations, but do not bound active HSM routes or solve
joint physical feasibility. The deep C4 sources support separator-sufficient
keys, dynamic residual reuse, and exact invalidation conditions, but do not
guarantee any hit or bounded no-cache fallback.

No family has a complete full-HSM prototype, differential evidence, JAX timing,
or maximum-turn bound. None is promoted to `VIABLE`. A future survivor must
combine: (1) exact observer/versioned persistent state; (2) compiled route
updates with a proved active-state cap; and (3) an exact query engine whose
cold/no-sharing path independently meets the hard gate. C4 may accelerate that
engine but cannot be its safety argument.
