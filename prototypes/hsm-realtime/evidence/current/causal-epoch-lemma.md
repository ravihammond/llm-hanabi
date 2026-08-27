# Source proof candidate: exact causal epochs for Mistaken retraction

Status: coordinator derivation for Phase 4, corrected after independent
source/proof review. No prototype, differential test, or timing exists yet. The
result concerns the current fixed-evidence synchronous loop; it explicitly
rejects cross-turn proof stability.

## Why this question matters

The present selected evaluation can run up to `B+1` Mistaken passes and exact-
solve up to `B` historical roots in each pass. The audited ceiling is
`B(B+1)` historical narrow solves. Merely caching the final disabled mask is
unsafe because selected outer-observer evidence changes across turns and
Grounded Repairs can alter earlier boundaries.

This note asks a narrower structural question:

> At one fixed generation, selected outer observer, target/evidence boundary,
> and compiled history, can the synchronous “ever disabled” fixed point be
> represented exactly by first-disable epochs over a lower-triangular causal
> system?

The provisional answer is yes. That representation does not itself make root
proof queries fast. It exposes a static epoch axis and removes the need to
rediscover the fixed-point schedule through repeated whole-history control.

## Canonical current owners

- fixed-point proof, publication, and capacity control:
  `history/fixed_point.py:82-239,242-469`;
- selected root Source activation:
  `solver/solve.py:452-500`;
- Source node/edge creation and chronological graph scan:
  `history/source_graph.py:125-252,324-536`;
- accepted-root compilation and final graph rebuild:
  `history/interpretation.py:317-436,439-525`;
- Source lifecycle projection:
  `history/source_advancement.py:87-476`;
- source schemas: `history/source_types.py:1-118`;
- canonical execution/counts/bounds: `AUDIT` §§6.4-6.7, 7.4-7.7,
  8.7-8.9, 9.2-9.5, and 11.3-11.4.

## Exact current recurrence

Fix a selected query coordinate

```text
q = (generation g, outer observer o, target B, evidence B, topology/config).
```

There is one historical root for each accepted transition `r < B`. Only clue
roots have a canonical nonliteral Source row. Let:

- `D^t` be the disabled Source mask entering current pass `t`, with `D^0=0`;
- `P_r(D,q)` mean root `r` is valid, its exact result is satisfiable, and its
  final Violation is universal under disabled mask `D` at coordinate `q`;
- `fit_r` be the root's selected-license compaction/physical-width capacity;
- `fit_all = AND_r fit_r`;
- `R_r` be the set of canonical Sources produced by current dependency
  retraction when root `r` is proven;
- `V_possible` be the current pre-scan that any positive historical Violation
  license exists.

The current control contract is piecewise:

```text
if not V_possible:
    execute zero pass bodies
    disabled_output = empty
    mistaken_output = empty
    capacity_output = true
else if not fit_all:
    evaluate every eligible root in the attempted pass
    globally gate the proof mask to empty
    disabled_output = empty
    mistaken_output = empty
    capacity_output = false
else:
    D^0 = empty
    for t = 0 .. min(B,H)-inclusive while changed:
        proven^t[r] = P_r(D^t,q)
        D^(t+1) = D^t union UNION_{r:proven^t[r]} R_r
        changed = D^(t+1) != D^t
    stop on the first equality pass
    disabled_output = final D
    mistaken_output = proven mask from the equality pass
    capacity_output = true
```

The code evaluates all eligible roots before applying any retraction from that
pass (`fixed_point.py:392-430`). Thus simultaneous-pass timing is observable.
`D` is inflationary even if `P_r` is non-monotone in disabled Sources. The
published `MistakenActions` mask is *not* the union of every earlier proof; it
uses only the last proof snapshot (`fixed_point.py:432-465`).

The no-positive path does not discover a latent root-fit failure because it
executes no body. `_evaluate_historical_roots` ANDs all root fits before
`_proven_historical_roots` gates the entire proof mask. Current `root_fit`
depends only on selected license count and physical-predicate width, not on
Source activity (`solve.py:452-500`), so it is invariant across passes at fixed
`q`. The separate accepted-history capacity status is not conjoined into this
root-fit scalar. The enclosing selected classifier discards the returned
fixed-point capacity bit, an observable qualification already recorded by
`AUDIT`.

## Lemma 1: strict earlier-Source dependence

**PROVED BOUND, source-scoped.** For a root at boundary `r`, the exact selected
root solver can activate a nonliteral Source only when that Source's transition
is strictly less than `r`:

```text
source_active = literal OR
  (0 <= source_transition < root_boundary AND not disabled)
```

(`solve.py:467-475`). Therefore, holding the compiled root plan and physical
evidence coordinate fixed,

```text
P_r(D,q) = P_r(D restricted to Sources with transition < r, q).
```

Later disabled bits cannot affect `P_r`. Literal Sources are not members of the
disabled mask.

This statement is about Source-mask dependence. Root feasibility also depends
on the current ONTIC evidence at `q`, so it does not imply cross-turn stability.

## Lemma 2: current dependency transfer is transition-local

**PROVED BOUND, source-scoped.** `_dependency_rows` lays out six node kinds for
each `(transition, focus lane)` and constructs every edge using node indices
from that same lane. `node_source_transition` repeats the owning transition.
There is no cross-transition edge (`source_graph.py:125-252`).

For a proven root at transition `r`, `_dependent_source_nodes` seeds only its
Convention-Application/Derived-Belief nodes, propagates six full layers, then
reduces reached nodes back to their `node_source_transition`. Finally
`source_by_transition` maps that same transition to its canonical Source
(`fixed_point.py:159-239`). Consequently:

```text
R_r is either empty or the singleton canonical nonliteral Source owned by r.
```

`R_r` is empty for play/discard roots, for a clue with no canonical Source, or
when the maximal graph has no qualifying node at that transition. The six
runtime passes remain part of current behavior, but they do not create a
cross-transition retraction edge at this snapshot.

This lemma must be invalidated if future compilers add cross-transition graph
edges; the table schema itself does not forbid them.

## Theorem 1: first-disable epochs reproduce the disabled mask

This theorem applies only on the active, all-root-fit branch
`V_possible AND fit_all`. On either other control branch, use the exact
piecewise outputs above and do not evaluate an epoch recurrence.

For each root `r`, let `s_r` be its canonical Source when `R_r={s_r}` and let
`retractable_r` state that this singleton exists. Define a first-disable epoch:

```text
tau_r in {1,...,B} union {INF}
```

For a fixed-shape implementation, `INF` must be an explicit out-of-range
sentinel such as `uint8(255)`; it is not an omitted array value.

where epoch `t` means the Source first appears in `D^t`. For roots in ascending
transition order, use already determined earlier epochs to define the exact
epoch cut:

```text
D_r(t) = {s_j : j < r and tau_j <= t}

tau_r = 1 + min {t >= 0 : retractable_r and P_r(D_r(t),q)}
        or INF when the set is empty.
```

It is sufficient to inspect `t=0..r`: among the `r` earlier transitions, each
pass that changes the earlier prefix visible to root `r` adds at least one
Source there. A globally changing pass that adds only Sources at transitions
`>=r` repeats the same cut and cannot change deterministic `P_r`.

**PROOF.** Induct on `r`. For `r=0`, Lemma 1 makes `P_0` independent of `D`, so
the recurrence records exactly whether pass zero disables `s_0`. Assume epochs
for every source transition `<r` equal their first appearance in the current
synchronous sequence. At pass `t`, Lemma 1 says `P_r` sees exactly those earlier
Sources whose induction-hypothesis epoch is at most `t`; later transitions are
irrelevant. This is `D_r(t)`. The first true pass therefore gives exactly
`tau_r=t+1`, and an always-false predicate gives `INF`. Lemma 2 means no other
root can disable `s_r`. Thus the statement holds for `r` and, by induction, all
Sources.

The final disabled mask is:

```text
D_star[s_r] = (tau_r != INF).
```

This proof does not require `P_r` to be monotone in disabled Sources. If a root
is true before an earlier Source is disabled and false afterward, its earliest
true epoch still permanently disables its own Source, matching the current
inflationary loop.

## Theorem 2: final Mistaken publication is a separate query

Once all finite `tau` values are known, define `D_star`. The equality pass sees
`D_star` and produces:

```text
final_proven[r] = P_r(D_star,q).
```

On the active, all-fit branch, the current public `MistakenActions` snapshot is
this final mask, gated by terminal equality, with its per-rule universal masks
from the same query. If `V_possible` is false, no final equality query executes
and publication stays empty. If `fit_all` is false, the attempted pass globally
gates proofs to empty and publication is empty with capacity false. On the
successful branch the snapshot can differ from roots whose Sources have finite
epochs:

- a proof at an earlier epoch remains in `D_star` even if it is false finally;
- a play/discard root can be finally Mistaken but owns no disabled Source;
- a clue root with no active dependency node can be finally Mistaken without
  a disabled canonical Source.

An exact redesign must therefore retain or recompute both artifacts:

1. the ever-proven Source epoch mask that controls selected semantics; and
2. the final-cut Mistaken proof/rule mask required by the broader semantic
   state and profiler projection.

Collapsing them into one Boolean per transition is incorrect.

## Corollary: the iteration bound is sufficient

At most one Source per accepted transition can be newly disabled. Every
changing pass adds at least one previously absent Source. With at most `B`
historical transitions, at most `B` changing passes exist, and one additional
pass proves equality. The current `min(B+1,H+1)` bound is therefore sufficient
under the current transfer relation, matching the source comment at
`fixed_point.py:453-456`.

## Rejected claim: old proofs are append-stable

**COUNTEREXAMPLE CLASS / SOURCE FACT.** An old root is exact-solved in an ONTIC
frame keyed to the current selected outer observer and current evidence
boundary (`fixed_point.py:278-303`). ONTIC restrictions intersect historical
observer domains with the outer observer's evidence at `B`; later plays,
discards, draws, clues, and Grounded Repairs can change that feasible-world
set. Thus `P_r(D,q_B)` need not equal `P_r(D,q_(B+1))`.

Ordinary evidence refinement can turn an unresolved historical action into a
universal Violation. Changes in which earlier Sources disable at which epoch
can also make a later root predicate take a different non-monotone path.
Different outer observers have different projections even at the same numeric
boundary. Persisting last turn's final `D_star` as truth is unsound without a
strong invalidation/update theorem.

The previously tempting statement “appending a root cannot change an old root”
is rejected.

## Lemma 3: maximal Source-transducer prefixes are ordinarily append-stable

**INFERENCE, source-scoped.** For the same generation, outer observer, topology,
and static convention configuration, with an immutable accepted prefix,
supported capacity state, and no newly admitted Grounded Repair affecting that
prefix, the *maximal Source graph* compiled with an empty disabled mask is a
chronological transducer:

- source `r` is compiled from public state/literal checkpoints at `r`, the
  accumulated Sources `<r`, and their boundary projection;
- the scan writes source row `r` and carries it only to later boundaries;
- appending transition `B` does not revisit inputs at `r<B`;
- the projection at old boundary `r` is checkpointed; a successful-play
  identity read through current projection is already written as a singleton
  to every observer's next remembered checkpoint.

This follows from `compile_source_graph`'s ascending `fori_loop`
(`source_graph.py:381-488`) and the archive's public-identity advancement. It
supports retaining per-observer maximal Source-transducer checkpoints and
appending one new step.

Qualifications:

- Grounded Repair storage can alter boundary-scoped domains and invalidates an
  affected suffix;
- generation reset invalidates everything;
- changing outer observer selects another observer-keyed transducer;
- this lemma does not make ONTIC root truth or the complete root plan
  append-stable: new born cards alter every historical ONTIC card set,
  restriction/cardinality factors, shared Decision IDs, and Guard references;
- a retained convention IR must use stable semantic keys, separate current-
  evidence physical factors, relink every table reference, and reproduce
  capacity behavior before it can be reused;
- final disabled-source graph state can change from the earliest Source whose
  epoch changes and therefore needs an exact suffix rescan.

An independent reviewer must validate this prefix-stability inference before
prototype state relies on it.

## Exact epoch algorithmic formulation

A direct exact replacement can use:

```text
PRECOMPUTE/RETAIN PER (generation, outer observer):
  maximal chronological Source transducer checkpoints
  canonicalized convention IR for each accepted root only where stable-key
    relinking has been proved and differentially validated
  root -> earlier Source dependency mask
  retractable-root -> canonical Source map
  repair/version dependencies and capacity status

AT SELECTED QUERY q:
  update current observer-safe physical evidence
  rebuild or exactly relink current shared-plan references
  derive current-evidence ONTIC factors for every historical root; treat every
    old root as potentially dirty until a finer invalidation theorem is proved
  for r = 0..B-1:
    construct all static epoch cuts t=0..H from tau[0:r]
    evaluate exact root proof P_r for every distinct cut in one staged batch
    tau[r] := first true cut + 1 when retractable, else INF
  D_star := finite(tau)
  evaluate all roots once at D_star for final Mistaken/rule masks
  suffix-scan the final Source transducer from earliest changed disabled Source
  compile/query the current selected action
```

The chronological `r` loop is bounded by `H=72` and can be a `lax.scan`. The
epoch axis is fixed at `H+1=73`; finite epochs fit in `uint8` with an explicit
sentinel such as 255, while a disabled mask per cut fits in three `uint32` words
for 72 Sources. Games can be vmapped.

However, naively calling the present nested exact solver for each of
`H(H+1)` root/epoch pairs is not a solution. The recurrence becomes useful only
with a compact direct counterexample/factor query that shares work across epoch
cuts, or a compiled decision diagram whose Source inputs are batched bits.

## Complexity target and hard envelope

Let `T_root(r,e)` be the cost of an exact compact proof for root `r` across `e`
epoch cuts, sharing root factors. Then:

```text
epoch resolution = O(sum_{r<B} T_root(r, min(r+1,H+1)))
final snapshot    = O(sum_{r<B} T_root(r,1))
final graph       = O((B-r_min_changed) * W_source_step)
```

The intended design goal is approximately linear in `B` times bounded compact
factor work, with the epoch dimension evaluated bit-parallel or as dense static
SIMD—not `B^2` invocations of Decision × Semantic Cell × witness DFS.

The hard-cap analysis must use `B<=72`, all 73 epoch cuts, five selected outer
observers, the audited Source/plan capacities, and a Grounded Repair forcing a
suffix rebuild from boundary zero. Performance remains unmeasured.

## Required falsification and validation

Before promotion to `VIABLE`:

1. independently prove `_prepare_action_plan` is the only Source-activation
   gate affecting a historical root and that relevance cannot reintroduce a
   later Source;
2. search every graph-edge writer for a cross-transition edge;
3. compare `_disable_proven_sources` with the singleton `R_r` transfer on
   captured maximal graphs, including clue Sources with zero active lanes;
4. exhaustively compare epoch recurrence against the protected synchronous
   loop on reduced Boolean root functions, including non-monotone functions;
5. differentially compare on bounded reachable HSM histories for every outer
   observer and every boundary;
6. include a root true early/false finally to verify ever-disabled versus final
   publication separation;
7. include no-positive-license and root-capacity-failure paths;
8. include normal appends, later reveals/draws/clues, observer rotation,
   Grounded Repairs at every reference boundary, and generation reset;
9. compare retained maximal-prefix/suffix-rebuild state with full graph/plan
   recomputation after every delta;
10. measure the complete update + epoch resolution + final graph + selected
    action path, synchronized, at `H=72` and across heterogeneous game batches.

## Present verdict

`CONCEPTUAL` after independent source/proof screening, pending the declared
differential epoch prototype and a compact root-query prototype.

The causal structure is real but narrower than an append-only cache: first-
disable epochs can reproduce current simultaneous retraction exactly at a fixed
observer/evidence coordinate, while changing evidence requires exact root
updates. Its value is to turn a dynamic global loop into a static triangular
dataflow amenable to shared compilation and JAX batching. It is not yet evidence
that the complete selected-action path can meet the latency gate.
