# Accepted-history incremental-state review

Status: `REJECT` as a replacement for the complete accepted-history and Source
pipeline. `RETAIN` only the narrower ordinary-append clue-IR and maximal-Source
checkpoint lemmas.

This is a source review, not candidate approval and not performance evidence.
No candidate was created because the complete emission did not meet the
source-proof gate in the task. No pytest, JAX execution, or benchmark was run.

## 1. Question and governing boundary

The proposed optimization is a persistent, observer-keyed state for the
five-player selected-action HSM. After a separate retained-chronology design
removes the `B+1` historical Knowledge solves, it would replace:

1. the fixed `H=72` accepted-root compiler scan;
2. the first, empty-disabled Source graph;
3. the second, final-disabled Source graph; and
4. the dense historical plan rows consumed by Mistaken Action and the current
   selected-action compilation.

The proposed fast state must preserve current executable semantics, including
row multiplicity, writer order and capacity behavior. It cannot merely cache a
previous dense `ActionLocalPlan`: literal Identity Decisions, local
Decision/Guard rows, Sources, outputs, and their references move when a new
Stable Card or historical root is inserted.

The governing source set was:

- root `AGENTS.md`, `CONTEXT.md`, and
  `docs/adr/0024-h-group-supports-three-workflows-through-two-semantic-operations.md`;
- `docs/reference/hsm-runtime-complexity-audit.md`, especially sections 6--13;
- the Phase-1 semantic matrix and its observer, Source, repair, and capacity
  invariants;
- `canonical-license-ir-stability-review.md`;
- `causal-epoch-lemma.md`, `source-monotone-mistaken-lemma.md`, and
  `accepted-history-fit-certificate-review.md`;
- the integrated candidate's `accepted_history.py` and the protected behavior
  in `history/interpretation.py`, plus `history/source_graph.py`,
  `history/source_advancement.py`, and `history/source_view.py`;
- the protected clue, play/discard, relationship, output, Source, plan-storage,
  and capacity writers under
  `src/obl/obl_train/conventions/h_group/**`; and
- the read-only integrated `accepted_history.py` candidate for its explicit
  `A_complete` normalization. That candidate is evidence about the writer
  seam, not semantic authority.

ADR-0024 permits persistent internal state as an implementation technique. It
does not permit a new semantic operation or a second engine. The externally
visible selected operation must still return the same exact Follow/Violation
result as `evaluate_selected_action`.

## 2. Precise proposed I/O

The strongest plausible retained interface is:

```text
update_accepted(
    state[generation, config, five observers],
    archive_before,
    archive_after,
    accepted_transition=B,
) -> updated_state

query_selected(
    state,
    archive,
    selected_action,
    target_boundary=B,
    outer_observer=current_actor,
) -> {
    accepted canonical rows or exact dense reconstruction,
    first-pass historical Follow/Violation facts,
    disabled Source mask,
    final Source view,
    current selected plan contribution,
    aggregate capacity/completeness status,
    selected Follow/Violation,
}
```

For exact ordinary appends, the state would need all of the following for each
of the five outer observers:

- `compiled_through` and an archive-generation/config key;
- canonical clue-root writer payload, including multiplicity and every
  physical DNF rather than only final truth masks;
- stable relationship, obligation, focused-interpretation, output, provenance,
  and Source coordinates needed by later Save-response and current clue work;
- exact writer demand and writer-order metadata sufficient to reconstruct every
  capacity success, failure, partial write, and downstream returned-ID use;
- the maximal empty-disabled Source transducer creation facts and boundary
  checkpoints; and
- a collision-free mapping from each semantic coordinate to every dense table
  row required by a fresh solver plan.

The state must travel with the lane. It must not be a process-global memo table
keyed by a hash. A branch fork copies the value logically, so later updates on
one branch cannot mutate the sibling.

The first three stable-payload bullets have a narrow source proof. The exact
writer-demand and collision-free fixed-universe bullets do not exist in the
current source. The final-disabled Source graph is not append-stable.

## 3. Stable versus dynamic census

The terms below concern an already historical root `r < B`, a fixed outer
observer `q`, one archive generation and static convention configuration, an
ordinary append from `B` to `B+1`, no admitted Repair touching the prefix, and
supported capacity state.

| Field or writer family | Ordinary-append status | Reason / required treatment |
| --- | --- | --- |
| Transition action, actor, root hand, touched mask, focus Stable Card | Stable | Archive prefix checkpoints and existing Stable Card IDs do not change. |
| Actor and outer-observer identity domains at root `r` | Stable | Historical clue preparation reads boundary-`r` domains, not later evidence. Outer observer is part of the state key. |
| Early Game at root `r` | Stable | It only scans accepted actor/action masks before `r`. |
| Sibling-clue availability and qualifying-clue-remains at `r` | Stable | Protected availability uses `request.target_boundary=r` and root history. |
| Clue-owned Follow/Violation semantic payload | Stable, narrow theorem | Keep sign, classifier, action/root, Stable Cards/masks, complete DNF, and multiplicity. Dense license and predicate-set IDs are not stable. |
| Focused interpretations, direct clue outputs, provenance | Stable semantic payload | Keep owning action, focus Stable Card, meaning, application coordinates, and semantic parent links. Relink all dense rows. |
| Relationship creation, prerequisites, witnesses, obligations | Stable semantic payload under the maximal prefix | Stable keys are based on source boundary/action/focus identity; obligation keys add prerequisite order. Dense Decision/Guard/provenance/table links move. |
| Maximal empty-disabled Source creation facts and old boundary checkpoints | Stable | This is the append transducer proved by the causal-epoch lemma. It is observer-specific. |
| Installed clue Source transition and availability boundary | Stable | Source rows compact clue transitions, with capacity `72`; reverse mapping still has global width `89`. |
| Save-response semantic payload | Stable after the root is historical | Focus Stable Card, paired output predicate, owning Source transition, action, classifier, and sign are canonical. Source/output/set row IDs must be relinked. |
| Play/Discard root action and selected Stable Card | Stable | They are archived root facts. |
| Play readiness used by generic classification | **Dynamic** | `_ready_play_slot` reads fireworks at `boundary.replay.target_boundary`, which is the current selected target, then applies old relationship prerequisites. |
| Discard effective-gotten used by generic classification | **Dynamic** | It reads `literal_gotten_before[current target]` and combines it with current Source-view obligations projected onto the old root hand. |
| Generic Play/Discard row presence | **Dynamic** | Resolved classifiers only append true rows, so the two facts above change row counts and every later dense offset. Re-evaluate every historical Play/Discard root. |
| Current ONTIC restrictions and copy Cardinalities | **Dynamic** | New evidence and new Stable Cards change the current physical base. They are not accepted-root cache fields. |
| Base Identity Decision count and all later dense IDs | **Dynamic** | A draw adds a Stable Card/Identity Decision. Local Decision, Guard, output, provenance, set, formula, and license IDs shift. |
| Capacity and completeness status | **Dynamic unless independently replayed** | New base counts change remaining headroom. Protected writers have both atomic and partially saturating behavior. |
| Final disabled Source graph and final Source view | **Dynamic** | Mistaken proofs use current evidence. Disabling an early Source changes effective geometry used to compile later Sources. |
| Source-active tests in exact solving | **Dynamic** | Retain Source transition keys, then resolve them against the query's final active/disabled state. Never cache the previous truth value. |

The dynamic Play/Discard kernel itself is bounded and conceptually exact. For
each old root it can gather the current public fireworks, current literal-gotten
checkpoint, retained root hand, and maximal/final relationship facts; rerun the
protected classifier truth functions; and emit the same true-row multiset. The
problem is not those two facts. The blockers are the final Source recurrence and
capacity-dependent whole-plan reconstruction.

## 4. Ordinary append construction that *is* proved

For fixed `q`, let `C(q,r)` be the canonical semantic multiset emitted by all
clue writers when `r` is already historical, with dense references replaced by
their defining coordinates. Let `M(q,r)` be the maximal empty-disabled Source
transducer checkpoint after processing root `r`.

Under the qualifications in section 3:

1. `C(q,r)` is unchanged by an ordinary append for every old clue root `r<B`.
2. `M(q,r)` is unchanged for every old boundary `r<=B`.
3. Transition `B` cannot reuse its prior *current* compilation. Current output
   has no accepted Source attachment. At boundary `B+1`, it must be compiled
   once in the historical mode.
4. An eager update compiles this new historical root for all five observers and
   advances each observer's maximal Source transducer by one step. A lazy
   observer design must catch up every missed root before that observer is
   queried; it cannot reuse another observer's Good-Touch result.
5. A query may relink the stable clue payload, recompute generic Play/Discard
   rows for all `H` slots, and resolve Source keys against the current cut.

This gives an exact append-only seam for clue payload and the *maximal* graph.
It does not prove the complete proposed replacement.

## 5. Counterexample 1: final Source checkpoints require a full suffix

The second graph is compiled with the disabled Source mask produced by
Mistaken Action. It is not the maximal graph with rows simply masked away.

Consider an early Source `s0` whose surviving obligation contributes effective
gotten/identity geometry at a later clue `s1`. In the maximal graph, `s1` is
prepared using that contribution and can create a focus/connection lane. If
current evidence proves the action owning `s0` Mistaken, `s0` is disabled.
Recompiling the final graph removes its contribution before `s1`; `s1` may now
create a different lane or none. Every still later Source consumes that changed
prefix.

Therefore an exact checkpoint algorithm must find the earliest Source whose
disabled bit or derived creation facts differ and replay every Source step from
that boundary. Current evidence can change an old Mistaken proof after an
ordinary append, so the earliest changed boundary can be zero. The hard bound
is still `H=72` Source steps. Storing the maximal checkpoint removes the first
full graph build; it does not replace the final build with an `O(1)` append or a
small Play/Discard-only correction.

Precomputing all cuts is not a bounded practical alternative: the Source mask
has 72 bits. No monotonicity lemma collapses every current-evidence cut to one
append-stable checkpoint. The Source-monotone proof bounds the present
all-false fixed point; it does not make old root proofs append-stable.

## 6. Counterexample 2: emitted rows are not an exact capacity replay log

Suppose an old clue root creates a local Branch Decision and Guard after the
literal Identity Decisions. A later draw adds a Stable Card, so a fresh plan has
one more base Identity Decision. Even in a fitting state, all later Decision
and Guard row IDs shift. Collision-free semantic keys and a complete relinker
can repair this ordinary ID shift.

Near a table limit, however, the extra base row changes a writer from success
to failure. Protected clue writers contain both atomic capacity checks and
downstream writers which consume returned row IDs. The reviewed branch seam can
publish a historical relationship from Source presence even when branch
allocation overflow left `guard_id=-1`. Play/Discard license insertion also has
partial saturation behavior. The final emitted plan consequently is not an
intent log from which the counterfactual writer execution can be recovered.

`history.within_capacity` is not a repair: it is false for benign inactive clue
branches on ordinary Play/Discard roots. `A_complete` correctly normalizes
inactive clue work and checks active clue/relationship/raw Play-Discard demand,
but it is a gate over the current execution. It does not materialize latent
rows which a failed atomic writer omitted.

An exact future design would need a capacity-independent, writer-ordered
semantic operation log. It would have to represent every attempted append,
returned semantic ID, failure branch, partial destination write, and later use
of that result. Replaying that log against current base counts would have to be
proved byte-for-byte equivalent to all 17 protected writers. No such IR,
collision-free fixed slot universe, or equivalence proof exists in the current
source. Caching only rows that were successfully emitted is unsound.

A specialization can use `A_safe && A_complete` and fall back to the canonical
72-root compiler when the certificate fails. That is exact dispatch, not a
complete replacement of the accepted-history scan. It also leaves the
worst-case Source suffix in section 5.

## 7. Deterministic semantic keys and relinking obligations

Hash equality is insufficient. A future retained IR needs injective bounded
coordinates, with the archive generation/config outside or inside every key.
The source already provides safe coordinates for:

```text
RootKey               = (generation, observer, root boundary, action)
SourceKey             = (generation, clue transition)
PlayConnectionKey     = (source boundary, action, focus identity)
ObligationKey         = (PlayConnectionKey, prerequisite order)
IdentityDecisionKey   = Stable Card ID
```

Every remaining row family needs an equally explicit occurrence coordinate.
Payload equality alone is not enough because duplicate licenses and outputs are
semantically multiplicative rows. A key therefore needs writer family and a
writer-local occurrence/alternative coordinate, not a deduplicating content
hash.

Dense reconstruction must:

1. pack valid semantic operations in the protected writer order;
2. build a key-to-dense-row map for each table;
3. rewrite every Decision, Guard, Source, output, set, formula, relationship,
   provenance, and license reference;
4. validate that every non-null reference resolves to one valid row of the
   correct table;
5. validate every true Branch Decision/Guard package (`domain_size=2`, full
   domain mask, allowed mask selecting the true branch);
6. preserve Source/output correlation for Save-response rows; and
7. reproduce every capacity failure and partial-write status, not reinterpret
   failure as semantic false.

The existing stable relationship and obligation keys cover only part of this
list. Decision/Guard writer-local occurrence identities, output/provenance
multiplicity coordinates, and a bounded capacity-independent intent universe
remain integration obligations.

## 8. Invalidation and branch policy

### Ordinary append

- Preserve old `C(q,r)` and maximal `M(q,r)` only under the same generation,
  topology, convention configuration, and observer.
- Compile the newly accepted root in historical mode; never copy its previous
  current-mode rows.
- Recompute dynamic Play/Discard truth for every old Play/Discard root.
- Recompute Mistaken/disabled Sources from current evidence and replay the
  final Source suffix from its earliest changed boundary.
- Rebuild dense references and capacity state for the fresh base.

### Grounded Repair

Grounded Repair can change observer identity domains and hence clue focus,
Good Touch, Source creation, ONTIC/copy factors, and Mistaken proofs. Without a
separate exact dependency frontier, the only proved policy is to invalidate all
five observer payloads and both Source transducers, then rebuild from boundary
zero. A repair-local suffix is permissible only after proving the earliest
affected root for every writer and Source dependency.

### Generation reset and configuration change

Clear every retained validity/count field. Change the generation/config key.
No row or checkpoint from the old generation may be addressable. Topology,
capacity, MCVP behavior, convention schema, or writer-order changes likewise
invalidate all state and require a new executable specialization.

### Observer rotation

Rotation does not invalidate a separately maintained observer entry. It only
selects `state[observer]`. Sharing entries is unsound because correlated Good
Touch depends on the outer observer. A lazy entry must replay all roots missed
since its own `compiled_through` before use.

### Branch and repair forks

Treat update as a pure reducer `(state, event) -> state`. A fork gets its own
value/version; a divergent transition at the same generation and boundary must
not hit a sibling's cache entry. If storage is physically shared, use persistent
copy-on-write nodes identified by exact parent/event coordinates, never an
unchecked hash or mutable `(generation,boundary)` singleton.

## 9. Exact five-player logical-byte accounting

This section counts logical array payload from declared shapes and dtypes. It
does not claim allocator, executable, or peak device bytes.

### 9.1 One full protected `ActionLocalPlan`

The 17 table constructors give these exact five-player logical bytes, including
each four-byte count scalar:

| Table | Bytes/row | Rows | Bytes |
| --- | ---: | ---: | ---: |
| Decisions | 11 | 1,058 | 11,642 |
| Guards | 13 | 112 | 1,460 |
| Knowledge Frames | 9 | 1,460 | 13,144 |
| Identity Restrictions | 21 | 77,098 | 1,619,062 |
| Cardinalities | 223 | 1,825 | 406,979 |
| Focused Interpretations | 30 | 288 | 8,644 |
| Play Connections | 75 | 288 | 21,604 |
| Play Prerequisites | 38 | 1,152 | 43,780 |
| Witnesses | 42 | 576 | 24,196 |
| Obligations | 42 | 576 | 24,196 |
| Progress | 30 | 288 | 8,644 |
| Action Licenses | 127 | 19,862 | 2,522,478 |
| Sources | 10 | 72 | 724 |
| Provenance | 39 | 3,600 | 140,404 |
| Output Contributions | 88 | 2,785 | 245,084 |
| Physical Predicate Sets | 925 | 3,360 | 3,108,004 |
| Predicate Formulas | 18 | 400 | 7,204 |
| **Total `P`** |  |  | **8,207,249** |

The audit's published `7,831,101` bytes is explicitly partial; the exact `P`
above adds the seven omitted plan relations from the same protected
constructors.

### 9.2 One complete five-player `ChronologicalSourceGraph`

For `H=72`, boundary count `73`, five focus lanes, padded hand width five, and
`N=72*5*6=2,160` dependency rows:

```text
creation facts             = 72*5*64                 =  23,040
boundary projections       = 73*72*5*31              = 814,680
chronology                  = 72 + 73*50*(1+4) +73*5 =  18,687
dependency nodes           = 2,160*(1+1+2+4)         =  17,280
dependency edges           = 2,160*(1+4+4)           =  19,440
built-through int16 scalar =                                2
one graph `G`                                             893,129 bytes
```

The 31-byte boundary row follows the protected dtypes for relationship ID,
support, focus mask, prerequisite index, obligation ID/state, candidate IDs,
counts, and current candidates. The arithmetic includes the displayed
`[73,72,5,5]` candidate fields, not only the largest one.

### 9.3 Exact closed surrogate and why it is not sufficient

The only currently specifiable static retained surrogate is one full dense plan
and one maximal graph for each observer, plus the existing archive. Define
metadata as generation/config `int32[2]`, `compiled_through int16[5]`, and
observer-valid `bool[5]`, exactly 23 bytes. With archive `A=254,500`:

```text
M_surrogate = A + 5*(P + G) + 23
            = 254,500 + 5*(8,207,249 + 893,129) + 23
            = 45,756,413 logical bytes per lane

batch E     = E * 45,756,413 bytes
batch 16    = 732,102,608 bytes
batch 1,024 = 46,854,566,912 bytes
```

A final graph adds at least another `G=893,129` query-temporary bytes; a fresh
packing plan adds `P=8,207,249`, before observer preparation, solver state, or
compiler intermediates.

This formula is exact for the stated surrogate, but the surrogate is not an
exact cache: its dense IDs and capacity outcomes go stale. Storing a separate
full plan for every root has the exact payload

```text
A + 5*(72*P + G) + 23 = 2,959,329,808 bytes per lane,
```

and still records only the capacity outcome at capture time, not the latent
counterfactual writer operations needed after base-count changes.

There is no source-proved exact byte formula for the desired compact,
sufficient canonical IR because the fixed collision-free occurrence universe
and capacity-independent writer operation log have not been defined. Giving a
smaller number would assume precisely the missing proof.

## 10. Hard work bounds and JAX schedule

If the missing IR were supplied, the best exact static schedule would be:

```text
accepted update:
  vmap over observer=5
    compile one newly historical root (masked by action kind)
    advance one maximal Source step
    write root payload/checkpoint at slot B

selected query:
  select one observer state
  vmap over root=72 for dynamic Play/Discard facts
  prefix-sum/scatter semantic operations into dense tables
  relink every reference and conjoin capacity/completeness validation
  run first Mistaken pass/fixed point
  find earliest changed disabled Source
  lax.scan 72 Source steps, masked before that boundary
  compile current selected action and exact-solve
```

The ordinary update executes five root compilers rather than a 72-root scan.
The dynamic Play/Discard census is `Theta(H)` roots. Packing/relinking is linear
in the retained semantic-operation capacities. The final Source work remains
worst-case 72 transducer steps, and each step projects the fixed source/lane/
prerequisite/candidate axes; a masked `lax.scan` gives a static executable, not
a smaller hard worst-case.

Repair or an unproved dependency change has hard rebuild work of five observers
times 72 root compilers plus five maximal Source scans, followed by the final
query scan. Generation reset is a fixed-shape zero/invalid initialization.

Environment batching places lanes on a leading `vmap` axis and turns on an
outer `lax.scan`. No Python loop, host callback, data-dependent shape, cache
lookup, or recompilation is permitted in the timed route. Branches carry their
own state values. These are schedule requirements only; no JAX run or timing
evidence was produced here.

## 11. Verdict

### `RETAIN`

- Observer-keyed canonical clue payload for an already historical clue root is
  ordinary-append stable under the stated generation/config/no-repair/capacity
  qualifications.
- The maximal empty-disabled Source transducer has append-stable old
  checkpoints under the same qualifications.
- Generic Play/Discard instability is localized to exact current-target
  readiness and effective-gotten re-evaluation; it need not force clue-root
  recompilation.
- Dense IDs must always be regenerated from injective semantic coordinates.

### `REJECT`

Reject the proposed component as a complete replacement now, because:

1. the final disabled Source graph can require a suffix beginning at zero, so
   no append-only checkpoint plus small Play/Discard correction replaces its
   hard 72-step scan;
2. successfully emitted rows are not a capacity-independent writer log, so a
   later base-row shift can change branch failure, orphan-reference, and
   partial-write behavior that the cache cannot reconstruct;
3. the required injective occurrence-key universe and full relinker are not
   defined for all 17 tables and duplicate semantic rows; and
4. consequently no compact sufficient static state, exact byte formula, or
   protected differential exists for the whole accepted-history emission.

An `A_safe && A_complete` specialization with a canonical fallback could be a
future exact optimization. It is not a replacement and must retain the fallback
until legal-state capacity completeness, the writer-operation IR, and the final
Source suffix are independently discharged.

## 12. Remaining integration obligations

Before reconsidering this verdict:

1. define a capacity-independent, fixed-shape semantic operation IR for every
   protected writer, including failed/partial operations and returned-ID flow;
2. prove collision-free occurrence coordinates and deterministic packing for
   all 17 tables, not only relationships and Sources;
3. prove `A_safe` and `A_complete` on-device from retained demand, and supply an
   exact canonical fallback for every rejected state;
4. prove Source/output/set/provenance correlation and Branch Guard integrity
   after relinking;
5. implement five observer entries and the historical-mode compile transition
   for a newly accepted clue;
6. implement conservative repair/reset/fork invalidation as part of lane state;
7. prove or retain the worst-case final Source suffix schedule;
8. differentially compare canonicalized full plans, both Source graphs,
   Mistaken rows, capacity bits, and selected Follow/Violation over ordinary
   appends, observer rotation, draws, terminal/final-round transitions,
   repairs, forks, and adversarial near-capacity cases; and
9. only then measure complete update-plus-query latency and peak memory at the
   required environment widths.
