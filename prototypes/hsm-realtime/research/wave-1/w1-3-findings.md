# W1-3 findings: treewidth/tensor exact queries and static JAX scheduling

Date: 2026-08-26. Formulation owner: W1-3. Evidence ledger:
[`w1-3-ledger.jsonl`](w1-3-ledger.jsonl). Deep analyses:
[`w1-3-deep.md`](w1-3-deep.md).

Evidence vocabulary is the common packet's vocabulary. There is no measured
prototype evidence in this wave. The newly supplied
`decision-branch-collapse-lemma.md` is unreviewed; this response uses its
`25^4` and `M_sv<=181` only as conditional stress-test parameters.

## 1. Formulation investigated

### B2 with C3 implementation sublens

Compile the selected-action HSM relation into exact finite factors and compute:

```text
sat        = OR_z Phi(z)
bad_follow = OR_z [Phi(z) AND NOT FinalFollow(z)]
violation  = OR_z [Phi(z) AND FinalViolation(z)]
```

using variable elimination/project-join dynamic programming over the Boolean
semiring. C3 asks whether the same schedule can be executed as fixed packed
bitset, gather/reduce, or pairwise tensor contractions in JAX. The decisive
parameter is the largest mixed-domain separator and its peak live memory, not
the spelling `einsum` or a favorable average order.

Historical Mistaken roots use the same exact counterexample form:
`hist_sat AND NOT SAT(Phi_hist AND NOT FinalViolation_hist)`, with analogous
per-rule channels and false on an empty relation.

Online changes version exact base factors and dirty every descendant bucket.
Repairs, evidence widening, Source changes, observer changes, and generation
changes are all permitted; none is assumed monotone.

### C5

Compile complete HSM reverse dependencies into static watcher arrays. Use a
bounded on-device frontier to process only exact dirty rules/factors, and use
stable compaction/bucketing/segmented reduction across simultaneous games.
The scheduler must reproduce the protected phase/order semantics under
nonmonotone retraction. It accelerates state maintenance and query streaming;
it does not replace B2's exact query engine.

### Audited hard envelope

The common packet fixes `P=5`, `K_live=4`, `K_h=5`, `I=25`, `C=50`,
`H=72`, `H+1=73`, `T=89`, `A_b=90`, `L_s=181`, and full tables including
`D=1,058`, `G=112`, `F=1,460`, `IR=77,098`, `Z=1,825`, `L=19,862`,
`Source=72`, `Provenance=3,600`, `PS=3,360`, and `Phi=400`. The current
selected Knowledge and residual-merge caches both have capacity zero.

## 2. Analogous competitive-programming or algorithmic problems

1. exact CSP on a partial k-tree or nice incidence tree decomposition;
2. bucket elimination and junction-tree marginalize-a-product queries;
3. exact #SAT/WMC on project-join trees;
4. FAQ/InsideOut semiring joins with legality-constrained aggregate ordering;
5. exact tensor-network contraction parameterized by line-graph/treewidth,
   contraction width, peak rank, and contraction-tree height;
6. contextual/causal factor splitting with explicit auxiliary separators;
7. exact many-query preprocessing on a retained join tree;
8. dense complete-assignment bitset filtering and existential reduction;
9. parallel prefix-sum frontier expansion, stable compaction, and split;
10. bulk-synchronous GPU graph frontiers with duplicate suppression; and
11. static JAX `while_loop`/`scan`/`vmap` plus keyed task sorting and segmented
    reductions.

The main negative analogues are mini-bucket width capping and low-rank tensor
truncation: both gain bounded work by changing the represented relation and are
therefore screened out.

## 3. Opened primary sources and ledger fragment

The machine-readable fragment contains 47 unique, directly opened artifacts:

| Quota owner | Opened | Deep | Required | Result |
| --- | ---: | ---: | ---: | --- |
| B2 total | 32 | 10 | 30 / 6 | pass |
| C3 tensor/contraction subset within B2 | 18 | 5 | 15 / 3 | pass |
| C5 | 15 | 3 | 15 / 3 | pass |
| Total | 47 | 13 | 45 / 9 | pass |

Disposition totals are 13 `deep`, 32 `supporting`, 2 `screened-out`, and 0
`duplicate`. Source types are 32 original papers, 13 official documentation
pages, one immutable official upstream-source revision, and one authoritative
algorithm text. Every deep row resolves to a source-specific heading in the
deep memo.

Accepted-corpus raw rows and within-agent-deduplicated rows are both 47 because
deduplication occurred before row creation. Five additionally inspected works
were deliberately not counted: three dynamic cache/transposition papers, one
ADD/BDD-primary paper assigned to another family, and one GPU SSSP copy whose
primary full-text locator was not reproducibly open in the tool. Abstract-only,
snippet-only, inaccessible, and territory-excluded items do not inflate totals.

The complete direct-inspection table is after §16; it maps every row to a
locator, internal anchor, finding, and consequence.

## 4. Proposed algorithm and exact data structures

### B2/C3: certified static project-join executor

Offline per supported static topology:

```text
FactorTemplate:
  scope_ids[max_arity]
  scope_domains[max_arity]
  value_layout, valid_mask, writer_kind
  observer/evidence/source/repair dependency bits

BucketTemplate:
  eliminated_var
  operand_ids[max_operands]
  input_scope, output_separator
  mixed_entry_count, packed_words, live_bytes
  descendant_bucket_bits

PlanTemplate:
  factor templates
  primal/incidence/line graphs
  legal project-join/contraction order
  three-channel attachment points
  exact width and peak-live-memory certificate
```

Runtime per observer/evidence/generation/Source coordinate:

```text
FactorState: values, validity, version
BucketState: packed/dense value, input-version vector, valid
QueryRoots: sat, bad_follow, violation, supported-domain projections
HistoricalRoots: hist_sat, hist_bad_violation, per-rule counterexamples
Status: capacity, overflow, template_id
```

Variables represent every relevant Decision, physical identity, and any
correlated application/package/formula auxiliary proven necessary. Factors
encode observer-safe evidence, restrictions, Guards, Sources, Provenance,
connections/prerequisites/witnesses, exact residual copies, physical
predicates/formulas, licenses, reductions, and hierarchy. An identity Decision
and physical identity may be fused only after an equality/bijection proof;
otherwise use one shared index or an explicit equality factor.

Exact copies should be compared in two representations:

- one direct complete-assignment mask when a proved small physical frontier
  makes that bounded; and
- count-chain or decomposition auxiliaries whose separator states retain all
  25 residual multiplicities and per-edge support.

No monolithic global-copy factor or decomposed count state is accepted without
a mixed-width certificate.

### Conditional four-card bitset

If independent review validates the branch-collapse reduction, one exact
complete-assignment relation has:

```text
25^4 = 390,625 assignments
12,208 uint32 words
48,832 bytes
final valid-word mask = 1
```

Base and Guard-activated factors become masks. The implementation streams
fixed chunks of at most 181 guarded queries rather than materializing every
result. It must mask the 31 padding bits after every complement.

### C5: phase-faithful static watcher scheduler

```text
watch_ptr[n_fact+1]       # CSR offsets
watch_rule[E_w]           # reverse consumers
rule_kind[n_rule]
rule_priority[n_rule]
fact_value[B,n_fact,...]
fact_reason[B,n_fact,...] # exact support/reason identity, not bare visited
fact_version[B,n_fact]
frontier[B,n_rule]
next_frontier[B,n_rule]
overflow[B]
```

One membership bit may coalesce several changed inputs for a consumer only if
the consumer rereads all complete current inputs and the processing boundary
is proved schedule-equivalent. Otherwise distinct semantic payloads require
distinct bounded tasks. Chronological replay, Source propagation, Mistaken
epochs, and current-query buckets remain separate ordered phases.

For the conditional 181 guarded queries, task records are
`(lane, query_id, factor-shape kind, exact group id)`. A stable global
compaction can bucket work by kernel shape. Reduction back to games is Boolean
OR keyed by lane; integer segment sum is safe only for scalar Boolean flags
followed by `>0`, never for packed uint32 words.

## 5. Bidirectional mapping to exact HSM

| HSM requirement | B2/C3 representation | C5 update/scheduling obligation |
| --- | --- | --- |
| observer-relative boundaries and privacy | coordinate-keyed evidence factors; no cross-observer root reuse | lane/observer keys on every event and retained state |
| literal, grounded, remembered, derived distinctions | separate typed factors and version sources | dirty the precise typed consumers; Repair invalidates its suffix/closure |
| Stable Card continuity | stable variable ID across factors/transitions | retained versions follow Stable Card, not hand slot |
| exact deck copies and physical witness | one joint relation, equality/copy and cardinality factors | enqueue copy/support consumers after any domain/residual change |
| accepted history/chronology | history-indexed factor/template inputs | ordered phases; no asynchronous cross-boundary reorder |
| Source/provenance/retraction | explicit gates or fixed cut parameters in each narrow relation | exact reason identity and retraction-aware reverse dependencies |
| Mistaken Action | counterexample/universal root factors at the correct epoch | reproduce simultaneous pass/disable semantics and six-pass propagation |
| Decision and Guard | finite variables and exact activation factors | changes dirty every downstream factor/bucket |
| Semantic Cells and physical predicates | atoms stay in separators until all consumers join | predicate/formula version changes enqueue exact consumers |
| applications/connections/witnesses | correlated variables/factors preserving order and ownership | task priority/phase retains required operational order |
| convention families/focus/priority/reduction | factors compiled from the complete protected writers; hierarchy before query fold | watcher census includes every writer and reducer |
| required worlds and outputs | three Boolean-semiring queries over the same relation | state reaches exact quiescence before query roots are read |
| empty worlds | `sat=false`, both public Booleans false | no stale task/root may make an empty relation nonempty |
| capacity/status quirks | explicit validity/capacity factors and status | overflow takes a separately bounded exact schedule |
| deterministic behavior | fixed order, full keys, collision-checked equality | stable priority keys and deterministic commit |

The reverse mapping is equally important: every external graph variable is a
named HSM choice/identity/auxiliary; every factor is owned by a concrete HSM
writer/constraint; every separator names the correlations it preserves; every
queue edge names the exact producer/consumer dependency; and every reduction
maps to the selected Follow/Violation hierarchy. Unmapped state is an omitted
semantic obligation, not an optimization.

## 6. Correctness invariant or proof sketch

### B2/C3 conditional proof

1. **Factor fidelity.** Prove a bijection between valid complete factor
   assignments and protected verified observable interpretations at one exact
   observer/evidence/generation/Source coordinate. Prove all local factors are
   true exactly on those assignments.
2. **Elimination induction.** Before bucket `i`, the conjunction of retained
   factors equals existential projection of `Phi` over already eliminated
   variables. Combining factors and OR-eliminating `z_i` preserves it by
   Boolean distributivity.
3. **Channel separation.** Evaluate `Phi`, `Phi&!FinalFollow`, and
   `Phi&FinalViolation` as separate channel relations on the same assignment.
   Therefore `follows=sat&!bad` and `violates=violation`, including the empty
   relation case.
4. **Supported domains.** For every requested `(v,a)`, compute
   `OR_{z:z_v=a}Phi(z)` from the same relation. Never multiply independent
   marginals.
5. **Packed representation.** Establish a bijection from valid tuples to bit
   positions; mask unused tail bits after NOT; show AND and OR correspond to
   relation intersection and union.
6. **Invalidation.** A bucket value is reusable iff its complete input-version
   vector and coordinate match. A changed factor invalidates every descendant
   in the static bucket DAG.

Steps 1 and 4 are not yet established for full HSM; the unreviewed four-card
lemma is not a substitute. Thus this is a proof plan, not a completed proof.

### C5 conditional proof

At a proved phase boundary, a consumer task recomputes its exact output from
all current inputs. Complete reverse watchers ensure every changed input marks
the consumer. Deterministic commit and version comparison enqueue exactly
those next consumers whose input can change. Induction over rounds then equals
the source phase's synchronous recurrence, provided:

- the source phase really is synchronous/confluent at that boundary;
- the priority schedule preserves every observable order dependency;
- reason identity makes retraction exact;
- a finite `R_max` and queue occupancy bound are proved; and
- overflow's dense schedule is itself exact and below the latency gate.

Those premises are currently missing for the integrated HSM scheduler. GPU BFS
visited-set proofs do not transfer because HSM has nonmonotone retraction.

## 7. Executable-style pseudocode

```text
COMPILE_TEMPLATE(protected_plan_shape):
    factors = extract_every_exact_factor_and_scope(protected_plan_shape)
    assert bidirectional_writer_census_complete(factors)
    graphs = build_primal_incidence_and_line_graphs(factors)
    order = offline_legal_project_join_order(graphs)
    buckets = materialize_bucket_dependency_dag(order, factors)
    certificate = mixed_domain_entries_and_peak_live_bytes(buckets)
    reject_template_if_certificate_exceeds_declared_limits()
    return static_template(factors, buckets, certificate)

UPDATE_FACTORS(template, old, delta, coordinate):
    changed = exact_factor_recompiler(delta, coordinate)
    dirty = reverse_closure(template.bucket_dag, changed)
    return old.with_versions(changed).invalidate(dirty)

EVALUATE_B2(template, state):
    for bucket_kind in template.static_schedule:
        ids = active_dirty_buckets_of_kind(bucket_kind)
        values = boolean_join_then_existential_project(ids, state)
        state = deterministic_store(values)
    sat  = nonempty(state.root_sat)
    bad  = nonempty(state.root_bad_follow)
    viol = nonempty(state.root_violation)
    return sat & ~bad, viol, state

EVALUATE_HISTORICAL_B2(template, state):
    sat = nonempty(state.hist_sat)
    bad = nonempty(state.hist_bad_violation)
    per_rule = sat & ~nonempty_each(state.hist_per_rule_bad)
    return sat & ~bad, per_rule

STREAM_CONDITIONAL_GUARDS(base_words, guard_factors, license_masks):
    guarded = false
    for fixed chunk in scan(ceil(181 / Q_CHUNK)):
        q_words = base_words & all_exact_activated_factors(chunk)
        guarded |= reduce_any(q_words & license_masks[chunk])
    return guarded

PROPAGATE_C5(state, seeded_facts):
    frontier = exact_reverse_consumers(seeded_facts)
    for phase in STATIC_PHASES:
        rounds = 0
        while any(frontier) & (rounds < phase.R_max):
            tasks = stable_compact_and_bucket(frontier, phase.priority)
            proposals = evaluate_rules_from_complete_inputs(tasks, state)
            state, changed = deterministic_commit(proposals, state)
            frontier = exact_reverse_consumers(changed)
            rounds += 1
        if any(frontier):
            state = phase.proved_dense_exact_fallback(state)
    return state
```

Every loop above must become fixed-shape `lax.scan`/`lax.while_loop`; the
pseudocode's iteration syntax does not authorize a timed Python loop.

## 8. Worst-case and amortized time

Define `m` factors, domain `d_v`, bucket joint scope `B_i`, separator `S_i`,
watcher edges `E_w`, rules `N_r`, per-fact committed change count `U_f`, phase
round bound `R_max`, batch lanes `N_env`, guarded query count `M<=181`, and
packed word count `W=12,208` only under the conditional four-card reduction.

### B2/C3

```text
T_elim <= SUM_i PRODUCT_{v in B_i} d_v
S_tables <= SUM_i PRODUCT_{v in S_i} d_v entries
```

The conventional `O(m*k^(w+1))`/`O(m*k^w)` follows only for uniform `k`.
It is not an HSM hard bound because no universal `w` is known. At current
schema limits the naive domain ceiling remains `32^E`; one exact-copy factor
can create a 50-card scope if not decomposed.

For the conditional packed relation:

```text
T_guard_words = O((1+M)W) <= 2,221,856 word visits/game
```

before factor construction and shared/grouped work. This finite count is not a
latency result.

Incremental recomputation costs the sum over dirty descendant buckets. Its
amortized benefit can be excellent for small deltas, but a Repair or Source
change may dirty all buckets. Qualification rests on that full-dirty maximum.

### C5

With exact coalescing by consumer and a proved synchronous round boundary:

```text
frontier occupancy <= N_r per lane
T_phase = O(R_max * (N_r + E_w + kernel_work))
```

Alternatively, with distinct events:

```text
watcher expansions <= SUM_f U_f * outdegree(f)
```

Neither `U_f`, `E_w`, `N_r`, nor integrated `R_max` has yet been extracted,
so no numeric queue/time certificate is available. Average sparse updates and
amortized queue work cannot qualify the maximum-turn gate.

Current work at risk remains the common packet's
`J_D*Q_max*N_W*(W_card+C^4)` narrow-solve envelope and up to `B(B+1)`
historical solves, plus full preparation and two Source builds. B2 could remove
the search nesting only if the faithful relation is compact; C5 could remove
full scans only if its watcher/schedule proof holds.

## 9. Space and preprocessing complexity

For byte Boolean dense tables, a scope uses `PRODUCT d_v` bytes before
compiler temporaries. A packed relation uses
`4*ceil(PRODUCT d_v/32)` bytes. Peak must include every simultaneously live
operand and output, three terminal channels where they cannot share, and
retained dirty-cache copies.

Illustrative hard products:

| Scope | Entries | 3 byte-bool channels | 3 packed uint32 relations |
| --- | ---: | ---: | ---: |
| `25^4` | 390,625 | 1,171,875 B | 146,496 B |
| `25^5` | 9,765,625 | 29,296,875 B | 3,662,112 B |
| `25^6` | 244,140,625 | 732,421,875 B | 91,552,740 B |
| `32^5` | 33,554,432 | 100,663,296 B | 12,582,912 B |
| `32^6` | 1,073,741,824 | 3,221,225,472 B | 402,653,184 B |

For conditional query streaming, all 182 packed relations would occupy
8,887,424 bytes/game or 71,099,392 bytes at batch 8; an `[8,8,12208]` query
chunk occupies 3,125,248 bytes. Persistent factor masks, outputs, and compiler
temporaries are additional.

Offline preprocessing builds factor templates, graphs, orders, bucket DAGs,
watchers, phase priorities, and width/memory certificates. Optimal contraction
planning may itself be combinatorial, but it is permitted offline for a finite
topology family. Every runtime topology/shape must select a precompiled
template without recompilation.

C5 state adds watcher CSR/ELL arrays, two per-lane frontiers, membership bits,
reason identities, versions, proposals, and global compaction/sort buffers.
Counts cannot be finalized before the watcher/reason schema is extracted.

## 10. Dependence on history length and ambiguity

- The fixed five-player history cap is `H=72`; finite is not synonymous with
  cheap.
- B2 work depends on factor count and separator products. History can add
  Decision/Guard/Source/package incidences even if the physical frontier is
  small, so a width proof must cover `B=72`.
- Incremental retained buckets can make ordinary small updates proportional to
  a dirty suffix/DAG closure rather than all history, but Repair may invalidate
  a maximal suffix or the complete coordinate.
- The conditional branch-collapse result would remove history-growing clue
  Branch enumeration and leave at most four 25-valued axes plus at most 181
  guarded checks. It is explicitly unreviewed and cannot bound full HSM yet.
- C5 total work depends on actual change waves and watcher degree. A late-turn
  retraction storm is the primary adversarial case.
- Heterogeneous ambiguity affects both separator width and query-mask density;
  dense bitsets pay fixed word work while sparse arenas risk overflow.

## 11. JAX representation and bounded-control lowering

Use only fixed-shape arrays and precompiled template IDs:

```text
factor_values[template_factor_bytes]
bucket_values[max_bucket_slots, max_bucket_words]
bucket_valid[max_bucket_slots]
bucket_versions[max_bucket_slots, max_operands]
watch_ptr, watch_rule, rule_kind, rule_priority
frontier[N_env,N_r], next_frontier[N_env,N_r]
query_words[N_env,Q_chunk,12208]  # conditional subcase only
```

- `lax.while_loop` carries fixed values/reasons/frontiers/overflow and stops at
  quiescence under a proved bound.
- `lax.scan` streams a fixed 181 query slots/chunks or static bucket schedule.
- `vmap` provides exact lane isolation.
- `lax.sort` supplies stable lexicographic task grouping when its cost wins.
- `associative_scan` can implement exact compaction/segmented OR only with a
  proved associative reset operator.
- `segment_sum` may aggregate Boolean scalars (`sum>0`), but not packed words.
- Numeric `einsum`/`dot_general` is not assumed to implement Boolean OR/AND.
  Use exact bitwise/logical kernels or prove integer nonoverflow.
- No runtime Python optimizer, host callback, dynamic allocation, or shape-
  dependent recompilation is allowed.

The official JAX pages are latest documentation; implementation claims were
cross-checked against the repository-pinned JAX 0.4.33 upstream source at the
immutable commit in `w01-a3-043`.

## 12. Batch behavior, memory, and expected divergence

Baseline: `vmap` one fixed schedule per game. This is simplest and isolates
semantics, but whole-batch makespan includes the most ambiguous/dirty lane and
every lane pays padded work.

Candidate: flatten valid tasks across lanes, stable-sort or compact by
`(phase_priority, kernel_kind, lane, rule/query id)`, run shape-homogeneous
kernels, then segment results by lane. It reduces idle work only when compaction
overhead and global buffers are smaller than padded execution. One lane's state
is never read by another.

Required comparison widths are `1,2,4,8,...` through saturation, with a later
declared production-relevant width. Report whole-batch latency and throughput,
not divided pseudo-latency. Adversarial heterogeneity includes:

- one lane with every rule/query dirty and all other lanes empty;
- equal active counts but different contraction widths;
- 181 guarded queries with 181 distinct factor shapes;
- all lanes simultaneously at maximum history/ambiguity; and
- repeated identical states, to separate exact retained-state reuse from
  favorable SIMD homogeneity.

No batch performance has been measured. Batch 8 memory numbers above are
sizing examples, not a production width claim.

## 13. Incompatible assumptions and semantic gaps

1. Tree/junction-tree exactness does not apply to a cyclic factor graph without
   a legal decomposition.
2. Small factor arity or low degree does not prove low contraction width.
3. Bounded primal treewidth can miss high-arity/incidence effects.
4. Sparse contextual factors conflict with static allocation unless overflow
   is bounded.
5. Approximate mini-buckets and tensor truncation violate exactness.
6. Numeric tensor arithmetic does not automatically equal Boolean OR/AND and
   may round or overflow.
7. Heuristic contraction orders do not certify maximum work or memory.
8. Source papers omit HSM observer privacy, Source retraction, convention
   priority, and capacity quirks; these must be encoded, not assumed.
9. BFS visited/duplicate suppression assumes monotone/idempotent discoveries;
   HSM can retract correlated derivations.
10. Worklist confluence is unproved for all HSM phases; arbitrary task reorder
    may change protected operational semantics.
11. A dense overflow fallback is useful only if its complete maximum is below
    the latency gate.
12. The four-card/branch-collapse source reduction is unreviewed and may omit
    a Decision, formula correlation, support-domain obligation, or Guard case.
13. C5 only schedules work; it cannot make an explosively wide exact B2 query
    safe.
14. None of the external performance measurements transfers to the declared
    repository hardware or the complete selected-action boundary.

## 14. Concrete counterexamples and adversarial tests

1. **Deck clique:** one exact-copy factor spans every represented card.
2. **History hub:** one identity Decision appears in many ordered packages and
   output predicates, forcing a large separator.
3. **Lost classifier atom:** eliminate a predicate truth before every license
   consuming it; two worlds merge with different final outputs.
4. **Independent marginals:** two cards each support identity `x`, but one copy
   remains; multiplying marginals admits `(x,x)`.
5. **Observer collision:** reuse a bucket from another outer observer with the
   same public history but different private evidence.
6. **Repair staleness:** a Repair changes an upstream factor while scope and
   tensor shape remain identical.
7. **Empty relation:** no physical witness must return `(false,false)`.
8. **Tail-bit bug:** NOT on the `25^4` bitset without final mask `1` creates 31
   fake worlds.
9. **Fifth ambiguity:** force a schema/reachable case with five non-singleton
   identity axes; the 12,208-word universe must reject or route exactly.
10. **Unfused identity:** Decision and physical card domains match but choose
    different values unless an equality factor is retained.
11. **Residual copies:** outside-frontier singleton identities consume the last
    copy; frontier masks must change accordingly.
12. **Guard counterexample:** inject a currently unemitted guarded Follow,
    guarded negative license, false-gated constraint, or non-null license
    Decision; the conditional branch collapse must reject or use exact fallback.
13. **181 unique queries:** every guarded row has a distinct activated package
    and formula, preventing unsafe grouping.
14. **Packed segment corruption:** two query words have the same high bit;
    integer segment sum carries rather than computing OR.
15. **Count overflow:** encode existential contraction by fixed-width model
    count on a relation with more models than the dtype.
16. **Alternative support retraction:** fact has two correlated reasons;
    retract them in separate waves and verify bare visited/count schemes fail.
17. **Nonconfluent order:** two dirty rule proposals read/write one derived
    value; reorder them and compare with protected phase semantics.
18. **Queue saturation:** maximum fan-out Repair dirties every consumer; exact
    fallback must stay on device and under the full gate.
19. **Batch hotspot:** one lane has maximum dirty work and seven have none;
    report batch makespan rather than average.
20. **Same count, different width:** two lanes have equal active factor counts
    but `25^4` versus `25^6` maximum separators.
21. **Template shape change:** later turn activates a new topology; assert no
    data-dependent compilation occurs.
22. **No-positive-license/capacity:** preserve the current empty/no-license and
    capacity-stop behavior rather than inventing a Boolean identity result.

## 15. Proposed isolated prototypes and differential oracle

### Prototype A: factor-width probe

Proposed path:
`prototypes/hsm-realtime/candidates/b2-factor-width-probe/`.

It should contain:

- read-only captured plan/schema inputs and a complete factor-writer census;
- primal, incidence, and line-graph extractors;
- several offline elimination/project-join planners;
- a machine-readable per-bucket certificate with scopes, mixed products, live
  bytes, and dirty descendants;
- an adversarial plan generator covering `H=72`, all full table capacities,
  deck-copy and history-hub constructions; and
- fixed-seed tests showing every protected writer maps to a factor.

This prototype screens B2 before expensive execution. A favorable corpus width
cannot promote it without an adversarial or proved bound.

### Prototype B: exact Boolean executor

Proposed path:
`prototypes/hsm-realtime/candidates/b2-boolean-project-join/`.

- Implement exhaustive reduced instances and the general static project-join
  schedule in NumPy reference plus JAX packed/dense variants.
- Implement three independent terminal channels and supported-domain edges.
- Conditionally implement the 25⁴ bitset and fixed 181-query streamer, with
  final-word mask, exact copy masks, and rejection of unsupported shapes.
- Differentially compare bounded captured inputs with the protected current
  solver and exhaustively compare reduced CSPs.
- Time complete factor construction, dirty update, all queries, synchronization,
  compile/first/warmed calls, memory, and batches.

### Prototype C: static watcher scheduler

Proposed path:
`prototypes/hsm-realtime/candidates/c5-static-watcher-scheduler/`.

- Extract exact producer/consumer/reason identities from read-only source.
- Compare protected dense phase schedules with deterministic double-buffer
  frontiers on captured and synthetic retraction traces.
- Implement vmap-padded, global-compacted, and shape-bucketed variants.
- Inject missed watchers, alternative reasons, order sensitivity, overflow,
  Repair storms, and heterogeneous batch hotspots.
- Integrate Prototype B; a scheduler microbenchmark alone cannot qualify.

No prototype exists in this wave, so no idea may be called `VIABLE`.

## 16. Funnel verdict

| Formulation/component | Verdict | Evidence-based reason |
| --- | --- | --- |
| B2 certified elimination | `CONCEPTUAL` | Exact algebra is sound conditional on factor fidelity, but no real-plan universal width/memory certificate or prototype exists. |
| C3 tensor/Boolean implementation | `CONCEPTUAL` | Static packed and contraction kernels are plausible; numeric semiring, peak memory, compile size, and end-to-end latency are unresolved. |
| Conditional `25^4` bitset | `CONCEPTUAL` | It has a finite 48,832-byte relation and explicit 181-query envelope only if the unreviewed reduction survives semantic review. |
| C5 watcher scheduler | `CONCEPTUAL` | JAX primitives and frontier layouts exist, but watcher completeness, nonmonotone schedule equivalence, queue bounds, and fallback latency are unproved. |
| Mini-bucket/truncated tensor | `SCREENED OUT` | They remove dependencies or tensor information and can remove/add exact HSM worlds. |

Retain B2/C3 and C5 for the three isolated prototypes. Do not promote absent a
runnable differential implementation. Even if the conditional bitset is fast,
the complete selected-action gate still includes replay/state update, Source
maintenance, factor construction, cache invalidation, and synchronization.

## Direct-inspection evidence table

| ID | Direct artifact | Exact inspected anchor | Finding and consequence |
| --- | --- | --- | --- |
| 001 | [Bucket Elimination](https://arxiv.org/pdf/1302.3572v1) | §§2-3, Fig. 3, Thm. 3.2, pp. 214-216 | Exact bucket recurrence; retain only with HSM induced-width certificate. |
| 002 | [K-tree CSP](https://cdn.aaai.org/AAAI/1990/AAAI90-001.pdf) | §3, Algorithm W, Thms. 1-5, pp. 6-8 | Partial-k-tree tractability; actual mixed domain products remain decisive. |
| 003 | [Incidence-treewidth #SAT](https://arxiv.org/pdf/cs/0610174v2) | §§3-4, table DP, Thm. 1, pp. 5-9 | Exact nice-tree DP; incidence summaries must be enriched for HSM. |
| 004 | [Hypertree decompositions](https://arxiv.org/pdf/cs/9812022v1) | §§3-5, Thms. 4.6/5.4, pp. 591-613 | High-arity CSP may use hypergraph width; bounded HSM width is unproved. |
| 005 | [Causal independence](https://www.cs.ubc.ca/~poole/papers/ZhangPoole96/ZhangPoole96.html) | §§2-4, heterogeneous factorization | Auxiliaries can reduce scope only with a proved associative independence. |
| 006 | [Contextual VE algorithm](https://www.cs.ubc.ca/~poole/papers/poole03a/poole03a-html/poole03a_19.html) | Abstract CVE algorithm and termination | Exact Guard-context splitting is relevant; dynamic sparse allocation is not JAX-static. |
| 007 | [Submodular-width CSP](https://arxiv.org/pdf/0911.0801) | §§3-4, main tractability/hardness results | Primal width is insufficient for high-arity factors; use a width screen. |
| 008 | [libDAI](https://www.jmlr.org/papers/volume11/mooij10a/mooij10a.pdf) | §2.1, Table 1, pp. 2169-2172 | Separates exact junction-tree from approximate loopy methods; only exact applies. |
| 009 | [Generalized distributive law](https://www.cs.ubc.ca/~murphyk/Teaching/Papers/GDL.pdf) | §§II-III,V, pp. 327-339 | Boolean marginalize-a-product is exact on a junction tree; no loopy shortcut. |
| 010 | [Factor graphs/sum-product](https://www.isiweb.ee.ethz.ch/papers/arch/aloe-2001-1.pdf) | §§II-III,VI, pp. 499-511 | Factor-variable representation is precise; cycle-free exactness cannot be assumed. |
| 011 | [Tree clustering](https://cdn.aaai.org/AAAI/1988/AAAI88-027.pdf) | §§3-6, pp. 151-154 | Retained join trees support many queries/local updates when topology stays fixed. |
| 012 | [Mini-buckets](https://www.ijcai.org/Proceedings/97-2/Papers/073.pdf) | §§2-4, pp. 1297-1302 | Width capping is approximate; screened out. |
| 013 | [FAQ/InsideOut](https://arxiv.org/pdf/1504.04044v7) | §§2,5-7; Algorithm 1 pp. 19-20; Thm. 5.5 pp. 20-21; Def. 5.10 p. 24 | Exact semiring VE plus order legality; sparse executor still needs a fixed arena. |
| 014 | [DPMC](https://arxiv.org/pdf/2008.08748v1) | §§3-6, Algorithms 1-2, Thms. 1-2, pp. 4-16 | Offline project-join plan and exact executor are the strongest C3 architecture analogue. |
| 015 | [Markov-Shi](https://arxiv.org/pdf/quant-ph/0511069v7) | §4 Thms. 4.5-4.6; §5 | Contraction complexity tracks line-graph width; sparse-looking networks can still be hard. |
| 016 | [O'Gorman](https://drops.dagstuhl.de/storage/00lipics/lipics-vol135-tqc2019/LIPIcs.TQC.2019.10/LIPIcs.TQC.2019.10.pdf) | Defs. 1-5, Thms. 1-2, pp. 10:2-10:10 | Work, storage, and parallel height are distinct and all must be bounded. |
| 017 | [Pfeifer et al.](https://arxiv.org/pdf/1304.6112) | §§II-IV, Algorithms 1-3 | Exact path planning can be expensive; keep it offline and measure memory too. |
| 018 | [Schutski et al.](https://arxiv.org/pdf/2004.10892) | §§2-4, heuristic path/slicing | Useful heuristic/slicing patterns cannot certify maximum HSM work. |
| 019 | [Tensor WMC/decompositions](https://arxiv.org/pdf/1908.04381v2) | §§3-5, Algorithm 1, pp. 4-11 | Exact tensors plus decomposition; equality correlations must be explicit. |
| 020 | [Fast counting](https://arxiv.org/pdf/1805.00475v2) | §2.1, eqs. 1-8, pp. 3-6 | COPY tensors preserve repeated-variable correlation; numeric counts can overflow. |
| 021 | [Hyperoptimized contraction](https://arxiv.org/pdf/2002.01935) | §§II-IV | Randomized multiobjective planning is evidence of path sensitivity, not a hard bound. |
| 022 | [Graphical/tensor duality](https://seigal.github.io/robeva2019duality.pdf) | Thm. 2.1, Prop. 3.4, pp. 276-280 | Marginalization/contraction equivalence holds after faithful factors exist. |
| 023 | [TensorNetwork](https://arxiv.org/pdf/1905.01330) | §§2-4, network API | Dynamic host graph libraries inform layout, not the timed JAX implementation. |
| 024 | [opt_einsum](https://joss.theoj.org/papers/10.21105/joss.00753) | Statement of Need, Implementation | Reusable preplanned paths are possible; operation minimum is not memory/latency proof. |
| 025 | [GPU WMC](https://drops.dagstuhl.de/storage/00lipics/lipics-vol112-esa2018/LIPIcs.ESA.2018.28/LIPIcs.ESA.2018.28.pdf) | §§3-5, Algorithms 1-2 | Exact treewidth GPU DP exists; its empirical numbers do not transfer to HSM/JAX. |
| 026 | [Low-depth circuit simulation](https://arxiv.org/pdf/1712.05384) | §§III-V | Accelerator VE shows width can dominate shallow source topology. |
| 027 | [Intermediate circuit simulation](https://arxiv.org/pdf/1805.01450) | §§II-IV | Slicing trades peak memory for repeated exact work; charge every slice. |
| 028 | [49-qubit simulation](https://arxiv.org/pdf/1710.05867) | §§2-4 | Exact cuts trade memory for parallel subtasks; throughput is not per-turn latency. |
| 029 | [Contracting Arbitrary Tensor Networks: General Approximate Algorithm and Applications in Graphical Models and Quantum Circuit Simulations](https://arxiv.org/pdf/1912.03014v2) | Main-text contraction discussion and swap/contract/merge SVD passages, pp. 1-3 | Low-rank truncation is lossy; screened out. |
| 030 | [JAX einsum](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.einsum.html) | `optimize` and `_dot_general` parameters | Precompute paths; API does not establish Boolean semiring behavior. |
| 031 | [JAX dot_general](https://docs.jax.dev/en/latest/_autosummary/jax.lax.dot_general.html) | dimension-number contract/examples | Stageable numeric contraction; integer/Boolean exactness requires separate proof. |
| 032 | [Time-space tradeoff](https://ics.uci.edu/~dechter/publications/r44-top-param-time-space-tradeoff.pdf) | §§2-4, UAI pp. 220-227 | Conditioning lowers space by multiplying work; no free exact fallback. |
| 033 | [JAX while_loop](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html) | Notes/fixed carry shape | On-device queue control is stageable; semantic round bound remains external. |
| 034 | [JAX scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html) | Notes/fixed carry shape | Fixed 181-query streaming avoids Python unrolling but still pays padded work. |
| 035 | [JAX vmap](https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html) | mapped-axis contract | Exact lane-isolated baseline; worst lane determines padded makespan. |
| 036 | [JAX segment_sum](https://docs.jax.dev/en/latest/_autosummary/jax.ops.segment_sum.html) | static `num_segments` | Useful for scalar flags/counts, unsound as packed-word OR. |
| 037 | [JAX associative_scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.associative_scan.html) | associativity requirement | Can build segmented OR/compaction only with a proved associative operator. |
| 038 | [JAX sort](https://docs.jax.dev/en/latest/_autosummary/jax.lax.sort.html) | stable/`num_keys` semantics | Deterministic bucketing primitive; overhead must beat simple padding. |
| 039 | [JAX JIT guide](https://docs.jax.dev/en/latest/jit-compilation.html) | static arguments; cache headings | Runtime static-value/shape changes can recompile; templates must be fixed. |
| 040 | [Async dispatch](https://docs.jax.dev/en/latest/async_dispatch.html) | waiting for values heading | `block_until_ready` is mandatory for latency evidence. |
| 041 | [JAX benchmarking](https://docs.jax.dev/en/latest/benchmarking.html) | compile/async/transfer sections | Warmup, sync, and transfer controls must cover the complete path. |
| 042 | [JAX control flow](https://docs.jax.dev/en/latest/control-flow.html) | tracing example; primitive table | Runtime Python loops/branches cannot control the timed queue. |
| 043 | [Pinned JAX 0.4.33 source](https://github.com/jax-ml/jax/blob/80e1c94de63e7f89667cdf35f38d8fe298e97a50/jax/_src/lax/control_flow/loops.py) | immutable SHA; loops.py 114-301, 1149-1248, 2012-2124, 2179-2280; scatter/lax reductions | Confirms version-relevant shape/control primitives and packed logical building blocks. |
| 044 | [OpenXLA operation semantics](https://openxla.org/xla/operation_semantics) | While heading/shape contract | Loop tuple shape is invariant; XLA supplies no semantic runtime bound. |
| 045 | [Blelloch scan, 1993 chapter](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf) | Chapter pp. 35-60; §§1.2-1.3, Thm. 1.1, pp. 39-48 | Scan gives exact compaction/split; PRAM work/depth is not JAX timing. |
| 046 | [Scalable GPU traversal](https://research.nvidia.com/sites/default/files/pubs/2012-02_Scalable-GPU-Graph/ppo213s-merrill.pdf) | §§3.1-3.3,4, pp. 117-123 | Prefix frontiers transfer; monotone visited suppression does not. |
| 047 | [Gunrock](https://arxiv.org/pdf/1501.05387) | §§3-4, advance/filter/compute | Kernel bucketing/load balance patterns need HSM order and retraction proofs. |

## Query-family log and coverage assessment

| Query family used | Representative direct-search vocabulary | Accepted IDs | Coverage result |
| --- | --- | --- | --- |
| variable elimination | `bucket elimination induced width exact inference Dechter` | 001,011,032 | Core recurrence and time/space tradeoff covered. |
| structural CSP | `k-tree CSP treewidth algorithm`, `incidence treewidth #SAT` | 002-004,007 | Primal, incidence, hypergraph widths covered; HSM bound missing. |
| contextual factorization | `causal independence variable elimination`, `contextual VE confactor` | 005,006 | Exact conditional refactoring covered; static allocation gap remains. |
| semiring message passing | `generalized distributive law semiring junction tree`, `factor graph sum product exact` | 009,010,013 | Algebra and order legality covered; cycle-free premise explicit. |
| project-join/WMC | `project join tree weighted model counting tensor executor` | 014,019,020,025 | Exact Boolean/counting mappings and GPU example covered. |
| contraction width | `tensor contraction treewidth line graph`, `contraction storage parallel height` | 015,016,022 | Structural time/space/depth measures covered. |
| contraction planning | `optimal tensor contraction sequence`, `hyper optimized contraction`, `opt_einsum path` | 017,018,021,024 | Exact and heuristic planning covered; hard HSM path absent. |
| slicing/time-space | `tensor slicing distributed exact simulation`, `tree clustering conditioning tradeoff` | 027,028,032 | Exact memory/work tradeoff covered; no latency escape found. |
| lossy alternatives | `mini bucket bounded inference`, `approximate tensor contraction truncation` | 012,029 | Both screened out on exactness. |
| JAX static transforms | `site:docs.jax.dev while_loop scan vmap sort associative_scan segment_sum` | 030,031,033-043 | Official docs plus pinned 0.4.33 source covered. |
| XLA loop semantics | `site:openxla.org XLA while operation shape` | 044 | Static loop tuple requirement covered. |
| parallel frontiers | `prefix sums compaction split`, `GPU graph frontier prefix scan duplicate` | 045-047 | Scan/frontier/bucketing covered; nonmonotone gap explicit. |

Canonical duplicates were encountered as arXiv PDF/abstract pages, DOI pages,
author copies, institutional records, and publisher copies. They were collapsed
to one canonical locator per work. Search snippets, metadata-only pages, and an
inaccessible Shafer-Shenoy source were not counted. Further synonymous tensor
and treewidth queries were beginning to repeat the same planner/width results;
the unsaturated gaps are not source volume but HSM-specific structural facts:

- extracted full factor scopes and a maximum-capacity width certificate;
- an independently reviewed decision/branch reduction;
- an exact watcher/reason census and scheduling-equivalence proof;
- numeric queue/round/memory bounds; and
- runnable complete-path JAX measurements.

Wave-1 coverage verdict: B2/C3 and C5 are literature-covered but
`needs-directed-wave` for these repository-derived proof and prototype gaps.
