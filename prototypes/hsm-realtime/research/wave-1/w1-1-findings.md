# Wave 1 W1-1 findings: exact dynamic causality, provenance, and view maintenance

## Outcome first

No `VIABLE` candidate was produced in this research-only wave because no
runnable prototype exists. The best coherent result is a `CONCEPTUAL`
architecture: collision-checked support/formula circuits plus exact,
observer-keyed incremental views, an explicit synchronous Mistaken Action
barrier, first-disable epochs, and counterexample queries over exact physical
relations. Dynamic graph topology, scalar derivation counts, ordinary
provenance semirings, and generic asynchronous dataflow are each insufficient
as complete HSM replacements.

`SOURCE FACT` in this document means established by an inspected artifact or
the reconciled repository packets. `INFERENCE` means this agent's mapping.
`HYPOTHESIS` means an unimplemented design. There are no `MEASURED` latency or
memory claims here.

## Corpus, deduplication, and search log

The machine-readable corpus is
[`w1-1-ledger.jsonl`](w1-1-ledger.jsonl); detailed analyses are in
[`w1-1-deep.md`](w1-1-deep.md).

### Counts after within-agent canonical deduplication

| Measure | Count |
|---|---:|
| directly opened, schema-recorded canonical artifacts | 45 |
| primarily assigned to A1 | 15 |
| primarily assigned to A3 | 15 |
| primarily assigned to A4 | 15 |
| deep artifacts, A1/A3/A4 | 4 / 4 / 4 |
| supporting artifacts | 28 |
| analytically screened out | 5 |
| original papers / authoritative algorithm texts | 43 / 2 |
| duplicate rows retained | 0 |

ArXiv abstract/PDF pairs, DOI pages, institutional records, and author copies
of the same paper were normalized to one canonical artifact. Examples include
F-IVM's Oxford/arXiv/publisher versions, the triangle-maintenance arXiv/ACM
versions, and the DRed PDF/DOI views. Search snippets, an inaccessible CiteSeer
PDF, a CAPTCHA-blocked PMC rendering, and metadata-only pages were not counted.
The search interface did not provide a stable raw-result export, so this agent
does not invent a pre-dedup raw hit count; 45 is the auditable accepted count.

### Query log

The following query families were issued, followed by direct opening of the
paper or authoritative full-text copy. Synonymous follow-ups were redirected
when results saturated.

| Formulation | Query strings/families | Redirect or result |
|---|---|---|
| A1 | `incremental cycle detection dynamic topological ordering paper pdf` | compatible search, two-way sparse topological-number search, randomized sparse algorithms |
| A1 | `fully dynamic transitive closure exact algorithm paper pdf` | matrix-polynomial and DAG tradeoff papers |
| A1 | `fully dynamic transitive closure in practice pdf` | supportive-vertex and exact practical studies |
| A1 | `fully dynamic single source reachability experimental study pdf` | cached-tree invalidation strategies |
| A1 | `dynamic graph algorithms survey Demetrescu Italiano pdf` | authoritative dynamic-graph taxonomy |
| A1 | `Ramalingam Reps complexity dynamic graph problems` | dynamic/change-sensitive lower-bound model |
| A1 | `Even Shiloach online edge deletion pdf` | classic queue-driven decremental cascade |
| A1 | `truth maintenance system locality de Kleer pdf` | local compilation and completeness limits |
| A1 | `ATMS consumer architecture problem solving pdf` | shifted from graph-only to formula-labelled dependencies |
| A3 | `assumption based truth maintenance system labels nogoods pdf` | canonical ATMS labels and environments |
| A3 | `ATMS general labeling algorithm propagate weave pdf` | incremental minimal-label algorithm |
| A3 | `massively parallel ATMS SIMD pdf` | explicit parallel set representation |
| A3 | `ATMS back to backtracking exponential all solutions pdf` | negative result for eager labels |
| A3 | `provenance semirings Green Karvounarakis Tannen pdf` | OR/AND provenance polynomials |
| A3 | `why provenance where provenance witness basis pdf` | explanation-granularity distinctions |
| A3 | `provenance aggregate queries semimodule pdf` | symbolic aggregates and comparison tokens |
| A3 | `limitations provenance difference pdf` | impossibility for ordinary difference provenance |
| A3 | `provenance games negation well founded pdf` | signed/why-not explanation structures |
| A3 | `fixed point logic provenance absorptive polynomial pdf` | finite antichain fixed-point provenance |
| A3 | `revisiting semiring provenance Datalog pdf` | inequivalent recursive provenance semantics |
| A4 | `incremental view maintenance DRed original paper pdf` | counting and Delete/Rederive |
| A4 | `Datalog materialisation backward forward algorithm pdf` | proof-guided deletion maintenance |
| A4 | `DRed counting optimized Datalog maintenance pdf` | hybrid recursive/nonrecursive maintenance |
| A4 | `modular materialisation Datalog custom algorithms pdf` | exact module interfaces |
| A4 | `differential dataflow CIDR paper pdf` | epoch/iteration delta traces |
| A4 | `Naiad timely dataflow SOSP pdf` | logical timestamps and progress frontiers |
| A4 | `DBToaster higher order delta processing pdf` | offline recursive delta compilation |
| A4 | `DBSP automatic incremental view maintenance rich query languages pdf` | compositional stream calculus |
| A4 | `F-IVM factorized incremental view maintenance Olteanu paper PDF` | view-tree/ring factorization |
| A4 | `IVM epsilon worst-case optimal incremental view maintenance paper PDF` | heavy/light exact update tradeoffs and lower bounds |

Coverage saturated for graph-only insertion ordering, generic ATMS labels, and
classical DRed variants: further results repeated the same incompatible
assumptions. Search was therefore redirected toward deletion provenance,
nonmonotone recursion, signed stream calculus, factorization, and exact
lower-bound papers.

## 1. Formulations investigated

### A1 — online causal dependency and retraction

Maintain a chronological HSM dependency system under accepted actions,
observer/evidence changes, Source disablement, and repair invalidation. Required
outputs include current root truth, monotone ever-disabled state, first-disabled
epoch, and final-cut Mistaken masks. All roots in one pass read the same old
disabled mask.

### A3 — provenance-preserving incremental knowledge

Maintain alternate exact explanations without losing world correlation,
physical feasibility, Source identity, or derivation structure. The
representation must distinguish joint prerequisites from alternatives and must
support exact retraction.

### A4 — incremental nonmonotone fixed-point/view maintenance

Incrementally maintain compiled convention tables, Source roots, universal
PassFit, and the bounded Mistaken Action recurrence under `+/-` changes while
preserving the audited operational schedule, observer boundary, capacity
behavior, and empty-world semantics.

## 2. Analogous competitive-programming and mathematical problems

These are analogues, not semantic reductions. Each misses at least one HSM
requirement.

| Analogue | Standard input/update/output | Useful technique | Lost HSM requirement |
|---|---|---|---|
| incremental cycle detection/topological order | insert directed edge; report cycle/order | bidirectional affected-region search from [Haeupler et al.](https://arxiv.org/abs/1105.2397) | deletions and semantic root changes |
| decremental single-source reachability | delete edge; report reachable vertices | level/work-queue cascade from [Even–Shiloach](https://doi.org/10.1145/322234.322235) | alternative proof formulas and added history |
| fully dynamic transitive closure | insert/delete edge; answer reachability | dynamic matrices from [Demetrescu–Italiano](https://arxiv.org/abs/cs/0104001) | world/CSP predicates and operational epochs |
| dynamic circuit evaluation | flip leaves; update output gates | reverse-consumer dirty propagation | bounded circuit size is not given |
| minimal-support enumeration | add justifications/nogoods; query contexts | ATMS antichains from [de Kleer](https://doi.org/10.1016/0004-3702(86)90080-9) | antichain can be exponential |
| annotated Datalog/provenance | update extensional facts; retain derivation polynomial | `+` alternatives and `*` conjunction from [Provenance Semirings](https://doi.org/10.1145/1265530.1265535) | ordinary formalism is positive/monotone |
| recursive materialized-view deletion | delete facts; update least fixed point | DRed/B/F from [Gupta et al.](https://doi.org/10.1145/170036.170066) | HSM synchronous disable-once recurrence |
| iterative differential computation | apply signed update at outer epoch | `(epoch, iteration)` traces from [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf) | dynamic runtime is not static JAX; schedule differs |
| cyclic join maintenance | single tuple update; maintain triangle answer | heavy/light IVM from [Kara et al.](https://doi.org/10.1145/3396375) | amortized bounds and much simpler query |
| exact Boolean relation emptiness | update factors; test existential/universal condition | bitsets/MDD plus counterexample emptiness | requires a proved HSM factor translation |

## 3. Direct source links and research coverage

The strongest retained sources by role are:

| Role | Direct artifacts | Finding |
|---|---|---|
| alternate explanations | [canonical ATMS](https://dekleer.org/Publications/An%20Assumption-Based%20TMS.pdf), [general labeling](https://dekleer.org/Publications/Corrected%20AAAI88.pdf) | preserve minimal alternative supports; output can explode |
| local/demand control | [locality](https://dekleer.org/Publications/Exploiting%20Locality%20in%20a%20TMS.pdf), [focusing](https://dekleer.org/Publications/AAAI88-035.pdf), [backtracking hybrid](https://dekleer.org/Publications/Back%20to%20Backtracking.pdf) | compile/focus exact work, but never confuse incomplete BCP with proof |
| formula provenance | [semiring provenance](https://www.cs.ucdavis.edu/~green/papers/pods07.pdf), [difference limits](https://arxiv.org/abs/1105.2255), [fixed-point provenance](https://arxiv.org/abs/1910.07910) | formula shape matters; negation/deletion need a separate semantics |
| exact recursive deletion | [DRed](https://www.cs.columbia.edu/~gravano/Qual/Papers/13%20-%20Maintaining%20Views%20Incrementally.pdf), [B/F](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2015/MNPH15b.pdf), [revisited comparison](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2019/MNPH19a.pdf) | dirty rederive/reprove can save work, worst case remains rematerialization |
| compiled deltas | [DBToaster](https://arxiv.org/abs/1207.0137), [F-IVM](https://arxiv.org/abs/1703.07484), [DBSP](https://www.vldb.org/pvldb/vol16/p1601-budiu.pdf) | offline operator/view compilation can share online work |
| iterative epochs | [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf), [Naiad](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/11/naiad_sosp2013.pdf) | distinguish input epochs from inner iterations; timing is semantic |
| complexity cautions | [dynamic graph complexity](https://www.microsoft.com/en-us/research/publication/computational-complexity-dynamic-graphs-problems/), [increment boundedness](https://sites.cs.ucsb.edu/~su/papers/others/icdt95.pdf), [IVM-epsilon](https://arxiv.org/abs/2004.03716) | locality and amortization do not imply a hard per-turn bound |

Corrected direct-source anchors for the Audit-A rows are:

| ID | Direct artifact and exact anchor | Scoped finding |
|---|---|---|
| `w01-a1-004` | [Bender et al.](https://arxiv.org/pdf/1112.0784), §2 Steps 1–5 pp.3–4; Theorem 4 p.5 | two-way sparse topological-number search, not soft-threshold search |
| `w01-a1-005` | [Bhattacharya–Kulkarni](https://arxiv.org/pdf/1810.03491), Theorem 1.1 p.2; §2 pp.4–14; Appendix A pp.16–30 | expected randomized insertion-only total-update result; no unanchored oblivious-sequence premise |
| `w01-a1-009` | [Demetrescu–Italiano](https://arxiv.org/pdf/cs/0104001), §4.1/Theorem 4 pp.9–21; §5 pp.25–26 | published title is *Mantaining Dynamic Matrices for Fully Dynamic Transitive Closure* |
| `w01-a1-017` | [de Kleer](https://dekleer.org/Publications/AIJ%20Version%20Light%20Copy.pdf), §§1.1,3,6,7,8.2, journal pp.166–190 onward | four label properties, disjunctions, propositional formulations, nonmonotonic justifications, and interpretation cost |
| `w01-a1-023` | [Morris–Nado](https://cdn.aaai.org/AAAI/1986/AAAI86-003.pdf), §2 pp.13–14; merge Theorems 1–3 pp.14–15 | action-world DAG and conditional merge safety |
| `w01-a1-032` | [Gupta–Mumick](https://homepages.inf.ed.ac.uk/wenfei/qsx/reading/gupta95maintenance.pdf), §§1,3.1,4.2,4.3, paper pp.1–11 | taxonomy, stored derivation counts, self-maintenance, and partial-reference maintenance |
| `w01-a1-039` | [McSherry et al.](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf), §§3.1–3.2 and 4.2–4.4, PDF pp.3–8 | epochs, iteration, traces, scheduling; article content is CC BY 3.0 |
| `w01-a1-045` | [Kara et al.](https://arxiv.org/pdf/2004.03716), §§3.3–6.3 pp.14–29; §§7–8 pp.31–36; §9 pp.41–42 | query-specific updates, amortized rebalancing, and conditional lower bounds |

Licence status was inspected per artifact and recorded in each ledger `notes`
field. No external code was copied. Author manuscripts with no explicit open
content licence were treated as copyrighted research sources, not reusable code.

## 4. Proposed exact algorithm and data structures

### `HYPOTHESIS`: Epoch-Factor IVM

The proposal is one architecture, not a buffet:

```text
static exact HSM rule templates
        -> collision-checked support/formula DAG
        -> observer/epoch-keyed materialized factor leaves
        -> reverse-consumer dirty propagation
        -> first-disable epoch scan with synchronous barriers
        -> final current-root and Mistaken queries
        -> exact selected Follow/Violation counterexample queries
```

#### Persistent state

- immutable opcode/operand arrays for convention templates and exact compiler
  modules;
- stable semantic keys for accepted roots, Sources, rules, Guards, physical
  predicates, and observer-relative cards;
- maximal chronological Source-transducer checkpoints where the reviewed
  prefix-stability qualifications hold;
- per-observer, per-evidence-epoch materialized grounded leaves and reverse
  consumer bitsets;
- support DAG nodes with structural equality checked after hashing;
- `root_formula[H]`, `current_root[H]`, `ever_disabled[H]`,
  `first_disabled_epoch[H]`, and final per-rule masks;
- repair/generation/configuration version dependencies;
- capacity/overflow state as observable data, never silent truncation.

#### Ephemeral selected-query state

- exact physical relation/factor state for at most the audited ambiguous
  frontier, plus exact deck-copy/cardinality constraints;
- all static epoch cuts for earlier Source masks;
- fixed dirty queues and duplicate-suppression bitsets;
- exact base/classifier counterexample relations and guarded deltas if the
  coordinator's unreviewed branch-collapse lemma survives review.

#### Formula operators

Positive conjunction and alternative derivation use `AND` and `OR` DAG nodes.
Negation, priority, universal aggregation, and disable-once state are distinct
typed operators with separately proved semantics. They are not encoded by
subtracting derivation counts.

## 5. Bidirectional mapping to HSM semantics

| HSM semantic object | Candidate representation | Required reverse check |
|---|---|---|
| literal Knowledge | immutable grounded leaf | reconstruct the same observer-visible fact |
| remembered/grounded Knowledge | observer/epoch leaf plus accepted prefix key | no future/private information enters the key |
| convention-derived Knowledge | typed rule/formula node | every path maps to a valid convention derivation |
| Source | stable Source node and root formula | same transition, literal status, dependency, and activity gate |
| alternate reasons | OR formula, not a count | each disjunct is an HSM explanation; none omitted |
| joint prerequisites | AND formula | all antecedents coexist in one feasible world |
| physical feasibility | exact relation/CSP factor | every represented assignment is physical and vice versa |
| Mistaken pass | barrier between old roots and newly disabled union | no within-pass feedback |
| ever-disabled Source | monotone state/first epoch | cannot be re-enabled by later current truth |
| final Mistaken mask | separate final-cut root query | not conflated with ever disabled |
| Follow | universal over exact feasible worlds | false on empty worlds and defeated by every counterexample |
| Violation | existential over exact feasible worlds | false on empty worlds and preserves hierarchy/reductions |
| convention priority | explicit deterministic reduction node | same tie order and suppressed candidates |
| Grounded Repair | versioned invalidation event | rebuild exactly the affected suffix, including boundary zero |

## 6. Correctness invariant and proof sketch

### Invariants

1. **Formula denotation.** For every compiled atom `a`, observer/evidence key
   `k`, and feasible physical world `w`, `eval(formula[a],w,k)` equals the
   current HSM atom truth.
2. **No stale leaf.** A materialized value is read only when all generation,
   observer, evidence, accepted-prefix, repair, configuration, and Source-cut
   versions match exactly.
3. **Delta reconstruction.** Integrating every emitted delta produces the same
   materialized relation as full exact recompilation at that key.
4. **Synchronous barrier.** Root values for pass `p` all use `D_p`; their union
   becomes visible only as `D_(p+1)`.
5. **Temporal separation.** `ever_disabled` is the union of historical disable
   events; final current root truth is recomputed at the final cut.
6. **Exact quantification.** Follow/Violation reduce over jointly feasible
   worlds, never independent supported domains.

### Conditional proof outline

- Structural induction on exact compiler rules proves formula denotation.
- Induction over a deterministic dirty worklist proves delta reconstruction,
  assuming every changed input enqueues every consumer.
- The reviewed causal-epoch recurrence can replace repeated global control at
  one fixed observer/evidence coordinate; induction in transition order proves
  its first-disable epochs when every root predicate is evaluated exactly.
- A final exact query at `D_star` recovers final Mistaken masks separately.
- Conditional on independent validation of the unreviewed decision-branch
  collapse, exact selected output reduces to base and unary guarded
  counterexample emptiness queries.

This is not a completed correctness proof: no complete convention-to-formula
compiler, capacity proof, or differential implementation exists.

## 7. Pseudocode

```text
PRECOMPUTE_STATIC(config):
    templates = compile_all_convention_rules_to_typed_exact_IR(config)
    circuit = hash_cons_with_structural_collision_check(templates)
    consumers = build_reverse_consumer_bitsets(circuit)
    return templates, circuit, consumers

UPDATE_ACCEPTED_TURN(state, action, observations, repairs):
    append archive and observer-safe transducer checkpoint
    if generation/config changed: invalidate all retained semantic state
    else if repair changed prefix r: invalidate suffix [r, end]
    update grounded observer facts and stable non-ONTIC views

    # The causal-epoch proof rejects old-root truth caching across ONTIC change.
    mark every historical ONTIC physical/root leaf dirty
    PROPAGATE_DIRTY_FORMULAS(state)

    if no positive historical Violation is possible:
        preserve audited zero-body outputs
    else if any audited root-fit check fails:
        execute required attempted evaluations and preserve global failure gate
    else:
        tau[:] = INF
        for root r in chronological order:                 # fixed lax.scan H
            cuts = construct_source_cuts(tau[0:r], 0..r)
            proof_by_cut = EXACT_ROOT_QUERY_BATCH(r, cuts)
            tau[r] = 1 + first_true(proof_by_cut) if retractable(r) else INF
        D_star = finite(tau)
        final_mistaken = EXACT_ALL_ROOT_QUERY_BATCH(D_star)
        rebuild final Source suffix from earliest changed disable epoch

    selected = COMPILE_SELECTED_EXACT_FACTORS(state, D_star)
    if independently_validated_branch_collapse_applies(selected):
        sat = EXISTS(W0)
        bad_follow = EXISTS(W0 AND NOT U_F)
        base_violation = EXISTS(W0 AND U_V)
        guarded_violation = OR_j EXISTS(W_j AND S_j)
        follows = sat AND NOT bad_follow AND NOT guarded_violation
        violates = base_violation OR guarded_violation
    else:
        follows, violates = EXACT_BOUNDED_FALLBACK(selected)
    return exact outputs and retained state

PROPAGATE_DIRTY_FORMULAS(state):
    queue = all dirty leaves, in stable ID order
    while queue not empty and steps < proved_queue_capacity:
        v = pop_min_stable_id(queue)
        new = eval_typed_node(v)
        if new != old[v]:
            old[v] = new
            enqueue every reverse consumer with duplicate suppression
    assert no overflow; overflow is a surfaced capacity result
```

## 8. Worst-case and amortized time

Let:

- `N,E` be materialized typed-circuit nodes and dependency edges;
- `N_d,E_d` be their dirty closure for one update;
- `B<=H=72` be history/root count;
- `e_r<=r+1<=73` be distinct epoch cuts for root `r`;
- `T_root(r,e)` be an exact, shared factor query for root `r` across `e` cuts;
- `T_selected(G)` be the selected base plus `G` guarded query cost;
- `W_step` be one Source-transducer suffix step.

Dirty propagation is bounded by `O(N_d+E_d)` and worst-case `O(N+E)`, assuming
fixed fan-in operators and duplicate suppression. The proposed full-turn
envelope is:

```text
O(N_d + E_d
  + sum_{r<B} T_root(r,e_r)
  + sum_{r<B} T_root(r,1)
  + (B-r_min_changed) * W_step
  + T_selected(G))
```

This removes no term by assertion: the exact physical/root terms remain
unknown. If each epoch cut invokes the current nested solver independently,
the design fails. The point is to compile and share factor work across cuts.

ATMS environment enumeration has a `2^n` output-size case. DRed/B/F worst-case
work approaches rematerialization. IVM-epsilon's update bound is amortized and
therefore cannot establish HSM's maximum-turn gate. No inspected source proves
the above envelope below one second.

## 9. Space and preprocessing complexity

Static templates/circuit/reverse edges require `O(N+E)` space and preprocessing
at least proportional to their construction. Exact canonicalization must store
full structural keys or verify collisions.

Small fixed metadata is attractive:

- `73` first-disable epoch values fit in a fixed `uint8` array with a distinct
  sentinel;
- a 72-Source mask fits in three `uint32` words;
- root/cut validity and dirty sets are fixed bitsets.

The unreviewed dense base-25 physical relation target has `25^4=390,625`
assignments and `12,208 uint32` words, or `48,832` bytes per bitset. Eagerly
materializing one such bitset for all `72*73=5,256` root/cut pairs would consume
`256,660,992` bytes (about 244.8 MiB) per game before formula, guard, or batch
state. Materializing 181 additional selected guarded bitsets would add
`8,838,592` bytes per game. This analytically rejects eager independent dense
materialization for training batches; shared circuits, MDDs, subset DP, or
streamed root/cut evaluation must be prototyped.

## 10. Dependence on history length and ambiguity

- The chronological root axis is hard-bounded by 72, not unbounded with turn
  number.
- Epoch cuts are hard-bounded by 73, but a naive root-by-cut solve is quadratic
  in history and still unacceptable if each solve contains nested search.
- Formula DAG evaluation is linear in the realized arena, but the arena can be
  exponential in independent alternative explanations.
- ONTIC evidence changes make every old root potentially dirty; this prevents
  claiming append-only root truth.
- Repairs can invalidate from boundary zero, so the worst case is a full suffix.
- Physical ambiguity remains bounded by audited capacities but exact deck-copy
  and joint-world feasibility cannot be replaced by per-card domains.
- Conditional branch collapse would remove a history-growing Boolean branch
  dimension, but that result is presently an unreviewed falsification target.

## 11. JAX representation

The proposed representation uses only static arrays on the timed path:

- `int32` opcode, operand, stable-key, version, and queue arrays;
- `uint32`/`uint64` masks for Sources, dirty nodes, domains, and relations;
- fixed-capacity relation rows with explicit validity masks;
- `lax.scan` over roots and turns, and bounded `lax.while_loop` for queues;
- deterministic stable-ID selection or a proved order-independent reduction;
- no Python loops, host callbacks, hash-table allocation, or data-dependent
  shape changes after compilation.

General ATMS, Naiad, Differential Dataflow, DBToaster, and DBSP runtimes do not
meet these constraints directly. Only their algebra/scheduling ideas transfer.
An overflow must be represented explicitly and included in semantic/capacity
testing; silent clipping is forbidden.

## 12. Batch behavior

`vmap` can add a leading game axis to all static state. Masked lanes continue
until the batch's maximum active root, queue step, factor iteration, or relation
bucket, so heterogeneous ambiguity creates real SIMD divergence. Potentially
safe bucketing keys are history length, physical-frontier size, and factor
density; buckets must not change semantics or hide transfer costs.

Shared immutable template arrays can be broadcast across games. Observer- and
game-specific materialized truth cannot be shared. Whole-batch makespan,
throughput, peak memory, and maximum lane latency must be measured; batch time
divided by width is not a measured per-turn latency.

## 13. Incompatible assumptions found

1. Insertion-only topological algorithms assume no deletion or root-value
   change.
2. Graph reachability assumes topology determines truth.
3. ATMS assumes explicit environment antichains are affordable.
4. Positive semiring provenance lacks general negation/difference semantics.
5. Scalar counts assume derivation multiplicity identifies surviving proof.
6. Least-fixed-point Datalog semantics does not encode HSM's disable-once,
   same-pass schedule or final-current/ever split.
7. Differential/Naiad runtimes assume dynamic asynchronous collections and
   progress mechanisms unavailable in a static JAX kernel.
8. Ring IVM assumes required aggregates have additive inverses and lawful
   distributivity.
9. Amortized update results permit individual outliers, disallowed by the hard
   latency gate.
10. Randomized one-sided-error transitive closure violates exactness.
11. Cached old-root truth assumes append stability rejected by changing ONTIC
    evidence.
12. Dense per-root/per-cut materialization assumes per-game memory that does not
    scale to meaningful simultaneous-game widths.

## 14. Counterexamples and negative results

| Counterexample | Incorrect candidate it falsifies |
|---|---|
| `P` true only in world 1 and `Q` only in world 2 | distributing universal quantification over OR |
| root has supports `a` and `b`; delete only `a` | Boolean touched-by-deletion retraction |
| root formula `(a AND b)` versus `(a OR b)` with same leaf count | scalar derivation count |
| `A<-B`, `B<-A`, deleted sole external support | naive recursive counts |
| root universally violating in pass 1, then not proved at the final cut | conflating ever-disabled with current truth |
| root B depends on Source A; A fails during same pass | asynchronous within-pass propagation |
| feasible-world set becomes empty | vacuous universal Follow/Violation rather than false/false |
| graph topology unchanged while observer evidence changes | graph-only dirty detection |
| repair changes an early grounded boundary | append-only cache without suffix invalidation |
| two formulas collide under an unchecked hash | lossy hash-consing |
| guarded negative or guarded Follow license appears in a schema-valid future plan | unguarded use of the branch-collapse fast path |
| one high-ambiguity lane in a large batch | reporting average throughput as maximum-turn latency |

Negative results were preserved: fastest randomized dynamic reachability,
incomplete BCP, eager ATMS environments, ordinary semiring difference, generic
scalar counting, and amortized heavy/light IVM were all rejected as complete
solutions.

## 15. Proposed prototype and differential-oracle plan

No prototype was created in this wave. Promotion requires these isolated,
separately reviewable stages:

1. **Epoch Boolean model.** Exhaustively compare the first-disable epoch scan
   with the audited synchronous loop for all reduced nonmonotone root functions,
   including early-true/final-false roots and empty retraction sets.
2. **Formula DAG kernel.** Build original collision-checked circuits with
   `AND/OR`, explicit temporal state, fixed dirty queues, arena overflow, and
   exhaustive truth-table comparison against expanded formulas.
3. **IVM invalidation model.** Apply append, reveal, clue, draw, observer switch,
   generation reset, and repairs at every boundary; compare every retained view
   with full isolated recomputation. Treat all old ONTIC roots dirty first.
4. **Branch-collapse falsifier.** Independently repeat the Guard/license writer
   census, inject schema-valid forbidden guards, and compare all branch
   assignments with base/unary guarded queries on reduced plans.
5. **Exact physical relation.** Compare dense bitset, MDD, subset DP, and current
   matching on exhaustive reduced instances and bounded targeted oracle cases,
   preserving exact copies/cardinality and empty worlds.
6. **Full selected-action prototype.** Integrate replay delta, plan/state update,
   epochs, final Source suffix, exact current classification, capacity behavior,
   and synchronization in the timed boundary.
7. **Adversarial JAX benchmark.** Compile once; measure warmups, p50/p95/p99/max,
   first-call, memory, every turn, max history, repairs from zero, high ambiguity,
   repeated/heterogeneous states, and batch widths through saturation.

Each stage needs a different author/reviewer. Passing a kernel microbenchmark
cannot promote the complete candidate.

## 16. Funnel verdicts

| Candidate/family | Verdict | Reason |
|---|---|---|
| dynamic topology/reachability as whole HSM | `SCREENED OUT` | topology does not determine exact root/world truth |
| randomized dynamic transitive closure | `SCREENED OUT` | error probability violates exactness |
| BCP as decision procedure | `SCREENED OUT` | sound but incomplete for arbitrary propositional consequence |
| scalar derivation counts | `SCREENED OUT` | loses formula shape, recursion bases, and temporal state |
| ordinary semiring subtraction | `SCREENED OUT` | difference/negation laws are insufficient |
| eager ATMS environment enumeration | `SCREENED OUT` | exponential label output with no HSM arena bound |
| dynamic graph/bitset dirty scheduler | `CONCEPTUAL` component | exact affected-region scheduling only |
| collision-checked support/provenance DAG | `CONCEPTUAL` | promising exact representation; unbounded arena and no prototype |
| DRed/B/F module scheduler | `CONCEPTUAL` | exact scheduling skeleton; root oracle can dominate |
| differential `(turn,pass)` state | `CONCEPTUAL` | useful temporal algebra; requires static JAX reimplementation |
| factorized/higher-order view compiler | `CONCEPTUAL` | can share factors; full HSM operator laws unproved |
| reviewed causal epochs | `CONCEPTUAL` | source/proof screened, but not differential or timed |
| unreviewed branch collapse | `CONCEPTUAL` falsification target | could remove branch search only if independent review and prototype pass |
| integrated Epoch-Factor IVM | `CONCEPTUAL` | coherent architecture, but no runnable full-path evidence |

There are zero `VIABLE`, `FINALIST`, or `QUALIFYING` candidates from W1-1. The
next wave should prioritize the exact epoch/formula/physical prototype above,
because further synonymous graph or generic Datalog searching will not address
the identified semantic and hard-envelope gaps.
