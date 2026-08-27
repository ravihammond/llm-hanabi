# W2-1 findings: exact observer state, compiled route machines, and residual transpositions

Date: 2026-08-26. Owner: W2-1. Machine-readable evidence:
[`w2-1-ledger.jsonl`](w2-1-ledger.jsonl). Source-specific deep analyses:
[`w2-1-deep.md`](w2-1-deep.md).

There is no prototype or measured latency evidence in this wave. The two local
seed lemmas named in the assignment are unapproved and are used only to build
counterexamples and conditional memory arithmetic.

Evidence labels apply as follows: direct-source paraphrases and packet values
are `SOURCE FACT`; stated mathematical consequences are `PROVED BOUND` only
under their displayed assumptions; HSM mappings and funnel judgments are
`INFERENCE`; proposed state, algorithms, and conditional proofs are
`HYPOTHESIS`; there are no `MEASURED` claims.

## 1. Formulations investigated

### A2 — observer-keyed incremental exact epistemic state

Maintain exact retained roots for `(generation, outer observer, evidence
boundary)` over immutable epistemic/factor nodes. Public physics may be shared,
but historical domains remain keyed by `(g,o,e,b,a,StableCard)`. Append creates
a new root while sharing full-equal old nodes; observer rotation selects a root;
Repair invalidates its exact suffix/dependency cone. The retained object must
include correlated convention routes, Sources/provenance, and exact deck-copy
factors, not independent per-card beliefs.

### A5 — compiled convention automata with persistent route configurations

Compile topology-constant rule skeletons into guarded transition tables.
Persistent nondeterministic configurations bind Stable Cards, identity lanes,
ordered prerequisites/candidates, Source/provenance, application status, and
obligations. A selected clue runs a pure noncommitting query transition.
Accepted append publishes the committed transition. Source disable and Repair
invalidate or suffix-replay exact route configurations. A separate exact
physical/query relation remains mandatory.

### C4 — collision-checked normalized residual transposition table

After exact propagation under a dynamic branch choice, serialize the complete
future-relevant residual in canonical structural order. Hash only selects
candidate slots; full payload equality authorizes reuse. Each summary contains
`sat`, `bad_follow`, `violation`, and required supported-domain information.
Generation, observer/evidence/root coordinate, Source/repair versions, route
state, exact copies, query channel, and every unresolved factor are keyed or
proved irrelevant. Overflow recomputes exactly.

### Audited envelope

The common packet fixes `P=5`, `K_live=4`, `K_h=5`, `I=25`, `C=50`, `H=72`,
`H+1=73`, `S_src=72`, 50 compact relationships, and `L_s=181`. Relevant full
capacities include `D=1,058`, `G=112`, `F=1,460`, `IR=77,098`, `Z=1,825`,
`L=19,862`, `Provenance=3,600`, `PS=3,360`, and `Phi=400`. They are current
storage ceilings, not proofs of a smaller A2 node, A5 route, or C4 residual cap.

## 2. Analogous competitive-programming and mathematical problems

1. dynamic epistemic logic product update and designated-world update;
2. shared cyclic/non-well-founded possibility graphs and union update;
3. intensional observer perspectives versus explicit possible-world sets;
4. iterated belief revision with history-sensitive correction state;
5. streaming/register/string transducers over data words;
6. quantified event automata and parametric trace slicing;
7. complex-event NFA instance pools and finite-prefix runtime monitors;
8. derivative/residual-language automata and symbolic transition guards;
9. dynamic-order DPLL/constraint search with component caching;
10. AND/OR context separators and dead-cache analysis;
11. incremental model counting after local/global formula modification;
12. collision-safe dictionaries, Zobrist fingerprints, and bounded tables;
13. cache invalidation after learned constraints or unsatisfiable siblings; and
14. exact bounded-memory state caching versus probabilistic bitstate hashing.

There is no close official contest problem that supplies the combined observer,
correction, causal-route, physical-cardinality, and three-channel contract.
Contest-like dictionary and automaton kernels therefore remain implementation
analogies, not semantic or latency evidence.

## 3. Opened direct sources and ledger fragment

The ledger has 45 directly opened, within-agent-deduplicated artifacts, exactly
15 primarily owned by each formulation. Nine are deep, three per formulation.

| Primary owner | Opened | Deep | Supporting | Screened out | Required | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A2 / F09 | 15 | 3 | 11 | 1 | 15 / 3 | pass |
| A5 / F10 | 15 | 3 | 11 | 1 | 15 / 3 | pass |
| C4 / F11 | 15 | 3 | 11 | 1 | 15 / 3 | pass |
| Total | 45 | 9 | 33 | 3 | 45 / 9 | pass |

Source types are 42 `original-paper` and three
`official-upstream-source` artifacts pinned to full commits. There are no
metadata-only, abstract-only, snippet-only, repository-homepage, or duplicate
rows. Every direct locator, anchor, finding, and consequence appears in the
inspection table after §16.

## 4. Proposed algorithms and data structures

### A2-EPI-DAG

Topology-constant templates:

```text
EventTemplate[event_kind]:
  precondition_writer_ids, postcondition_writer_ids
  observer_visibility_relation, affected_factor_kinds

NodeSchema[node_kind]:
  fixed child slots, payload layout, equality fields
```

Per game:

```text
PublicPrefix[H+1]                 exact public physics and accepted deltas
LiteralCheckpoint[P,H+1,C]       observer-safe checkpoint domains
RepairIndex[H+1,C]               typed Grounded evidence and versions
EpiNode[node_cap]:
  kind, child_ids[child_cap], payload, full_hash, valid, generation
Root[P,H+1]:
  maximal_source_node, final_source_node, physical_factor_node,
  route_factor_node, hierarchy_node, semantic_version
Dirty[P,H+1]                     exact suffix/dependency metadata
```

Nodes are immutable and hash-consed only after full structural equality. A
literal public prefix is not itself an epistemic root. Sharing across
observers is permitted only for nodes whose payload and descendants exclude
observer-relative data by proof. A Repair creates new versions; it never
mutates a node reachable from an old coordinate.

### A5-ROUTE-QEA

```text
RuleTransition[rule,state,event_kind,guard_lane]:
  next_state, register_updates, emission_kind, phase

RouteConfig[P,R_cap]:
  state, rule, outer_observer, source_id, relationship_id
  focus_card, focus_identity_lane, meaning_kind
  prereq_cards[K_h], prereq_identities[K_h], prereq_cursor
  candidate_cards[K_h], candidate_cursor, owners[K_h]
  connection_status, obligation_id
  provenance_formula_id, maximal_source_version, final_source_version
  valid, overflow

RouteSupportFormula[formula_cap]:
  operator, parents[4], source_guard, world_condition, version
```

Precompile focus/event decode and rule-control tables. Keep one row per
future-distinguishable correlated route. `QUERY` copies/masks route rows into a
fixed ephemeral arena; it never publishes an unaccepted clue transition.
Physical identities/copies and selected hierarchy are evaluated in an exact
factor/query engine, not replaced by automaton acceptance.

### C4-FULL-RESIDUAL-TT

```text
ResidualDescriptor[key_word_cap]:
  coordinate and generation/version words
  sorted active variable IDs and propagated domains
  exact residual copy counts and frame-valid Stable Cards
  sorted unresolved factor IDs plus canonical payload/version
  Source/provenance/Decision/Guard/application/route state
  formula/Semantic-Cell/predicate/hierarchy/query-channel state

TTEntry[N_cap]:
  valid, full_hash, key_length, key_words[key_word_cap]
  sat, bad_follow, violation
  support_summary[support_cap]
  dependency_versions[dep_cap], age
```

Normalization is independent of the branch trail and dynamic choice order only
if exact propagated closure is confluent. Otherwise phase/scheduler state is
part of the descriptor. Use fixed bounded probing. On hash match compare length
and every valid key word. On full-table/probe overflow, compute the residual
exactly without caching; never report “visited.” A global semantic generation
bump is a safe invalidator and a potentially severe performance baseline.

## 5. Bidirectional mapping to exact HSM

| HSM contract item | A2 node/root | A5 route machine | C4 residual key/summary |
| --- | --- | --- | --- |
| generation, outer observer, evidence boundary | root coordinate and node version | configuration coordinate | mandatory key prefix |
| historical boundary, actor, Stable Card | checkpoint/repair factor node | event/register binding | root/factor identity and version |
| public physics and ontic update | shared typed prefix/factor | event alphabet fields | normalized physical factors |
| literal/remembered/Grounded/derived distinction | distinct typed node kinds | distinct input/support fields | distinct factor types and versions |
| deterministic focus and side touches | focus factor with pre-clue geometry | compiled transition plus Stable-Card registers | residual route/focus payload |
| Play/Save coexistence | alternative correlated child nodes | separate live configurations | separate factors/variables |
| Prompt/Finesse order and owners | ordered route-factor payload | prerequisite/candidate arrays and cursors | full ordered route state |
| Sources/provenance/retraction | maximal/final roots and support DAG | Source/version/formula fields | active-source and dependency fields |
| Mistaken phases | exact epoch/final snapshot inputs | phase-specific disable projection | phase and source cut in key |
| Decision/Guard/Application | typed logical factor nodes | route guard/application outputs | propagated variables/factors |
| Semantic Cells/physical predicates | exact query-factor nodes | not solved by automaton | unresolved factors and support summary |
| exact deck copies/joint witness | joint physical factor DAG | separate exact engine | residual counts/card factors |
| convention priority/reduction | hierarchy factor/root | compiled emission plus exact reducer | hierarchy/query-channel state |
| selected output | three roots over same exact world relation | emissions feed exact relation | cached three-channel summary |
| capacity/overflow behavior | valid/overflow and exact fallback | explicit route overflow | explicit TT overflow/recompute |

Reverse mapping is mandatory. Every A2 node must name the HSM evidence or
semantic object it represents; every A5 state/register/emission must name its
writer, route, Source, and consumer; every C4 word and cached output must name a
future-relevant residual field. Unmapped external state is either redundant by
proof or an omitted HSM obligation.

## 6. Correctness invariants and proof sketches

### A2 conditional proof

1. **Coordinate fidelity.** At each `(g,o,e)`, every leaf physical/evidence
   factor uses only the common packet's historical domain rule.
2. **World correspondence.** Unfoldings of `Root[o,e]` are in bijection with
   fresh capacity-fitting protected interpretations at that coordinate.
3. **Append induction.** Exact event update retains precisely feasible
   `(old-world,event)` pairs and correctly updates observer alternatives,
   ontic facts, routes, and Sources.
4. **Sharing.** Two node IDs merge only if full type, payload, coordinate-
   relevant versions, and children are equal; immutable sharing preserves all
   unfoldings.
5. **Repair.** Every node whose denotation depends on the repaired fact is
   rebuilt or invalidated; all other reused nodes have a dependency proof.
6. **Query.** The three selected roots compute existential projections of the
   same exact relation, establishing the required two outputs.

Steps 1–3 have no complete HSM construction and step 5 has no bounded cone.

### A5 conditional proof

Induct on accepted prefixes. Initially, active configurations equal all
freshly compilable initial rule routes. Assuming equality at `e`, match the
complete accepted event against every exact live configuration; retain every
enabled successor with its binding/support, retain permitted waiting routes,
and delete exactly those invalidated by Source semantics. Prove the resulting
set equals fresh rule compilation at `e+1`. Stable Card—not slot—bindings make
movement invariant. A query transition operates on an ephemeral copy, so it
cannot affect the induction. Repair proof restarts from a checkpoint before
the earliest changed guard. No complete compiler or `R_cap` proof exists.

### C4 conditional proof

Define `Norm(R)` so that `Norm(R1)=Norm(R2)` iff every continuation branch,
propagation, support query, and terminal channel has identical semantics.
Induct on remaining search variables: terminals are equal by full residual
labels; at an internal node, equal residuals select semantically equivalent
dynamic branches, produce equal normalized children, and combine their exact
summaries identically. Hashes never enter the proof; full equality does.
Version/dependency equality proves cross-turn reuse. No full HSM normal form or
size/hit bound has been proved.

## 7. Pseudocode

### A2 update/query

```text
APPEND_EPI(state, delta, e):
  public2 = update_public_prefix(state.public, delta)
  for o in 0..4:
    checkpoint2[o] = update_observer_checkpoint(state, o, delta)
    event = instantiate_exact_event(o, e, delta)
    maximal2[o] = union_or_product_update(state.root[o,e].maximal, event)
    final2[o] = apply_exact_source_projection(maximal2[o], delta)
    root[o,e+1] = intern_full_equal(
        combine(checkpoint2[o], maximal2[o], final2[o], exact_physics(public2)))
  return state with immutable new roots

REPAIR_EPI(state, b, grounded):
  version = next_semantic_version()
  seed exact dependency/suffix dirtiness at b
  for t in static range 0..H-1 masked by b <= t < state.e:
    rebuild every dirty observer root at t+1 under version
  return rebuilt state

QUERY_EPI(state, o, e, action):
  phi = selected_relation(root[o,e], action)  # ephemeral for clue
  return (SAT(phi) and not SAT(phi and not Follow),
          SAT(phi and Violation))
```

### A5 route update/query

```text
ADVANCE_ROUTES(configs, delta):
  next = empty fixed route arena
  for each padded config c:
    for each padded transition t for (c.rule,c.state,delta.kind):
      if c.valid and exact_guard(c,delta,t):
        emit full successor(update_registers(c,delta,t)) into next
  deduplicate only by full future-behavior equality
  apply exact Source phase without merging alternate supports
  return next or explicit overflow

QUERY_ROUTES(configs, selected_action):
  scratch = ADVANCE_NONCOMMITTING(configs, counterfactual_delta(selected_action))
  factors = emit_exact_route_factors(scratch)
  return EXACT_PHYSICAL_AND_HIERARCHY_QUERY(factors, selected_action)

REPAIR_ROUTES(checkpoint, b, history):
  configs = checkpoint_before(b)
  masked static scan t=b..e-1: configs = ADVANCE_ROUTES(configs, history[t])
  return configs
```

### C4 exact memoized residual search

```text
SOLVE(residual):
  r = EXACT_PROPAGATE_TO_CANONICAL_PHASE(residual)
  if inconsistent(r): return (false,false,false,empty_support)
  if terminal(r): return EXACT_TERMINAL_SUMMARY(r)
  key = NORMALIZE_COMPLETE_RESIDUAL(r)
  for probe in fixed 0..probe_cap-1:
    slot = probe_slot(HASH(key), probe)
    if table[slot].valid and FULL_EQUAL(table[slot].key,key):
      return table[slot].summary
  v = DYNAMIC_EXACT_BRANCH_CHOICE(r)
  ans = exact_identity_combine(SOLVE(assign(r,v,a)) for every a in domain(v))
  insert if a bounded slot exists; otherwise return ans without caching
  return ans
```

## 8. Worst-case and amortized time

| Operation | Worst-case bound | Amortized/typical possibility | Hard-gate consequence |
| --- | --- | --- | --- |
| A2 append | explicit product `O(A_e+edges_e)`, with `A_e<=N_e*E_e`; repeated products may grow exponentially in updates | immutable sharing can make idle/repeated children cheap | no proved maximum nodes or work |
| A2 rotation | eager: selection `O(1)` after charging five updates; lazy: sum of missed updates | normal rotation suggests at most four ordinary deltas | Repair destroys the four-turn bound |
| A2 Repair at `b` | `O(sum_{t=b}^{e-1} update_work_t)` absent narrower cone | exact dependencies may spare unrelated nodes | full-history repair remains unbounded for target |
| A5 append | `O(P*R_live*T_match)` plus exact emissions/dedup | indexed event kinds skip irrelevant transition slots | no proved `R_peak`; branching can multiply configs |
| A5 Source disable | `O(R_live + dirty_support)` or suffix replay | support index may delete a small cone | alternate supports and changed geometry can be global |
| A5 Repair | `O((e-b)*P*R_peak*T_match)` | checkpoints shorten suffix only when valid | no universal checkpoint/cone bound |
| C4 node | `O(propagate + K_key*probe_cap + branches)` | true hits replace a subtree by lookup | every residual may be unique |
| C4 full search | `O(N_tree*(propagate+K_key*probe_cap))` no-sharing envelope | `N_unique << N_tree` on favorable decomposable instances | cache does not remove catastrophic fallback |
| C4 invalidation | global version `O(1)` plus future recomputation; precise closure `O(E_dep)` | unchanged fully keyed entries may survive | append stability is unproved |

Expected/amortized dictionary results from universal, perfect, or cuckoo hashing
are not worst-turn HSM bounds. A fixed `probe_cap` gives bounded lookup only;
it shifts table saturation to the exact recomputation path.

## 9. Space and preprocessing complexity

A2 offline event/node schemas are topology constant. Runtime space is
`O(public_prefix + P*checkpoints + N_epi*node_bytes + P*(H+1)*root_bytes +
dependency_edges)`. Explicit world products can make `N_epi` exponential in
updates. A fully materialized current-evidence domain tensor
`[P,H+1,P,C]` alone has 91,250 entries before route/world correlations; storing
every evidence-boundary history naively adds another boundary axis.

A5 offline space is `O(Q*event_kinds*T_slots)` for rule tables. Runtime is
`O(P*R_cap*(register_bytes+support_bytes) + provenance_arena + checkpoints +
physical_engine)`. Determinization can move an exponential configuration set
into `Q`; retaining nondeterminism can move it into `R_cap`. Neither hides it.

C4 runtime is
`O(N_cap*(key_word_cap + summary_cap + dependency_cap) + trail + propagation)`.
Full keys may dwarf Boolean summaries. A topology-only precomputed hash layout
does not precompute runtime residuals. Cache invalidation metadata is charged,
as is exact no-cache trail storage.

Conditional only on later approval of the four-variable lemma:

```text
25^4                         = 390,625 assignments
ceil(25^4 / 32)             = 12,208 uint32 words
one complete bitset         = 48,832 bytes
181 guarded bitsets         = 8,838,592 bytes/game
181 guarded + one base      = 8,887,424 bytes/game
that 182-bitset slab × 32   = 284,397,568 bytes
```

The last word has one valid bit; every complement needs a tail mask of `1`.
Streaming query chunks reduces peak storage, but the physical bitset is not a
complete C4 key and per-entry bitsets can still exhaust memory.

## 10. Dependence on history length and ambiguity

A2's ordinary delta is small, but an enlarged evidence boundary can change
which checkpoints are authoritative for historical visible cards. Worlds and
possibility nodes grow with epistemic/event ambiguity, not just `e`. Repairs
can reach boundary zero. Therefore neither append nor later-turn work has a
proved history-independent bound.

A5 route multiplicity grows with unresolved focus identities, ordered
prerequisites, candidate cards/owners, rule coexistence, and alternate Sources.
With `k` independent Stable-Card registers a naive binding universe has a
`C^k` factor; current row capacities are not a theorem eliminating it. A long
unresolved route keeps configurations live across history.

C4 work depends on the number of distinct propagated residuals. Ambiguity can
increase both tree nodes and key size. History affects factor/root versions and
can eliminate cross-turn hits. A repeated identical query may hit, while an
adversarial sequence changes one future-relevant version at every turn and
makes every entry distinct.

## 11. Static-shape JAX representation

All three hypotheses can be spelled with fixed arrays, masks, integer IDs, and
bounded `lax.while_loop`/`scan` control, but no external source proves the HSM
capacities or performance of that spelling.

- A2: fixed immutable node/edge arenas, padded child slots, roots and dirty
  bitsets. Runtime hash-cons probing is bounded and collision checked. Arena
  overflow invokes a separately bounded exact route or fails qualification.
- A5: dense rule transition tables and `[batch,P,R_cap]` configurations.
  Updates use masked gather/guard/scatter into deterministic output slots;
  duplicate removal needs full keys and bounded sorting/probing.
- C4: per-lane fixed open-address table, key-word arrays, bounded probes,
  reversible trail, and staged dynamic branch choice. No Python dictionary,
  recursive host object, rehash, or callback is permitted.

W1-3 owns official JAX/XLA documentation evidence, so this fragment does not
duplicate those rows or turn generic transform syntax into a systems claim.

## 12. Batch behavior, memory, and heterogeneous divergence

`vmap` over per-game A2/A5/C4 state gives deterministic ownership and avoids
cross-lane mutation, but whole-batch makespan follows the hardest lane inside a
padded loop. One lane with a boundary-zero Repair, maximum route pool, or
no-sharing residual search can force all lanes to the static work envelope.

A shared cross-game A2 node or C4 residual table could exploit identical games,
but exact keys must exclude no lane-local coordinate and concurrent insertion
must have deterministic functional semantics. Until proved, per-game tables
are the safer exact layout and multiply memory by batch width.

A5 can bucket route transitions by rule/event kind only through an exact static
device scheduler; it cannot drop inactive alternatives. C4 lookup divergence
depends on probe chains and subtree hits. Report whole-batch latency and memory,
not divided pseudo-per-game latency. No batch width is demonstrated here.

## 13. Incompatible assumptions and semantic gaps

### A2

- Product/union-update literature lacks HSM Sources, route order, hierarchy,
  selected-output quantifiers, exact deck copies, and capacity quirks.
- Compact possibility semantics has product-equivalent worst cases.
- Append-only or plan-oriented semantics does not define Grounded Repair.
- Per-card or per-observer marginals lose joint correlations.

### A5

- Linear streaming bounds assume one-pass finite/copyless machine state.
- Parametric/QEA monitor tables are finite per trace but data-dependent and can
  grow with bindings/nondeterminism.
- Standard monitors do not retract earlier events or preserve two Source views.
- Automaton acceptance does not solve exact physical feasibility or hierarchy.

### C4

- Fingerprint collision probabilities, however small, are not exact equality.
- Context or component keys are sufficient only under their separator proof.
- Expected hash performance and empirical cache hits do not bound a turn.
- Eviction/replacement is safe only if the fallback recomputes, not if it marks
  a residual visited.
- Ordinary append and Repair do not share a proved invalidation cone.

## 14. Counterexamples and adversarial tests

1. Two outer observers with equal public state but different checkpoint domains.
2. A later revealed identity queried at an earlier evidence boundary.
3. Slot shift after play/draw with an obligation bound to the Stable Card.
4. Two equal focus-domain masks with opposite ordered prerequisites.
5. Two routes identical except Source/provenance; disable only one Source.
6. A play advances only the identity lane that owns its candidate.
7. A clue query is evaluated then rejected; committed state must not advance.
8. Repair boundary zero invalidates every descendant route/root.
9. Exact-copy loss: two per-card-supported identities cannot coexist jointly.
10. Same physical residual, different Guard or hierarchy/query channel.
11. Forced hash collision between satisfiable and unsatisfiable residuals.
12. Table saturation with every residual unique and bounded-probe failure.
13. Cache entry learned under active Source reused after Source disable.
14. Nonconfluent propagation schedules producing same domains but different
    future work; either normalize phase state or prove confluence.
15. Conditional `25^4` tail complement without mask creates 31 fake worlds.
16. Conditional four-variable state with a fifth semantic/formula variable:
    identical physical bitsets but different selected outputs.
17. Heterogeneous batch: one repeated cache-hit lane and one no-sharing Repair
    lane at `e=72`.

The unapproved source-monotone lemma cannot discharge cases 2, 5, 8, 13, or
17 without an independently approved whole-residual dependency theorem. The
unapproved branch-collapse lemma cannot discharge cases 9, 10, 15, or 16.

## 15. Proposed prototypes and differential-oracle plans

No prototype was run in this source-only wave. Each plan starts below `VIABLE`.

### A2 reduced epistemic arena

Implement a bounded reduced DEL/HSM substrate twice: fresh product rebuild and
immutable shared possibility arena. Generate all small observer/event traces,
rotate observers, shift Stable Cards, and inject old Repairs. Compare complete
world relations and every historical domain coordinate, then compare the three
selected channels. Record node/edge growth, append and boundary-zero repair.
Only after that, add captured capacity-fitting protected HSM inputs and bounded
fresh-oracle comparisons.

### A5 route-machine compiler

Compile isolated focus, Prompt, Finesse, delayed-play, Save, and Source-disable
writers into padded QEA-like tables. Compare active route configurations,
ordered cursors, obligations, support formulas, and emitted factors against a
fresh reference compiler for exhaustive reduced traces. Mandatory cases are
all 1–8 above. Measure maximum live configurations before claiming `R_cap`.
Integrate an exact physical query only if route-state parity holds.

### C4 normalized residual cache

Build a reduced finite-domain exact solver with dynamic MRV order, exact
propagation, three channels, supported domains, full residual serialization,
and bounded open addressing. Differentially compare every result with
exhaustive enumeration. Inject hash collisions, reorder branches, modify and
repair factors, saturate the table, and generate no-sharing residual trees.
Then extract real selected-plan residuals and compare cached versus cache-off
results. Cache-off maximum must independently satisfy the deadline for C4 to
be part of a qualifying architecture.

## 16. Funnel verdicts

| Candidate | Verdict | Reason |
| --- | --- | --- |
| A2-EPI-DAG | `CONCEPTUAL` | Exact update/sharing semantics are plausible, but product-equivalent worst-case growth, full HSM world mapping, Repair cone, static capacity, and latency are unproved. |
| A5-ROUTE-QEA | `CONCEPTUAL` | Compiled transitions can remove repeated rule decoding, but the active correlated route bound and full physical/query integration are absent. |
| C4-FULL-RESIDUAL-TT | `CONCEPTUAL` | Full equality and versioning can make hits sound, but key completeness, hit rate, table capacity, invalidation, and no-cache worst case are unproved. |

The coherent architectural hypothesis is A2 retained roots plus A5 compiled
route updates plus C4 as an optional exact accelerator in a separate exact
query engine. It is not promoted: combining three conceptual components does
not remove their worst cases. In particular C4 cannot be the fallback safety
argument, and none addresses the severe no-history exact query on its own.

## Direct-inspection evidence table

| ID | Direct source and exact anchor | Paraphrased inspected finding | Claim or consequence |
| --- | --- | --- | --- |
| w02-a1-001 | [BMS PDF](https://ir.cwi.nl/pub/4497/04497D.pdf), §2.1–2.2, report pp.11–13, eq.2.2 | Update worlds and observer edges are products filtered by preconditions. | Exact observer update; world multiplication risk. |
| w02-a1-002 | [Bolander–Andersen PDF](https://www2.compute.dtu.dk/~tobo/bolaea_epis.pdf), Definitions 8–10, pp.15–16 | Designated worlds/events and universal applicability remain explicit. | Do not choose one explanation/event. |
| w02-a1-003 | [AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/9665/9524), §2 Specification, pp.3327–3328; §3 A Classical Encoding, pp.3328–3330, especially Definition 2 | Epistemic formulas can be compiled to perspective-like classical fluents in the stated fragment. | Intensional A2 representation, not full HSM proof. |
| w02-a1-004 | [IJCAI PDF](https://www.ijcai.org/Proceedings/16/Papers/150.pdf), §2 Definitions 1–3, pp.606–608 | Modal depth changes epistemic planning complexity under product update. | Small public delta does not imply small belief update. |
| w02-a1-005 | [DELPHIC PDF](https://arxiv.org/pdf/2307.15451v1), §3.3 Definition 19/Lemma 1/Theorem 1, pp.9–10 | Union update shares possibilities and is product-update equivalent, with equal-structure worst cases. | Best A2 sharing analogue; no worst-case escape. |
| w02-a1-006 | [Functional STRIPS PDF](https://arxiv.org/pdf/1903.11777v1), §§3–5, pp.4–12 | Observer perspectives can be computed intensionally for a restricted model. | Projection possible only with correlation proof. |
| w02-a1-007 | [epistemic compilation PDF](https://arxiv.org/pdf/1806.10561v2), §§3–5, pp.3–8 | Logical separability enables modular reasoning but compilation can cost succinctness. | Factor only proven separable HSM state. |
| w02-a1-008 | [term-modal PDF](https://arxiv.org/pdf/1906.06047v2), §§4–5, pp.13–23 | First-order schemas compact repeated action structure while grounding preserves objects. | Share topology templates, not grounded worlds for free. |
| w02-a1-009 | [epistemic actions PDF](https://arxiv.org/pdf/2203.06744v1), §§2.2–2.7 pp.7–12; §§5–6 pp.26–51; §7 pp.52–60 | Completeness, decidability, finite-model, and expressivity boundaries depend on the stated languages and operations. | Screen out unrestricted logic as bounded evaluator. |
| w02-a1-010 | [agent-update PDF](https://arxiv.org/pdf/2211.02452v4), §§3–4, pp.8–17 | Selectively perceived updates create different transformed observer models. | Observer roots need distinct evidence coordinates. |
| w02-a1-011 | [Aucher PDF](https://cdn.aaai.org/ocs/1397/1397-7403-1-PB.pdf), §§2–3, pp.1–6 | Update equivalence is characterized through model/action semantics and bisimulation. | Sharing requires an observational-equivalence proof. |
| w02-a1-012 | [Darwiche–Pearl PDF](https://ftp.cs.ucla.edu/pub/stat_ser/R202.pdf), §§2–4, pp.5–13 | Same current beliefs can have different future revision behavior without revision state. | Current domain mask is not a sufficient Repair state. |
| w02-a1-013 | [justified perspectives PDF](https://ojs.aaai.org/index.php/ICAPS/article/download/27193/26966/31262), §§3,6, pp.3–8 | Perspective facts retain justifications; some common-belief evaluation may not terminate. | Track evidence type; no hard update bound. |
| w02-a1-014 | [untruthful announcements PDF](https://ojs.aaai.org/index.php/ICAPS/article/download/27211/26984/31280), §§3–4, pp.3–7 | Perceived announcement type changes the observer's belief update. | Public physics alone is not an A2 key. |
| w02-a1-015 | [DELPHIC source](https://raw.githubusercontent.com/a-burigana/delphic_asp/6e082488721da7b2199db2dcf5f4f729d3413a6a/modules/delphic/union_update.lp), commit `6e082…`, union-update lines 3–51 | Time-indexed ASP rules build worlds, relations, valuations, and designated worlds. | Inspectable update implementation; host ASP is not JAX. |
| w02-a1-016 | [streaming transducers PDF](https://www.cis.upenn.edu/~alur/Popl11.pdf), §2.2, Props.1–2 pp.2–4; §5.4 pp.11–12 | Copyless fixed-machine updates are linear; extensions quickly lose decidability. | Only compile fixed A5 skeleton under strict limits. |
| w02-a1-017 | [parametric monitoring PDF](https://fsl.cs.illinois.edu/publications/rosu-chen-2012-lmcs.pdf), §8 Figure 3, pp.32–34 | Algorithm B keeps monitor state per compatible parameter binding. | Exact route pool analogue with unproved binding cap. |
| w02-a1-018 | [QEA PDF](https://www.cs.man.ac.uk/~regerg/papers/fm12.pdf), §§3–4 Definitions 2–7, pp.3–8 | Bindings, guards, assignments, nondeterministic runs, and quantifiers form route-like monitors. | Closest A5 formal model; append-only gap. |
| w02-a1-019 | [NFAb PDF](https://people.cs.umass.edu/~yanlei/publications/sase-sigmod08.pdf), §§3.1–3.2 PDF pp.3–5; §§4.1–4.2 pp.5–6; §§5.1–5.2 pp.7–9 | Buffered NFAs expose simultaneous nondeterministic runs and share their partial matches in a versioned buffer. | Route/support sharing idea; active configurations remain data dependent. |
| w02-a1-020 | [Cayuga PDF](https://www.cidrdb.org/cidr2007/papers/cidr07p47.pdf), §3 and §4.3, pp.4–8 | Instance lists and epochs index many automaton runs. | Layout idea; query equivalence is not HSM equivalence. |
| w02-a1-021 | [CEP PDF](https://drops.dagstuhl.de/opus/volltexte/2019/10307/pdf/LIPIcs-ICDT-2019-5.pdf), §§3–5, pp.5–14 | Selection semantics changes which complex-event matches survive. | HSM must retain all semantically feasible routes. |
| w02-a1-022 | [SRA PDF](https://arxiv.org/pdf/1811.06968v2), §§3–4, pp.5–13 | Symbolic guards and registers compact infinite/data alphabets under an effective theory. | Guard compactness can hide hard exact solving. |
| w02-a1-023 | [VPL PDF](https://www.cis.upenn.edu/~alur/Stoc04.pdf), §§2–3, pp.3–9 | Input-driven stack actions support determinization and closure. | Transfer only if HSM route nesting is proved visible. |
| w02-a1-024 | [runtime-verification PDF](https://christian.schallhart.net/publications/2011--tosem--runtime-verification-for-ltl-and-tltl.pdf), §§2–4, pp.6–31 | Finite-prefix monitors distinguish conclusive from extendable verdicts. | Formalize route status; not selected-world quantification. |
| w02-a1-025 | [Springer full article](https://link.springer.com/article/10.1007/s10009-021-00608-0), §§3–4 | Parametric slicing can be translated into rule systems with corresponding instances. | Alternative A5 compilation; host dynamic-state gap. |
| w02-a1-026 | [derivatives PDF](https://arxiv.org/pdf/1212.5003v1), §§3–5, pp.5–17 | Residual derivatives generate DFA/NFA/AFA when the support is finite. | Compile temporal residuals only after data-state proof. |
| w02-a1-027 | [alternating-register PDF](https://arxiv.org/pdf/1202.3957v2), §3 Definition 3.1/Theorem 3.5, pp.10–14; §5 from p.25 | Decidability relies on a one-register alternating data-word fragment; the data-tree model begins separately in §5. | Screen out as full HSM route machine. |
| w02-a1-028 | [symbolic-automata PDF](https://arxiv.org/pdf/2310.02393v1), §§2–4, pp.5–19 | Symbolic transition terms share concrete alphabet cases through theory guards. | Compress alphabet, but charge guard solver. |
| w02-a1-029 | [single-use-register PDF](https://arxiv.org/pdf/1907.10504v2), §§2,3,5, pp.5–39 | Robust equivalences rely on consuming a register after use. | HSM persistent cards/Sources violate premise. |
| w02-a1-030 | [MarQ source](https://raw.githubusercontent.com/selig/qea/b80f956ad90daa24c48ad923c95388c6453d81ab/qea/src/qea/monitoring/impl/monitors/general/Incr_QVarN_FVar_NonDet_QEAMonitor.java), commit `b80f9…`, lines 15–160 | Runtime maps bindings to copied nondeterministic state/binding arrays and extends compatible bindings. | Concrete route multiplicity; dynamic Java is not JAX. |
| w02-a1-031 | [Zobrist report](https://research.cs.wisc.edu/techreports/1970/TR88.pdf), Introduction pp.1–2; Description of the Method p.3 | XOR feature keys update incrementally but are fingerprints, and the source permits collision-caused error. | Use only before full equality. |
| w02-a1-032 | [context-cache PDF](https://ics.uci.edu/~dechter/publications/r218.pdf), Definitions 1–2/Props.1–2, pp.1–3 | Context is sufficient because it separates the descendant subproblem; some contexts can never hit. | Proof template plus no-sharing adversary. |
| w02-a1-033 | [decomposition PDF](https://arxiv.org/pdf/0712.2389v1), §§3–5, pp.4–15 | Propagation can reveal branch-specific independent components. | Dynamic-order C4 distinct from fixed BDD order. |
| w02-a1-034 | [backtracking PDF](https://arxiv.org/pdf/1401.3458v1), §§3–4, pp.399–420 | Dynamic backtracking plus component caching can exploit structure missed by fixed elimination on some families. | Possible speedup, no universal hit bound. |
| w02-a1-035 | [DynaMC PDF](https://cs.uwaterloo.ca/~vanbeek/Publications/aaai06.pdf), component cache pp.2–4; experiments pp.5–6 | Cached residual components can survive some modifications, but overhead/benefit varies and can be negative. | Append/repair reuse must be proved and benchmarked. |
| w02-a1-036 | [Cachet heuristics PDF](https://homes.cs.washington.edu/~beame/papers/cachet-heuristics.pdf), §2 pp.227–229; §§3–5 pp.229–235 | Fixed-cache lazy deletion and dynamic branch/component selection change reuse; cross-component implications need controlled handling. | Exactness rules survive, but cache hits and latency have no hard lower bound. |
| w02-a1-037 | [Cachet component-cache PDF](https://homes.cs.washington.edu/~beame/papers/cachet.pdf), Table 1 pp.21–22; Lemma 1/Theorem 1 pp.23–24; Tables 3–4/Theorem 2 pp.24–25; §4 p.25 | A learned clause can make a context-omitting component-cache value stale; the paper proves a specific sibling/descendant-removal repair. | HSM must key/version every semantic constraint and prove a broader invalidation rule. |
| w02-a1-038 | [Princeton report PDF](https://www.cs.princeton.edu/techreports/1991/310.pdf), §2/Figure 2/Lemmas 2.1–2.4 pp.6–9; Theorem 2.5 p.9; §4 Theorems 4.4–4.6 pp.16–17 | Dynamic dictionaries have randomized bounds once exact keys exist. | Lookup mechanics do not bound HSM residual count. |
| w02-a1-039 | [cuckoo hashing PDF](https://tidsskrift.dk/brics/article/download/21692/19128/49315), §3, report pp.5–10 | Two-location lookup is simple; insertion can cycle and rehash. | Need bounded deterministic overflow in JAX. |
| w02-a1-040 | [selective memoization PDF](https://www.cs.cmu.edu/~rwh/papers/memoization/jul02.pdf), §§2–3, pp.2–8 | Memo keys follow explicitly revealed dependencies. | Every future-relevant HSM dependency must enter key. |
| w02-a1-041 | [TDS PDF](https://liacs.leidenuniv.nl/~plaata1/papers/aaai99.pdf), §§1–3, pp.1–4 | A transposition table can route distributed duplicate work to owners. | Scheduling idea only; exact identity/ownership required. |
| w02-a1-042 | [universal hashing PDF](https://www.cs.princeton.edu/courses/archive/fall09/cos521/Handouts/universalclasses.pdf), Props.1–3, pp.144–147 | Universal families bound collision probability but do not eliminate it. | Probability cannot authorize HSM reuse. |
| w02-a1-043 | [Stockfish source](https://raw.githubusercontent.com/official-stockfish/Stockfish/03e27488f3d21d8ff4dbf3065603afa21dbd0ef3/src/tt.cpp), commit `03e274…`, tt.cpp lines 43–150 | Clustered table uses key16, generation aging, and replacement; positions update Zobrist keys incrementally. | Layout evidence and exactness counterexample. |
| w02-a1-044 | [bitstate PDF](https://spinroot.com/spin/Doc/fmsd98.pdf), §§1–2 pp.289–294; §4 pp.297–299; §6 pp.301–303; §7 p.304 | Hash collisions deliberately omit states and coverage is estimated. | Screened out: violates exact HSM. |
| w02-a1-045 | [state-cache PDF](https://patricegodefroid.github.io/public_psfiles/fmsd95.pdf), Algorithm 1 pp.229–233; §§4–6 pp.237–243 | Bounded cache eviction trades memory for revisitation/coverage depending on mode. | Overflow must recompute exactly and still meet gate. |

## Query-family log, deduplication, and coverage gaps

| Owner | Query families used | Counted directly opened result |
| --- | --- | ---: |
| A2 | `dynamic epistemic logic product update incremental`; `possibility semantics union update`; `epistemic planning observer perspectives`; `knowledge compilation epistemic`; `iterated belief revision correction`; `untruthful announcements`; cited implementation trail | 15 |
| A5 | `streaming/register transducer data words`; `parametric monitoring trace slicing`; `quantified event automata`; `complex event processing automaton instances`; `runtime verification finite prefix`; `symbolic/alternating/single-use register automata`; official QEA implementation trail | 15 |
| C4 | `dynamic-order component caching`; `incremental model counting cache invalidation`; `context-minimal AND OR cache`; `transposition table normalized state`; `dynamic perfect/cuckoo/universal hashing`; `bounded state cache`; production game transposition source | 15 |

Discovery used citation trails and search engines, but only direct paper bodies
or immutable source files count. Multiple representations were collapsed before
row creation: DELPHIC arXiv/author copies, the Bauer metadata/mirror and author
PDF, official versus mirror Cuckoo PDFs, and multiple files in each of the three
pinned repositories. One repository revision counts once. Raw ledger rows are
45; within-agent canonical dedup leaves 45, with 45 unique IDs and 45 unique
canonical locators. A canonical-string scan of all Wave-1 ledger fragments
and the live W2-3 fragment found zero overlaps. W2-2 separately confirmed that
it will not claim the two Cachet artifacts. No duplicate row is retained merely
for audit padding.

The main remaining evidence gaps are:

- no source proves a bounded exact HSM epistemic-node or active-route arena;
- no primary source supplies append-plus-old-Repair invalidation for this
  combined observer/causal/physical state;
- no C4 source proves a useful minimum hit rate or bounded no-cache HSM path;
- no source demonstrates pure static JAX execution for these exact structures;
  official JAX evidence is owned by W1-3 and must be integrated later; and
- no official contest statement/editorial was found that preserves enough of
  the three assigned formulations to count without padding.

Coverage is broad enough for the requested Wave-2 funnel but not saturated and
does not justify promotion. A directed next search should target correction-
capable finite-state monitors, immutable epistemic-update implementations with
formal size bounds, and exact persistent CSP caches whose invalidation theorem
includes deletions and changing root context.
