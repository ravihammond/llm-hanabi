# Independent reconciliation of the current selected-action HSM

## Review status and scope

This is the independent Phase-2 source-fidelity and complexity review of:

- `replay-history-dossier.md`;
- `exact-solver-dossier.md`; and
- `jax-topology-dossier.md`.

It describes the current implementation only. It neither proposes nor approves
a replacement algorithm. `AUDIT` means exactly
`docs/reference/hsm-runtime-complexity-audit.md`.

The review checked the dossiers against `AUDIT` and the protected owners named
below. No protected source, test, configuration, third-party file, or existing
reference was edited, and no test, profiler, Python, or JAX workload was run for
this review.

Evidence labels have one meaning throughout this file:

- **SOURCE FACT**: directly established by current protected source or the
  canonical audit's source-grounded account.
- **MEASURED**: copied from the supplied profiler record, with the boundary in
  `AUDIT` §3; not reproduced here.
- **PROVED BOUND**: a scalar-work or finite-invocation bound derived from the
  represented program and stated capacities. It is not elapsed time.
- **INFERENCE**: a limited conclusion from source facts, not a measurement.

### Overall verdict

**APPROVED WITH THREE PRECISION CORRECTIONS.** The three dossiers agree with the
current owners and `AUDIT` on the selected-operation boundary, call order,
capacities, invocation counts, observer privacy, retention, scalar-work bounds,
profiler lifecycle, and production transform topology. The corrections are:

1. Replay dossier §"Global replay and topology geometry" calls the five focus
   lanes "color-compatible." They are **clue-compatible Physical Card Identity
   lanes**: a color clue varies rank and a rank clue varies color. The source
   expands any clue-compatible domain to five singleton lanes
   (`rules/relationships/ownership.py:456-474`). This is terminology only; the
   capacity five and all formulas remain correct.
2. JAX dossier §4.4 says production has one `io_callback` per update step. The
   exact source statement is **one callback primitive in every `_update_step`
   for each mapped `pmap` replica**. Source alone does not establish the final
   physical host-callback count or scheduling. This does not change the claim
   that production has no profiler-style per-selected-action callback
   (`train.py:391-443,1104-1147`).
3. Both semantic dossiers correctly preserve the five-versus-six Source-graph
   discrepancy, but it can be partially adjudicated. Runtime has six node kinds
   and executes six propagation bodies. The offline oracle's prose saying
   "five ... node kinds" is stale. Its numeric five remains a conservative
   closure bound for the currently emitted DAG, whose longest displayed edge
   chain has only three edges. The oracle value is not a runtime iteration
   count and is not consumed by runtime. Runtime complexity must use six; the
   stale prose must remain recorded.

No section is rejected. The corrections above must be carried into the
semantic dossier and later research packets rather than silently editing the
author dossiers.

## Authoritative owner set reviewed

The decisive protected owners were:

- selected composition: `projections/selected.py`;
- observer boundary: `replay/projection.py`, `replay/preparation.py`, and
  `replay/state.py`;
- topology/table capacities: `replay/limits.py`, `solver/capacities.py`,
  `solver/plan_storage.py`, and `solver/limits.py`;
- chronological replay: `history/interpretation.py`,
  `history/source_graph.py`, `history/source_advancement.py`, and
  `history/source_view.py`;
- historical retraction: `history/fixed_point.py` and
  `history/source_types.py`;
- rule compilation: `rules/clues/action_plan.py`,
  `rules/clues/availability.py`, `rules/play_discard/early_game.py`, and
  `rules/play_discard/plan.py`;
- exact solver: `solver/solve.py`, `solver/decisions.py`, `solver/state.py`,
  `solver/semantic_cells.py`, `solver/knowledge.py`, `solver/cardinality.py`,
  `solver/matching.py`, `solver/cache.py`, `solver/activation.py`,
  `solver/fold.py`, and `solver/hierarchy.py`;
- profiler composition: `profiler/selected_rollout.py`,
  `profiler/rollout_callbacks.py`, `profiler/timing_collector.py`,
  `profiler/rollout_execution.py`, `profiler/progress.py`, and
  `profiler/supervision.py`;
- production composition: `wrapper.py`, `training.py`, `train.py`,
  `production_step.py`, `wrappers.py`, and
  `config/ippo_maxent_hsm_rcpo.yaml`;
- independent proof/oracle wording: `capacity_proof_oracle.py`,
  `test_capacity_proofs.py`, and `physical_csp_oracle.py` under the protected
  H-Group test tree.

`AUDIT` §§6-11 and §§12-15 reconcile the same owners. This review uses the
audit's symbols rather than inventing synonyms.

## Reconciled selected-operation contract

### Exact input and public output

**SOURCE FACT.** The narrow operation is:

```text
evaluate_selected_action(
    lane: HGroupLaneState,
    selected_action_id: scalar Canonical Action ID,
    num_players: static topology,
    mcvp_enabled: static Boolean = false,
) -> FollowViolation(follows: bool, violates: bool)
```

The request boundary and evidence boundary both equal the pre-transition
archive `transition_count`; the perspective is the current actor at that
boundary. The action is assumed authority-legal by this semantic seam. The
result contains exactly two stopped-gradient Boolean leaves
(`projections/selected.py:36-46,125-149`; `AUDIT` §6.1).

**SOURCE FACT.** For a selected fold with at least one retained world:

```text
follows  = universal final Follow
violates = existential final Violation
```

If no world is retained, both are false. Within one world, hierarchy reduction
makes any Violation suppress Follow. Across worlds, final Follow is AND and
final Violation is OR (`solver/fold.py:31-91`, `solver/solve.py:719-749`).

### Persistent state

**SOURCE FACT.** `HGroupLaneState` has exactly one field: the immutable
generation-scoped `HSMArchiveState`. Production separately retains raw Hanabi
authority state in `HGroupWrapperState` (`replay/__init__.py:44-52`;
`wrapper.py:19-24`).

The archive retains fixed-shape physical/public replay and evidence:

- generation, topology, transition count, and boundary validity;
- public boundary chronology, hands, zones, owners, slots, fireworks, tokens,
  discards, terminal/final-round state;
- Stable Card birth registry, omniscient identity and draw facts held behind
  the projection boundary;
- accepted action/outcome/touch/focus facts;
- Grounded Repairs;
- remembered observer domains, literal gotten checkpoints, and literal clue
  domains.

Static Python state also retains topology/MCVP configuration and an
`lru_cache(maxsize=4)` of immutable `RuntimeShape` metadata. That cache contains
capacities, not semantic answers (`solver/capacities.py:225-255`).

### Ephemeral state

**SOURCE FACT.** Every selected call rebuilds and discards:

- the request, Observer Replay Projection, and all 90 prepared actor rows;
- the complete 17-table plan and chronological Knowledge answers;
- installed clue Sources, reverse map, accepted meanings, and first graph;
- Mistaken proof snapshot and disabled-Source set;
- second graph, current view, current meaning, and finalized plan;
- compact selected licenses, relevance masks, Decision ordering/search state;
- Semantic Partition/traversal, witness stack, Cardinality and matcher state;
- fresh zero-row Knowledge/Cardinality caches and their answers;
- all exact work counters and internal capacity results; and
- the final Boolean value after the caller consumes it.

Values can be reused inside one call, but no prepared plan, graph, fixed point,
cache answer, or solver continuation crosses to the next turn (`AUDIT`
§11.2-§11.5).

### Advancement and reset

**SOURCE FACT.** Production classifies against the pre-transition lane, then
advances raw authority and appends the accepted transition. A nonterminal turn
returns the advanced archive. At terminal, production returns a freshly reset
authority/archive generation rather than the constructed terminal advanced
lane (`wrapper.py:89-148`). The profiler instead freezes completed lanes and
does not auto-reset them.

## Reconciled five-player vocabulary and capacities

### Global and topology geometry

| Symbol/coordinate | Five-player value | Exact meaning |
| --- | ---: | --- |
| `P`, `P_cap` | 5, 5 | live players and global player axis |
| live hand, `K_h` | 4, 5 | live hand size and padded HSM slot axis |
| `I`, `C` | 25, 50 | physical identities and Stable Card/copy-slot axes |
| `H`, `H+1` | 72, 73 | topology historical transitions/boundaries |
| `T`, `A_b` | 89, 90 | global archive transitions/boundaries |
| actions / No-op | 49 / 48 | canonical action count / No-op ID |
| clue identity lanes | 5 | singleton clue-compatible identity lanes |
| replay relationships | 50 | compact Source-view relationship capacity |
| `L_s` | 181 | compact selected Action License rows |
| selected direct predicate width | 4 | live five-player hand width |
| selected Knowledge/merge cache | 0 / 0 | no retained exact answer rows |
| `N_cls` | 9 | hierarchy classifier rows |

### Full 17-table row capacities

| Table | Rows | Table | Rows |
| --- | ---: | --- | ---: |
| Decisions `D` | 1,058 | Guards `G` | 112 |
| Knowledge Frames `F` | 1,460 | Identity Restrictions `IR_cap` | 77,098 |
| Cardinalities `Z_cap` | 1,825 | Focused Interpretations | 288 |
| Play Connections | 288 | Play Prerequisites | 1,152 |
| Witnesses | 576 | Obligations | 576 |
| Progress | 288 | Action Licenses `L` | 19,862 |
| Sources `S_src` | 72 | Provenance `V_cap` | 3,600 |
| Output Contributions | 2,785 | Physical Predicate Sets `PS_cap` | 3,360 |
| Predicate Formulas `Phi_cap` | 400 |  |  |

Every table has a fixed array and a scalar logical count/validity mask. The
important nested payloads include `[Z_cap,50]` Cardinality members, `[L,5]`
license references, `[V_cap,4]` Provenance parents, and
`[PS_cap,5,20]` predicate atoms (`solver/capacities.py:117-195`;
`solver/plan_storage.py:58-271`).

### Search variables

- `B`: prior accepted actions at the selected boundary.
- `p(B)`: executed Mistaken loop bodies, `0 <= p(B) <= B+1`.
- `E`: relevant Decisions in one narrow solve; not full `D`.
- `d[i]`: relevant Decision domain widths, each at most 32.
- `R`: distinct Stable Cards in the selected Semantic Partition.
- `q[ell,i]`: predicate-equivalent cells for referenced card `i` at Decision
  leaf `ell`, at most `I`.
- `U`, `U_cap`: logical and fixed selected Semantic Partition rows.
- `Z`: logical Cardinalities; in current literal compilation,
  `Z=(B+1)I`.

The symbols above have the same meanings in every formula below.

## Reconciled current pseudocode

```text
EVALUATE_SELECTED_ACTION(lane, action, topology, mcvp):
    B := lane.archive.transition_count
    observer := lane.archive.current_player[B]
    request := selected request(target=B, evidence=B, observer, topology, mcvp)

    boundary := PREPARE_OBSERVER_BOUNDARY(lane.archive, request)
      projection := evidence-bounded, observer-safe replay with suffix zeroed
      actors := vmap PREPARE_ACTOR_ROW over all A_b=90 rows

    chronological := COMPILE_CHRONOLOGICAL_KNOWLEDGE(boundary, request)
      plan := allocate all 17 tables and compile literal rows
      root_state := initialize all Decision/Guard state
      current := direct Knowledge solve of CURRENT_ACTOR frame at B
      for represented boundary 0..B:
          reuse current row at B; direct-solve historical CURRENT_ACTOR otherwise

    history := INTERPRET_ACCEPTED_ACTIONS(boundary, chronological, request)
      install clue Sources by scanning H slots; build global reverse map
      graph1 := COMPILE_SOURCE_GRAPH(disabled=empty)
      scan all H root slots:
          when root is valid, in range, and non-No-op:
              materialize Source view
              call masked clue compiler
              scan that root's Early Game prefix
              call masked play/discard compiler, including all sibling clues

    fixed := RESOLVE_MISTAKEN_ACTIONS(request, immutable history)
      disabled := empty; changed := any historical positive Violation license
      while pass < min(B+1,H+1) and changed and capacity:
          for each of H roots:
              scan all F Frames for root's ONTIC frame
              exact-solve the valid root if its frame exists
          prove roots only from capacity-fitting satisfiable universal Violations
          retract their Convention/Derived-Belief nodes
          propagate through the immutable Source graph for six runtime passes
          simultaneously grow only valid nonliteral canonical Sources
      capacity additionally requires terminal equality; publish T-wide proof rows

    graph2/current := PREPARE_CURRENT_ACTION(final disabled Sources)
      rebuild Source graph once; take one current view; scan current Early prefix
    finalized := COMPILE_CURRENT_ACTION_PLAN(current, selected action)
      call masked clue compiler once
      call masked play/discard compiler once, including all sibling clues

    frame := current observer-relative ONTIC frame
    result := NARROW_EXACT_SOLVE(finalized.plan, frame, B, action, disabled)
    return stop_gradient(result.follows, result.violates)
```

There are exactly two graph compiler calls: one before accepted historical
meanings and one after the fixed point. No fixed-point body rebuilds the graph
(`history/interpretation.py:338-350,439-483`; `history/fixed_point.py:336-469`).

### One narrow exact solve

```text
NARROW_EXACT_SOLVE(plan, frame, root, action, disabled):
    activate literal and prior non-disabled Sources
    scan full L; compact the root/action licenses to fixed L_s

    relevant := monotone Source/Provenance/Guard dependency closure
    construct keys and lexicographically sort all D rows
    search only E relevant Decisions, lower value first
    root_state := restore full Decision domains and all Guards
    partition := compile output-changing selected physical predicates

    if E == 0: visit root leaf once
    else iterate bounded Decision DFS:
        narrow one Decision; recompute all Guards and consistency
        final choices call the leaf reducer even if inconsistent
        non-final inconsistent choices prune; backtracks restore full state

    at each reached leaf:
        base := cached-wrapper Knowledge solve (zero rows, therefore a miss)
        collect the R distinct partition-referenced cards supported by base
        enumerate maximal per-card predicate-equivalent Semantic Cells
        for each complete cell combination:
            constrain the base domains to the selected cells
            constrained := cached-wrapper Knowledge solve (again a miss)
            verified := state consistent and constrained satisfiable
                        and one physical witness exists
            if verified: activate licenses, reduce hierarchy, fold world truth

    return count-gated universal Follow and existential Violation
```

### One Knowledge solve and witness

```text
SOLVE_KNOWLEDGE(plan, frame, symbolic state, assumptions):
    prepare observer-relative domains from restrictions, Sources, Guards,
      Provenance, relation packages, prerequisites, and assumptions
    propagate all active Cardinality rows until stable/inconsistent/bounded
    create card-to-50-copy-slot graph
    find one complete augmenting-path matching
    if it exists, use alternating reachability to retain every supported edge
    satisfiable &= symbolic consistency, nonempty domains, Cardinality consistency

HAS_PHYSICAL_WITNESS(supported solution):
    maintain fixed [C+1,C] domain stack
    select a minimum-width ambiguous valid card (MRV)
    for each identity:
        fix it; rerun Cardinality fixed point
        run complete matching feasibility without support reachability
        descend only if feasible
    accept first all-singleton assignment; otherwise backtrack to exhaustion
```

Semantic cells do not treat per-card supported masks as an independent
Cartesian physical model. Every complete cell combination is re-conjoined with
the full physical CSP and witness-checked (`solver/semantic_cells.py:424-660`).

## Exact source-level invocation ledger

Let `v <= B` be historical roots passing the accepted actor/action/No-op gate,
and let `h_t <= B` be roots exact-solved in Mistaken pass `t`.

| Operation | Count in one selected evaluation |
| --- | ---: |
| Observer projection | exactly 1 |
| prepared actor bodies | exactly 90 |
| literal plan construction | exactly 1 |
| direct chronological Knowledge solves | exactly `B+1` |
| clue-Source installation | exactly 1 |
| Source-graph compilation | exactly 2 |
| graph boundary projections | exactly `2(B+2)` |
| graph effective-geometry derivations | exactly `2(B+1)` |
| accepted root scan slots | exactly 72 |
| historical/current Source views | exactly `v` / exactly 1 |
| historical/current clue compilers | exactly `v` / exactly 1 |
| historical/current play-discard compilers | exactly `v` / exactly 1 |
| Early Game calls | exactly `v+1` |
| five-player sibling-clue loop bodies | exactly `40(v+1)` |
| Mistaken pass bodies | exactly runtime `p`, `0<=p<=B+1` |
| fixed-point root/frame tests | exactly `72*1460*p` vector entries |
| dependency propagation bodies | exactly `6p` full graph passes |
| historical narrow exact solves | `sum_t h_t <= Bp <= B(B+1)` |
| final current narrow exact solve | exactly 1 |

The fixed root scan and compiler counts are logical staged counts. They do not
assert distinct kernels, materialized buffers, or serial physical execution.

## Reconciled scalar-work bounds

All bounds below are scalar-work expressions under variable capacities. For a
fixed compiled topology the whole program is finitely bounded `O(1)`, but that
notation conceals the relevant finite products. None of these formulas predicts
JAX/XLA wall-clock time.

### Preparation, plan, chronology, and history

```text
W_actor = O(CI + CK_h + P_cap*K_h*I + P_cap*K_h + C + I)

W_obs = O(M_arch + A_b*P_cap*C + A_b*W_actor + CI)

W_plan = O(M_plan + FC + IR_cap + D + Z_cap*C)

W_chron(B) = W_plan
             + O(D+G+H*K_h+B*K_h)
             + (B+1)W_KS_direct(B)

W_sg(B) = O(M_sg0 + (H+1)C + (B+2)M_sgp + (B+1)M_geo
             + B*M_src + H*f_src*(k_src+e_src))

W_history(B) = O(H+S_src+T + W_sg(B)
                 + B(W_view+M_clue+M_pd)
                 + K_h*I*B(B-1)/2)
```

One current Early Game prefix converts the combined historical/current loose
prefix envelope to `K_h*I*B(B+1)/2`. Each play/discard compiler executes
exactly `10(P-1)=40` sibling iterations in five players; these are clue
semantic reductions, not sibling exact solves.

### Fixed point and complete turn

```text
W_retract = O(H*f_src*(k_src+e_src) + T + S_src)

W_fp(B) = O(L + S_src + 2H*N_cls + T*N_cls
            + p(B)(HF + B*X_hist(B) + H*N_cls + W_retract))

W_current_prepare_compile(B)
  = O(W_sg(B) + W_view + B*K_h*I + M_clue + M_pd)

W_turn(B) = W_obs + W_chron(B) + W_history(B) + W_fp(B)
            + W_current_prepare_compile(B) + X_current(B) + O(1)
```

The `B*X_hist` factor is a per-pass upper. The actual historical exact count is
`n_hist=sum h_t`; it can be zero and never exceeds `B*p(B)`.

### Knowledge, Cardinality, and matching

```text
W_domains = O(C + IR + V_cap + V*a_prov
              + 2PS_cap*a_clause*a_atom + Phi_cap + Phi
              + Pre_cap + Conn_cap*K_h + N_conn + N_pre + N_wit
              + Conn_cap^2 + Conn_cap*K_h*C
              + N_conn*Conn_cap*C^2*I)

W_card(B) = O(Z*C^2*I)
          = O((B+1)C^2*I^2) for current Z=(B+1)I

W_match = O(C^4 + C^3 + C^2*I)

W_KS_direct(B) = O(W_domains + W_card(B) + W_match)
W_KS_cached(B) = O(D+C + W_domains + W_card(B) + W_match)
```

One augmentation is `O(C^3)` because it executes `C` breadth layers over a
`C*C` edge matrix. Building a complete matching attempts up to `C`
augmentations, hence `O(C^4)`. Exact edge support then adds `O(C^3+C^2I)`.
Describing the complete matcher as merely `O(C^3)` is rejected.

With `N_W <= 1+sum(i=1..C,I^i)=O(I^C)`:

```text
W_witness(B) = O(C^2 + N_W(C+I+W_card(B)+C^4))
```

This is a deliberately pessimistic finite tree ceiling, not a realized event
count.

### Decision, Semantic Cell, and exact-solve nesting

```text
N_D = 1 + sum(i=1..E, product(j=1..i,d[j]))
J_D = product(i=1..E,d[i]) <= 32^E

Q[ell] = product(i=1..R,q[ell,i]) <= I^R

N_Q_event[ell] = 1                                      if R=0
                  1 + 2*sum(i=1..R-1,product(j=1..i,q[ell,j]))
                    + Q[ell]                            otherwise
```

For one Decision leaf:

```text
W_sem_leaf(B,ell) = O(W_KS_cached(B) + U_cap + C
  + N_Q_event[ell](I+U)
  + Q[ell](U + W_KS_cached(B) + W_witness(B) + W_fold))
```

One complete narrow solve is:

```text
X(B) = O(W_selected_plan + W_relevance + W_order + D+G+W_part+N_cls
         + N_D(D+G+32) + J_D*W_sem_max(B))
```

The deepest isolated verification envelope is:

```text
O(J_D * Q_max * N_W * (W_card(B)+C^4))
```

and fixed-point history can multiply that by the actual `n_hist`, with
`n_hist<=B(B+1)`. This is not a claim that runtime is exponential in turn
number or that any measured input approached the ceiling.

## Turn-zero adjudication

At `B=0`, source proves:

```text
p(0)=0
n_hist=0
v=0
historical Early Game prefix work=0
```

Turn 0 nevertheless executes:

1. the complete projection and all 90 prepared actor rows;
2. the full 17-table literal plan;
3. one current direct Knowledge solve;
4. fixed Source installation and the 72-root accepted scan;
5. two Source graphs, each with seed and target projections;
6. fixed Mistaken setup/publication but no loop body;
7. one current Source view and empty Early Game call;
8. both current compiler routes and exactly 40 sibling clue bodies;
9. one complete current narrow exact solve; and
10. the profiler's callback/scheduling effects when measured there.

**MEASURED.** The supplied HSM-on Turn-0 bracket was 10.923 seconds.
**INFERENCE.** Historical exact solves, accepted historical compiler bodies,
triangular Early Game history, and Mistaken passes cannot cause that duration.
Static source does not attribute the duration among the surviving stages.

## Observer privacy and exactness qualifications

### Privacy invariants

**SOURCE FACT.** The archive can retain omniscient identity/draw data, but
`ObserverReplayProjection` contains neither scalar hidden identity nor draw
order. It contains packed evidence domains only (`replay/projection.py:43-129`).

For each historical boundary/actor/card:

- a card visible to that historical actor receives the selected outer
  observer's evidence-bounded checkpoint domain;
- that actor's own hidden card receives the actor's literal clue domain;
- both are intersected with boundary-scoped Grounded Repairs;
- archive-wide omniscient per-player remembered identities are not consulted;
- checkpoints after evidence and transitions at/after evidence are zeroed; and
- historical Knowledge and Early Game consume actor-relative exact domains, not
  hidden scalar truth.

A redesign that keys only on public chronology but omits the
outer-observer/historical-actor domain coordinate merges semantically distinct
states. A cache containing omniscient hidden identity in semantic answers
violates this boundary.

### Capacity observability

**SOURCE FACT.** Exactness is qualified by the represented proof-derived
capacities. Current selected output does not surface or conjoin every internal
capacity status:

- `PreparedHistory.within_capacity` and finalized current compiler/view status
  are not read by selected classification;
- `resolve_mistaken_actions` initializes its own capacity state to true rather
  than conjoining history capacity, and its returned capacity bit is discarded;
- historical exact-solve capacity does gate fixed-point proofs and continuation;
- current `_prepare_action_plan` capacity is discarded;
- `SemanticPartition.within_capacity` is produced but not consulted by the
  selected enumerator; and
- zero-row caches are exact recomputation, not approximation.

Full cache keys are compared after hash shortlisting whenever rows exist, so no
unchecked hash collision is accepted (`solver/cache.py:219-508`).

### Five-versus-six dependency-pass discrepancy

**SOURCE FACT.** Runtime `SourceNodeKind` has six entries and `_dependency_rows`
emits six fixed edge families per Source lane. `_dependent_source_nodes` loops
to `len(SourceNodeKind)`, therefore it executes six propagation bodies per
Mistaken pass (`history/source_types.py:13-21`;
`history/source_graph.py:178-255`; `history/fixed_point.py:159-208`).

**SOURCE FACT / DISCREPANCY.** The offline proof oracle says "five ordered
semantic node kinds," returns `dependency_propagation_bound=5`, and its test
asserts five (`capacity_proof_oracle.py:322-340`;
`test_capacity_proofs.py:78-100`). The prose is false for the current enum.

**ADJUDICATION.** Runtime work accounting uses six. The current emitted edge
families have maximum directed chain length three, so five and six are both
more than enough to reach closure from any directly retracted node. The oracle
value is neither used by runtime nor equal to the runtime body's iteration
count. This is a stale naming/count-description issue, not evidence of an
under-propagated current graph. It remains a source/test discrepancy that later
work must cite rather than normalize away.

## JAX, profiler, and production reconciliation

### Profiler executable lifecycle

**SOURCE FACT.** One Selected Rollout Timing command performs:

```text
prepare initial fixed-width carry
lower one jitted rollout
compile it once
invoke the executable once
  -> all turns execute inside one compiled lax.while_loop
block_until_ready(final tree)
effects_barrier()
snapshot callback records
```

There is no source-level lowering or compilation once per turn
(`profiler/rollout_execution.py:38-102`;
`profiler/selected_rollout.py:286-373`). Turn 0 is the first timed iteration;
there is no prior warm-up invocation.

### Exact Timed Turn boundary

**SOURCE FACT.** A Timed Turn is one host-observed start/stop callback bracket
around the fixed-width selected-action batch. Action lookup and authority/
chronology prevalidation occur before it. Authority step, archive append, carry
adoption, final readiness/barrier, and reporting occur after it.

The start callback publishes its frame before sampling the start clock and
returns the Boolean permit controlling a `lax.cond`. The permitted branch runs
inactive-input substitution, one fixed-width `vmap(evaluate_selected_action)`,
and the ordered stop callback. The stop callback samples its clock immediately
on entry. With width greater than one, the resulting duration is whole-batch
makespan, not per-lane latency (`profiler/rollout_callbacks.py:18-94`;
`profiler/timing_collector.py:64-181`).

**MEASURED.** In the supplied CPU, five-player, width-one command:

- HSM-off completed 53 brackets with a 69.152 microsecond arithmetic mean;
- HSM-on completed only Turn 0 at 10.923 seconds; and
- Turn 1 emitted no paired completion before the whole command crossed its
  configured 300-second ceiling, so it has no authoritative duration.

The current CLI default is 120 seconds; 300 seconds was the supplied command's
configuration. HSM-off is an instrumentation-floor control and cannot simply
be subtracted from HSM-on.

### Production transform topology

**SOURCE FACT.** The checked canonical production configuration is two-player,
not five-player. At source level its HSM route is:

```text
Python loop over 76 outer calls
  pmap update_agents across jax.device_count() replicas
    nested jit update_agents
      scan 1,003 update steps
        scan 128 rollout turns
          production_step
            vmap 1,024 environment lanes per replica
              jitted ConventionRewardLogWrapper.step
                HGroupWrapper.step
                  evaluate_selected_action once per environment lane
        PPO epoch/minibatch scans, with no environment/HSM call
```

Configuration arithmetic gives `NUM_UPDATES=76,293`, 76 outer calls, and 1,003
inner updates, leaving 65 nominal updates undispatched by the nested integer
divisions. One pmapped outer call contains
`1,003*128*1,024=131,465,216` logical selected evaluations per replica. These
are logical mapped evaluations, not serial Python calls, kernels, or a latency
bound.

Production has no profiler per-action start/stop callback or callback-controlled
semantic `cond`. It has one `log_global_metrics` callback primitive in each
`_update_step` per mapped replica and readiness only after the complete pmapped
outer call. Follow/Violation and replay advancement are stopped-gradient. No
production selected-action latency, five-player batch scaling, peak memory, or
throughput is measured by current source.

### Logical memory, not physical allocation

**PROVED BOUND.** The current JAXMARL archive constructor carries 254,500
logical bytes per lane (about 248.535 KiB). At 1,024 lanes that is 260,608,000
logical archive bytes per mapped replica (about 248.535 MiB). Ten explicitly
byte-counted five-player plan-table groups sum to 7,831,101 logical bytes for
one action-local plan, and seven other plan relations plus other state remain.

These are constructor payloads, not peak device allocation or simultaneous
residency. XLA can fuse, eliminate, alias, or reuse buffers. No current source
or supplied result establishes buffer liveness, physical replication, transfer
volume, or memory-bound causality.

## Section-by-section dossier disposition

### `replay-history-dossier.md`

| Section | Verdict | Review note |
| --- | --- | --- |
| Scope/result capsule | APPROVE | Correct selected boundary, two graph calls, `B+1`, retention, and Turn 0. |
| Symbols/capacities | APPROVE WITH CORRECTION | Replace "color-compatible" with "clue-compatible" identity lanes. All numeric capacities agree. |
| Stage inputs/outputs | APPROVE | Lifetimes and capacity-flow qualifications agree with schemas. |
| Source call graph | APPROVE | Exact call order; logical `vmap` warning is necessary. |
| Observer preparation | APPROVE | Full 90-row privacy transform and `W_obs` agree. |
| Literal plan | APPROVE | Full 17 tables, `FC`, `IR_cap`, `D`, and `Z_cap*C` agree. |
| Chronological Knowledge | APPROVE | Exactly one current plus `B` historical direct solves. |
| Sources/first graph | APPROVE | `B+2` projection and `B+1` geometry counts are exact; overflow behavior is correctly preserved. |
| Historical compilers | APPROVE | Fixed 72 scan with at most `v<=B` live bodies; both routes execute per live body. |
| Early Game/siblings | APPROVE | Triangular loose bound and exactly 40 sibling bodies per compiler are correct. |
| Mistaken fixed point | APPROVE | Immutable graph/plan, monotone Sources, six runtime propagation bodies, and `B(B+1)` solve ceiling agree. |
| Current compilation | APPROVE | Second graph, one view/prefix, and both current compilers agree. |
| Fixed/logical and invocation ledgers | APPROVE | Counts preserve `H` versus `B` and `v` versus `B`. |
| Combined bound/Turn 0 | APPROVE | Scalar versus wall-time boundary is explicit. |
| Retention/privacy/capacity | APPROVE | Correct rebuild and observer-domain coordinates; ignored capacity bits preserved. |
| Discrepancy/conclusion | APPROVE WITH ADJUDICATION | Use six for runtime work; preserve stale oracle prose as described above. |

### `exact-solver-dossier.md`

| Section | Verdict | Review note |
| --- | --- | --- |
| Selected and narrow boundaries | APPROVE | Inputs, compact seam, Boolean/historical outputs agree. |
| Capacities/symbols | APPROVE | All 17 tables and search variables agree. |
| Solver/cache state | APPROVE | Fixed continuations and collision-safe request-local cache schemas agree. |
| Relevance/ordering/Decision DFS | APPROVE | Full seed/closure, full-`D` sort, final-inconsistent leaf nuance, and `E=0` path agree. |
| Knowledge/Cardinality | APPROVE | Full-row fixed point and pre-pass nonempty nuance agree. |
| Exact matching | APPROVE | Complete `O(C^4)` match plus support closure is correctly separated. |
| Semantic Partition/traversal | APPROVE | Selected licenses, formula leaves, cell grouping, constrained re-solve, and joint CSP are correct. |
| Witness/fold | APPROVE | MRV first-witness search and universal/existential fold agree. |
| Hidden ambiguity/caches | APPROVE | Three ambiguity levels and zero-row but nonzero key work agree. |
| Invocation/bounds | APPROVE | `N_D`, `Q`, `N_W`, `X(B)`, and history multipliers match `AUDIT`. |
| Fixed/logical/Turn 0 | APPROVE | Correctly separates current exact work from absent historical work. |
| Exactness/oracles | APPROVE | Capacity qualifications and independent reduced physical oracle are accurately bounded. |
| Discrepancy/capsule | APPROVE WITH ADJUDICATION | Runtime six/oracle-five issue is resolved only to the extent stated above. |

### `jax-topology-dossier.md`

| Section | Verdict | Review note |
| --- | --- | --- |
| Evidence vocabulary/boundaries | APPROVE | Narrow, Timed Turn, and research qualification boundaries remain distinct. |
| Profiler lifecycle | APPROVE | One lower/compile/invoke and callback/timeout semantics agree. |
| HSM-off | APPROVE | Correct instrumentation-floor interpretation. |
| Production state/config | APPROVE | Wrapper nesting and checked two-player coordinates agree. |
| Transform stack/counts | APPROVE | `76`, `1003`, `128`, `1024`, arithmetic, and logical-count caveats agree. |
| Callbacks/gradients | APPROVE WITH CORRECTION | Qualify global-metrics callback as per update step per mapped replica; physical count unmeasured. |
| Static/dynamic geometry | APPROVE | Changing `B` changes values/loop trips, not shapes; no source reason for per-turn recompilation. |
| Memory/retention | APPROVE | Byte arithmetic and logical-not-physical caveat agree. |
| Measurements/Turn 0 | APPROVE | Copied values and evidence absences match `AUDIT`. |
| JAX requirements/terminology | APPROVE | Makespan, throughput, quotient, first-call, and warm definitions are correctly separated. |
| Discrepancy audit | APPROVE | Precision guards correctly prevent profiler/production or scalar/wall-time conflation. |

## Research-boundary consequences

The current dossier is approved as a faithful input to later competitive
formulations only if every packet preserves these constraints:

1. observer/evidence/historical-actor coordinates and suffix masking;
2. literal, Grounded, and nonliteral Source distinctions;
3. accepted-action meanings, dependency retraction, and deterministic
   simultaneous Source disabling;
4. exact supported Knowledge domains, general Cardinalities, and deck-copy
   feasibility;
5. Decision/Guard and output-changing Semantic Cell semantics;
6. hierarchy's per-world and across-world quantifiers;
7. the fixed-capacity exactness qualification and current observable capacity
   caveats;
8. both the no-history current path and history/fixed-point multiplication;
9. a complete ready-result and retained-state update benchmark boundary;
10. static JAX shapes, no timed Python/host semantic control, honest batch
    makespan, and no turn-dependent recompilation.

The dossier supports no claim that one audited term dominates 10.923 seconds,
that Turn 1 lasted a particular amount, that runtime is exponential by turn,
that logical bytes are peak memory, or that profiler latency transfers
numerically to production. Any later candidate claiming removal of a current
cost must map its replacement state and work back to the corresponding owner
and formula above.
