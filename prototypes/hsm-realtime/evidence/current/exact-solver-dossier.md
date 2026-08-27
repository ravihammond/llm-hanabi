# Current HSM exact-solver dossier

Status: bounded Phase-2 reconstruction only. This document describes the
current implementation. It proposes no replacement algorithm and reports no new
runtime measurement.

## Evidence notation and scope

- **SOURCE FACT** means directly established by the protected repository source
  or by the canonical runtime audit.
- **PROVED BOUND** means a scalar-work or invocation bound derived from that
  source under the stated variables.
- **INFERENCE** means a limited interpretation that is not directly measured.
- AUDIT means
  docs/reference/hsm-runtime-complexity-audit.md, read here at §§5–10 and
  §§13–15. Its scalar-work model treats fixed capacities as variables; this is
  not an XLA wall-clock model (AUDIT:638–660).
- All source paths below are repository-relative. Protected files were read
  only. No tests, profiler runs, or JAX programs were executed for this dossier.

## 1. Precise selected-operation and exact-solve boundaries

### 1.1 Public selected operation

**SOURCE FACT.** The operation is:

    evaluate_selected_action(
        lane: HGroupLaneState,
        selected_action_id,
        num_players,
        mcvp_enabled=False,
    ) -> FollowViolation(follows, violates)

The Replay Boundary is the archive transition count and the observer is the
current player at that boundary. Observer projection is built before the
selected semantic composition. The result is stopped-gradient and contains
exactly two Boolean leaves
(src/obl/obl_train/conventions/h_group/projections/selected.py:125–149;
AUDIT:775–795, 4448–4462).

**SOURCE FACT.** Cross-turn HSM state is only the archive. The prepared observer
projection, 17-table plan, Source graphs, Mistaken Action fixed point, solver
continuation, and Knowledge answers are not returned in HGroupLaneState
(AUDIT:3892–3996, 4339–4358, 4509–4519).

### 1.2 Complete selected composition

**SOURCE FACT.** Before the final exact solve, the current path:

1. prepares an observer-relative replay boundary;
2. compiles chronological Knowledge and the literal plan;
3. interprets accepted actions and constructs the first Source graph;
4. resolves the historical Mistaken Action fixed point;
5. rebuilds the Source graph under disabled Sources;
6. prepares and compiles the current selected action;
7. finds the target ONTIC Knowledge Frame;
8. calls classify_action_plan and returns only Follow/Violation.

The two Source-graph builds are outside, not inside, Mistaken Action pass bodies
(src/obl/obl_train/conventions/h_group/projections/selected.py:49–149;
AUDIT:770–1402, 3065–3070, 4347–4355).

### 1.3 Narrow exact-solver input and output

**SOURCE FACT.** After current or historical plan compilation, one narrow solve
receives:

- the complete ActionLocalPlan, with the Action License table subsequently
  replaced by a compact selected-action table;
- frame_id, normally an observer-relative ONTIC frame;
- root_boundary;
- selected_action_id;
- disabled_sources on the canonical Source axis;
- static selected compact-license capacity;
- static direct physical-predicate width;
- static Knowledge cache capacity.

Preparation activates literal Sources plus non-disabled Sources created before
root_boundary, scans the full original Action License table, selects the exact
root/action rows, and compacts them
(src/obl/obl_train/conventions/h_group/solver/solve.py:452–497).

**SOURCE FACT.** The current public exact output is only:

    follows = (retained_world_count > 0) AND universal_final_follow
    violates = (retained_world_count > 0) AND existential_final_violation

The final selected entry discards both exact work counts and the compact-plan
within-capacity bit
(src/obl/obl_train/conventions/h_group/solver/solve.py:719–749).

**SOURCE FACT.** The historical entry returns:

- satisfiable, defined as retained interpretation count greater than zero;
- retained interpretation count;
- universal per-classifier violation mask;
- universal final hierarchy violation;
- exact work counts;
- separately, compact-plan within-capacity.

(src/obl/obl_train/conventions/h_group/solver/solve.py:670–708).

## 2. Five-player capacities and symbols

### 2.1 Global and topology axes

**SOURCE FACT.**

| Coordinate | Five-player value | Meaning |
| --- | ---: | --- |
| P | 5 | live players |
| live hand size | 4 | five-player hand width |
| P_cap | 5 | global player capacity |
| K_h | 5 | global HSM hand-slot width |
| I | 25 | standard identities |
| C | 50 | Stable Cards and exact copy slots |
| H | 72 | topology historical transitions |
| topology boundaries | 73 | H + 1 |
| T | 89 | global archive transitions |
| A_b | 90 | global archive boundaries |
| canonical actions | 49 | includes No-op |
| L_s | 181 | compact selected Action Licenses |
| selected direct-predicate width | 4 | live hand width |
| NUM_CLASSIFIERS | 9 | hierarchy classifier rows |
| Decision value width | 32 | uint32 domain bits |
| predicate clauses | 5 | MAX_PLAYERS |
| predicate atoms per clause | 20 | (MAX_PLAYERS - 1) times K_h |

Sources:
src/obl/obl_train/conventions/h_group/replay/limits.py:5–12;
src/obl/obl_train/conventions/h_group/solver/capacities.py:199–255;
src/obl/obl_train/conventions/h_group/solver/limits.py:5–9;
AUDIT:662–723, 3594–3649, 3711–3728.

### 2.2 All 17 plan tables

**SOURCE FACT.** Every table has an int32 logical count and a fixed-capacity
valid array. Five-player row capacities are:

| Relation | Rows | Solver role |
| --- | ---: | --- |
| Decisions | 1,058 | finite symbolic choices, uint32 domains |
| Guards | 112 | tri-valued Decision/Source gates |
| Knowledge Frames | 1,460 | boundary, observer, frame-kind coordinates |
| Identity Restrictions | 77,098 | signed/guarded frame-card identity domains |
| Cardinalities | 1,825 | min/max counts over up to 50 member cards |
| Focused Interpretations | 288 | clue focus interpretation records |
| Play Connections | 288 | relationship packages and identity/progress choices |
| Play Prerequisites | 1,152 | ordered connection prerequisites |
| Witnesses | 576 | candidate owner/identity/provenance records |
| Obligations | 576 | response obligations |
| Progress | 288 | relationship progress state |
| Action Licenses | 19,862 | Follow/Violation licenses before compaction |
| Sources | 72 | literal and convention-derived truth ownership |
| Provenance | 3,600 | guarded dependency records, four parents maximum |
| Output Contributions | 2,785 | profiler evidence, not selected partition seeds |
| Physical Predicate Sets | 3,360 | DNF-like physical atoms, 5 by 20 payload |
| Predicate Formulas | 400 | formula gates; current audited writer count is zero |

Sources:
src/obl/obl_train/conventions/h_group/solver/plan.py:27–67;
src/obl/obl_train/conventions/h_group/solver/capacities.py:15–34, 117–196;
src/obl/obl_train/conventions/h_group/solver/plan_storage.py:42–286;
AUDIT:3651–3759.

**SOURCE FACT.** Important nested payloads include Cardinality members
[Z_cap, 50], Action License Source/card/predicate references [L, 5],
Provenance parents [V_cap, 4], and Physical Predicate Set atoms
[PS_cap, 5, 20]. Row counts alone therefore understate fixed scalar work
(AUDIT:3693–3750).

### 2.3 Search and logical-prefix symbols

**SOURCE FACT.**

- B: prior accepted actions at the selected boundary.
- p(B): actual Mistaken Action loop-body passes, from zero through B + 1.
- E: relevant Decisions in one exact solve; E is not D.
- d[i]: runtime width of relevant Decision i, at most 32.
- R: distinct Stable Cards referenced by the selected Semantic Partition.
- q[ell,i]: predicate-equivalent cells for card i at Decision leaf ell, at most I.
- U: logical selected Semantic Partition rows; U_cap is its fixed width.
- Z: logical Cardinality rows. Current literal compilation has Z = (B + 1)I.
- IR, V, N_conn, N_pre, N_wit: logical prefixes of the corresponding tables.
- F, D, G, L, S_src, V_cap, Conn_cap, Pre_cap, Wit_cap, PS_cap, Phi_cap:
  full capacities.

The complete vocabulary and distinction between logical prefixes and full
axes are in AUDIT:662–768.

## 3. Exact solver state

### 3.1 Symbolic Decision/Guard state

**SOURCE FACT.** SolverState carries:

- decision_domains[D], uint32;
- guard_status[G], int8 with TRUE, UNRESOLVED, IMPOSSIBLE;
- consistent, Boolean.

A Guard is TRUE when a nonempty Decision domain is a subset of its allowed
mask, IMPOSSIBLE when it has no supported allowed value, and otherwise
UNRESOLVED. Initial, narrowed, and restored states recompute all Guard statuses
and whole-state consistency
(src/obl/obl_train/conventions/h_group/solver/state.py:18–137).

**SOURCE FACT.** DepthFirstSearchState carries active, depth, the full SolverState
arrays, cursor[D] int8, and trail_domain[D] uint32. It is a static-shape iterative
continuation, not Python recursion
(src/obl/obl_train/conventions/h_group/solver/decisions.py:28–38, 571–652).

### 3.2 Physical and semantic state

**SOURCE FACT.**

- FrameSolution carries satisfiable, identity_domains[C], card_valid[C], and
  matching-work diagnostics
  (src/obl/obl_train/conventions/h_group/solver/matching.py:28–38).
- SemanticPartition carries count, physical_card_id[U_cap],
  identity_mask[U_cap], and within_capacity
  (src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:32–39).
- Semantic traversal carries assignment[C] int8 and physical_cursors[C] uint32.
- Physical witness DFS carries domain_stack[C+1,C] uint32,
  branch_card[C+1], remaining_values[C+1], a bounded depth, and found/done flags
  (src/obl/obl_train/conventions/h_group/solver/knowledge.py:294–487).

### 3.3 Selected fold

**SOURCE FACT.** SelectedWorldFold carries count, universal per-rule violation,
universal final follow, existential final violation, and universal final
violation. The first verified cell initializes universal fields; later cells
AND universal fields and OR existential violation
(src/obl/obl_train/conventions/h_group/solver/fold.py:31–91).

**SOURCE FACT.** Per cell, Action Licenses are activated, classifier-level truth
is reduced by the hierarchy, and any classifier violation suppresses every
Follow for that world. Final Follow and Violation cannot both survive for the
same hierarchy result
(src/obl/obl_train/conventions/h_group/solver/activation.py:421–507;
src/obl/obl_train/conventions/h_group/solver/hierarchy.py:22–41;
tests/obl/obl_train/conventions/h_group/test_replay_architecture.py:130–158).

### 3.4 Cache state

**SOURCE FACT.** KnowledgeFrameCache rows contain:

- valid and hash;
- frame id;
- full Decision-domain vector and consistency;
- assumed card id/mask and assumed per-card domains;
- complete cached FrameSolution and avoided-pass counts.

CardinalityCache similarly stores a full collision-checkable input key and
complete propagated result. Hash equality only shortlists rows; every key field
is compared before a hit
(src/obl/obl_train/conventions/h_group/solver/cache.py:27–99, 182–510).

## 4. Source-grounded exact-solve pseudocode

### 4.1 Selected-plan front end

**SOURCE FACT.**

    PREPARE_SELECTED_PLAN(plan, boundary, action, disabled):
        source_active =
            literal OR (0 <= source_transition < boundary AND not disabled)
        invalidate all other Source rows
        selected_rows =
            valid License AND matching root boundary AND matching action
        scan the full original License table
        compact selected rows into fixed L_s rows
        calculate compact-row and direct-predicate capacity status
        return compact plan, within_capacity

Source: src/obl/obl_train/conventions/h_group/solver/solve.py:452–497.

### 4.2 Relevance closure

**SOURCE FACT.**

    RELEVANT_DECISIONS(plan, frame, action):
        active_frame = exactly the requested frame, if in range
        active_licenses = valid compact rows for action

        seed Decisions, Guards, Sources from active licenses
        seed Guards/Sources from frame-owned restrictions/cardinalities
        seed Guards/Sources/Decisions/Provenance from all relation tables

        repeat at most g + s + v + 1 times, stopping on equality:
            active Source -> its Provenance
            active Provenance -> parents, Guard, Source
            active Guard -> Source

        active Guard -> its Decision
        active Provenance -> inherited Decision
        return valid Decision mask

This is a monotone closure over fixed arrays, not a merely local walk
(src/obl/obl_train/conventions/h_group/solver/decisions.py:55–286).

### 4.3 Canonical Decision order and DFS

**SOURCE FACT.**

    ENUMERATE_NARROW(plan, frame, action):
        relevant = RELEVANT_DECISIONS(...)
        for all D rows:
            compute domain width and canonical keys
        lexicographically sort all D rows by:
            domain width,
            earliest event/source-transition coordinate,
            classifier/rule,
            stable card,
            Decision kind,
            row id
        send irrelevant rows to sentinel positions
        root = restore complete SolverState
        partition = compile selected Semantic Partition
        create zero-width selected cache and empty fold
        DFS only first E sorted Decision rows, values low to high
        at every reached leaf:
            traverse every Semantic Cell and fold verified cells

Sources:
src/obl/obl_train/conventions/h_group/solver/decision_order.py:10–115;
src/obl/obl_train/conventions/h_group/solver/solve.py:567–659.

**SOURCE FACT.**

    DECISION_DFS(depth, state):
        domain = current Decision domain
        for each set uint32 value bit, low to high:
            child = narrow Decision to bit
            recompute all Guards and consistency
            if this is the final Decision:
                call leaf reducer
            else if child is consistent:
                descend
        restore parent domain and recompute parent state on backtrack

The source orders the final-leaf condition before child.consistent. Thus it can
invoke the leaf reducer for an inconsistent final choice. Semantic verification
then requires state.consistent, so that choice retains no world. This is a
control-flow nuance, not a semantic relaxation
(src/obl/obl_train/conventions/h_group/solver/decisions.py:390–568;
src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:532–559).

**SOURCE FACT.** When E = 0 the root leaf reducer is invoked exactly once
(src/obl/obl_train/conventions/h_group/solver/decisions.py:589–652).

### 4.4 Observer-relative Knowledge solve

**SOURCE FACT.**

    SOLVE_KNOWLEDGE(plan, frame, symbolic_state, assumptions):
        domains, card_valid, nonempty =
            prepare observer-relative frame domains from:
                compiled restrictions and Sources/Guards/Provenance
                relation packages and prerequisites
                supplied card/domain assumptions
        domains, cardinality_ok =
            propagate all active Cardinality rows to a fixed point
        solution =
            enforce complete standard-deck copy feasibility and exact support
        satisfiable =
            solution.satisfiable
            AND symbolic_state.consistent
            AND nonempty
            AND cardinality_ok
        return solution with satisfiable

Source: src/obl/obl_train/conventions/h_group/solver/knowledge.py:34–85.

**SOURCE FACT.** Play Connection package preparation explicitly uses
observer-relative domains and does not read hidden physical identity from the
archive
(src/obl/obl_train/conventions/h_group/solver/propagation.py:49–63).
Equivalent packages sharing Source, Guard, and focus are disjunctive; independent
Sources remain conjunctive. Package propagation is a bounded monotone fixed
point
(src/obl/obl_train/conventions/h_group/solver/propagation.py:65–481).

### 4.5 Cardinality fixed point

**SOURCE FACT.**

    PROPAGATE_CARDINALITIES(plan, frame, domains, state):
        repeat until unchanged/inconsistent or C*I passes:
            for every logical Cardinality row 0 .. Z-1:
                scan all C member slots
                compute forced-in and possible-in counts
                if counts cannot meet row min/max: inconsistent
                if forced-in reaches max: remove row identity from other members
                if possible-in reaches min: force row identity on possible members
        return domains, consistent, pass count

Every pass scans every logical row; there is no current incidence work queue.
The consistency condition is evaluated on the pre-body domains, so a newly
empty domain can be observed on the next changed pass
(src/obl/obl_train/conventions/h_group/solver/cardinality.py:20–116;
AUDIT:3099–3117).

### 4.6 Exact deck-copy matching and supported domains

**SOURCE FACT.**

    ENFORCE_COPY_FEASIBILITY(identity_domains, card_valid):
        expand each of 25 identities into its exact standard-deck copy slots
        build valid-card to compatible-copy-slot bipartite edges
        find a complete matching using bounded augmenting paths
        if none: unsatisfiable
        else:
            orient alternating graph around the complete match
            compute fixed Floyd-Warshall-style reachability
            retain exactly edges participating in some complete matching
            reduce supported copy edges back to 25-identity masks

Sources:
src/obl/obl_train/conventions/h_group/solver/matching.py:41–288;
AUDIT:3119–3144.

**SOURCE FACT.** Matching enforces exact standard copy counts and all-different
copy slots. It is not sufficient by itself to prove all general Cardinality
relations jointly; the witness DFS supplies that joint check after supported
domains are computed.

### 4.7 Selected Semantic Partition and traversal

**SOURCE FACT.**

    COMPILE_SELECTED_PARTITION(plan, action):
        select direct physical card/mask predicates from compact action Licenses
        find every referenced Physical Predicate Set
        transitively include sets referenced by Predicate Formulas
        flatten valid atoms
        return fixed partition rows and capacity status

Profiler Output Contributions are not seeds for the selected partition
(src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:320–386).

**SOURCE FACT.** For each referenced card, identities are grouped into a
maximal cell when every selected partition predicate has the same truth value.
The cell remains intersected with the base supported domain
(src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:389–421).

**SOURCE FACT.**

    TRAVERSE_SEMANTIC_CELLS(plan, frame, symbolic_state, partition):
        base_solution = cached Knowledge solve
        collect distinct referenced cards that are valid in base_solution
        enumerate the Cartesian product of per-card predicate-equivalence cells
        for each complete cell combination:
            constrain base domains to that symbolic cell
            constrained_solution = cached Knowledge solve under those domains
            verified =
                symbolic_state.consistent
                AND constrained_solution.satisfiable
                AND HAS_PHYSICAL_WITNESS(constrained_solution)
            if verified:
                activate selected licenses
                reduce hierarchy
                fold output
        if no card is referenced:
            evaluate the single empty-partition candidate

Source:
src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:424–660.

**SOURCE FACT.** Per-card supported masks are not treated as an independent
Cartesian physical model. Every complete semantic combination is re-solved
against all constraints, then subjected to a joint witness search. This is the
key observer-hidden-card ambiguity structure in current source.

### 4.8 Physical witness DFS

**SOURCE FACT.**

    HAS_PHYSICAL_WITNESS(solution):
        put supported domains at stack depth zero
        while no witness and root not exhausted:
            if entering:
                select valid ambiguous card with minimum domain width (MRV)
                if none: accept singleton assignment
            else if selected card has an untried identity:
                fix that identity
                rerun Cardinality fixed point
                reject if empty/inconsistent
                run complete-copy assignment feasibility
                descend only if feasible
            else:
                backtrack
        return whether a singleton joint witness was found

It stops at the first witness. It does not recompute exact supported-edge
reachability inside each branch, only complete-assignment feasibility
(src/obl/obl_train/conventions/h_group/solver/knowledge.py:294–487;
AUDIT:3165–3188).

### 4.9 Fold and output

**SOURCE FACT.**

    FOLD_VERIFIED_CELL(cell):
        rule_follow, rule_violation = activate selected Action Licenses
        hierarchy = reduce classifier priority
        across verified worlds:
            final_follow = universal AND
            final_violation = existential OR
            universal_final_violation = universal AND
            universal_rule_violation[classifier] = universal AND

An unsatisfiable action with no retained world returns Follow=false and
Violation=false on the current selected entry because both are gated by
count > 0
(src/obl/obl_train/conventions/h_group/solver/fold.py:42–91;
src/obl/obl_train/conventions/h_group/solver/solve.py:719–749).

## 5. Observer-hidden-card ambiguity, verified from source

### 5.1 Literal symbolic identities

**SOURCE FACT.** Literal plan compilation creates one PHYSICAL_IDENTITY Decision
for each card born by the available evidence and initializes its domain from
the projection's grounded card mask. The table is fixed D-wide but the logical
count is the born-card prefix
(src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:237–260).

**SOURCE FACT.** Knowledge Frames are constructed for every represented
boundary/player across four kinds: ONTIC, PRE_ACTION,
COUNTERFACTUAL_POST_CLUE, and CURRENT_ACTOR. The logical frame count is
(B + 1) times P times 4
(src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:76–101;
src/obl/obl_train/conventions/h_group/solver/vocabulary.py:19–25).

**SOURCE FACT.** Identity-restriction discovery scans the full F by C
opportunity set. ONTIC restrictions intersect ontic and observer domains;
other frame kinds use observer domains. This is frame/observer-relative
knowledge, not omniscient deck identity
(src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:178–236).

### 5.2 Three levels of exact ambiguity

**SOURCE FACT.**

1. A card has an observer-legal identity bitset after restrictions, relations,
   Cardinality propagation, and copy matching.
2. For output evaluation, identities with identical truth across every relevant
   physical predicate are grouped into one Semantic Cell.
3. Because different cards' masks remain correlated by deck-copy and
   Cardinality constraints, a complete per-card cell choice is re-solved and
   witness-checked jointly.

Physical predicate evaluation is tri-valued possible/proven over symbolic
domains. Within a selected Semantic Cell the predicates relevant to output are
made exact without exposing hidden archive truth
(src/obl/obl_train/conventions/h_group/solver/predicates.py:121–192;
src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:389–660).

**CORRECTNESS INVARIANT, SOURCE FACT.** Grouping identities is sound only with
respect to the complete selected output-changing predicate partition, and
widening within one equal-truth cell must remain conjoined with the canonical
physical CSP. Current traversal explicitly preserves that conjunction
(src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:424–466).

## 6. Caches and retention

**SOURCE FACT.** Five-player selected runtime cache widths are:

| Cache | Width | Timed-path consequence |
| --- | ---: | --- |
| Knowledge Frame cache | 0 | no row can hit or be stored |
| merge/completed-state cache | 0 | not used by narrow selected solve |

Sources:
src/obl/obl_train/conventions/h_group/solver/capacities.py:81–90, 226–255;
AUDIT:3620–3630, 4357–4358.

**SOURCE FACT.** Zero rows remove retained comparisons but do not remove key
construction. Each selected cached Knowledge request hashes frame id, the full
D-wide Decision-domain vector, consistency, assumed card/mask, and C-wide
assumed domains. Cardinality cache keys are also built on miss paths
(src/obl/obl_train/conventions/h_group/solver/knowledge.py:88–291;
src/obl/obl_train/conventions/h_group/solver/cache.py:612–621;
AUDIT:3146–3163).

**SOURCE FACT.** Hash collisions are not accepted as hits: full keys are
compared. Thus the current caches are collision-safe. With width zero they are
correctness-neutral recomputation wrappers, not stale state.

**SOURCE FACT.** No cache survives the selected call, and no exact result,
prepared plan, partition, or DFS continuation survives to the next turn.

## 7. Exact invocation counts and scalar-work bounds

### 7.1 Decision, Semantic Cell, and witness counts

For relevant Decisions in actual order:

    N_D = 1 + sum(i=1..E, product(j=1..i, d[j]))
    J_D = product(i=1..E, d[i])

**PROVED BOUND.** J_D is at most 32^E, and N_D is O(32^E), with only a
constant-factor addition for backtracking. These are ceilings before consistency
pruning, not realized counts (AUDIT:725–736, 3301–3322).

For one Decision leaf ell:

    N_Q_prefix[ell] =
        1 + sum(i=1..R, product(j=1..i, q[ell,j]))
    Q[ell] = product(i=1..R, q[ell,i]) <= I^R

    N_Q_event[ell] = 1                                      when R = 0
                      1
                      + 2*sum(i=1..R-1,
                              product(j=1..i, q[ell,j]))
                      + Q[ell]                              when R >= 1

**PROVED BOUND.** N_Q_event is O(N_Q_prefix) and O(I^R). It includes
exhausted-cursor/backtrack bodies that still refine a U-row cell. q is leaf
local because the base Knowledge domains depend on the Decision assignment
(AUDIT:738–758, 3324–3345).

For physical witness search:

    N_W <= 1 + sum(i=1..C, I^i) = O(I^C)

**PROVED BOUND.** Literal witness loop bodies add only a constant factor to this
attempted-child/tree ceiling. MRV, propagation rejection, and first-witness
termination can make actual counts much lower. This is not evidence that any
observed turn reached the ceiling (AUDIT:760–768, 3347–3364).

### 7.2 One Knowledge solve

**PROVED BOUND.**

    W_domains = O(C + IR + V_cap + V*a_prov
        + 2*PS_cap*a_clause*a_atom + Phi_cap + Phi
        + Pre_cap + Conn_cap*K_h + N_conn + N_pre + N_wit
        + Conn_cap^2 + Conn_cap*K_h*C + N_conn*Conn_cap*C^2*I)

The last term bounds Connection-package fixed-point work. The current plan has
no live Formula writer, so logical Phi is zero, while generic Phi_cap consumers
remain (AUDIT:3072–3097 and 713–716).

**PROVED BOUND.**

    W_card = O((C*I)*(Z*C)) = O(Z*C^2*I)

With current Z = (B + 1)I:

    W_card(B) = O((B+1)*C^2*I^2)

This is a maximum-pass ceiling; equality/stability can stop earlier
(AUDIT:3099–3117).

**PROVED BOUND.**

    one augmenting path = O(C^3); complete matching = O(C^4)
    alternating reachability = O(C^3); support reduction = O(C^2*I)
    W_match = O(C^4 + C^3 + C^2*I)

The complete-copy solver must not be described as merely O(C^3)
(AUDIT:3119–3144).

**PROVED BOUND.**

    W_KS_direct(B) = O(W_domains + W_card(B) + W_match)
    W_KS_cached(B) = O(D + C + W_domains + W_card(B) + W_match)

The D + C term represents zero-width-wrapper key work
(AUDIT:3146–3163).

### 7.3 Witness, partition, and fold

**PROVED BOUND.**

    W_witness(B) = O(C^2 + N_W*(C + I + W_card(B) + C^4))
    <= O(I^C*((B+1)*C^2*I^2 + C^4))

(AUDIT:3165–3188).

**PROVED BOUND.**

    W_selected_plan = O(S_src + L + L_s*K_h)
    W_relevance = O(F + L_s + M_seed + (g+s+v+1)*M_close
        + G + V_cap + D)
    W_order = O(D + M_key + D*log(D))
    W_part = O(L_s*K_h + Phi_cap
        + PS_cap*a_clause*a_atom + U_cap)
    W_fold = O(PS_cap*a_clause*a_atom + Phi_cap + Phi
        + L_s*K_h + N_cls)

The order expression is scalar comparison-sort work; XLA lowering is backend
dependent (AUDIT:3190–3242).

### 7.4 One complete narrow exact solve

For Decision leaf ell:

    W_sem_leaf(B, ell) = O(W_KS_cached(B) + U_cap + C
        + N_Q_event[ell]*(I+U)
        + Q[ell]*(U + W_KS_cached(B) + W_witness(B) + W_fold))

Let W_sem_max be the maximum over reached Decision leaves.

**PROVED BOUND.**

    X(B) = O(W_selected_plan + W_relevance + W_order + D + G
        + W_part + N_cls + N_D*(D+G+32) + J_D*W_sem_max(B))

Historical and current calls share this structure but can have different
Sources, E, d, partitions, and pruning. They are X_hist and X_current, not
equal measured costs (AUDIT:3227–3292).

**PROVED BOUND.** The deepest candidate-verification upper path inside one
exact solve is:

    O(J_D * Q_max * N_W * (W_card(B) + C^4))

This isolates one nested term. It omits additive front-end, base Knowledge,
traversal-event, and fold work and is not an exact operation count
(AUDIT:3366–3436).

### 7.5 Historical multiplication

Let h_t be roots exact-solved in Mistaken pass t.

    n_hist = sum(t=1..p(B), h_t)
    0 <= h_t <= B
    0 <= n_hist <= B*p(B) <= B*(B+1)

**PROVED BOUND.** The deepest historical envelope is:

    O(n_hist * J_D_max * Q_max * N_W_max * (W_card(B) + C^4))

and the deliberately looser finite-width form is:

    O(B*p(B) * 32^E_max * I^R_max * I^C
        * ((B+1)*C^2*I^2 + C^4))

If n_hist is zero, this contribution is zero. These bounds do not imply that
runtime is exponential in turn number
(AUDIT:3438–3499).

### 7.6 Complete selected turn

**SOURCE FACT / PROVED BOUND.**

    W_turn(B) = W_obs + W_chron(B) + W_history(B) + W_fp(B)
        + W_current_prepare_compile(B) + X_current(B) + O(1)

Chronological compilation makes exactly B + 1 direct Knowledge solves:

    W_chron(B) = W_plan + O(D+G+H*K_h+B*K_h)
        + (B+1)*W_KS_direct(B)

The expanded current-source expression includes two Source-graph builds,
fixed H-root/F-frame scans per Mistaken pass, up to B*p(B) historical exact
solves, current compiler work, and the final current exact solve
(AUDIT:3501–3562).

## 8. Fixed-capacity versus logical-prefix work

**SOURCE FACT.**

| Stage | Current axis behavior |
| --- | --- |
| Observer projection | masks full global 90-boundary/89-transition arrays |
| Actor preparation | maps all 90 boundary rows |
| Knowledge Frames | full F arrays; logical (B+1)P4 rows |
| Identity Restriction discovery | full F*C opportunities |
| Cardinality construction | full Z_cap arrays and [Z_cap,50] members; logical (B+1)I |
| Chronological Knowledge | dynamic boundary prefix 0..B; output remains H+1 |
| Accepted-action compilation | fixed H scan; at most B live bodies |
| Source chronology | dynamic 0..B-1 loop; H/H+1 storage |
| Early Game | dynamic 0..target-1 prefix |
| Sibling clues | all 10(P-1), which is 40 at P=5, per play/discard compile |
| Mistaken roots | every pass visits H roots and scans F frames per root |
| Dependency retraction | six layers over full node/edge arrays |
| License selection | full L scan, then fixed L_s |
| Relevance | full seed, then full closure arrays per pass |
| Decision ordering | sort all D; search only E |
| Cardinality propagation | logical Z rows, all C members |
| Witness | fixed [C+1,C] stack, dynamic bounded DFS |
| Copy matching | full C card and C copy-slot axes |

Sources: AUDIT:3858–3880; corresponding solver owners in AUDIT:4441–4492.

**SOURCE FACT.** A fixed-shaped source value is not proof of physical
materialization or simultaneous device residency. Logical payload sizes cannot
be used as peak-memory or wall-time attribution without executable evidence
(AUDIT:3594–3600, 3881–3890).

## 9. Turn 0: work that remains and evidence boundary

At B = 0:

    p(0) = 0
    n_hist = 0
    active accepted historical compiler bodies = 0
    historical Early Game triangular work = 0

**SOURCE FACT.** Turn 0 still executes:

- the complete observer projection and fixed preparation;
- allocation/construction of the 17-table literal plan;
- one direct current chronological Knowledge solve;
- Source installation and fixed H-slot scan;
- the first Source graph;
- fixed Mistaken setup and final publication with zero loop bodies;
- the second Source graph;
- one current Source view and empty-prefix Early Game call;
- current clue and play/discard compiler routes, including 40 sibling clue
  candidates for P = 5;
- one final current exact solve including relevance, full-D order, Decision DFS,
  Semantic traversal, Knowledge, witness, matching, and fold as reached.

Source: AUDIT:3564–3592.

**INFERENCE.** Fixed preparation/current compilation and the current exact solve
are plausible contributors to no-history cost because they remain at B = 0.
There is no internal timing/work ledger that attributes any share to them
(AUDIT:4396–4407).

**SOURCE FACT.** The supplied 10.923-second Turn-0 bracket cannot be attributed
to historical exact solves or Mistaken Action loop bodies. It also cannot be
assigned to any remaining stage from static source. The measurement is a
five-player CPU, width-one, callback-instrumented first execution; no warmed
stage breakdown exists (AUDIT:4367–4376, 4553–4560).

## 10. Exactness and fixed-capacity caveats

1. **SOURCE FACT.** Exactness is exact for the represented finite plan and
   proof-derived capacities, not an unqualified mathematical claim beyond those
   capacities (AUDIT:4580–4587).

2. **SOURCE FACT.** classify_action_plan discards the compact Action License
   within-capacity result
   (src/obl/obl_train/conventions/h_group/solver/solve.py:734–749).

3. **SOURCE FACT.** The selected SemanticPartition has within_capacity, but
   _enumerate_narrow_action constructs it and does not consult that field
   (src/obl/obl_train/conventions/h_group/solver/solve.py:567–659;
   src/obl/obl_train/conventions/h_group/solver/semantic_cells.py:320–373).

4. **SOURCE FACT.** Current selected classification does not consult the
   finalized history/compiler within-capacity result
   (src/obl/obl_train/conventions/h_group/projections/selected.py:49–96;
   AUDIT:1940–1955).

5. **SOURCE FACT.** Mistaken historical proofs require per-pass capacity status,
   satisfiability, and universal final violation; the fixed point itself fails
   capacity when its terminal disabled-Source set is still changing
   (src/obl/obl_train/conventions/h_group/history/fixed_point.py:82–99,
   336–469).

6. **SOURCE FACT.** The Knowledge and Cardinality caches use full-key collision
   checks. There are no unchecked hash-collision semantics.

7. **SOURCE FACT.** Standard-copy matching is exact for deck-copy feasibility
   and supported matching edges. General Cardinality correlation is completed
   by fixed-point propagation plus joint witness DFS.

8. **PROVED BOUND.** All loops have finite static capacity/depth bounds. For one
   fixed topology the program is strictly O(1), but that statement hides the
   finite products and full arrays; the scalar-work model is the meaningful
   structural account (AUDIT:638–660).

9. **SOURCE FACT.** The observed profiler timings do not prove an
   exponential-by-turn wall-clock curve, do not give an authoritative Turn-1
   duration, and do not measure production training topology
   (AUDIT:4329–4407, 4500–4578).

## 11. Differential and independent-oracle map

No oracle was executed during this read-only reconstruction.

| Oracle/test source | Observable coverage | Limit |
| --- | --- | --- |
| tests/obl/obl_train/conventions/h_group/physical_csp_oracle.py:88–176 | independent exhaustive assignments; signed restrictions; arbitrary min/max Cardinalities; exact standard copy counts; supported identities; possible/proven queries | deliberately small case cardinalities; not the full convention engine |
| tests/obl/obl_train/conventions/h_group/test_physical_csp_oracle.py:216–335 | fixed cases including ambiguous focus, exhausted rank-five support, unsat, duplicate-copy correlation, matching-removes-local-edge, signed restrictions; selected output compared with oracle query results | bounded targeted fixtures |
| tests/obl/obl_train/conventions/h_group/test_physical_csp_oracle.py:339–424 | boundary-zero observer beliefs for four hidden cards compared with exhaustive physical assignments | one five-player boundary family; profiler path is expensive |
| tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py:337–540 | blind play, grounded false application, duplicate-copy infeasibility, exact matching support, multi-game vmap independence, physical witness | mainly two-player selected scenarios plus independent micro-oracle |
| tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py:563–1339 | hidden-truth boundaries, hierarchy/convention interactions, Sources/retraction, prompt/finesse, Early Game, saves, correlated trash | scenario coverage, not exhaustive state-space proof |
| tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py:1343–1821 | selected/profiler parity for legal actions at targeted boundaries and hierarchy mutual exclusion | selected and profiler share much source; parity is not independent semantics |
| tests/obl/obl_train/conventions/h_group/capacity_proof_oracle.py:55–319 and tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py:27–77 | independently factorized emission sites, row minima, selected/profiler capacity coverage | proves reviewed compiler-row bounds, not runtime latency |
| tests/obl/obl_train/conventions/h_group/test_replay_architecture.py:48–128 | selected/profile preparation parity and absence of full action-catalogue axis from selected closed JAXPR | architecture/shape checks, not solver exhaustiveness |
| tests/obl/obl_train/conventions/h_group/test_replay_architecture.py:130–158 | Follow/Violation/neither and hierarchy precedence | isolated hierarchy reduction |

**SOURCE FACT.** The physical oracle enumerates complete assignments directly
and is therefore independent of the solver's matching/witness implementation.
It is suitable for differential checks on reduced instances
(tests/obl/obl_train/conventions/h_group/physical_csp_oracle.py:88–176).

## 12. Discrepancy and underspecification ledger

### 12.1 Source/AUDIT agreement

No material discrepancy was found between the audited exact-solver control flow,
capacities, nested invocation formulas, and the current owning solver source.
In particular:

- the source sorts all D rows before searching E;
- a reached Decision leaf performs a base Knowledge solve;
- each complete Semantic Cell performs a constrained solve and witness check;
- matching includes a C-deep sequence of O(C^3) augmenting-path calls, producing
  the audit's O(C^4) complete-match bound;
- selected cache width is zero but full keys are constructed;
- Source dependency retraction executes six fixed passes.

### 12.2 Live source/AUDIT versus capacity-oracle inconsistency

**SOURCE FACT.** SourceNodeKind currently has six values:
CONVENTION_APPLICATION, DERIVED_BELIEF, PLAY_CONNECTION,
CONNECTION_OBLIGATION, JUSTIFICATION_FORMULA, and MEANING_CONSTRAINT
(src/obl/obl_train/conventions/h_group/history/source_types.py:13–22).

**SOURCE FACT.** _dependent_source_nodes runs lax.fori_loop from zero to
len(SourceNodeKind), hence six propagation passes
(src/obl/obl_train/conventions/h_group/history/fixed_point.py:159–208).
AUDIT describes six passes and k_src = 6
(AUDIT:713–717, 2011–2017, 3872–3874).

**DISCREPANCY.** The independent capacity oracle says the acyclic graph has
five ordered semantic node kinds and returns dependency_propagation_bound = 5;
its test asserts 5
(tests/obl/obl_train/conventions/h_group/capacity_proof_oracle.py:322–340;
tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py:79–101).
That assertion is stale or otherwise unexplained relative to live source. This
dossier does not invent a reconciliation.

### 12.3 Capacity-status observability

**SOURCE FACT.** Several internal capacity bits exist but are not conjoined into
the current public selected output, as listed in §10. Therefore byte-for-byte
parity with the current two-Booleans seam is not by itself proof of
capacity-unconditional semantic exactness. Any later validation must state
whether it reproduces current observable behavior or strengthens capacity
failure handling. This dossier does not choose between them.

## 13. Compact problem capsule for later fidelity review

**SOURCE FACT.** One current exact solve is a finite observer-relative CSP:

- symbolic variables are relevant Decision bitsets;
- Guards, Sources, and Provenance define conditional activation;
- each Decision leaf induces an exact Knowledge CSP over up to 50 Stable Cards
  and 25 identities;
- signed restrictions, connection packages, and general Cardinalities narrow
  domains;
- exact physical copies form a 50-card/50-copy bipartite feasibility problem;
- only output-changing physical predicates define Semantic Cell equivalence;
- every cell is jointly re-solved and witness-checked;
- verified cells are universally/existentially folded through nine classifier
  priorities.

**PROVED BOUND.** The current risk is not one isolated matcher or one history
scan. It is the composition:

    historical fixed-point passes
    times historical roots solved per pass
    times Decision assignments
    times Semantic Cell combinations
    times witness attempts
    times Cardinality/matching work

plus large fixed and prefix-dependent additive work. At Turn 0 the historical
multipliers are identically absent, but the fixed front end and current nested
exact solve remain (AUDIT:3294–3592, 4521–4568).

This capsule is descriptive only. It is not a redesign proposal, performance
claim, or assertion that any theoretical ceiling was realized.
