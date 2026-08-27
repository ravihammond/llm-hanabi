# Current HSM Replay and History Dossier

## Scope, authority, and evidence labels

This dossier reconstructs only the current selected-action replay/history path:
observer preparation, literal plan construction, chronological Knowledge,
Source-graph construction, accepted-action clue/play/discard compilation, Early
Game and sibling-clue scans, and the Mistaken Action fixed point. It does not
select or propose an algorithm.

`AUDIT` means `docs/reference/hsm-runtime-complexity-audit.md`. Sections 6–11
were read completely and checked against the owning protected source. Protected
source and tests were not edited.

Claims use these labels:

- **SOURCE FACT** — directly visible in current repository source or tests.
- **PROVED BOUND** — derived from source-visible loop bounds and declared fixed
  capacities; it is scalar logical work, not a JAX/XLA latency prediction.
- **INFERENCE** — a consequence of source facts that is not itself an explicit
  runtime assertion or measurement.

No tests were run for this analysis-only trace. Test references below are a
read-only concordance, not newly measured evidence.

## Result capsule

**SOURCE FACT.** One selected evaluation receives a lane containing only an
`HSMArchiveState`, the selected Canonical Action ID, a static player count, and
the static MCVP switch; it returns only two detached Booleans, Follow and
Violation (`src/obl/obl_train/conventions/h_group/projections/selected.py:36-46,125-149`;
`src/obl/obl_train/conventions/h_group/replay/__init__.py:44-52`).

**SOURCE FACT.** The archive persists across nonterminal turns, but every
observer projection, prepared actor row, 17-table plan, chronological solve,
Source graph, accepted-action meaning, disabled-Source fixed point, exact-solver
ordering/search state, and Knowledge answer is rebuilt for each selected action
(`AUDIT:3892-4055`; `src/obl/obl_train/conventions/h_group/wrapper.py:89-148`).

**SOURCE FACT.** The replay/history route contains exactly two calls to
`compile_source_graph` per selected evaluation: once before accepted historical
meanings and once after Mistaken Action convergence. No fixed-point pass rebuilds
the graph (`src/obl/obl_train/conventions/h_group/history/interpretation.py:338-350,460-477`;
`src/obl/obl_train/conventions/h_group/history/fixed_point.py:336-469`).

**SOURCE FACT.** With `B` accepted transitions before the current action,
chronological compilation performs exactly `B+1` direct Knowledge solves: one
current solve plus `B` historical actor solves. The current row is reused inside
the represented-prefix mapper (`src/obl/obl_train/conventions/h_group/history/interpretation.py:161-314`).

**PROVED BOUND.** If the Mistaken Action loop executes `p(B)` passes, it invokes
at most `B*p(B)` historical narrow exact solves, with
`0 <= p(B) <= B+1`; hence at most `B*(B+1)`. Every executed pass still scans all
`H=72` root slots and all `F=1460` Knowledge Frame rows per root before gating
the exact solve (`src/obl/obl_train/conventions/h_group/history/fixed_point.py:242-333,336-469`;
`AUDIT:2956-3008`).

**SOURCE FACT.** At `B=0`, there are no active historical compiler bodies, no
historical exact solves, no historical Early Game prefix work, and zero Mistaken
Action loop bodies. Turn 0 nevertheless runs full fixed observer preparation,
the full plan, one Knowledge solve, two Source graphs, current clue and
play/discard compilers (including 40 five-player sibling clues), and one current
exact solve (`AUDIT:3548-3592`).

## Symbols and five-player capacities

### Global replay and topology geometry

| Symbol | Five-player selected value | Meaning and source |
|---|---:|---|
| `P` | 5 | Live players. |
| `P_cap` | 5 | Global replay player width. |
| live hand size | 4 | Four cards per player in five-player Hanabi. |
| `K_h` | 5 | Global padded hand-slot width. |
| `I` | 25 | Physical identities. |
| `C` | 50 | Stable Card capacity / standard-deck copy slots. |
| action count | 49 | Canonical actions including No-op; No-op is 48. |
| `H` | 72 | Topology-reachable maximum accepted transitions. |
| topology boundaries | 73 | `H+1`. |
| `T` | 89 | Global archive transition width; not reduced to `H`. |
| `A_b` | 90 | Global archive/preparation boundary width. |
| focus lanes per clue Source | 5 | One lane per possible color-compatible focus identity. |
| replay relationship capacity | 50 | `MAX_REPLAY_RELATIONSHIPS = MAX_CARDS`. |
| selected Knowledge cache | 0 | Exact request-local cache has no retained rows. |
| compact selected-license rows, `L_s` | 181 | Used after scanning full Action Licenses. |
| compact direct predicate width | 4 | Live five-player hand width. |
| classifiers, `N_cls` | 9 | Fixed classifier axis. |

**SOURCE FACT.** Global limits are declared at
`src/obl/obl_train/conventions/h_group/replay/limits.py:5-12`; the five-player
topology is `(hand=4, actions=49, H=72)` at
`src/obl/obl_train/conventions/h_group/solver/capacities.py:110-115`; cache
defaults are zero at `src/obl/obl_train/conventions/h_group/solver/capacities.py:80-90,225-255`; relationship capacity is 50
at `src/obl/obl_train/conventions/h_group/rules/relationships/schema.py:10-13`;
and `N_cls=9` at
`src/obl/obl_train/conventions/h_group/solver/vocabulary.py:1-6`.

### Full five-player 17-table plan

| Table | Rows | Table | Rows |
|---|---:|---|---:|
| Decisions `D` | 1,058 | Guards `G` | 112 |
| Knowledge Frames `F` | 1,460 | Identity Restrictions `IR_cap` | 77,098 |
| Cardinalities `Z_cap` | 1,825 | Focused Interpretations | 288 |
| Play Connections | 288 | Play Prerequisites | 1,152 |
| Witnesses | 576 | Obligations | 576 |
| Progress | 288 | Action Licenses `L` | 19,862 |
| Sources `S_src` | 72 | Provenance `V_cap` | 3,600 |
| Output Contributions | 2,785 | Physical Predicate Sets `PS_cap` | 3,360 |
| Predicate Formulas `Phi_cap` | 400 |  |  |

**SOURCE FACT.** These values are the five-player tuple in
`src/obl/obl_train/conventions/h_group/solver/capacities.py:117-195`, in the
17-table order declared at `src/obl/obl_train/conventions/h_group/solver/capacities.py:15-34`. Every table has a fixed array
and a scalar logical count/valid mask; replay data never changes its shape
(`src/obl/obl_train/conventions/h_group/solver/plan_storage.py:42-48,58-271`).

**SOURCE FACT.** Physical Predicate Sets retain global `5 x 20` clause/atom
payloads even though five-player live hands have four cards
(`src/obl/obl_train/conventions/h_group/solver/plan_storage.py:209-243`;
`src/obl/obl_train/conventions/h_group/solver/limits.py:5-9`). Cardinality rows
retain 50 member-card slots
(`src/obl/obl_train/conventions/h_group/solver/plan_storage.py:93-104`).

### Important transient shapes

**SOURCE FACT.** Prepared actor arrays always have 90 boundary rows. Examples
are `[90,5,5]` public hands, `[90,5]` acting hands/candidate masks,
`[90,50]` actor/outer/owner domains, and `[90,25]` remaining/unplayed/playable/
Trash values (`src/obl/obl_train/conventions/h_group/replay/preparation.py:32-92,315-348`).

**SOURCE FACT.** A five-player Source graph contains active/focus lanes
`[72,5]`, prerequisite identities `[72,5,5]`, candidate IDs `[72,5,5,5]`,
boundary connection support `[73,72,5]`, boundary candidate IDs
`[73,72,5,5]`, and dependency node and edge axes of
`72*5*6 = 2,160` rows each
(`src/obl/obl_train/conventions/h_group/history/source_advancement.py:50-102,162-456`;
`src/obl/obl_train/conventions/h_group/history/source_graph.py:178-255,459-552`).

**SOURCE FACT.** `AUDIT` derives a persistent archive constructor payload of
254,500 logical bytes per lane, about 248.535 KiB. This is a logical dtype/shape
ledger, not peak or necessarily materialized device memory (`AUDIT:3788-3858`).

## Exact stage inputs and outputs

| Stage | Exact input | Exact output | Lifetime |
|---|---|---|---|
| Selected request | `HGroupLaneState.archive`, selected action, static players/MCVP | `HSMEvaluationRequest` with `target=evidence=B`, perspective=current actor | Call-local |
| Observer projection | Omniscient archive plus request | `ObserverReplayProjection`: public chronology and privacy-safe domains, with later suffix zeroed | Call-local |
| Actor preparation | Projection plus request | `PreparedReplayBoundary` with all 90 actor rows, current target row, and evidence-feasibility bit | Call-local |
| Literal plan | Projection, request, static `RuntimeShape` | Empty/fill-masked 17-table `ActionLocalPlan` with Frames, literal restrictions, identity Decisions, and copy Cardinalities | Call-local |
| Chronological Knowledge | Prepared boundary, request, plan shape | `ChronologicalKnowledgeCompilation`: literal plan, `[H+1,K_h]` exact actor-hand domains, root solver state, current hand | Call-local |
| Accepted interpretation | Boundary, chronological compilation, request | `PreparedHistory`: extended plan, `H` root descriptors, first Source graph, transition-to-Source map, empty disabled mask, aggregate capacity bit | Call-local |
| Mistaken fixed point | Request, immutable prepared history, shape | `MistakenActionResolution` (published mistaken rows and final disabled Source mask), work counters, capacity bit | Call-local |
| Current preparation | Boundary, chronological compilation, history, final disabled mask | `PreparedCurrentAction`: history with second graph/mask, current Source view, Early Game Boolean | Call-local |
| Current compilers | Prepared current plus selected action | Finalized plan and aggregate `within_capacity` | Call-local |
| Current exact solve | Finalized plan, ONTIC frame, selected action, disabled mask, compact capacities | Follow/Violation Booleans | Returned only |

Sources: `src/obl/obl_train/conventions/h_group/projections/selected.py:49-149`;
`src/obl/obl_train/conventions/h_group/replay/projection.py:18-129,228-358`;
`src/obl/obl_train/conventions/h_group/replay/preparation.py:32-153,196-378`;
`src/obl/obl_train/conventions/h_group/history/interpretation.py:38-115,161-533`;
`src/obl/obl_train/conventions/h_group/history/fixed_point.py:33-64,336-469`.

## Source call graph

```text
evaluate_selected_action(lane, selected_action_id, num_players, mcvp)
  # selected.py:125-149
  B := lane.archive.transition_count
  observer := archive.current_player[B]
  request := selected_evaluation_request(target=B, evidence=B, observer)

  prepared := CanonicalReplay.prepare
    -> prepare_observer_boundary                 # preparation.py:138-153
       -> build_observer_projection              # projection.py:228-358
       -> _prepare_projected_boundary             # preparation.py:196-378

  _evaluate_selected_action                      # selected.py:99-122
    -> compile_chronological_knowledge            # interpretation.py:161-314
       -> compile_action_local_plan               # plan_compilation.py:162-267
       -> initialize_solver_state
       -> solve current CURRENT_ACTOR frame
       -> scalar-map represented prefix and solve B historical frames

    -> interpret_accepted_actions                 # interpretation.py:317-436
       -> install_clue_sources                    # source_graph.py:48-98
       -> compile_source_graph                    # source_graph.py:324-552; build 1
       -> lax.scan H root slots
          -> source_graph_view                    # source_view.py:53-288
          -> compile_clue_action_plan             # clues/action_plan.py:252-280
          -> is_early_game                        # play_discard/early_game.py:37-127
          -> append_play_discard_action_plan      # play_discard/plan.py:179-284
             -> direct_qualifying_clue_remains    # clues/availability.py:28-157

    -> _classify_action_plan                      # selected.py:49-96
       -> resolve_mistaken_actions                # fixed_point.py:336-469
          -> repeated _evaluate_historical_roots # fixed_point.py:242-333
             -> solve_historical_action_plan
          -> _disable_proven_sources              # fixed_point.py:159-239
       -> prepare_current_action                  # interpretation.py:439-483
          -> compile_source_graph                 # build 2
          -> source_graph_view
          -> is_early_game
       -> compile_current_action_plan             # interpretation.py:486-533
          -> compile_clue_action_plan
          -> append_play_discard_action_plan
       -> classify_action_plan                    # one current narrow exact solve

  return stop_gradient(FollowViolation)
```

**SOURCE FACT.** This is the logical per-lane route inside the profiler's one
fixed-width `vmap`; it does not mean Python calls it once per lane. The selected
rollout itself is lowered once, compiled once, invoked once, and turns execute
inside one compiled `lax.while_loop` (`AUDIT:883-939,1058-1238`).

## Stage reconstruction and pseudocode

### 1. Observer replay preparation

```text
BUILD_OBSERVER_PROJECTION(archive, request):
    final_outer_domains[C] := literal-or-remembered outer domains at evidence B
                              intersect Grounded Repairs
    for all [90, 5, 50] boundary/actor/card entries:
        if historical actor could see the card:
            use outer observer's evidence-bounded checkpoint domain
        else:
            use that actor's own literal domain
        intersect Grounded Repairs
    zero every checkpoint row > evidence boundary
    zero every transition row >= evidence boundary
    hide cards born after evidence; omit scalar card identity and draw order
    return privacy-safe projection

PREPARE_PROJECTED_BOUNDARY(projection, request):
    actor_rows := vmap(PREPARE_ACTOR, arange(90))
    # suffix rows are invalid, not removed
    target := actor_rows[B]
    return projection, actor_rows, target hand/domains/counts,
           active=(target actor == outer observer and not terminal),
           fixed_evidence_feasible=all born domains nonempty
```

**SOURCE FACT.** `build_observer_projection` uses no convention-derived state
and never puts `archive.card_identity` or draw order in its output schema
(`src/obl/obl_train/conventions/h_group/replay/projection.py:1-7,43-129,132-181,228-358`).
Historical visible-card domains come from the selected outer observer's
checkpoint evidence, while a historical actor's hidden self cards use that
actor's literal domains
(`src/obl/obl_train/conventions/h_group/replay/projection.py:259-287`).

**SOURCE FACT.** Actor preparation maps the complete global 90-row axis. One row
constructs public hands, actor and outer domains, literal-owner domains,
literal-gotten, remaining/unplayed counts, immediately playable identities, and
known Trash (`src/obl/obl_train/conventions/h_group/replay/preparation.py:216-331`).

**PROVED BOUND.** With `M_arch` denoting fixed archive masking/copy work and
`W_actor = O(CI + CK_h + P_cap*K_h*I + P_cap*K_h + C + I)`:

```text
W_obs = O(M_arch + A_b*P_cap*C + A_b*W_actor + C*I),  A_b=90.
```

This is fixed-capacity work even at `B=0` (`AUDIT:2838-2862`).

### 2. Literal plan construction

```text
COMPILE_ACTION_LOCAL_PLAN(projection, request, shape):
    allocate every fixed field of all 17 tables
    fill full F=1460 Frame axis; logical valid count = (B+1)*P*4
    inspect every F*C Frame/card opportunity
    compact applicable restrictions into IR_cap=77,098 rows
    fill full D=1,058 Decision axis; valid prefix = born cards by evidence
    fill all Z_cap=1,825 Cardinality rows and [Z_cap,50] member payloads
    logical Cardinality count = (B+1)*25
    return literal/grounded plan
```

**SOURCE FACT.** The plan allocator always constructs every table field from
static proof-derived capacities (`src/obl/obl_train/conventions/h_group/solver/plan_storage.py:58-286`).
Frame, restriction, Decision, and copy-Cardinality compilation is at
`src/obl/obl_train/conventions/h_group/solver/plan_compilation.py:76-267`.

**PROVED BOUND.** With `M_plan` the complete fixed plan-value construction:

```text
W_plan = O(M_plan + F*C + IR_cap + D + Z_cap*C).
```

The logical prefix changes counts/masks but not these array widths
(`AUDIT:2863-2887`).

### 3. Chronological Knowledge compilation

```text
COMPILE_CHRONOLOGICAL_KNOWLEDGE(boundary, request, shape):
    plan := COMPILE_ACTION_LOCAL_PLAN(...)
    root_state := initialize_solver_state(plan)
    current := solve_knowledge_frame(CURRENT_ACTOR frame at B)
    save current actor's exact-supported hand domains

    represented boundaries := [0..H]       # storage width H+1 = 73
    valid := boundary <= B
    for root_id in scalar fori_loop [0 .. sum(valid)-1]:
        if root is current target/actor:
            reuse current domains
        else:
            solve historical CURRENT_ACTOR frame
        store hand domains in fixed [73,5] output

    return plan, root state, all represented hand domains, current hand
```

**SOURCE FACT.** `_map_valid_prefix` loops only to the sum of valid rows; the
comment explicitly rejects `vmap` because it would execute copy matching for
padded rows (`src/obl/obl_train/conventions/h_group/history/interpretation.py:118-136,286-306`).

**SOURCE FACT.** The invocation count is exactly one current solve and `B`
historical solves, hence `B+1`; the current branch is reused, not solved again
(`src/obl/obl_train/conventions/h_group/history/interpretation.py:181-193,215-266`).

**PROVED BOUND.** If `W_KS_direct(B)` is one direct Knowledge solve:

```text
W_chron(B) = W_plan
             + O(D + G + H*K_h + B*K_h)
             + (B+1)*W_KS_direct(B).
```

One direct Knowledge solve includes domain preparation, bounded Cardinality
propagation, and exact copy feasibility; it is not constant work
(`AUDIT:2889-2914,3092-3180`).

### 4. Accepted clue Sources and first Source graph

```text
INSTALL_CLUE_SOURCES(plan, projection, B, transition_capacity=H):
    scan all H transition slots for prior color/rank clues
    compact them into S_src=72 canonical nonliteral Sources
    build global source_by_transition[T=89]
    return plan, reverse index, sources_within_capacity

COMPILE_SOURCE_GRAPH(boundary, B, disabled_sources, reverse_index, H):
    build successful-play prefix [H+1,C]
    create empty [H,5,...] Source lanes
    seed [H+1,...] boundary projection storage with one full projection
    for source_boundary in [0..B-1]:
        project all padded Source lanes at this boundary
        derive effective gotten/identity/blocked-Finesse geometry
        prepare clue context
        if prior active clue and not disabled:
            construct five convention Source lanes and relationships
        else:
            retain empty lanes
    project all lanes at target B once more
    derive target effective geometry
    flatten six node kinds and six edge families
    return immutable chronological graph
```

**SOURCE FACT.** One accepted clue emits at most one canonical Source row, whose
availability begins after its transition (`src/obl/obl_train/conventions/h_group/history/source_graph.py:48-98`).
Graph chronology, active-Source masking, clue-context construction, and final
dependency arrays are at
`src/obl/obl_train/conventions/h_group/history/source_graph.py:324-552`.

**SOURCE FACT.** A prior clue with an out-of-range canonical Source ID is still
considered active by the graph expression; only an in-range disabled row
suppresses it
(`src/obl/obl_train/conventions/h_group/history/source_graph.py:353-370,415-418`). This matters to overflow
semantics and must not be silently simplified.

**SOURCE FACT.** Per graph build there are exactly `B+2` calls to
`project_source_graph_boundary`: one storage seed, `B` loop calls, and one
target call. Effective geometry runs `B+1` times
(`src/obl/obl_train/conventions/h_group/history/source_graph.py:381-514`).

**PROVED BOUND.** Using `f_src=5` focus lanes and the AUDIT's fixed payload
symbols:

```text
W_sg(B) = O(M_sg0
            + (H+1)*C
            + (B+2)*M_sgp
            + (B+1)*M_geo
            + B*M_src
            + H*f_src*(k_src+e_src)).
```

The loop prefix is `B`; graph storage remains `H/H+1` shaped
(`AUDIT:2916-2955`).

### 5. Accepted historical action compilers

```text
INTERPRET_ACCEPTED_ACTIONS(...):
    roots := fixed arrays of H=72 transition coordinates
    valid[root] := root < B
    install clue Sources once
    build first Source graph once

    lax.scan root_id over all H slots:
        root_valid := accepted and actor/action in range and not No-op
        if valid:
            view := SOURCE_GRAPH_VIEW(first graph, root boundary)
            plan := COMPILE_CLUE_ACTION_PLAN(plan, accepted action)
            early := IS_EARLY_GAME(root boundary)
            plan := COMPILE_PLAY_DISCARD_ACTION_PLAN(plan, accepted action, early)
            accumulate capacity proofs

    return PreparedHistory(first graph, plan, roots, reverse index,
                           empty disabled mask, capacity proof)
```

**SOURCE FACT.** The scan always has `H` slots; only the valid branch invokes
the body (`src/obl/obl_train/conventions/h_group/history/interpretation.py:328-422`).
For each valid root, both compiler routes are called regardless of action family;
internal masks decide whether rows survive
(`src/obl/obl_train/conventions/h_group/history/interpretation.py:365-402`).

**SOURCE FACT.** The clue compiler always prepares context and runs its fixed
pipeline: Play Connections/Direct Play, physical variants, focused licenses,
Good Touch, Save Principle, Tempo, optional MCVP, branch Guards, relationships,
outputs, and their capacity proofs
(`src/obl/obl_train/conventions/h_group/rules/clues/action_plan.py:28-56,59-249,252-280`).

**SOURCE FACT.** The play/discard compiler decodes the action, classifies current
relationships, unconditionally reduces sibling clue availability, emits Play,
Prompt, Finesse, Early Game, and Trash-before-Chop licenses, and appends
historical Save-response violation licenses
(`src/obl/obl_train/conventions/h_group/rules/play_discard/plan.py:179-284`).

### 6. Early Game and sibling-clue scans

```text
IS_EARLY_GAME(target=r):
    early := true
    for transition in [0..r-1]:
        if early and transition is discard:
            expand exact actor hand masks over K_h*I
            identify cards whose every supported identity is Trash
            reconstruct ordinary chop after excluding gotten/known-Trash cards
            if discarded card is non-Trash ordinary chop: early := false
    return early
```

**SOURCE FACT.** The implementation's phase predicate is specifically “no prior
non-Trash ordinary chop discard,” consuming exact historical hand domains and
no hidden truth or later-boundary evidence
(`src/obl/obl_train/conventions/h_group/rules/play_discard/early_game.py:37-127`).

**PROVED BOUND.** Historical root `r` costs at most `O(r*K_h*I)`; all historical
roots plus current target contribute:

```text
K_h*I * (B*(B-1)/2 + B) = K_h*I*B*(B+1)/2.
```

Non-discard rows and rows after Early Game ends take cheaper branches
(`AUDIT:2960-2984`).

```text
DIRECT_QUALIFYING_CLUE_REMAINS(...):
    derive effective-gotten and blocked-Finesse-owner state once
    for action_id in [2*hand_size .. No-op-1]:
        prepare one sibling clue context
        check token/touch/authority validity
        create connections and direct Play/Save meaning
        accept iff focus exists, direct meaning exists, and clue is non-Tempo
    return OR over candidates
```

**SOURCE FACT.** The reducer does not compile an action catalogue or exact-solve
siblings (`src/obl/obl_train/conventions/h_group/rules/clues/availability.py:28-50`).
Its loop covers exactly `10*(P-1)` IDs
(`src/obl/obl_train/conventions/h_group/rules/clues/availability.py:52-157`), hence exactly
40 candidates for five players per play/discard compiler call.

**PROVED BOUND.** There are at most `B+1` play/discard compiler bodies (at most
`B` historical plus one current), so five-player sibling iterations are at most
`40*(B+1)`. For a structurally valid canonical archive where every prior root
passes the action/actor checks, this count is exactly `40*(B+1)`.

### 7. Mistaken Action fixed point

```text
RESOLVE_MISTAKEN_ACTIONS(request, immutable history, shape):
    historical_violation_possible := scan all L original licenses
    disabled := empty[S_src]
    changed := historical_violation_possible
    pass_limit := min(B+1, H+1)

    while pass < pass_limit and changed and within_capacity:
        for root_id in [0..H-1]:
            scan all F Frames to find root's ONTIC frame
            if root/frame valid:
                exact := solve_historical_action_plan(plan, disabled)
                retain satisfiable and universal rule/final Violation proof

        proven := valid AND in range AND capacity AND satisfiable
                  AND universally final-Violating
        direct nodes := Convention Application / Derived Belief nodes owned by proven roots
        propagate dependency retraction through full graph for six runtime passes
        map affected transitions to valid nonliteral canonical Sources
        updated_disabled := disabled OR newly_disabled
        changed := updated_disabled != disabled

    capacity_success requires terminal equality (not changed)
    publish final Mistaken Action rows over global T=89
    return final proof snapshot, disabled Sources, work, capacity
```

**SOURCE FACT.** Historical roots, plan, and first graph are immutable. Each
pass disables all newly proven Sources simultaneously, and only the disabled
mask grows (`src/obl/obl_train/conventions/h_group/history/fixed_point.py:1-6,336-430`).

**SOURCE FACT.** A root is proven Mistaken only when it is valid/in-range,
the exact solve fits capacity, at least one compatible interpretation exists,
and the final hierarchy violates universally
(`src/obl/obl_train/conventions/h_group/history/fixed_point.py:82-99,242-320`).

**SOURCE FACT.** Direct retraction begins only at Convention Application and
Derived Belief nodes for proven transitions. Dependency closure is propagated
over the immutable graph; only valid nonliteral canonical Source rows can enter
the disabled mask
(`src/obl/obl_train/conventions/h_group/history/fixed_point.py:159-239`). Literal
and Grounded facts are not disabled
(`src/obl/obl_train/conventions/h_group/history/fixed_point.py:1-6,237-239`).

**SOURCE FACT.** The runtime calls the dependency pass exactly
`len(SourceNodeKind)=6` times per executed fixed-point pass
(`src/obl/obl_train/conventions/h_group/history/fixed_point.py:193-208`;
`src/obl/obl_train/conventions/h_group/history/source_types.py:13-21`).

**PROVED BOUND.** Let `h_t` be valid historical exact solves in pass `t`:

```text
0 <= p(B) <= B+1
0 <= h_t <= B
n_hist = sum_t h_t <= B*p(B) <= B*(B+1).
```

Per executed pass, fixed setup includes `H*F` Frame matching, `H*N_cls` proof
storage, and fixed graph/reverse-index retraction work, in addition to
`h_t` exact solves. The complete scalar envelope is:

```text
W_retract = O(H*f_src*(k_src+e_src) + T + S_src)

W_fp(B) = O(L + S_src + 2*H*N_cls + T*N_cls
            + p(B)*(H*F + B*X_hist(B) + H*N_cls + W_retract)).
```

This does not imply all `B` roots solve on every pass and is not a wall-clock
model (`AUDIT:2985-3039`).

### 8. Current preparation and compilation

```text
PREPARE_CURRENT_ACTION(final disabled mask):
    rebuild complete Source graph once with final disabled Sources
    materialize one current Source view
    scan current Early Game prefix of length B
    return history with second graph, view, early flag

COMPILE_CURRENT_ACTION_PLAN(selected action):
    run clue compiler once
    run play/discard compiler once (and therefore all 40 sibling clues)
    return finalized plan and aggregate capacity proof
```

**SOURCE FACT.** These are unconditional source-level calls for the selected
action (`src/obl/obl_train/conventions/h_group/history/interpretation.py:439-533`).

**PROVED BOUND.** Current preparation/compilation is:

```text
W_current_prepare_compile(B)
  = O(W_sg(B) + W_view + B*K_h*I + M_clue + M_pd).
```

## Fixed-capacity versus logical-prefix loops

| Stage | Actual represented loop/axis | Logical valid work |
|---|---|---|
| Projection suffix masking | Full 90 boundaries and 89 transitions | Evidence suffix zeroed |
| Actor preparation | `vmap` exactly 90 rows | Rows `0..B` valid |
| Frame construction | Full `F=1460` values | `20*(B+1)` Frames in 5p |
| Restriction discovery | Exactly `F*C=73,000` opportunities; fixed 77,098 output | Only born/relevant cards valid |
| Cardinality construction | Full 1,825 rows with 50 members | `25*(B+1)` rows valid |
| Chronological Knowledge | Scalar loop of exactly `B+1` represented rows | Exactly `B+1` solves including current |
| Source installation | Fixed `H=72` transition scan and global `T=89` reverse map | At most `B` clue Sources |
| Source graph chronology | Dynamic `B` source-boundary loop | Fixed `H/H+1` storage |
| Accepted compilation | Fixed `H=72` `lax.scan` | At most `B` compiler bodies |
| Historical Early Game | One dynamic prefix `0..r-1` per valid root | Triangular total `B(B-1)/2` |
| Current Early Game | Dynamic prefix `0..B-1` | Adds `B` |
| Sibling clue reduction | Exactly 40 candidate IDs per compiler call | One Boolean result |
| Fixed-point roots | Exactly `H=72` root iterations per pass | At most `B` exact solves/pass |
| Fixed-point Frame lookup | Full `F=1460` mask per root | One ONTIC frame selected if present |
| Retraction propagation | Exactly six full node/edge passes per fixed-point pass | Monotone disabled Source mask |
| Source/Mistaken publication | Fixed Source `72` and global transition `89` axes | Valid roots/Sources masked |

Sources: `AUDIT:3859-3889`; the stage owners cited above.

## Exact invocation ledger

Let `v <= B` be historical roots passing the actor/action/No-op gate and `p=p(B)`.
For a valid canonical accepted-action archive, normally `v=B`; the source gate
still makes `v<=B` the unconditional statement.

| Operation | Exact or bounded invocation count per selected evaluation |
|---|---:|
| Observer projection | exactly 1 |
| Prepared actor body | exactly 90 mapped rows |
| Literal plan construction | exactly 1 |
| Direct Knowledge solves in chronology | exactly `B+1` |
| Source installation | exactly 1 |
| Source-graph compiler | exactly 2 |
| Full boundary projections inside both graph builds | exactly `2*(B+2)` |
| Effective-geometry derivations inside both graphs | exactly `2*(B+1)` |
| Accepted root scan slots | exactly 72 |
| Historical Source views | exactly `v` |
| Current Source views | exactly 1 |
| Historical clue compilers | exactly `v` |
| Historical play/discard compilers | exactly `v` |
| Current clue compiler | exactly 1 |
| Current play/discard compiler | exactly 1 |
| Early Game calls | exactly `v+1` |
| Five-player sibling clue candidate bodies | exactly `40*(v+1)` |
| Mistaken loop bodies | exactly runtime `p`, `0<=p<=B+1` |
| Root slots examined within fixed point | exactly `72*p` |
| Full Frame-row match tests within fixed point | exactly `72*1460*p` vector entries |
| Dependency propagation passes | exactly `6*p` full node/edge passes |
| Historical narrow exact solves in fixed point | `n_hist=sum h_t <= B*p <= B(B+1)` |
| Current narrow exact solve | exactly 1 |

**INFERENCE.** Eliminating only history replay cannot make the current no-history
path cheap: fixed preparation, full plan construction, two graph builds, the
current compilers/sibling reducer, and current exact solve all remain at `B=0`.
This inference identifies surviving work, not its measured share of latency.

## Combined scalar-work decomposition

**PROVED BOUND.** The audited source-call decomposition is:

```text
W_turn(B) = W_obs
            + W_chron(B)
            + W_history(B)
            + W_fp(B)
            + W_current_prepare_compile(B)
            + X_current(B)
            + O(1)
```

where:

```text
W_history(B) = O(H + S_src + T
                 + W_sg(B)
                 + B*(W_view + M_clue + M_pd)
                 + K_h*I*B*(B-1)/2)
```

and an ownership-preserving expansion is:

```text
W_turn(B) =
    W_obs
    + W_plan + O(D+G+H*K_h+B*K_h)
    + (B+1)*W_KS_direct(B)
    + 2*W_sg(B)
    + O((B+1)*(W_view+M_clue+M_pd))
    + O(K_h*I*B*(B+1)/2)
    + O(H+S_src+T + L+S_src+2*H*N_cls+T*N_cls)
    + O(p(B)*(H*F+H*N_cls+W_retract))
    + O(B*p(B)*X_hist(B))
    + X_current(B).
```

`X_hist` and `X_current` contain the separate narrow exact solver's Decision,
Semantic Cell, physical witness, propagation, and matching searches. Their
search dimensions can multiply, but scalar Big-O is not a JAX wall-clock model
(`AUDIT:3294-3546`).

## No-history `B=0` path

At Turn 0, source establishes:

```text
B = 0
p(0) = 0
n_hist = 0
v = 0
historical Early Game inspected transitions = 0
```

The complete surviving path is:

1. **SOURCE FACT:** one projection and all 90 prepared actor rows.
2. **SOURCE FACT:** one complete 17-table literal plan.
3. **SOURCE FACT:** one current direct Knowledge solve; represented-prefix row
   zero reuses it, so there is no historical solve.
4. **SOURCE FACT:** one Source installation scanning 72 slots and building an
   89-transition reverse map.
5. **SOURCE FACT:** first Source graph with two full boundary projections
   (storage seed and target) and one effective-geometry derivation.
6. **SOURCE FACT:** fixed 72-slot accepted-action scan, all invalid; no historical
   view or compiler body.
7. **SOURCE FACT:** fixed Mistaken setup and final publication, but zero loop
   bodies because no historical Violation license is possible.
8. **SOURCE FACT:** second Source graph, again two full projections and one
   effective-geometry derivation.
9. **SOURCE FACT:** one current Source view and an empty current Early prefix.
10. **SOURCE FACT:** one clue compiler and one play/discard compiler, including
    exactly 40 sibling clue candidates.
11. **SOURCE FACT:** one current narrow exact solve and Boolean projection.

**INFERENCE.** The supplied 10.923-second Turn 0 cannot be attributed to
historical exact solves, accepted historical compiler bodies, triangular Early
Game history, or Mistaken fixed-point passes. Static source does not identify
which surviving stage dominates (`AUDIT:3548-3592`).

## Persistent, ephemeral, rebuild, and invalidation ledger

### Persistent across a nonterminal turn

**SOURCE FACT.** `HGroupLaneState` has exactly one field: the immutable
generation-scoped archive (`src/obl/obl_train/conventions/h_group/replay/__init__.py:44-52`).
The production wrapper separately retains raw authority state and this lane
(`src/obl/obl_train/conventions/h_group/wrapper.py:19-24,142-148`).

The archive retains:

- topology/generation counters and valid boundary prefix;
- public boundary chronology, hands by Stable Card ID, zones/owners/slots;
- born-card registry, omniscient physical identities, and draw order;
- accepted actions, public outcomes, touched cards, and literal focus;
- Grounded Repairs;
- remembered observer domains, literal gotten, and literal clue domains.

Source: `src/obl/obl_train/conventions/h_group/replay/state.py:196-300`.

**SOURCE FACT.** Static Python wrapper configuration retains the MCVP option.
`_action_runtime_shape` retains only immutable shape metadata in an
`lru_cache(maxsize=4)`; its cache rows remain zero. It does not retain an
archive-dependent plan or answer
(`src/obl/obl_train/conventions/h_group/wrapper.py:36-51`;
`src/obl/obl_train/conventions/h_group/solver/capacities.py:225-255`).

### Ephemeral and rebuilt on every selected action

Every item below is absent from `HGroupLaneState` and rebuilt:

- selected request;
- Observer Replay Projection and all 90 prepared actor rows;
- empty/literal plan and chronological `B+1` Knowledge solutions;
- installed clue Sources and transition reverse index;
- first graph, accepted clue/play/discard meanings, and root descriptors;
- Mistaken proof state and disabled Source mask;
- second graph and current Source view;
- current clue/play/discard meanings;
- per-exact-solve compact license table, relevance closure, sorted Decisions,
  Decision/Semantic/witness continuation, and Knowledge/Cardinality cache;
- final Follow/Violation after it is consumed for this action.

Sources: `AUDIT:3942-4008`; `src/obl/obl_train/conventions/h_group/projections/selected.py:99-149`.

**SOURCE FACT.** Within one call, values are reused: the prepared boundary feeds
all stages; the literal plan is extended; the first graph/accepted plan remain
immutable across Mistaken passes; the disabled mask grows monotonically; the
second graph/view feeds both current compilers. This is value reuse, not
cross-turn retention (`AUDIT:3974-4008`).

### Advancement and invalidation

**SOURCE FACT.** On a nonterminal step, classification uses the pre-transition
archive, then authority advances, and `CanonicalReplay.advance` appends the
accepted transition to a new immutable archive
(`src/obl/obl_train/conventions/h_group/wrapper.py:89-107,120-148`;
`src/obl/obl_train/conventions/h_group/replay/__init__.py:125-137`).

**INFERENCE.** There is no semantic-cache invalidation protocol because no
semantic continuation is retained. Any changed archive prefix or admitted
Grounded Repair is naturally reflected by rebuilding all semantic intermediates
from the new archive. A retained redesign would need a proved invalidation rule
for every state item above; current source supplies no such rule.

**SOURCE FACT.** On terminal, production returns a newly reset authority and a
new Archive Generation, not the constructed terminal `advanced_lane`
(`src/obl/obl_train/conventions/h_group/wrapper.py:100-148`).

**SOURCE FACT.** Each historical/current exact solve creates a fresh request-local
Knowledge cache. With zero rows, lookups cannot hit, stores retain no answers,
and historical roots/passes do not share solver continuation (`AUDIT:4030-4055`;
`src/obl/obl_train/conventions/h_group/solver/capacities.py:80-90,225-249`).

## Observer privacy contract in this path

1. **SOURCE FACT:** Selected evaluation sets `target_boundary == evidence_boundary
   == archive.transition_count` and perspective to the current actor
   (`src/obl/obl_train/conventions/h_group/projections/selected.py:134-142`;
   `src/obl/obl_train/conventions/h_group/replay/__init__.py:204-220`).
2. **SOURCE FACT:** The archive may retain omniscient identity/draw facts, but
   `ObserverReplayProjection` has neither field; it carries packed candidate
   masks only (`src/obl/obl_train/conventions/h_group/replay/projection.py:43-129`).
3. **SOURCE FACT:** The outer observer's final card domains combine literal
   clue domains, remembered visible identities, and evidence-bounded Grounded
   Repairs, never convention assumptions
   (`src/obl/obl_train/conventions/h_group/replay/projection.py:132-181`).
4. **SOURCE FACT:** For each historical actor/checkpoint/card, a card visible to
   that actor uses the selected outer observer's checkpoint domain; the actor's
   own hidden card uses their literal domain. Archive-wide per-player omniscient
   remembered identities are expressly not consulted
   (`src/obl/obl_train/conventions/h_group/replay/projection.py:259-287`).
5. **SOURCE FACT:** Checkpoints after evidence and transitions at/after evidence
   are zero-filled
   (`src/obl/obl_train/conventions/h_group/replay/projection.py:184-225,289-357`).
6. **SOURCE FACT:** Historical Knowledge solves use the actor-relative
   `CURRENT_ACTOR` frame and exact-supported hand domains, never hidden scalar
   physical identities (`src/obl/obl_train/conventions/h_group/history/interpretation.py:195-284`).
7. **SOURCE FACT:** Source creation uses observer-safe prepared domains:
   literal-owner domains for Prompt ownership and clue-source visible domains
   for Finesse (`src/obl/obl_train/conventions/h_group/history/source_graph.py:258-321`).
8. **SOURCE FACT:** Early Game consumes the exact historical actor hand result,
   prepared at that boundary, and cannot consult later or hidden evidence
   (`src/obl/obl_train/conventions/h_group/rules/play_discard/early_game.py:37-110`).

**INFERENCE.** A replacement that keys only on public physical chronology but
drops outer-observer/historical-actor domain coordinates would merge states the
current observable contract keeps distinct. Conversely, caching omniscient
archive identities into semantic results would violate this privacy boundary.

## Capacity and exactness qualifications

### Proof-derived fixed shapes

**SOURCE FACT.** Runtime table shapes are copied from reviewed offline emission
proofs, and selected/profiled paths share them
(`src/obl/obl_train/conventions/h_group/solver/capacities.py:1-5,117-255`).
Tests assert all four topologies, equality with independently computed row
minima, and fixed-point capacity bounds
(`tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py:18-100`).

**INFERENCE.** These tests justify the declared supported emission domain; they
do not turn runtime capacity bits into impossible values for malformed inputs or
future rule changes. Exactness claims must retain the same supported-domain
qualification.

### Capacity bits and where they flow

**SOURCE FACT.** `install_clue_sources` returns `within_capacity`; every
historical Source view and compiler adds its own proof into
`PreparedHistory.within_capacity`
(`src/obl/obl_train/conventions/h_group/history/source_graph.py:68-98`;
`src/obl/obl_train/conventions/h_group/history/interpretation.py:338-435`).

**SOURCE FACT.** Fixed-point historical exact-solve capacity is used to prove a
root and to continue passes. A still-changing state at the pass limit is marked
capacity failure (`src/obl/obl_train/conventions/h_group/history/fixed_point.py:82-99,392-469`).

**SOURCE FACT / CAVEAT.** The fixed point initializes its capacity state to
`True`; it does not conjoin `history.within_capacity`. `_classify_action_plan`
discards the fixed point's returned capacity Boolean
(`src/obl/obl_train/conventions/h_group/history/fixed_point.py:440-469`;
`src/obl/obl_train/conventions/h_group/projections/selected.py:59-66`).

**SOURCE FACT / CAVEAT.** Current preparation/compiler capacity is accumulated
into `finalized.within_capacity`, but selected classification never reads it
(`src/obl/obl_train/conventions/h_group/history/interpretation.py:515-533`;
`src/obl/obl_train/conventions/h_group/projections/selected.py:67-92`).

**SOURCE FACT / CAVEAT.** Historical exact solving returns compact-license
capacity and the fixed point consumes it. Current `classify_action_plan`
discards `_prepare_action_plan`'s corresponding Boolean
(`src/obl/obl_train/conventions/h_group/solver/solve.py:670-708,719-749`).

**SOURCE FACT.** Zero Knowledge-cache capacity is exact uncached work, not an
approximation (`src/obl/obl_train/conventions/h_group/solver/capacities.py:80-90`).

**INFERENCE.** For inputs inside the proven capacities, discarded overflow bits
should remain false by the offline proof. A replacement must either preserve
those same proved bounds or expose equivalent failure behavior; treating ignored
bits as a general runtime guarantee would overstate current evidence.

## Source/test concordance

| Required observable | Owning source | Read-only test/corpus evidence | What the test establishes; limit |
|---|---|---|---|
| Selected and profiler share one prepared boundary | replay projection/preparation | `tests/obl/obl_train/conventions/h_group/test_replay_architecture.py:48-74` | Tree equality at one boundary; not exhaustive chronology. |
| No selected action-catalogue axis | selected call path | `test_replay_architecture.py:108-127` | Closed JAXPR lacks global `MAX_ACTIONS`; sibling reducer remains scalar/fixed. |
| Hidden authority/overlay fields cannot affect preparation | projection privacy boundary | `tests/obl/obl_train/conventions/h_group/test_canonical_replay.py:337-365` | Observer-equivalent hidden variants equal; visible control differs. |
| Later evidence cannot leak backward | suffix masking | `test_canonical_replay.py:368-384` | Boundary-zero preparation unchanged after later clue. |
| Grounded Repair is boundary/card scoped | observer domains | `test_canonical_replay.py:240-305` | Repair narrows only eligible card/boundary and invalid scope is rejected. |
| Stable cards and current hidden truth do not alter selected meaning | preparation/chronological frames | `tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py:562-618` | Two observer-equivalent post-compaction decks classify equally. |
| Hidden duplicate truth does not disable a clue Source | Source graph/fixed point | `test_workflow_scenarios.py:823-851` | Unprovable hidden mistake remains trusted in one scenario. |
| Early clue vetoes opening chop discard | Early Game + sibling reducer | `test_workflow_scenarios.py:749-774` | Turn-0 discard is Violation when a qualifying clue remains. |
| Exact correlated Trash discard does not end Early Game | chronological exact hand domains + Early scan | `test_workflow_scenarios.py:1285-1339` | Known-Trash discard preserves the later veto in one long history. |
| Source-dependent response retracts after history changes | first graph, fixed point, second graph | `test_workflow_scenarios.py:1709-1752` | Selected/profiler parity after candidate/dependent-application retraction. |
| Historical blind play can be published Mistaken | fixed-point proof publication | `test_workflow_scenarios.py:1791-1818` | Profiler reports one past Mistaken Action in a concrete history. |
| Static capacities cover topology/emission domain | capacities and offline oracle | `tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py:18-100` | Topology/table/fixed-point bounds; not runtime latency or arbitrary future rules. |
| Relationship identity is stable | Source relationship identity | `test_replay_architecture.py:24-45` | Creation coordinates reproduce relationship and obligation IDs. |

## Audit reconciliation and discrepancies

### Confirmed AUDIT corrections

- **SOURCE FACT:** Turn iterations occur in one lowered/compiled profiler
  `lax.while_loop`; no per-turn recompilation (`AUDIT:883-939`).
- **SOURCE FACT:** Exactly two graph compiler calls, not one per Mistaken pass
  (`AUDIT:4009-4028`).
- **SOURCE FACT:** Chronological Knowledge solves `B+1` frames, not padded
  `H+1` matching solves (`AUDIT:2863-2914`).
- **SOURCE FACT:** Accepted compilation scans `H` roots but enters at most `B`
  bodies; both compiler families run inside a valid body (`AUDIT:2916-2955`).
- **SOURCE FACT:** Early Game creates triangular prefix work; sibling clues are
  fixed semantic reductions, not sibling exact solves (`AUDIT:2956-2984`).
- **SOURCE FACT:** Selected Knowledge cache width is zero and no cross-turn
  semantic continuation exists (`AUDIT:3892-4055`).
- **SOURCE FACT:** Turn 0 contains no historical solve/fixed-point body but does
  retain severe current/fixed-shape work (`AUDIT:3548-3592`).

### Discrepancy review

**SOURCE FACT.** No discrepancy was found between AUDIT §§6–11 and the traced
runtime owners for call order, loop axes, invocation counts, retention, privacy,
or five-player capacities.

One adjacent proof/test wording mismatch should remain visible:

- Runtime `SourceNodeKind` has six kinds and `_dependent_source_nodes` executes
  exactly six propagation loop bodies (`source_types.py:13-21`;
  `src/obl/obl_train/conventions/h_group/history/fixed_point.py:193-208`). This
  agrees with `AUDIT`'s six-pass scalar-work
  count (`AUDIT:1924-1933,3012-3015`).
- The offline oracle prose says “five ordered semantic node kinds,” returns a
  dependency propagation bound of 5, and the capacity test expects 5
  (`tests/obl/obl_train/conventions/h_group/capacity_proof_oracle.py:322-340`;
  `tests/obl/obl_train/conventions/h_group/test_capacity_proofs.py:79-100`).
- **INFERENCE:** five may mean the maximum number of dependency edges between
  six ordered kinds, while six is the runtime iteration count. The oracle's
  wording itself says “kinds,” so the two quantities are not cleanly named. This
  dossier does not choose or repair an interpretation.

## Dossier conclusions

1. **SOURCE FACT:** The persistent model is physical replay, not incremental
   semantics. All convention and solver state is request-local.
2. **SOURCE FACT:** Observer preparation is a full 90-row privacy-preserving
   transform even at `B=0`; chronological Knowledge alone uses a logical prefix.
3. **SOURCE FACT:** Historical compilation is a fixed 72-slot scan with at most
   `B` bodies, two masked compiler routes per body, triangular Early Game scans,
   and 40 five-player sibling clue reductions per play/discard compiler call.
4. **SOURCE FACT:** Mistaken resolution is a monotone disabled-Source fixed point
   over one immutable first graph; historical exact search can be invoked up to
   `B*(B+1)` times, but graph compilation remains exactly twice per turn.
5. **SOURCE FACT:** The second graph is necessary in current dataflow because it
   replays chronology after final Source disabling; it feeds the only current
   Source view and current compilers.
6. **INFERENCE:** Any exact redesign must preserve historical actor privacy,
   Source provenance/retraction, exact hand domains used by Early Game, and the
   distinction between fixed structural axes and logical prefixes. Retaining
   semantic state would be a new architecture requiring proved invalidation,
   not a cache already latent in the current lane.
