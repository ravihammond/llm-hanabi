# Exact selected-action HSM: common research problem packet

Status: frozen Phase-4 research input, not an algorithm recommendation.

This packet fixes the problem that every formulation and literature-search
agent must solve. A formulation may replace the representation, evaluation
order, or retained state. It may not weaken these inputs, outputs, semantic
invariants, capacity qualifications, or benchmark boundaries. Lens-specific
packets must reproduce or explicitly import every numbered field below.

## 0. Evidence labels and authority

- **SOURCE FACT** means directly established by repository sources or the
  canonical audit.
- **PROVED BOUND** means a derivation whose assumptions are stated here.
- **MEASURED** means supported by linked raw measurements with the stated
  benchmark boundary.
- **INFERENCE** means a source-grounded conclusion still requiring validation.
- **HYPOTHESIS** means a candidate research direction.

Role-specific repository authorities:

1. `docs/h-group/*.md` is normative for intended H-Group convention prose.
2. `CONTEXT.md` owns canonical HSM vocabulary, the observer/evidence contract,
   and explicit configured meanings, while preserving recorded conflicts with
   the guides.
3. ADR-0024 owns the selected-action operation and workflow boundary.
4. `docs/reference/hsm-runtime-complexity-audit.md` (`AUDIT`) is canonical for
   the present runtime, capacities, execution topology, and evidence limits.
5. Current protected HSM source/tests are a read-only concrete oracle where
   they agree with the semantic contract.
6. `third_party/willflame-bot/**` supplies possible patterns only; it is not a
   correctness oracle and is GPLv3.

Use these reviewed local concordances rather than a loose summary:

- `../evidence/conventions/semantic-matrix-review.md`;
- `../evidence/current/reconciled-review.md`;
- `../evidence/current/replay-history-dossier.md`;
- `../evidence/current/exact-solver-dossier.md`;
- `../evidence/current/jax-topology-dossier.md`.

Return to the owning source and the relevant `AUDIT` section before asserting
that current work has been removed or semantics preserved.

## 1. Title

**Online exact observer-relative selected-action classification for
five-player H-Group Hanabi.**

Each lens packet must add a distinct subtitle naming its mathematical model.

## 2. Plain-English problem statement

At Replay Boundary `B`, after exactly `B` accepted transitions and before the
candidate transition `B`, an observer sees only information permitted at that
coordinate. Boundary zero follows the initial deal and precedes the first
action. H-Group conventions
can attach literal, grounded, remembered, and convention-derived meanings to
stable physical cards; explanations can depend on earlier explanations and
can be retracted when an earlier action is proved Mistaken. Given one
authority-legal candidate action for the current player, determine exactly
whether all feasible convention interpretations mark it Follow and whether
at least one feasible interpretation marks it Violation, after hierarchy
reduction in which an applicable Violation suppresses Follow within a world.

The replacement must do this as an online, statically shaped JAX computation.
It should retain proved semantic state across turns and process the small new
public event, rather than reconstructing all earlier work. It must still
produce exactly the current observable pair for the declared, source-resolved
semantic scope, preserve in-game symbolic ambiguity inside the exact feasible-
world model, and enforce joint physical feasibility and exact deck-copy
constraints. Unresolved authority conflicts remain explicit scope, parameters,
and limitations; they do not become extra runtime worlds unless an authority
defines that parameterization.

This is not the action-selection problem. It classifies an arbitrary selected
authority-legal action. It is also not independent per-card belief inference:
correlations between convention explanations and physical identities matter.

## 3. Formal input

At selected boundary `B`, the logical input is:

```text
Input(B) = (
  topology: static num_players=5 and fixed runtime capacities,
  generation: reset identity,
  selected_outer_observer: current actor at boundary B,
  evidence_boundary: B,
  historical coordinates keyed by (historical_boundary, historical_actor),
  public physical history through boundary B,
  observer-safe literal and remembered evidence through B,
  grounded repairs through B,
  accepted action/outcome/touch/focus facts for roots 0..B-1,
  convention configuration including mcvp_enabled,
  selected_action_id: one authority-legal canonical action,
  exact generation-tagged derived candidate state from boundary B-1,
  including update history, overflow status, and repair-invalidation status
)
```

The protected current operation has the narrow signature:

```text
evaluate_selected_action(
    lane: HGroupLaneState,
    selected_action_id: scalar Canonical Action ID,
    num_players: static topology,
    mcvp_enabled: static Boolean = false,
) -> FollowViolation(follows: bool, violates: bool)
```

**SOURCE FACT.** Request and evidence boundaries both equal the pre-transition
archive `transition_count`; the perspective is the actor at that boundary.
The selected action has already passed authority legality. The two Boolean
outputs are stopped-gradient values. See `AUDIT` §§6.1, 7.1, and 11.

Private omniscient archive facts may be used only to advance physical public
state or construct an observer-safe projection. They may not leak into an
owner-relative explanation or feasibility query.

**SOURCE FACT.** Historical semantic domains are keyed by generation, selected
outer observer, evidence boundary, historical boundary, historical actor, and
Stable Card. For a card visible to the historical actor, use the selected outer
observer's evidence-bounded checkpoint domain. For the historical actor's own
hidden card, use that actor's literal clue domain. Intersect both with boundary-
scoped Grounded Repairs. Zero checkpoint rows after the evidence boundary and
transition rows at or after it. Never consult archive-wide omniscient remembered
identities or later convention conclusions. Retained derived state is never a
new evidence authority.

## 4. Online updates between turns

An accepted transition supplies a bounded event:

```text
Delta(B -> B+1) = (
  action kind/actor/target/value/touch geometry,
  played or discarded Stable Card and public revealed identity if any,
  draw/birth/owner/slot movement,
  stack/discard/token/life/final-round changes,
  literal gotten-domain changes,
  observer-memory checkpoint changes,
  any grounded repair accepted at this transition
)
```

Required pre-transition query and subsequent accepted update:

```text
answer[B] = QUERY_EXACT(S[B], selected_action_id[B])
if that authority-legal action is accepted:
    S[B+1] = UPDATE_EXACT(S[B], Delta(B -> B+1))
```

The algorithm may eagerly update all five observers or lazily process a fixed
bounded backlog before an observer's next query. That required work remains
inside the timed selected-action boundary unless it is demonstrably shared,
pre-game preprocessing independent of runtime data.

Generation reset must invalidate every semantic cache entry. A Grounded
Repair targeting earlier evidence must have a proved bounded invalidation or
an exact fallback whose measured worst case remains below the hard gate.

## 5. Required output and exact quantifiers

For the set `W` of retained, jointly feasible final worlds after convention
hierarchy reduction, return:

```text
follows  = (W != empty) and for_all w in W: final_follow(w)
violates = exists w in W: final_violation(w)
```

If `W` is empty, both values are false. Within one world, a surviving
Violation suppresses Follow. Across worlds, Follow is universal and Violation
is existential. The complete source hierarchy and capacity behavior—not this
two-line expression alone—define which contributions survive.

Equivalent counterexample queries are permitted when proved:

```text
sat        = SAT(Phi)
bad_follow = SAT(Phi and not final_follow)
violation  = SAT(Phi and final_violation)
follows    = sat and not bad_follow
violates   = violation
```

For the current historical Mistaken predicate, a positive root proof is an
exact satisfiable universal Violation query, subject to current capacity and
continuation rules. A candidate must derive, not assume, an equivalent
counterexample encoding.

No diagnostic, note, explanation, or chosen action is part of the observable
selected-action output. Such state is nevertheless semantically required if
later answers depend on it.

## 6. Five-player capacity bounds

The current supported topology has these audited fixed axes:

| Symbol / coordinate | Value | Meaning |
| --- | ---: | --- |
| `P`, `P_cap` | 5, 5 | live and padded players |
| `K_live`, `K_h` | 4, 5 | live five-player hand and fixed HSM slot width |
| `I`, `C` | 25, 50 | identities and Stable Card/copy-slot axes |
| `H`, `H+1` | 72, 73 | historical transition/boundary capacity |
| `T`, `A_b` | 89, 90 | archive transition/boundary capacity |
| canonical actions / No-op | 49 / 48 | padded space includes No-op; selected seam receives a legal non-No-op |
| clue identity lanes | 5 | clue-compatible singleton lanes |
| Source-view relationships | 50 | compact relationship rows |
| compact selected licenses `L_s` | 181 | root/action license rows |
| direct predicate width | 4 | live hand width |
| selected Knowledge / residual-merge cache | 0 / 0 | no Knowledge rows; merge cache is unused by selected solving |
| hierarchy classifier rows `N_cls` | 9 | output reducers |

Current full-plan table capacities are:

| Table | Rows | Table | Rows |
| --- | ---: | --- | ---: |
| Decisions `D_cap` | 1,058 | Guards `G_cap` | 112 |
| Knowledge Frames `F_cap` | 1,460 | Identity Restrictions `IR_cap` | 77,098 |
| Cardinalities `Z_cap` | 1,825 | Focused Interpretations | 288 |
| Play Connections | 288 | Play Prerequisites | 1,152 |
| Witnesses | 576 | Obligations | 576 |
| Progress | 288 | Action Licenses `L` | 19,862 |
| Sources `S_src` | 72 | Provenance `V_cap` | 3,600 |
| Output Contributions | 2,785 | Physical Predicate Sets `PS_cap` | 3,360 |
| Predicate Formulas `Phi_cap` | 400 |  |  |

Nested payloads include `[Z_cap,50]` cardinality members, `[L,5]` references,
`[V_cap,4]` parents, and `[PS_cap,5,20]` atoms. These are current
storage ceilings, not a requirement that a redesign allocate the same tables.
Any smaller capacity must be proved sufficient for the exact supported scope.

Useful variable-capacity symbols:

- `B <= H`: prior accepted actions;
- `p(B) <= B+1`: current Mistaken loop bodies;
- `IR`, `Z`: logical valid Identity Restriction and Cardinality row counts;
- `E`: relevant Decision variables, with domain `d[i] <= 32`;
- `R`: distinct Stable Cards in a selected Semantic Partition;
- `q[ell,i] <= I`: predicate-equivalent cells for card `i` at leaf `ell`;
- `Z=(B+1)I` in current literal cardinality emission;
- `n_hist <= B*p(B) <= B(B+1)`: historical narrow exact solves.

**Capacity qualification.** Current selected output discards or fails to
conjoin some internal `within_capacity` bits, and current fixed shapes are not
a mathematical unbounded exactness proof. A replacement must preserve the
observable current behavior on supported capacity-fitting inputs and must make
its own overflow behavior explicit. It may improve capacity handling only as
a separately specified semantic change, not silently.

## 7. Exact semantic invariants

Every proposal must map its state and transitions to all of these invariants.
The complete 29-family matrix and 20 discrepancy entries live in
`../evidence/conventions/semantic-matrix-review.md`.

### 7.1 Physical and observer substrate

1. Five suits and exact per-identity multiplicities `3,2,2,2,1` for ranks
   1–5; stack legality, public discards, tokens, lives, and final round.
2. Stable Card identity preserves meanings, clues, sources, and obligations
   through slot shifts; slot 0 is oldest/rightmost.
3. A player's own physical identities are not observer evidence. Teammate
   cards, public reveals, clue geometry, stacks, discards, and public actions
   are visible at the correct historical boundary.
4. Historical replay may use only facts visible or remembered at that boundary;
   later reveals, draws, and convention conclusions must not leak backward.
   Its exact key is `(generation, selected outer observer, evidence boundary,
   historical boundary, historical actor, Stable Card)`. Visible historical-
   actor cards use the selected outer observer's checkpoint domain; that actor's
   hidden cards use their literal domain; both intersect boundary Grounded
   Repairs and masked suffixes.
5. Literal clue value/touches and grounded repairs are distinct from
   convention-derived meanings; teaching `Info:` fields are never evidence.
6. Physical feasibility is joint across cards and exact copies. Per-card
   supported masks cannot be treated as an independent Cartesian product.

### 7.2 Meanings, focus, and persistent causal state

7. Focus is computed deterministically from the pre-clue hand: leftmost
   retouch if no new touch; the only new card; pre-clue chop among multiple
   new cards; otherwise leftmost new card. Finessed-as-gotten affects novelty.
8. Play and Save explanations may coexist and retain reason/source provenance;
   a side touch does not inherit the focus's direct meaning.
9. Delayed Play, Prompt, and Finesse retain identity-correlated, ordered
   prerequisites and target alternatives. Readiness is not independent per
   identity/card.
10. Prompt candidate order is left-to-right with no skipping; current and
    waiting status follows Stable Cards across slot movement.
11. Finesse uses an unclued, unpromised matching card and can create a blind
    obligation; documented Prompt precedence and recipient cases apply.
12. Accepted-action history, Source dependencies, and provenance determine
    which Convention Applications survive. Retraction must propagate through
    dependencies without retaining a conclusion whose support disappeared.
13. Mistaken Action proof disables Convention/Derived-Belief Sources under
    current chronological, capacity, and fixed-point semantics. Literal and
    grounded facts are not retracted as convention sources.

### 7.3 Rule families and reduction

14. Exact focus/Play/Delayed-Play, Save, 5-Save, 2-Save, Critical-Save,
    Good-Touch, Save-Principle, Prompt, Finesse, Early-Game, MCVP/Tempo, and
    documented strategy applicability must be represented at source strength.
15. Chop is rightmost unclued; known clued Trash precedes ordinary chop
    discard; all-clued and known-Trash intersections remain an explicit source
    ambiguity rather than an invented rule.
16. A 5 Save uses rank 5 and a qualifying pre-clue chop. A 2 Save observes
    visible-copy/double-chop conditions. Critical Save means final
    not-yet-discarded copy and excludes the documented 5 case.
17. Good Touch separates focus value from each side touch; duplicate/exhausted
    and known-Trash wording is preserved with the recorded ambiguity.
18. Save Principle urgency, prior discard option, already gotten status, and
    supported focus meaning are all evaluated. It does not erase an applicable
    Good-Touch Violation; within-world violation wins.
19. Early Game and MCVP behavior must be parameterized or scoped according to
    a declared authority because the guides and `CONTEXT.md` disagree. Never
    silently select a predicate or promote advisory prose to a violation.
20. Deterministic tie-breaking, convention priority, meaning constraints,
    Decision/Guard effects, Semantic Cell equivalence, and fixed-capacity
    behavior must match the protected oracle wherever the contract is closed.
21. Every structurally valid Convention Application is TRUE in all represented
    worlds, FALSE in none, or UNRESOLVED in some. UNRESOLVED is neither a
    probability nor permission to flatten correlations. Peer applications
    coexist unless a named Meaning Constraint supplies exact min/max cardinality.
22. A candidate clue's Counterfactual Post-Clue Projection may contain its
    literal clue facts and jointly supported meaning, but no reveal, draw, turn
    advance, or future consequence.

### 7.4 Unresolved authority conflicts

The proposal must carry, not erase, these blocker classes:

- D01–D03: Early Game predicate/text and MCVP activation/value/exceptions;
- D04: Good-Touch known-Trash and duplicate threshold wording;
- D06–D10: subtype labels, Prompt qualification/failure, Finesse scope and
  urgency;
- D11: advisory general-strategy language versus classifier strength;
- D12: later invalidation of delayed alternatives;
- D13: five-player/Player-4 figure and executable-coverage gap, not a semantic
  contradiction;
- D14: the documented Good-Touch Blue-3/Red-3 fixture typo, not runtime
  uncertainty;
- D15–D20: full hierarchy, all-clued Trash, critical/Trash precedence,
  Save uniqueness/order, remembered visible twins, and guide legality language.

A prototype can be differentially exact over the current implemented policy
while reporting these normative limitations. It cannot claim the conflicting
documentation itself has been resolved.

## 8. Current algorithm pseudocode

```text
CURRENT_SELECTED(lane, action):
  B, observer := pre-transition boundary and current actor
  projection := observer-safe replay projection through B
  prepared := prepare all 90 actor/boundary rows
  plan := allocate and compile the full 17-table literal plan
  chronological := direct Knowledge solve at every boundary 0..B
  install clue Sources
  graph1 := build Source graph with no disabled Sources
  scan all H=72 historical root slots:
    if the slot is a valid accepted non-No-op root < B:
      materialize its Source view
      invoke both masked compiler routes, including its Early-Game prefix
        and all 40 five-player sibling-clue loop bodies
  disabled := empty
  repeat at most B+1 Mistaken passes until unchanged/capacity failure:
    exact-solve every eligible historical root under immutable history
    prove satisfiable universal Violations
    retract proved Convention/Derived Sources
    propagate dependencies for six fixed graph passes
    grow disabled set simultaneously
  graph2 := rebuild Source graph with final disabled Sources
  compile current Source view, Early prefix, clue and play/discard rules
  scan full L and compact selected root/action licenses to L_s
  compute exact relevance closure over Sources, Provenance, Guards, Decisions,
    restrictions, cardinalities, connections, prerequisites, and witnesses
  enumerate relevant Decision assignments
  for each reached Decision leaf:
    solve base Knowledge/physical CSP
    enumerate per-card Semantic Cell combinations
    for each combination:
      re-solve constrained Knowledge CSP
      run exact physical witness DFS with cardinality + matching
      if feasible: activate licenses, reduce hierarchy, fold world result
  return universal Follow and existential Violation
```

One Knowledge solve constructs observer-relative domains from restrictions,
Sources, Guards, Provenance, connections, prerequisites, witnesses, and
assumptions; reaches a bounded cardinality fixed point; builds a 50-copy-slot
graph; finds a complete augmenting-path matching; and uses alternating
reachability to preserve every supported edge. Witness DFS uses MRV, fixes an
identity, reruns cardinality and exact matching, and backtracks exhaustively.

**SOURCE FACT.** There are exactly two Source-graph builds and exactly `B+1`
chronological direct Knowledge solves. The current fixed point performs at most
`B(B+1)` historical exact solves. At `B=0` it performs none of the historical
compiler bodies, Mistaken passes, or historical exact solves, but still runs
the full preparation/current exact path.

## 9. Current complexity and catastrophic multipliers

For relevant Decision domain widths `d[i]`:

```text
N_D = 1 + sum(i=1..E, product(j=1..i,d[j]))
J_D = product(i=1..E,d[i]) <= 32^E
```

At Decision leaf `ell`:

```text
Q[ell] = product(i=1..R,q[ell,i]) <= I^R
Q_max = max Q[ell] over reached Decision-leaf Semantic traversals,
        or zero when none is reached
N_W <= 1 + sum(i=1..C,I^i) = O(I^C), a deliberately loose attempted-child /
      tree-size scale, not a realized while-loop event count
```

With current `Z=(B+1)I`:

```text
W_card(B)  = O((B+1) C^2 I^2)
W_match    = O(C^4 + C^3 + C^2 I)
W_witness  = O(C^2 + N_W(C+I+W_card(B)+C^4))
```

One narrow solve contains the envelope:

```text
O(J_D * Q_max * N_W * (W_card(B) + C^4))
```

and historical fixed-point replay can multiply narrow solves by actual
`n_hist <= B(B+1)`. Other repeated work includes all 90 prepared actor rows,
full-plan initialization, `B+1` chronological solves, two global Source graphs,
and history compilers. These are scalar-work bounds, not XLA wall-clock
predictions.

**MEASURED.** The supplied CPU callback profiler recorded HSM-on
Turn 0 at 10.923 seconds. Turn 0 has no historical exact solves. The 300-second
timeout covered the whole command; Turn 1 has no authoritative duration.
HSM-off is an instrumentation floor, not a subtractable baseline. Production
has different `pmap -> jit -> scan -> scan -> vmap` composition and no
equivalent per-turn callback. See `AUDIT` §§3, 6, 9, 12, and 13.

A successful design must remove both the severe no-history current-query cost
and growth/repetition with history. Reducing only one term does not qualify.

## 10. Preprocessing and retained-state permissions

Allowed:

- arbitrary generation/topology-constant preprocessing before gameplay;
- compiling convention rule automata, factor templates, variable orderings,
  safe quotient maps, transition tables, and fixed schedules;
- exact per-lane state retained across turns, including observer-specific
  literal/grounded domains, causal Source/provenance state, compiled semantic
  summaries, cache entries, and solver continuations;
- hash-consing or memoization with collision-free keys or full equality checks;
- search-order heuristics and conservative pruning with an exactness proof;
- a bounded exact fallback whose complete worst-case path meets the latency
  gate.

Forbidden:

- using future/private identities as observer evidence;
- heuristic pruning, beams, sampling, approximate inference, learned
  classification, reduced convention coverage, or lossy compression;
- unchecked hash collisions or stale cache entries without invalidation proof;
- hiding required update/cache/synchronization work outside timing;
- treating WillFlame or per-card unions as semantic equivalence;
- data-dependent recompilation or Python control on the timed path.

At generation reset, all retained semantic state must be reset or tagged so no
answer crosses generations. At any repair/correction, invalidation must be
proved complete. Persistent state is an algorithm choice, not an observable
output, so representations may be radically different if these invariants
hold.

## 11. Memory constraints

There is no artificial byte ceiling, but memory must be statically predictable,
compatible with meaningful simultaneous-game batches, and measured. Reference
facts for comparison:

- current five-player archive/lane logical payload: about 254,500 bytes;
- audited partial per-call plan logical payload: about 7,831,101 bytes before
  every temporary/search buffer;
- current selected Knowledge and merge caches: zero rows.

Authors must report symbolic space, concrete five-player bytes, per-lane versus
shared bytes, peak temporaries, and scaling at batch widths `1,2,4,8,...` until
hardware saturation. A large offline constant shared across games must still
fit the declared device. Avoid state spaces exponential in all `H`, `C`, or
the unconstrained number of convention explanations unless a proved small
parameter bounds the actually materialized frontier.

## 12. JAX and parallel-execution requirements

The complete selected-action path must have:

- fixed runtime shapes for the declared topology and configurations;
- `jax.jit` compatibility with compilation before gameplay;
- no per-turn host callback, Python loop, worker thread, or device-host oracle;
- no hidden data-dependent recompilation on later turns;
- bounded `lax.scan`, `lax.while_loop`, or static work queues for dynamic logic;
- pure array state suitable for `vmap` across heterogeneous games and
  compatibility with outer `scan` and device-level parallelism;
- predictable memory and explicit overflow/status behavior;
- deterministic reductions and tie-breaking where observable;
- synchronization by `block_until_ready()` or equivalent for every timing.

Authors must distinguish scalar work, compiled instruction behavior, device
memory traffic, SIMD divergence, and measured wall time. An algorithm that is
excellent in Python but requires dynamic allocation or recursion is not viable
until a statically bounded JAX lowering is supplied.

## 13. Hard latency and validation target

Primary timed boundary: every operation needed to update exact persistent
state and produce the selected-action pair consumed by the caller. It includes
observer projection work that remains necessary, incremental updates, cache
maintenance/invalidation, and synchronization. Fixed topology compilation may
be excluded only if no later input shape causes recompilation.

Hard target on declared reference hardware:

```text
maximum warmed end-to-end latency over every declared five-player turn < 1.0 s
preferred maximum <= 0.5 s
otherwise preferred p99 <= 0.5 s while maximum remains < 1.0 s
```

Required measurements include startup, preprocessing, lowering, compilation,
first post-compilation call, warmed p50/p95/p99/max/variance, failures/timeouts,
cache construction/invalidation, transfers, peak memory, batch makespan, and
throughput. Do not divide batch makespan by width and call it measured turn
latency.

Workloads must include every turn of multiple complete seeded five-player
games; early/middle/late/final-round and maximum-history legal states;
high-ambiguity and branching cases; every convention family and priority
interaction; exact copies/duplicates; repairs/invalidation; repeated and
heterogeneous states; exhaustive reduced instances; adversarial states authored
independently; and batch widths through a declared production-relevant width.

Finite tests do not prove all legal states. Combine measured coverage with a
parameterized bound and hard-work envelope for at least `H=72`, `C=50`,
`I=25`, `P=5`, and the audited table capacities.

## 14. Mapping analogous algorithms back to HSM

Every cited problem, paper, editorial, or implementation must be mapped in both
directions:

```text
external variable/constraint/update/query
    <-> exact HSM card/source/decision/guard/license/physical semantics
```

The response must identify which HSM feature violates each external
algorithm's assumptions—for example non-monotone source retraction, joint copy
constraints, universal/existential output quantifiers, observer-boundary
privacy, fixed-capacity overflow, or JAX static control. Similar vocabulary is
not evidence of applicability.

External technical research must use opened primary sources: original papers,
official contest statements/editorials, official documentation, inspectable
upstream repositories, or authoritative algorithm texts. Search snippets do
not count. Record each artifact in a machine-readable ledger conforming to
`../evidence/source-ledger.schema.json` and do not reproduce copyrighted
solutions verbatim.

## 15. Required research-agent response schema

Each lens response must contain, in this order:

1. formulation investigated;
2. analogous competitive-programming or algorithmic problems;
3. opened primary-source links and ledger fragment;
4. proposed algorithm and exact data structures;
5. bidirectional mapping back to every affected HSM invariant;
6. correctness invariant or proof sketch;
7. executable-style pseudocode;
8. worst-case and amortized time, with parameters defined;
9. space and preprocessing complexity;
10. dependence on history length and ambiguity;
11. JAX array representation and bounded-control lowering;
12. batch behavior, memory, and expected divergence;
13. incompatible assumptions and semantic gaps;
14. concrete counterexamples and adversarial tests;
15. proposed isolated prototype and differential oracle;
16. `SCREENED OUT`, `CONCEPTUAL`, or `VIABLE` verdict with evidence.

No author may approve its own finalist. Any `VIABLE` result requires a runnable
prototype; any prototype that reaches `FINALIST` requires independent semantic,
complexity, JAX, benchmark, adversarial, and citation review.

## 16. Seed lemmas requiring independent proof, not assumptions

These source-derived ideas are included to invite attack. They are not frozen
facts and may not be imported without proof.

### L1. Small ambiguous physical frontier

**HYPOTHESIS.** After observer-safe preparation, every non-singleton born card
may lie in the historical actor's hidden hand or the selected outer observer's
hidden hand in a non-ONTIC chronological frame, suggesting at most
`2*K_live=8` simultaneously ambiguous Stable Cards there. The current compiler's
ONTIC frame additionally intersects evidence at the selected outer boundary,
suggesting at most `K_live=4` ambiguous cards in both current and historical
exact-action solves.

Required attack: trace observer memory, grounded repairs, unborn/removed cards,
historical actor/outer-observer coincidence, and every restriction writer. Find
a reachable counterexample or prove the bound for the current supported scope.

### L2. Exact generalized-cardinality subset DP

**HYPOTHESIS, conditional on the stated emitted row family.** If exactly `n`
cards remain ambiguous and every current copy-cardinality row is an identity-
specific lower/upper bound, an exact partition DP can assign identity subsets:

```text
forward[i,S] = whether cards S can be assigned among identities < i
transition chooses T subset of remaining cards allowed for identity i,
  respecting its residual copy lower/upper bound
```

This has `O(I*3^n)` transition work and `O(I*2^n)` state; forward/backward
reachability can recover every supported `(card,identity)` edge. At `n<=8`,
the base transition count is `25*3^8=164,025` before masks/constants.

Required attack: prove the current compiler emits only the assumed row family,
incorporate physical predicates and correlated convention choices, and show
that support extraction plus witness existence equals the current matcher/CSP.

### L3. Quantifier collapse to direct counterexample queries

**HYPOTHESIS.** Decision DFS, Semantic Cell enumeration, and witness DFS are
evaluation strategies rather than observable semantics. If the full plan can
be encoded as one finite formula `Phi`, three exact satisfiability queries can
compute the final pair as in §5 without enumerating every world.

Required attack: encode Decision/Guard ordering, Sources, Provenance, physical
predicate formulas, supported-domain semantics, hierarchy, capacity behavior,
and the distinction between existential witnesses and supported identities.

### L4. Causal disable epochs

**HYPOTHESIS.** At one fixed selected outer-observer and evidence-boundary
coordinate, historical root `r`
activates only nonliteral Sources from strictly earlier transitions, and current
Source-graph dependency edges are transition-local. If the present inflationary
batch fixed point starts from the empty disabled set, represent each Source by
its first disable epoch `tau`. Root `r` can be evaluated against every epoch
cut of already-defined earlier Sources and assigned the first epoch at which
its universal Violation proof succeeds. This may reproduce synchronous
simultaneous-pass behavior even when a root predicate is non-monotone in the
disabled set.

Appending public evidence **can** change an old root's ONTIC feasible worlds,
and a Grounded Repair can change historical inputs. Cross-turn proof stability
must not be assumed. A retained design must update/re-evaluate affected root
formulas or prove a stronger evidence-monotonic result; in the worst case all
72 roots may be dirty, but they must not invoke the present nested solver 72
times per epoch.

Required attack: prove strict Source chronology and graph locality in all node
types; derive the epoch recurrence against the actual synchronous loop;
preserve “ever disabled” Sources separately from the final-pass Mistaken proof
snapshot; keep distinct outer observers' projections and retained states
separate; handle non-monotone disabled-source predicates, evidence changes,
capacity stops, Grounded Repairs, six-pass propagation, and observable quirks.

### L5. Dual incremental Source transducers

**HYPOTHESIS.** Retaining both (a) a maximal Source view with no convention
retractions and (b) the final view under disable epochs may replace the two
whole-history graph rebuilds. Each new root appends bounded transition-local
state. The maximal view compiles historical meaning; the final view compiles
the selected current action. Every retained representation is partitioned or
fully keyed by generation and the selected observer coordinate.

Required attack: distinguish ordinary append from Grounded Repair; show exactly
which old maximal facts are prefix-stable and which final facts change when
disable epochs change; preserve effective geometry, gotten state, focus,
sibling reduction, Early Game, and connection state; define exact observer and
repair invalidation; and measure both views inside the selected path.

## 17. Candidate-screening rule

Retain an idea only if it addresses a demonstrated multiplier or removes a
whole rebuild while preserving the exact quantifiers and semantics. Bit packing,
layout, fusion, and ordering are components, not standalone success. Screen out
any algorithm whose exact fallback retains the current catastrophic nested
search or whose unbounded path can cross the latency gate.

The desired end state is one coherent architecture, likely combining a causal
incremental state machine with a compact exact query engine—not a menu of
unintegrated optimizations.
