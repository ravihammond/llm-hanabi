# WillFlame Core State and Incremental-Update Dossier

## Scope and evidence discipline

This is a bounded, read-only trace of the vendored WillFlame bot's core state
and update architecture. It covers `IdentitySet`, `BasicCard`/`ActualCard`/
`Card`, `Player`, `State`, `Game`, `StateProxy`, the generic action handler,
the physical action helpers, player elimination, common-to-player propagation,
and directly relevant tests. It does not inspect or endorse WillFlame's full
convention implementation, action selection, or endgame search.

The inspected upstream is the Git submodule
`third_party/willflame-bot` at commit
`0e4c0ea8188e3907f408eeb49410e64422141a77` (commit subject
`Variant improvements (v1.11.3)`, dated 2026-03-16). Its configured upstream is
`https://github.com/will-hanabi-bot/hanabi-bot.git`. Access date: 2026-08-26.
No protected source was edited and no tests or benchmarks were run.

Claims use these labels:

- **SOURCE FACT**: directly established by the inspected repository source,
  README, licence, or test code.
- **PROVED BOUND**: derived from source-visible loops under stated symbols. It
  is scalar JavaScript work, not measured latency.
- **INFERENCE**: a source-grounded architectural consequence not asserted by
  the upstream author.
- **HYPOTHESIS**: a pattern worth testing in an original HSM prototype.
- **MEASURED**: reserved for an executed result. There are no MEASURED claims
  in this dossier.

The Phase-1 comparison authority is the reconciled semantic matrix and its 20
selected-action invariants at
`prototypes/hsm-realtime/evidence/conventions/semantic-matrix-review.md:34-137`.
That matrix points to the normative `docs/h-group/*.md`, `CONTEXT.md`, and
ADR-0024 sources. WillFlame is never treated as an HSM correctness oracle.

## Result capsule

**SOURCE FACT.** Normal WillFlame operation is event-incremental: one action is
appended to `State.actionList`, dispatched by type, and applied to the current
`Game`. A clue/play/discard/draw updates the affected physical fields and card
thoughts, then runs current-state elimination, link refresh, and team
propagation as required. It does not normally reconstruct every earlier turn
(`third_party/willflame-bot/src/action-handler.js:25-200`;
`third_party/willflame-bot/src/basics.js:20-248`).

**SOURCE FACT.** “Incremental” does not mean locally constant work. Clue, draw,
play, and discard paths can rescan every live hand for each player perspective,
iterate elimination fixed points, recompute links and hypothetical stacks, and
run an exponential subset search in `card_elim`
(`third_party/willflame-bot/src/basics/player-elim.js:24-330`;
`third_party/willflame-bot/src/basics/helper.js:23-85`;
`third_party/willflame-bot/src/basics/Player.js:398-543`).

**SOURCE FACT.** History replay is an exceptional correction/navigation path.
`Game.rewind` creates a blank game from a retained base snapshot, inserts
synthetic `identify`/`ignore`/`finesse` actions, and replays the prefix and
future action stream. `Game.navigate` similarly rebuilds to a requested turn
(`third_party/willflame-bot/src/basics/Game.js:275-420`).

**INFERENCE.** The architecture avoids the current HSM's unconditional
per-selected-action semantic replay by retaining beliefs and connections across
events. It does not establish exact HSM equivalence, a sub-second upper bound,
or a JAX-compatible state representation.

## Symbols used for complexity and memory

| Symbol | Meaning | Standard five-player value or bound |
|---|---|---:|
| `P` | Players | 5 |
| `K` | Live hand size per player | 4 |
| `N=P*K` | Live cards across hands | at most 20 |
| `S` | Suits | 5 |
| `U=5*S` | Identity universe | 25 |
| `C` | Stable card orders created so far | at most deck size, 50 in standard Hanabi |
| `Q=P+1` | Private player models plus `common` | 6 |
| `A` | Stored action events, including draw/turn/synthetic events | grows with history |
| `M` | `card_elim` cross-elimination candidates | at most `N` |
| `W` | Waiting-connection/link payload size | data dependent |

The five-player hand rule is normative HSM evidence, not a WillFlame capacity
declaration (`docs/h-group/overview.md:5-24`; Phase-1 matrix F01 at
`prototypes/hsm-realtime/evidence/conventions/semantic-matrix-review.md:42`).
WillFlame uses dynamic arrays rather than fixed `C`, `N`, `A`, or `W` storage.

## Core data and state model

### IdentitySet: one-word identity domains

**SOURCE FACT.** An `IdentitySet` stores its domain as one JavaScript number.
Identity `(suitIndex, rank)` maps to bit
`suitIndex*5 + (rank-1)`. The default constructor sets all `5*S` bits. Set
intersection, difference, union, equality, and membership are numeric bitwise
operations returning new sets
(`third_party/willflame-bot/src/basics/IdentitySet.js:7-69,139-179`).

**SOURCE FACT.** Conversion to `BasicCard[]` is lazy. The first `array` access
scans all `5*S` positions and caches the resulting array on that particular
set. `map`, `filter`, `every`, `some`, and iteration delegate to this array
(`third_party/willflame-bot/src/basics/IdentitySet.js:85-137,181-184`).

**SOURCE FACT / CAVEAT.** The population-count getter uses a 32-bit bit-twiddle.
Although a private `#length` field exists, no inspected assignment ever updates
it, so nonzero cardinality is recomputed on each `length` access. The array, not
the length, is the effective lazy cache
(`third_party/willflame-bot/src/basics/IdentitySet.js:7-12,71-102`).

**PROVED BOUND.** For an identity array of length `r`:

```text
toMask / has / intersect / subtract / union / equals = O(1)
parse an explicit identity array                         = O(r)
first array materialization                             = O(U) time, O(r) space
later array-backed traversal                            = O(r), r <= U
length                                                  = O(1) word operations per call
```

These bounds rely on the one-machine-word representation, not a general
arbitrary-size bitset.

**INFERENCE / INCOMPATIBLE ASSUMPTION.** JavaScript bitwise operators coerce to
a 32-bit word, while the class has no suit-count guard. The standard five-suit
domain (`U=25`) and the README's six-suit variants (`U=30`) fit; this exact
encoding does not generalize unchanged beyond a 32-bit identity universe
(`third_party/willflame-bot/src/basics/IdentitySet.js:18-22,36-45,92-99`;
`third_party/willflame-bot/README.md:16-20`).

### Cards: physical record versus belief record

| Class | Persistent fields | Role |
|---|---|---|
| `BasicCard` | suit and rank | Identity value and matching helpers. |
| `ActualCard` | identity, stable `order`, draw-turn index, literal clued flags, literal clue list | Physical/outer-observer card record in `State.deck`. |
| `Card` | all `ActualCard` fields plus `possible`, `inferred`, connection/rewind locks, statuses, booleans, first touch, reasoning turns | One perspective's belief and convention state for the stable order. |

Sources:
`third_party/willflame-bot/src/basics/Card.js:12-106,108-207`.

**SOURCE FACT.** `possible` is documented as positive/negative-information
possibilities; `inferred` is documented as convention inference. Optional sets
separately retain Finesse, rewind, pre-reveal, and information-lock domains
(`third_party/willflame-bot/src/basics/Card.js:124-165`).

**SOURCE FACT.** `Card.possibilities` returns `inferred` unless it is empty, in
which case it falls back to `possible`. `reset_inferences` records a reset and
reconstructs inferences from locks, old inferences, or literal possibilities
(`third_party/willflame-bot/src/basics/Card.js:242-244,365-401`).

**SOURCE FACT.** `Card.identity` can derive an identity from singleton literal
possibility, visible physical fields, rewind identity, info lock, or singleton
inference. Callers choose `symmetric`/`infer` flags at each call site
(`third_party/willflame-bot/src/basics/Card.js:283-322`).

**INFERENCE.** The physical/belief split and stable `order` coordinate are useful
architectural separations. The fallback from empty `inferred` to `possible` is
not HSM's TRUE/FALSE/UNRESOLVED application algebra and does not retain a full
reason-labelled proof for each identity.

### State: current physical/public boundary plus event history

**SOURCE FACT.** `State` retains turn/tokens/strikes/Early flag; current hands as
stable-order arrays; deck records; per-turn action lists; play/discard stacks and
maximum reachable ranks; variant copy counts; current player; next card order;
cards left; and endgame counter
(`third_party/willflame-bot/src/basics/State.js:21-104`).

**SOURCE FACT.** Stable card identity is the `order` index. Removing a play or
discard splices that order from its holder's hand; drawing unshifts a new order
into the hand and creates deck/thought entries at that order
(`third_party/willflame-bot/src/basics.js:87-118,147-191,199-247`).

**SOURCE FACT.** Physical predicates such as copy count, public base count,
Trash, criticality, playability, and valid clues are current-state queries over
stacks, discards, hands, and deck
(`third_party/willflame-bot/src/basics/State.js:222-341`).

**SOURCE FACT.** `State.minimalCopy` copies all current physical state and the
full `actionList`, but does not copy every constructor field explicitly; it is
used for base/simulation/replay snapshots
(`third_party/willflame-bot/src/basics/State.js:191-220`).

### Player: one observer model and materialized summaries

**SOURCE FACT.** Each `Player` contains a `thoughts[order]` Card array,
current/future domain summaries (`all_possible`, `all_inferred`), links,
play-links, waiting connections, hypothetical stacks/map/play sets, unknown
plays, an elimination-restoration map, and a per-card patch ledger. Index `-1`
denotes `common`
(`third_party/willflame-bot/src/basics/Player.js:20-78`).

**SOURCE FACT.** A `Game` creates one `Player` per seat and one common model.
Consequently, the same stable card may have distinct belief Cards for the
holder, every other player, and common knowledge
(`third_party/willflame-bot/src/basics/Game.js:68-85,105-111`).

**SOURCE FACT.** On draw, the new physical deck entry uses the action's known or
unknown identity. Perspective `i` receives the action identity when
`i != holder` or `i == ourPlayerIndex`, and otherwise receives `(-1,-1)`;
`common` always receives `(-1,-1)`. In the live own-hand case the action itself
supplies an unknown identity, whereas other visible hands supply identities
(`third_party/willflame-bot/src/basics.js:147-183`).

**SOURCE FACT.** `updateThoughts` and `withThoughts` replace just one Card entry
in the thoughts array. Updates to `common` listen for patches by default; private
players do not unless explicitly requested
(`third_party/willflame-bot/src/basics/Player.js:131-157`).

**INFERENCE.** Separate per-player and common beliefs are a direct architectural
analogue of observer-relative state. Correct privacy still depends on every
caller's `symmetric`/`infer` flags and on which identity is present in the outer
`State.deck`; it is not enforced by a typed projection boundary.

### Game: retained semantic state, correction base, and simulations

**SOURCE FACT.** `Game` owns current `State`, all private players, `common`,
stable revealed `deck_ids`, last action per player, own-hand history for the
bot's clues, notes, transient next-ignore/Finesse directives, rewind counters,
and a `base` snapshot of state/players/common
(`third_party/willflame-bot/src/basics/Game.js:23-85`).

**SOURCE FACT.** `minimalCopy` clones the current physical state and deep-clones
selected semantic properties, with a recursion-depth guard. `simulateClean`,
`simulate_clue`, and `simulate_action` derive hypothetical games from this copy
without mutating the original returned value
(`third_party/willflame-bot/src/basics/Game.js:155-173,423-502`).

**SOURCE FACT / CAVEAT.** Copy-on-write is a programming convention, not enforced
immutability. Final proxy results are not frozen; the module exposes an explicit
`mutate` helper, and the test harness applies returned games using
`Object.assign`
(`third_party/willflame-bot/src/StateProxy.js:244-258`;
`third_party/willflame-bot/src/basics.js:250-261`;
`third_party/willflame-bot/test/test-utils.js:167-213`).

## Copy-on-write implementation and update granularity

### StateProxy mechanics

**SOURCE FACT.** `produce(base, producer)` wraps accessed objects lazily in
revocable proxies. On the first write to a node, `markChanged` shallow-copies
that node and recursively marks/copies all ancestors. Finalization returns the
unchanged base for an unmodified proxy and structurally shares untouched
branches
(`third_party/willflame-bot/src/StateProxy.js:8-21,25-83,94-164,183-235`).

**SOURCE FACT.** A patch listener records `add`/`replace` patches for directly
modified array/object properties. `applyPatches` follows the recorded path and
assigns the value; array shrinkage is encoded as a replacement of `length`
(`third_party/willflame-bot/src/StateProxy.js:260-347`).

**PROVED BOUND.** Let a write path traverse containers with shallow sizes
`d_1...d_h`, and let `e_i` be the number of entries visited when finalizing each
modified copied container. Ignoring proxy constant factors:

```text
one produce write path = O(sum_i d_i + sum_i e_i)
new storage           = O(sum_i d_i)
```

Changing `thoughts[order]` therefore copies the `thoughts` array of length up to
`C`; appending an action copies the outer action-list array and the current
turn's event array. It is not an `O(1)` persistent-vector implementation.

**INFERENCE.** Structural sharing reduces whole-object deep copies and makes
action-local deltas explicit. Dynamic proxies, revocation, classes, Maps/Sets,
and variable arrays are not directly representable inside a JAX `jit` path.

### Generic event dispatch

```text
HANDLE_ACTION(action):
    append action to actionList[current turn]
    if own clue: snapshot own hand in handHistory
    dispatch by type:
        clue    -> convention interpret_clue; update last action; clear transient flags
        play    -> reveal actor thought; convention interpret_play; update last action
        discard -> reveal actor thought; convention interpret_discard; update last action
        draw    -> onDraw physical/belief update
        turn    -> update current player/turn; convention update_turn; update notes
        identify-> rewrite a belief/reveal, then team elimination
        ignore/finesse -> append synthetic correction directive
        gameOver -> stop
    return new current Game
```

Source: `third_party/willflame-bot/src/action-handler.js:25-200`.

**SOURCE FACT.** `interpret_clue`, `interpret_play`, `interpret_discard`, and
`update_turn` are subclass hooks. The core dispatcher does not itself define
H-Group meanings or Follow/Violation
(`third_party/willflame-bot/src/basics/Game.js:175-225`).

### Physical action update breadth

| Event | Local update | Broader current-state maintenance |
|---|---|---|
| Clue | Update literal clue fields for touched deck Cards and literal domains for every card in target hand | Common copy/cardinality elimination; optional Good-Touch elimination; link refresh; propagate common deltas and recompute each player's deductions. |
| Play/discard | Remove one stable order, reveal identity, update stack/discard/token/endgame facts | Common elimination and links; team-wide elimination/summaries. |
| Draw | Add one order/deck Card and one thought Card to every perspective | `card_elim` and link refresh for every private player and common; optional common Good-Touch elimination. |
| Turn | Advance counters/current actor | Convention-specific turn update and note recomputation. |

Sources: `third_party/willflame-bot/src/basics.js:20-248`;
`third_party/willflame-bot/src/action-handler.js:36-135`.

**INFERENCE.** The delta is history-local but propagation is state-global. A
single event can touch one physical card yet scan all `N` live cards and all
`Q` observer models.

## Persistent deductions, dirty propagation, and invalidation

| Retained item | Construction/update | Invalidation or repair |
|---|---|---|
| `Card.possible` | Literal positive/negative clue information and copy elimination | Intersect/subtract on events; revealed cards collapse to identity. |
| `Card.inferred` | Convention inference and Good-Touch elimination | May subtract incrementally; empty set can trigger `reset_inferences`; `restore_elim` can union a falsely removed identity. |
| `all_possible` / `all_inferred` | Domain for future Cards | `card_elim` subtracts fully exhausted identities; `restore_elim` restores `all_inferred`. |
| `common.patches[order]` | Patch listener on common thought changes | Applied to each private player, excluding `possible`/`inferred`; then cleared. |
| `elims[identity] -> orders` | Records Good-Touch inference removals | `restore_elim(identity)` revisits recorded orders, restores still-literal possibilities, then deletes the ledger row. |
| `links` / `play_links` | Ambiguous-card and play dependency summaries | `refresh_links` removes resolved/invalid links, narrows viable orders, and rediscovers links. |
| `waiting_connections` | Convention-created future connection obligations | Common list is copied to every player during team propagation; convention code advances/repairs it. |
| `hypo_stacks`, maps, play sets | Materialized predicted play progress | Recomputed by `update_hypo_stacks` from current stacks, hands, thoughts, links, and waiting connections. |
| literal per-card `clues`; `reasoning_turn` | Appended on clue/domain narrowing | Persists with stable order; rewind rebuilds it from action replay. |
| `actionList`, `last_actions`, `handHistory` | Appended/indexed per event | Retained for full game; cleaned/corrected replay creates a replacement Game. |
| `base` | Initial state/player/common snapshot | Reused as replay origin; not incrementally advanced. |
| `IdentitySet.#array` | Lazy decoded array for one bit mask object | Never invalidated because set operations return new `IdentitySet` objects. |

Sources:
`third_party/willflame-bot/src/basics/Player.js:27-78,131-157,398-543`;
`third_party/willflame-bot/src/basics/player-elim.js:318-329,342-620,623-805`;
`third_party/willflame-bot/src/basics/helper.js:23-85`;
`third_party/willflame-bot/src/basics/Game.js:41-85,275-420`.

**SOURCE FACT.** Common patches deliberately do not overwrite a private
player's `possible` or `inferred` domain. Team propagation applies other common
Card-field changes, intersects common domains with that private player's
literal possibilities, copies waiting connections, reruns deductions, and
clears the patch map
(`third_party/willflame-bot/src/basics/helper.js:23-85`).

**SOURCE FACT / CAVEAT.** Repair is not a complete dependency truth-maintenance
system. `checkFix` contains an explicit TODO saying recursive eliminations are
not fully undoable because the trigger relation is not retained; it may instead
rewind from a relevant draw and replay
(`third_party/willflame-bot/src/basics/helper.js:120-168`).

**SOURCE FACT / CAVEAT.** Duplicate hypothetical plays use recursive alternative
recomputation, with an explicit comment that not every possible arrangement is
covered and that the current behavior is hoped to be sufficient
(`third_party/willflame-bot/src/basics/Player.js:527-540`).

**INFERENCE.** The retained summaries are effective engineering caches, but
their validity is maintained by convention-specific call sequencing, targeted
repair, and occasional replay rather than a general dependency proof.

### Separate simulation caches

**SOURCE FACT.** `Game.hash` concatenates live order lists, every player's
inferred-card summaries, deck rendering, the latest turn's actions, clue tokens,
and turn count
(`third_party/willflame-bot/src/basics/Game.js:113-120`). A process-global clue
simulation cache keys `Game.hash + JSON(action)` and stores hypothetical games
and clue results; the global cache is replaced when a replay, live game,
self-play run, or test setup initializes its environment
(`third_party/willflame-bot/src/tools/util.js:22-31`;
`third_party/willflame-bot/src/conventions/h-group/clue-finder/determine-clue.js:121-177`;
`third_party/willflame-bot/test/test-utils.js:90-99`).

**INFERENCE / INCOMPATIBLE ASSUMPTION.** `Game.hash` omits many fields present in
`Card`, `Player`, and `State`, and no collision or semantic-completeness proof is
attached. That cache may be suitable under WillFlame's own call invariants; it
cannot be transferred into exact HSM as an unchecked key.

## History representation and replay behavior

**SOURCE FACT.** Every incoming event, including `draw`, `turn`, and synthetic
repair actions, is appended to `State.actionList[state.turn_count]` before
dispatch. This is a full ordered event history grouped by game turn
(`third_party/willflame-bot/src/action-handler.js:25-34`).

**SOURCE FACT.** History has several secondary indices:

- `last_actions[player]` for most recent clue/play/discard;
- `handHistory[turn]` only when the bot itself gives a clue;
- `ActualCard.clues` and `Card.reasoning_turn` per stable order;
- `drawn_index` on cards;
- waiting connections and link objects for still-live deductions.

Sources: `third_party/willflame-bot/src/basics/Game.js:41-59`;
`third_party/willflame-bot/src/basics/Card.js:54-84,186-207`.

**SOURCE FACT.** `rewind(action_index, inserted_actions)`:

1. cleans and copies the current action list;
2. checks a maximum of 100 rewinds and nesting depth of 3;
3. starts from `base` via `createBlank`;
4. replays the prefix;
5. inserts correction actions, delaying `identify` until its order is drawn;
6. replays the remaining past actions and current final turn;
7. returns the rebuilt Game.

Source: `third_party/willflame-bot/src/basics/Game.js:275-365`.

**PROVED BOUND.** If replaying one event costs `E_i`, a rewind around history
position `j` costs `Omega(A)` just to copy/flatten/traverse the stored history
and `O(sum_i E_i)` for dispatched replay, excluding nested rewinds. It is not a
constant-time invalidation operation.

**INFERENCE.** This is a hybrid incremental/replay design: retain current
semantics for ordinary events; fall back to exact procedural reconstruction
when a later reveal invalidates a deduction the local ledgers cannot repair.
The reconstruction is exact only with respect to WillFlame's own procedural
interpreter, not HSM's complete-explanation semantics.

## Elimination algorithms and complexity

### Literal/copy `card_elim`

**SOURCE FACT.** `card_elim` builds a map of currently certain identities,
collects ambiguous cross-elimination candidates, and applies:

1. ordinary copy exhaustion across all hands;
2. recursive singleton propagation;
3. a subset DFS for symmetric/naked-set cross elimination;
4. an endgame holder-set reduction after the deck empties;
5. repeated cross elimination while its DFS reports a change.

Source: `third_party/willflame-bot/src/basics/player-elim.js:24-330`.

**SOURCE FACT / CAVEAT.** The final loop is written as
`while (cross_elim() || endgame_elim(...))`, but the applicable endgame branch
returns no change Boolean. Endgame elimination by itself therefore cannot keep
that loop running; only a truthy cross-elimination result can
(`third_party/willflame-bot/src/basics/player-elim.js:240-316`).

**SOURCE FACT.** The subset routine branches include/skip for each of `M`
candidates. It prunes when accumulated multiplicity cannot be met and returns
early after a changing subset, but a no-change instance can visit the full
binary subset tree
(`third_party/willflame-bot/src/basics/player-elim.js:154-238`).

**PROVED BOUND.** One subset enumeration has `O(2^M)` nodes and recursion depth
`M`, with `M<=N`. Its per-node set construction/comparison is polynomial in
`M+U`; a successful elimination removes at least one remaining possibility bit.
Thus a deliberately loose termination envelope is at most `N*U` successful
bit-removal rounds plus a terminal round, but the exponential enumeration can
recur. This is history-independent explosive risk, not a turn-number exponent.

### Good-Touch elimination and links

**SOURCE FACT.** `good_touch_elim` builds hard/soft identity match maps,
eliminates Trash and duplicate inferences, handles symmetric cross groups, and
iterates basic/cross reductions until neither changes. Removed inferences are
recorded in `elims`
(`third_party/willflame-bot/src/basics/player-elim.js:333-620`).

**SOURCE FACT.** `find_links` groups same-domain ambiguous cards in a hand;
`refresh_links` drops resolved/invalid links, narrows promised links, applies
focus reductions, and then calls `find_links`
(`third_party/willflame-bot/src/basics/player-elim.js:623-772`).

**INFERENCE.** These are current-state fixed points with retained repair
metadata. They avoid enumerating convention explanations, but they do not prove
joint feasible worlds or HSM's universal Mistaken predicate.

## Memory model

**PROVED BOUND.** Ignoring JavaScript object/header overhead and variable
connection payloads, the dominant belief storage is:

```text
State physical/deck arrays             O(C + N + A + S)
Q perspective thought arrays           O(Q*C)
bit-domain payload per thought         O(1) words, plus optional lazy O(U) decode
literal clue/reasoning histories        O(total touches and recorded updates)
links/waiting connections/hypo maps     O(W + Q*N + Q*S)
base snapshot                           O(Q*C + C + A) in its copied fields
```

For standard five-player current beliefs, `Q=6`, `C<=50`, `U=25`, and
`N<=20`, but the arrays and history lists are dynamically sized. Object,
Map/Set, proxy, and string/hash overhead is not represented by these logical
bounds.

**SOURCE FACT.** Per-card clue arrays, reasoning-turn arrays, action history,
notes, and connection lists can grow with play. No static capacity or predictable
device-memory layout is declared in the inspected core
(`third_party/willflame-bot/src/basics/Card.js:54-84,186-207`;
`third_party/willflame-bot/src/basics/State.js:33-42`;
`third_party/willflame-bot/src/basics/Game.js:41-65`).

## Direct test concordance

No test was executed. These are SOURCE FACTS about committed test intent.

| Behavior | Direct/nearest test | What it covers | Evidence limit |
|---|---|---|---|
| Six-suit visible 5 elimination | `third_party/willflame-bot/test/conventionless/elim.js:12-39` | Distributed singleton/copy elimination across four hands. | One constructed state; convention test uses HGroup setup. |
| Mixed-identity visible elimination | `third_party/willflame-bot/test/conventionless/elim.js:41-71` | One identity becomes certain while two cards retain the same two-identity domain. | Does not exhaust subset cases or prove stored correlation. |
| No asymmetric elimination when clue giver holds duplicates | `third_party/willflame-bot/test/conventionless/elim.js:73-92` | Preserves three inferences in a duplicate-holder scenario. | One specific Good-Touch interaction. |
| Variant clue-domain bitsets | `third_party/willflame-bot/test/conventionless/basic_variants.js:14-87` | Rainbow/Pink inclusion and exclusion, White exclusion. | Indirect `IdentitySet` exercise, not bitset unit tests. |
| Sequential event update harness | `third_party/willflame-bot/test/test-utils.js:90-164,167-213` | Builds hands through draw events, runs elimination, then applies action/draw/turn incrementally. | Harness behavior, not an equivalence or performance test. |

**SOURCE FACT.** A repository-wide text search found no directly named unit test
for `StateProxy`, patch generation/application, `IdentitySet` algebra, rewind
invalidation, or cache-key completeness. The package test command is Node's
built-in `node --test`; no core benchmark script is declared
(`third_party/willflame-bot/package.json:12-21`).

## Transferable high-level patterns

These are ideas to re-derive, not code to copy.

1. **Stable-card indexing — HYPOTHESIS.** Keep beliefs, clue history, and
   obligations keyed by Stable Card ID while hands store only current ordered
   IDs. This directly supports Phase-1 invariant 7.
2. **Separate literal and convention domains — HYPOTHESIS.** A compact literal
   domain plus separately justified derived domains can avoid rebuilding raw
   clue elimination. HSM must retain reason/source structure rather than
   WillFlame's single `inferred` union/fallback.
3. **Small exact identity bitsets — HYPOTHESIS.** With fixed `U=25`, bit-parallel
   intersection/union/subtraction is naturally JAX-friendly when represented as
   an integer tensor. Use a declared unsigned width and proof, not JavaScript's
   implicit 32-bit coercion.
4. **Event-delta propagation — HYPOTHESIS.** Make changed cards, identities,
   Sources, and connections explicit dirty events, and update only dependent
   views. HSM needs static-capacity queues and conservative overflow handling.
5. **Per-observer materialization — HYPOTHESIS.** Retain separate outer-observer,
   historical-actor, and common/literal views so privacy is structural rather
   than reconstructed from omniscient state.
6. **Hybrid local repair plus replay — HYPOTHESIS.** Use proved dependency
   invalidation normally and a bounded exact rebuild only for rare unsupported
   repair shapes. Qualification would require the fallback's hard latency to
   remain below the target; WillFlame's linear full replay is not such proof.
7. **Materialized summaries — HYPOTHESIS.** Retain copy exhaustion, connection
   readiness, and phase summaries if every update and invalidation can be
   expressed as exact static-shape transforms.
8. **Explicit correction ledger — HYPOTHESIS.** A complete Source-to-derived
   dependency graph could generalize `patches`/`elims` while avoiding their
   documented recursive-restoration gap.

## Semantic gaps against the Phase-1 HSM invariants

“Gap” means the inspected core does not establish the requirement. Some
convention-specific WillFlame code may implement analogous behavior, but that
was outside this bounded trace and remains non-authoritative.

| Phase-1 requirement | What the core offers | Exact gap or incompatible assumption |
|---|---|---|
| 1: pre-transition selected-action boundary | Actions are dispatched sequentially from the current Game. | Core offers no operation that classifies one already-authority-legal action into HSM output before transition. |
| 2/29: narrow hierarchy-resolved Follow/Violation | Convention hooks update beliefs and choose/interpret actions. | No core `FollowViolation`, Action-License table, independent principle contributions, or hierarchy reducer. |
| 3: strict observer boundary | Private Player models plus `common`; hidden holder thought created unknown. | Visibility is enforced by object contents and per-call `symmetric` flags, not a typed Observer Replay Projection. Physical/visible `state.deck` identities are consulted by deductions. |
| 4: historical actor cannot gain later evidence | Current per-player thoughts persist and correction can replay. | No immutable historical actor projection/checkpoint contract is visible in core; replay reruns current procedural rules with inserted information. |
| 5: literal immutability | `ActualCard.clues`, action events, touch list, and stable order are separate from inferred domains. | Synthetic rewind actions rewrite procedural interpretation; core has no formal literal-versus-Source dependency boundary or proof that literal facts cannot be affected. |
| 6: exact joint physical witness | Copy counts, singleton propagation, subset/naked-set elimination, and current domains. | Independent `possible` sets plus selected subset rules do not constitute complete enumeration/proof of every joint deck-copy-feasible world. No exact witness or matching oracle is exposed. |
| 7: stable card continuity | Stable numeric `order` indexes deck and all thoughts. | Strong analogue; needs fixed-capacity JAX representation and boundary validity masks. |
| 8: deterministic HSM focus | Card fields include focused/clued/status and stable hand order. | Core delegates focus semantics to convention code; no source-independent proof of Phase-1 focus cases. |
| 9/10: reason-preserving ambiguity and no implicit one-hot | `possible`, `inferred`, optional Finesse/lock sets, links, waiting connections. | `inferred` is largely an unlabeled identity set and empty falls back to `possible`; full coexisting application provenance/cardinality is not represented by the core schema. |
| 11/26: exact three-valued applications | Domains and status flags. | No TRUE/FALSE/UNRESOLVED application object quantified over complete feasible worlds. |
| 12–15: exact connections, Prompt/Finesse reduction, source-sensitive obligation | Waiting connections, links, statuses, Finesse IDs/index, transient correction fields. | Core fields can store procedural connections but do not prove complete-chain correlation, unique-owner Prompt, Prompt-before-Finesse, or trusted Source identity/retraction. |
| 16/25: universal Mistaken predicate and transitive Source retraction | `elims`, patches, targeted restore, and procedural rewind. | No “every complete explanation violates” quantifier. No immutable literal/grounded nodes plus stable Convention Application/Derived Belief dependency graph. Recursive repair is explicitly incomplete. |
| 17: configured MCVP | Game subclasses/settings exist. | README coverage/settings are WillFlame-specific; inspected core does not establish project MCVP default/applicability semantics. |
| 18: principle evidence then hierarchy once | Core Good-Touch elimination mutates inference domains. | Belief elimination is not independent selected-action rule evidence; no violation-wins reducer. |
| 19: counterfactual containment | `simulate_clue` and `simulate_action` create hypothetical games. | `simulate_clue` increments the turn count and convention simulation may update persistent fields; no HSM proof that reveal/draw/future consequences are excluded from classification. |
| 20: no invented hard priority | README says the bot expects conventions followed and handles suboptimal play “within reason.” | This behavior is procedural/advisory, not a source-strength-preserving HSM applicability and hierarchy contract. |

Phase-1 anchors:
`prototypes/hsm-realtime/evidence/conventions/semantic-matrix-review.md:63-70,72-137`.

### Additional coverage gaps

**SOURCE FACT.** The README describes a deterministic human-facing bot that
expects conventions to be followed “within reason,” performs no in-game
learning, and supports H-Group levels 1–11 and 13 but not level 12
(`third_party/willflame-bot/README.md:3-23`).

**INFERENCE.** That declared scope is not the repository HSM's exact
selected-action contract. Passing WillFlame tests or reproducing its action does
not prove observer-relative complete-explanation or Follow/Violation parity.

## JAX and batch incompatibilities of the concrete representation

**SOURCE FACT.** The inspected implementation uses JavaScript classes, mutable
object properties, revocable proxies, Maps, Sets, recursive DFS, dynamically
growing arrays, strings/JSON hashes, exceptions, and convention method dispatch
(`third_party/willflame-bot/src/StateProxy.js:23-208`;
`third_party/willflame-bot/src/basics/player-elim.js:18-330`;
`third_party/willflame-bot/src/basics/Game.js:23-173`).

**INFERENCE.** It cannot be placed directly under JAX `jit`, `vmap`, or `scan`.
The transferable structure would need fixed-shape tensors, validity masks,
bounded queues, pure update functions, explicit loop caps/capacity results, and
batch-consistent memory. The current `O(2^M)` subset DFS and linear rewind also
fail the requested predictable hard-latency argument even though `M<=20` in
standard five-player live hands.

## Licence and attribution

**SOURCE FACT.** The vendored WillFlame bot contains GNU General Public License
version 3 (`third_party/willflame-bot/LICENSE:1-17`). Its README says its basic
structure and ideas were themselves taken from Zamiell's example bot and names
the upstream project and convention support
(`third_party/willflame-bot/README.md:1-8`). The containing repository is MIT
licensed (`LICENSE:1-21`).

**INFERENCE / PROCESS REQUIREMENT.** Do not copy WillFlame implementation text
into an MIT prototype without a licence-compatibility decision. Re-derive
high-level patterns independently, cite the upstream repository and exact
commit, and keep provenance in the report. This dossier is technical evidence,
not legal advice.

## Final assessment

1. **SOURCE FACT.** WillFlame retains current physical, per-observer belief,
   connection, and summary state and advances it one incoming event at a time.
2. **SOURCE FACT.** It uses compact identity bitsets and structural sharing, but
   a local event can still trigger all-hand/all-perspective fixed points and an
   exponential ambiguous-card subset DFS.
3. **SOURCE FACT.** It has explicit dirty metadata (`patches`, `elims`) and
   correction replay, while source comments acknowledge incomplete recursive
   repair and incomplete duplicate hypothetical arrangements.
4. **INFERENCE.** Stable IDs, domain bitsets, per-observer state, and dirty
   dependency propagation are promising patterns to re-derive for HSM.
5. **INFERENCE.** The concrete state, cache keys, repair semantics, dynamic
   memory, and procedural convention model cannot establish exact HSM parity,
   hard sub-second latency, or JAX batch suitability.
