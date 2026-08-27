# WillFlame H-Group action-selection trace

## Status, scope, and verdict

This is a bounded, read-only Phase-3 trace of WillFlame's H-Group action
selection. It covers:

- `take-action.js`;
- `urgent-actions.js`;
- `action-helper.js`;
- all four files under `clue-finder/`;
- the action-selection seam in `h-group.js` and `Game.js`;
- the endgame call that is synchronously awaited by `take_action`;
- the four Level-1 test files and representative higher-level action tests;
- the repository README, package metadata, and licence text.

No third-party or protected file was changed. No test, benchmark, Node process,
or profiler was run. Test statements below are static source evidence, not test
results from this investigation.

Evidence labels have these meanings:

- **SOURCE FACT**: directly stated by inspected source or test code.
- **PROVED BOUND**: derived from the loops and stated finite dimensions; it is
  scalar work, not elapsed time.
- **INFERENCE**: a limited consequence of source facts.
- **HYPOTHESIS**: an idea that still requires an exact HSM derivation and test.

### Bottom line

**SCREENED OUT AS A REPLACEMENT; RETAIN AS AN ARCHITECTURAL IDEA SOURCE.**

**SOURCE FACT.** WillFlame's `take_action(game)` returns one chosen
`PerformAction`. The project's selected-action HSM instead accepts an already
selected canonical action and returns two Booleans, `follows` and `violates`.
The latter are universal/existential reductions across retained exact semantic
worlds, after Source retraction, Decision/Guard search, Semantic Cell traversal,
and physical-witness checking. These are different input/output problems
(`third_party/willflame-bot/src/conventions/h-group/take-action.js:212-217`;
`docs/reference/hsm-runtime-complexity-audit.md:770-793,1064-1201`).

**SOURCE FACT.** Normal WillFlame selection is a deterministic hierarchy of
candidate filters, hypothetical clue simulations, urgency buckets, scalar clue
scores, and early returns. Its endgame branch uses a recursive worker with a
30-second cutoff and, by default, retains all no-trash arrangements while
keeping at most three arrangements from each trash-containing pattern group.
Neither branch computes an exact Follow/Violation classification for an
arbitrary selected action
(`take-action.js:217-755`; `shared/endgame.js:21,62-97,134-164,462-574`).

**INFERENCE.** WillFlame supplies valuable patterns—retained per-card domains,
event-updated connection state, bounded direct clue enumeration, local
hypothetical deltas, typed candidate buckets, and deterministic ordering—but
none can be treated as an HSM correctness oracle. Each must be re-derived under
the complete project contract.

## Reviewed primary sources

| Concern | Owning source |
| --- | --- |
| Top-level policy and endgame dispatch | `src/conventions/h-group/take-action.js` |
| Urgency construction | `src/conventions/h-group/urgent-actions.js` |
| Value and play/discard ordering | `src/conventions/h-group/action-helper.js` |
| Candidate enumeration and interpretation | `src/conventions/h-group/clue-finder/clue-finder.js` |
| Hypothetical evaluation and memoization | `src/conventions/h-group/clue-finder/determine-clue.js` |
| Safety forecast | `src/conventions/h-group/clue-finder/clue-safe.js` |
| Fix-clue search | `src/conventions/h-group/clue-finder/fix-clues.js` |
| Retained game/thought state | `src/basics/Game.js`, `src/basics/Card.js`, `src/conventions/h-group.js` |
| Legal clue generation | `src/basics/State.js:295-313`, `src/variants.js:194-223` |
| Endgame search reached by policy | `src/conventions/shared/endgame.js` |
| Examples/corpus | `test/h-group/level-1.js`, `test/h-group/level-1/*.js`, representative `test/h-group/level-{2,3,5,7,9,10,11}.js` |
| Project claims and support boundary | `README.md:1-30` |
| Licence/environment | `LICENSE`, `package.json` |

Paths in this note below `src/` or `test/` are relative to
`third_party/willflame-bot/` unless stated otherwise.

## Exact output and policy boundary

### What WillFlame computes

**SOURCE FACT.** `HGroup.take_action()` delegates directly to the async
`take_action(this)` function. Its result is one play, discard, colour clue, or
rank clue (`src/conventions/h-group.js:27-54`;
`src/constants.js:7-15`).

**SOURCE FACT.** The policy does not receive an arbitrary candidate action.
It constructs a restricted set of actions internally and exits at the first
matching policy branch. Actions omitted by generation or an earlier return are
never evaluated as alternatives (`take-action.js:217-755`).

### What exact selected-action HSM computes

**SOURCE FACT.** The project operation is conceptually:

```text
evaluate_selected_action(lane, selected_action_id, topology, mcvp)
    -> FollowViolation(follows, violates)
```

For a nonempty exact fold, Follow is universal across retained worlds and
Violation is existential; an empty fold returns both false. It rebuilds the
observer projection and plan, interprets accepted history, resolves Mistaken
Action Sources, then exact-solves the selected action
(`docs/reference/hsm-runtime-complexity-audit.md:104-151,383-442,479-560`).

**ADJUDICATION.** Choosing an action that WillFlame regards as strategically
best is not evidence that the action follows the project's convention model.
Not choosing another action is not evidence that the other action violates it.
WillFlame therefore cannot differentially validate either output bit.

## State consumed by action selection

### Public/physical game state

**SOURCE FACT.** The reviewed policy reads, directly or through helpers:

- player hands and card orders;
- visible `state.deck` identities and card metadata (`clued`, `newly_clued`,
  prior clue records and draw index);
- current play stacks, maximum ranks, score and maximum score;
- clue tokens, pace, strikes, deck size, endgame-turn count, and early-game
  flags;
- current/next player indices, player count, names, and variant;
- turn count, discard-state markers, and, in the endgame solver, action history.

Examples are `take-action.js:217-258,311-349,464-500,615-755`,
`clue-finder/clue-finder.js:342-470`, and `clue-finder/clue-safe.js:160-250`.

**SOURCE FACT.** `State.allValidClues(target)` constructs rank 1 through 5 and
one clue for each clueable suit, then removes clues that touch no card
(`src/basics/State.js:295-313`). For ordinary five-suit Hanabi this is at most
ten candidates per target.

### Observer and common thought state

**SOURCE FACT.** `Game` retains a `players[]` thought model for every player and
a separate `common` model. Each `Card` thought can contain `possible`,
`inferred`, finesse/rewind domains, status, focus/reset/hidden/uncertain flags,
and reasoning metadata. `HGroup` additionally retains `moveHistory`,
`finesses_while_finessed`, and `stalled_5`
(`src/basics/Game.js:23-64`; `src/basics/Card.js:121-208`;
`src/conventions/h-group.js:27-87`).

**SOURCE FACT.** Selection reads all three perspectives:

- `me`, notably own `possible`/`inferred` domains and hypothetical stacks;
- `common`, notably chops, play/trash/locked status, links, play links,
  waiting connections, dependent connections, and common hypothetical stacks;
- individual `game.players[target]` models for what a receiver is inferred to
  know, their chop, anxiety play, and loaded/locked state.

Representative owners are `take-action.js:217-294,351-423,464-588`,
`action-helper.js:126-230`, `urgent-actions.js:34-145,213-505`, and
`clue-finder/determine-clue.js:31-119,188-220`.

**SOURCE FACT.** Live draw handling stores unknown identity `(-1,-1)` in the
drawing player's own thought perspective while visible other-player identities
are available; common thoughts start unknown. This is a real information-
boundary mechanism, but it is not the project's evidence-bounded Observer
Replay Projection (`src/basics.js:147-190`).

**INFERENCE.** The action seam consumes an already-maintained epistemic model.
It has no separately typed literal/grounded/remembered/convention-derived
provenance boundary comparable to current HSM. A domain value or flag alone
does not show which Source justified it or how it should retract after a
mistake.

## Candidate generation and ranking

### Policy capsule

The source-faithful high-level flow is:

```text
take_action(game):
    derive own believed-playable and believed-trash orders
    derive special discard candidates; remove overlaps
    bucket own playables into six priorities and choose first/best

    immediately play a bluff or endangered hidden finesse when applicable

    play, save, fix, stall := find_clues(game)
    urgent := find_urgent_actions(...)
    return highest immediate unlock/save/fix action when applicable

    apply generation-discard rules
    score retained play clues plus safe saves; optionally defer a clue

    if narrow endgame trigger:
        await recursive worker and possibly replace its clue with policy clue

    process fixed source-order branches:
        endgame connector play
        finesse clue/play
        blind final-round play
        sarcastic/Gentleman/Baton/Shout/positional actions
        ordinary playable/trash actions
        thresholded best clue interleaved with lower urgency buckets
        early save and stall fallbacks

    discard known trash else chop else locked-discard choice
```

This is a control-flow summary of `take-action.js:217-788`, not a claim that
all branches have equal convention level or are active in every game.

### Play and discard candidates

**SOURCE FACT.** Initial play candidates come from `me.thinksPlayables`.
`determine_playable_card` places them into six buckets: active
finesse/speed-up, connecting plays, self-connecting plays, rank 5, ambiguous
plays, and other/risky plays. It searches the card's possibility set and the
hands for next-rank connections, then deterministically sorts the first bucket
(`action-helper.js:121-230`).

**SOURCE FACT.** `find_best_playable` takes the first nonempty bucket and its
first card, with special ordering for unknown ones, chop-move value checks, and
older-finesse filtering (`take-action.js:31-101`). Thus it ranks a selected
subset; it does not prove every alternative play.

**SOURCE FACT.** Ordinary discard choice is deliberately narrow: known trash,
otherwise common chop, otherwise a locked-hand sacrifice
(`take-action.js:774-788`). The endgame helper returns at most one positional
discard, or one ordinary discard (`take-action.js:155-170`).

**SOURCE-TEXT EDGE CASE.** That helper tests `discardable` by JavaScript
truthiness at line 169. A valid card order `0` therefore produces an empty
candidate list when no positional action exists. This does not prove a
reachable production failure, but it disproves treating the helper as an
exhaustive discard enumerator.

### Clue candidates

**SOURCE FACT.** `find_clues` loops every non-giver target and every valid
colour/rank clue, calls `get_clue_interp`, and classifies surviving clues as
play, save/chop-move, or one of seven stall groups. It retains every accepted
play clue but only the maximum-valued save per target
(`clue-finder/clue-finder.js:327-413`).

**SOURCE FACT.** It then normalizes the downstream-discard remainder term,
generates fix clues unless disabled, and returns four candidate families
(`clue-finder/clue-finder.js:415-484`).

**SOURCE FACT.** `find_all_clues`, used by the endgame worker, narrows this
again to play clues, each target's one save, stall groups 0--2, and distribution
group 6. Other stall candidates never enter the endgame action set
(`take-action.js:138-153`).

### Urgency and total ordering

**SOURCE FACT.** `find_urgent_actions` allocates `2 * prioritySize + 1`
buckets. For each future player it considers early expected clues, whether an
intervening player can clue, locked/anxiety states, direct unlocks,
play-over-save, trash fixes, save urgency, and urgent/nonurgent fixes. It sorts
clues within each bucket by decreasing scalar clue value and appends them after
non-clue actions, explicitly preferring the existing actions on a tie
(`urgent-actions.js:203-343`).

**SOURCE FACT.** `take_action` does not reduce all actions with one objective.
Its source order is the outer priority. For example, it immediately returns an
unlock in bucket zero, handles next-player urgent buckets, later gives a play
clue only if its value reaches `minimum_clue_value`, and falls through to early
saves/stalls/discards (`take-action.js:294-309,653-755`).

**SOURCE FACT.** Clue value is the fixed heuristic:

```text
0.5 * (#finesses + #playables)
+ 0.51 + 0.1 * extra useful new touches
+ 0.01 * elimination count
- #bad touches
- 0.1 * #duplicate chop moves
- 0.1 * avoidable duplicates
- 0.1 * remainder^2
+ a small precision term
```

`select_play_clue` performs a linear maximum scan. Strict `>` means the first
enumerated clue wins exact score ties
(`action-helper.js:21-57`).

**ADJUDICATION.** Array/source order supplies deterministic choices in many
states. The inspected tests do not establish a global HSM-required tie-break,
and the numerical MCVP proxy is not an exact convention proof.

## Hypothetical clue evaluation

### Interpretation pipeline

**SOURCE FACT.** For each raw clue, `get_clue_interp`:

1. computes touched cards and focus/chop;
2. rejects focus interactions with active finesses, linked own cards, or some
   hypothetical-giver situations;
3. simulates the clue from the receiver's perspective;
4. checks whether the resulting inference is acceptable;
5. derives elimination, bad-touch, duplicate, finesse, playable, chop-move,
   discard, safety, and interpretation statistics;
6. converts the result into play/save/stall families or rejects it.

The owning ranges are `clue-finder/clue-finder.js:157-325` and
`clue-finder/determine-clue.js:121-220`.

**SOURCE FACT.** `evaluate_clue` creates a minimal hypothetical game, runs the
convention's clue interpreter, and, for the current player as giver, emulates
turn-boundary side effects before checking acceptability. It caches either the
full hypothetical result or failure (`clue-finder/determine-clue.js:127-178`).

**SOURCE FACT.** `Game.simulateClean` deliberately replaces `rewind` with a
no-op before clue interpretation. Therefore these candidate simulations do
not recursively replay history when a hypothetical interpretation would
normally rewind (`src/basics/Game.js:423-469`).

**INFERENCE.** Disabling rewinds is a major way the clue selector avoids a
history replay inside every candidate. It is not evidence that its hypothetical
state has the exact same repair/retraction semantics as current HSM.

### Safety forecast

**SOURCE FACT.** `clue_safe` simulates the clue, applies a turn update so
waiting connections advance, clears `newly_clued`, and calls `safe_situation`
(`clue-finder/clue-safe.js:153-184`).

**SOURCE FACT.** The safety routine forecasts a next discarder along a single
procedural path. Loaded players either contribute a possible clue or play the
selected finessed card; the forecast checks chop danger, potential clue givers,
an early expected clue, and at most one further connectable sequence
(`clue-finder/clue-safe.js:19-131,194-229`).

**SOURCE FACT.** `connectable` recursively follows the first iterated playable
and returns immediately; it does not explore the remaining playables if that
first continuation fails (`clue-finder/clue-safe.js:40-68`).

**SOURCE-TEXT DISCREPANCY.** The second-discard calculation creates
`has_early_clue2`, but `safe2` uses the earlier `has_early_clue` variable. The
return uses `has_early_clue2` for the discard field
(`clue-finder/clue-safe.js:219-228`). This is internally inconsistent source,
not a proven reachable mismatch; it must not be copied into an exact design.

**ADJUDICATION.** `safe` means safe under this forecast, not safe in every
observer-consistent physical world. There is no physical-witness CSP or exact
deck-copy all-different check at this policy seam.

### Expected and fix clues

**SOURCE FACT.** `find_expected_clue` is a generator over other targets and
their valid clues. Callers often request only `.next()`, so the search stops at
the first clue satisfying basic or caller-specific expectations. It sets
`hypothetical`, `noFix`, and `noRecurse` by default
(`clue-finder/clue-finder.js:121-149`; `urgent-actions.js:153-177`).

**SOURCE FACT.** Fix-clue generation first heuristically identifies a card as
needing repair. It then re-simulates existing play/save candidates that do not
touch that card plus direct clues that do. Only candidates meeting one of two
local criteria are retained (`clue-finder/fix-clues.js:20-140,143-208`).

**INFERENCE.** Early generator termination and selective fix targets are
appropriate for choosing one bot action, but cannot establish complete
classification of all selected actions or all explanations.

## Retention, reuse, and invalidation

### Persistent derived state

**SOURCE FACT.** Action selection consumes retained `state`, per-player
thoughts, common thoughts, links, waiting connections, hypothetical stacks,
last actions, and H-Group move state. It does not rebuild those structures by
replaying history at the start of `take_action` (`src/basics/Game.js:23-64`;
`src/conventions/h-group.js:27-87`; `take-action.js:217-286`).

**SOURCE FACT.** Actual mistake handling elsewhere can call `Game.rewind`,
which rebuilds from a blank game and replays prior and future actions. Guards
throw after the rewind counter exceeds 100 or when the pre-increment nested
depth is already greater than 3, but one rewind scans a history prefix and
suffix (`src/basics/Game.js:275-364`). This cost is outside
the isolated `take_action` body yet belongs to any full-turn architecture that
borrows WillFlame's retained state.

**INFERENCE.** Persisting derived facts and updating them on accepted actions is
the strongest transferable pattern. Exact HSM would still need explicit
Source/provenance ownership and proved dirty/invalidation rules, including
mistake retraction, rather than relying on mutable flags alone.

### Clue-evaluation cache

**SOURCE FACT.** `evaluate_clue` uses a process-global `Map`. Its key is
`game.hash + JSON.stringify(action)`; its value contains an entire
`hypo_game` and `result`, including cached failures
(`clue-finder/determine-clue.js:127-178`; `src/tools/util.js:21-31`).

**SOURCE FACT.** `Game.hash` includes hands, every player's inferred identity
strings, the entire logged deck, the last action-list entry, clue tokens, and
turn count. It omits at least `possible` domains, most per-card flags,
waiting connections, links, hypothetical stacks/plays, play stacks, discard
state, strikes, pace, and H-Group move fields—all of which are read directly or
indirectly by clue evaluation (`src/basics/Game.js:109-120`).

**PROVED KEY LIMIT.** Over the representable in-memory state space, the cache
key is non-injective with respect to consumed state: two games can share every
keyed field while differing in an omitted `possible` domain or waiting
connection, and clue evaluation reads those omitted fields. Reachability of a
wrong hit was not tested, but the key cannot support an exact-cache proof as
written.

**SOURCE FACT.** The cache is initialized to a new unbounded `Map` at game
initialization and in the endgame worker. No per-turn eviction or capacity is
present in the reviewed path (`src/command-handler.ts:166-178`;
`src/conventions/shared/endgame.js:576-582`).

**PROVED SPACE SHAPE.** If `M` distinct keys are evaluated, the Map has
`Theta(M)` entries, and every successful entry retains a hypothetical-Game
reference plus its result. The worst-case retained payload is
`O(M * |hypo_game|)` before accounting for structural sharing, with no
source-level fixed `M`. This is incompatible with predictable fixed-shape JAX
memory.

**SOURCE FACT.** `find_clues` also stores each candidate's hypothetical game in
a local `hypo_games` object, but the current function no longer reads that
object after population (`clue-finder/clue-finder.js:352-375,440-445`). This is
ephemeral retention, not cross-turn reuse.

## Where exhaustive proof is avoided

The following are source mechanisms, not criticisms of a bot whose purpose is
action choice:

| Mechanism | Exact source behavior | Why it cannot establish HSM exactness |
| --- | --- | --- |
| Restricted input problem | Generate and return one action | Never classifies an arbitrary selected action |
| Candidate filtering | Rejects clues before ranking based on focus, finesse, links, safety, value and interpretation | A rejected candidate gets neither Follow nor Violation proof |
| One save per target | Reduces all save candidates with `maxOn` | Loses alternatives and their semantics |
| First expected clue | Generator callers use `.next()` | Existence/first match, not all valid explanations |
| Single-path safety | Forecasts likely plays/clues/discard and first connection | Not universal over legal or physical worlds |
| Scalar value | Weighted heuristic and threshold | Strategic score is not a logical convention predicate |
| Fixed early returns | Source order dominates later candidates | No exhaustive action comparison or hierarchy proof |
| Narrow discard helper | At most one ordinary/positional discard | Not all authority-legal discards |
| Selective fix search | Only flagged cards and candidate/direct clues | No complete provenance repair proof |
| Simulation without rewind | Hypothetical `rewind` is disabled | Avoids replay cost but omits that repair mechanism |
| Incomplete memo key | Reuses by a subset of consumed state | No exact invalidation argument |
| Endgame action pruning | Uses selected H-Group clues and at most one discard | Not the full legal action set |
| Endgame sampling | Retains the no-trash group but keeps at most three arrangements from each trash-containing pattern group by default | Explicitly lossy physical-world reduction |
| Endgame timeout | Throws/returns unsolved after 30 seconds | No sub-second or worst-case qualification |

The key sources are `clue-finder/clue-finder.js:129-149,157-325,342-484`,
`clue-finder/clue-safe.js:40-68,194-229`, `action-helper.js:21-57`,
`take-action.js:143-170,217-788`, and
`shared/endgame.js:62-97,134-164,343-408,462-574`.

## Complexity and growth

### Symbols

For standard five-player, five-suit Hanabi:

- `P = 5` players;
- `K = 4` live cards per hand (`src/constants.js:31`);
- `C <= 50` physical cards;
- `I = 25` base identities;
- `q_t <= 10` raw colour/rank clues for one target;
- `Q = sum(q_t) <= 40` raw clues from one giver to four targets;
- `W` retained waiting-connection records;
- `Lk` retained links/play links;
- `h` action-history length;
- `E_hyp` cost of one hypothetical clue interpretation with safety bypassed;
- `E_safe` cost of one current-giver interpretation including safety forecast;
- `F_sim` cost of one fix-clue simulation;
- `X_end` cost of the recursive endgame worker.

`E_hyp`, `E_safe`, and `F_sim` are intentionally symbolic. They invoke the
convention interpreter and maintained thought/connection machinery outside
these four action files; replacing them with a constant would hide the main
cost.

### Normal clue/action path

**PROVED BOUND.** Raw clue enumeration performs at most `Q = 40`
`get_clue_interp` calls in standard five-player play. The bound is on call
count, not on work inside each call
(`clue-finder/clue-finder.js:356-405`; `src/basics/State.js:298-313`).

**PROVED BOUND.** A safety forecast may call `early_game_clue` once on its first
discard forecast and once on its second. Each early-game query can scan
valid clues for eligible hypothetical giver/target pairs until a match or
exhaustion. Because those nested evaluations set `hypothetical` and
`noRecurse`, they bypass another safety call. The candidate/safety structure is
therefore quadratic in clue count in the exhausted early-game case, not
unbounded recursive clue finding:

```text
clue interpretation phase
    = O(Q * (base_simulation + Q * E_hyp))
```

Constant factors depend on which safety branch runs
(`clue-finder/determine-clue.js:188-220`;
`clue-finder/clue-safe.js:194-229`; `urgent-actions.js:153-177`).

**PROVED BOUND.** In the worst structural fix-clue case, up to `(P-1)K` cards
each scan that target's retained play/save clues plus at most ten direct clues:

```text
fix phase = O((P-1) * K * (q_max + 10) * F_sim)
```

This is loose because many cards are rejected before simulation, but source
contains no tighter universal logical count (`clue-finder/fix-clues.js:34-140`).

**PROVED BOUND.** Outside simulations, playable bucketing is bounded by
`O(K * I * P * K + K log K)`, clue selection is linear in retained candidates,
urgent-clue sorting is `O(A log A)` for `A` retained urgent entries plus local
target/hand scans, and play-over-save is `O(Q * P * K)` under constant-time set
predicates
(`action-helper.js:126-230`; `urgent-actions.js:89-145,213-343`).

**INFERENCE.** For five-player base Hanabi, raw action and clue counts are
small. The expensive unknown is repeated hypothetical interpretation and
cloning, including its dependence on `C`, `I`, `W`, and `Lk`. This trace found
no timing evidence or hard scalar upper envelope for those internals.

### History and memory growth

**SOURCE FACT.** The normal `take_action` policy has no unconditional loop from
turn zero through history. It mostly consumes retained current state. However,
the endgame action generator scans backward through `actionList`, and actual
mistake rewinds replay history (`shared/endgame.js:362-371`;
`src/basics/Game.js:275-364`).

**INFERENCE.** Later-turn work can still grow with accumulated dynamic arrays
(`W`, links, thought rows, history), the number of distinct global-cache keys,
and endgame search depth. No static capacity, amortized bound, or latency cap
below one second is established here.

### Endgame branch

**SOURCE FACT.** The policy awaits a new worker when the game is in endgame and
the missing score is at most `suits + 1` (`take-action.js:425-462`). The worker:

- sets a 30-second deadline;
- enumerates or samples own-card arrangements;
- recursively considers candidate actions and possible draws;
- memoizes states in dynamic Maps;
- branches until a win/loss/trivial result or deadline.

The owners are `shared/endgame.js:62-245,343-450,462-574`.

**PROVED BOUND.** `X_end` is not bounded below one second by source; the explicit
deadline is 30 seconds. The recursion is finite for a finite remaining game but
has a data-dependent branching product over arrangements, actions, draws, and
remaining turns. This path alone disqualifies WillFlame's complete selected
action policy from the research latency gate.

## JAX and simultaneous-game assessment

**SOURCE FACT.** The inspected implementation is Node/JavaScript and requires
Node `^22.6.0`. The policy uses dynamic objects and arrays, mutation and sort,
generators, Maps with full-Game values, recursion, JSON/string hashing, logging
state, async Promises, and a worker thread conditionally created by an endgame
action call (`package.json:1-21` and the sources above).

**ADJUDICATION.** It is not JAX-`jit` compatible, does not have static shapes,
does not expose `vmap`/`scan` composition, and has no fixed predictable memory
or device-only timed path. The async endgame Worker is direct host control.

**HYPOTHESIS.** Re-derived candidate families and dirty-event queues could be
encoded as fixed-capacity integer/bitset tables and batched across games. That
would be a new algorithm; transliterating these dynamic control flows would not
meet the requirement.

## Semantic gap matrix against exact selected-action HSM

| Required HSM property | WillFlame action-selection evidence | Adjudication |
| --- | --- | --- |
| Already-selected action input | Internally generates candidates | **Missing; different problem** |
| Exact `(follows, violates)` output | Returns one `PerformAction` | **Missing** |
| Observer-relative information | Own/other/common thought models and hidden own identities | Useful pattern, but no evidence-bounded replay projection |
| Literal/grounded/remembered/convention distinction | Possible/inferred domains and flags | No typed provenance equivalence shown |
| Accepted-action history semantics | Retained state; actual rewinds can replay | Different repair model; simulation disables rewind |
| Action Licenses and hierarchy | Fixed policy branches and urgency buckets | Ranking is not exact license classification |
| Follow/Violation reduction | No analogous result | **Missing** |
| Sources/dependency retraction | Links/waiting connections; rewinds for mistakes | No exact Source DAG/fixed-point parity |
| Mistaken Action behavior | README/source say rewinds can repair prior interpretation | Not current HSM's simultaneous Source disabling proof |
| Knowledge Frame satisfiability | Identity domains and eliminations | No equivalent frame solver demonstrated |
| Decision and Guard semantics | Procedural conditionals | No enumerated exact Decision-domain proof |
| Semantic Cell equivalence | None at policy seam | **Missing** |
| Physical-witness feasibility | Concrete/hypothetical state and endgame arrangements | No exact joint witness check; endgame samples |
| Exact deck-copy/cardinality | Underlying card elimination may use counts | Not shown equivalent to exact witness/cardinality CSP |
| Convention priority/reduction | Source-ordered policy and numeric MCVP | Strategic policy differs from semantic hierarchy |
| Full convention families | README claims H-Group levels 1--11 and 13; not 12 | Different and incomplete support boundary |
| Deterministic tie behavior | Stable enumeration/source order in many branches | Tests permit multiple outputs; no project parity proof |
| Fixed-capacity qualification | Dynamic arrays/Maps and recursive worker | **Incompatible** |
| JAX transforms/batching | Node async policy | **Missing/incompatible** |

Current-HSM meanings in this table are grounded in
`docs/reference/hsm-runtime-complexity-audit.md:372-560,770-793,1064-1201`.
WillFlame is never used as a correctness oracle.

## Concrete incompatible assumptions and counterexamples

1. **Selection is not classification.** A WillFlame action test can pass while
   every unchosen legal action remains unexamined. No conversion from “not
   selected” to “violates” is valid.
2. **Safety is procedural, not universal.** If two possible connecting plays
   exist and the first iterated one fails while the second succeeds,
   `connectable` returns the first result and never explores the second
   (`clue-safe.js:51-67`).
3. **Cache equality is weaker than semantic equality.** Two representable games
   with equal inferred sets and keyed public fields but different `possible`
   sets or waiting connections have the same `Game.hash`, despite evaluation
   reading those differences.
4. **Endgame belief reduction is lossy.** With more than three arrangements in
   a nonempty trash-pattern group, default endgame search retains only the first
   three and redistributes the group's probability. The all-no-trash group is
   retained separately (`shared/endgame.js:145-164`).
5. **Fallback actions need not be convention proofs.** At eight clues and no
   valid stall, the policy may play the discardable card or slot one; another
   fallback returns the first valid clue (`take-action.js:735-746,758-771`).
6. **Intentional signalling actions are policy choices.** Positional play can
   deliberately misplay when strikes permit, and special Gentleman/Baton/Shout
   discards can precede an ordinary play (`action-helper.js:239-293`;
   `take-action.js:571-650,688-697`). Their selection does not classify every
   alternative.
7. **Feature levels differ.** The README states support for levels 1--11 and 13
   but not 12, expects convention-following focus/chop behavior, and performs no
   in-game learning (`README.md:3-23`). This cannot stand in for the project's
   unified documented contract.
8. **Full-turn update cost is displaced.** Normal action choice benefits from
   retained state, but an actual correction can replay history. An HSM design
   must time and bound that maintenance rather than hiding it before selection.

## Test-source evidence and limits

### Static inventory

**SOURCE FACT.** The four Level-1 files contain 56 `it(...)` cases. Eight cases
in `level-1.js` call `take_action`. Across the H-Group test tree, 96 calls to
`await game.take_action()` occur in 16 files. These are text counts from source,
not executed results.

### What the Level-1 cases specify

The eight Level-1 action fixtures specify examples including:

- play clue over save when clue count permits (`test/h-group/level-1.js:17-42`);
- lower-touch critical save choice (`level-1.js:44-61`);
- discard rather than an explicitly unsafe save (`level-1.js:132-152`);
- a clue that sets up double saves (`level-1.js:154-171`);
- early-game double-chop-two save (`level-1.js:242-258`);
- deferring a clue to another giver (`level-1.js:307-325`);
- urgent play clue to a threatened chop (`level-1.js:327-343`);
- choosing some play rather than clueing an own-hand link
  (`level-1.js:345-361`).

Other Level-1 cases establish fixture-local candidate behavior: reject a
visible-duplicate two-save, prefer a save that fills a play, exclude a save in
front of a finesse, exclude nonsensical/out-of-order play clues, admit selected
trash-touch finesses, and count bad-touch orders
(`level-1.js:101-130,173-206`; `level-1/play-clues.js:184-237`;
`level-1/good-touch-principle.js:301-323`).

### What the corpus does not establish

**SOURCE FACT.** The eight Level-1 complete action fixtures use only two to four
players. The five-player Level-1 fixture at `level-1.js:173-206` checks
`find_clues`, not complete `take_action`.

**SOURCE FACT.** Some broader tests intentionally allow multiple answers or
assert only action kind, so the corpus does not define a unique global tie
contract. Representative cases are `test/h-group/level-2.js:885-900` and
`test/h-group/level-5.js:378-390`.

**ADJUDICATION.** The inspected tests are useful bot-policy examples. They do
not establish observer-indistinguishability, typed provenance, exact Source
retraction, Mistaken fixed-point parity, all physical witnesses, exact
cardinality feasibility, Semantic Cell equivalence, every alternative action's
two masks, JAX transformability, latency, memory, or batch scaling.

## Transferable patterns, with required exactness work

| Pattern worth retaining | Why useful | Proof/engineering obligation before HSM use |
| --- | --- | --- |
| Retain current observer/common domains | Avoid unconditional history rebuild on each query | Event-complete update rules and observer-boundary proof |
| Retain explicit connection records | Localize finesse/delayed dependencies | Typed Source ownership, dependency retraction, capacity bound |
| Enumerate only ten direct clue labels per target | Small standard-Hanabi outer action set | Must compile/classify the supplied selected action even if policy would omit it |
| Hypothetical delta simulation | Reuses current state for candidate consequences | Must preserve all repairs and physical worlds, or prove a sufficient delta |
| Typed play/save/fix/stall buckets | Good static-layout vocabulary | Buckets cannot replace exact licenses/hierarchy reduction |
| Deterministic lexicographic/source order | Reproducible tie behavior | Align with normative project tie rules, not JS insertion accidents |
| Dirty/incremental thought updates | Promising online small-update structure | Conservative invalidation and exact fallback with bounded work |
| Memoize identical semantic subproblems | Potentially removes repeated clue simulations | Complete canonical key, checked equality, fixed capacity, eviction proof |
| Separate cheap policy filters from expensive simulation | Useful scheduling idea | Filters must be conservative for classification, never drop a valid explanation |

**HYPOTHESIS.** The most promising transferable architecture is not the
WillFlame policy itself. It is a fixed-capacity, observer-keyed truth-maintenance
state that persists literal domains and Source dependencies, processes accepted
actions with an event queue, and answers the selected action from exact compiled
state. This note supplies no prototype or correctness proof for that design.

## Licence and attribution boundary

**SOURCE FACT.** The vendored repository includes the GNU General Public
License version 3 text in `third_party/willflame-bot/LICENSE`. Its README says
the bot is no longer actively developed and credits structural ideas from
Zamiell's example bot (`README.md:1-8`). `package.json` has no separate
`license` field.

**ADJUDICATION.** This research note copies no implementation. Any future use
should re-derive high-level algorithms from the semantic problem and cite the
idea source. Incorporating or adapting code requires a separate licence-
compatibility decision; this note is not legal advice.

## Final disposition

| Question | Result |
| --- | --- |
| Correct oracle for project HSM? | **No** |
| Same input/output problem? | **No** |
| Exact over all observer-consistent worlds? | **No evidence; endgame is explicitly sampled** |
| Complete action enumeration? | **No** |
| Static-shape JAX path? | **No** |
| Sub-second complete-path evidence? | **No; no measurement, and endgame allows 30 seconds** |
| Useful transferable patterns? | **Yes, after exact re-derivation** |
| Candidate-funnel verdict | **SCREENED OUT as replacement; architectural patterns retained** |

No measured or universal performance claim follows from this trace.
