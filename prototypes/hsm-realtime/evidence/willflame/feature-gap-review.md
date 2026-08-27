# WillFlame unified feature-gap and source-fidelity review

## Review mandate, authority, and independence

This is the independent Phase-3 synthesis of the pinned WillFlame bot as an
architectural idea source. It is not an algorithm selection, an HSM correctness
oracle, or a performance claim. The reviewed submodule is
`third_party/willflame-bot` at commit
`0e4c0ea8188e3907f408eeb49410e64422141a77` (2026-03-16).

I read these secondary dossiers completely:

- `prototypes/hsm-realtime/evidence/willflame/core-state-incremental.md`;
- `prototypes/hsm-realtime/evidence/willflame/interpretation-connections.md`;
- `prototypes/hsm-realtime/evidence/willflame/action-selection.md`; and
- the 29-feature, 20-invariant Phase-1 authority matrix at
  `prototypes/hsm-realtime/evidence/conventions/semantic-matrix-review.md`.

I then inspected the decisive primary source and direct-test ranges cited below.
The Phase-1 matrix remains the semantic comparison authority; WillFlame source
and tests establish only what WillFlame does.

### Authorship abstention

I authored `interpretation-connections.md`. I therefore **abstain from approving
that dossier as an independent reviewer**. No claim in this synthesis is treated
as corroborated merely because it appears there. Connection and invalidation
claims below were rechecked against primary source, the independent core/action
dossiers, and a separate read-only correlation audit. Corrections to my dossier
are listed explicitly near the end.

Evidence labels:

- **SOURCE FACT**: directly visible in the pinned source, tests, licence, or the
  project semantic authority.
- **PROVED BOUND**: follows from cited control flow under stated finite symbols;
  it is scalar-work analysis, not latency.
- **MEASURED**: an executed result. There are no MEASURED claims here.
- **INFERENCE**: a source-grounded consequence not directly asserted upstream.
- **HYPOTHESIS**: a pattern that still needs an original exact HSM derivation,
  prototype, and validation.

Unless a path is written in full, H-Group source basenames resolve under
`third_party/willflame-bot/src/conventions/h-group/` (including its
subdirectories), basics basenames resolve under `src/basics/`, and test anchors
resolve under `third_party/willflame-bot/`. This scope rule disambiguates
basenames that recur in other convention implementations.

No test, Node command, benchmark, profiler, or JAX workload was run for this
review.

## Unified disposition

**INFERENCE — `SCREENED OUT` as an HSM replacement or correctness oracle.**
WillFlame solves a different problem. It maintains mutable bot beliefs, interprets
accepted events procedurally, generates a subset of candidate actions, and returns
one action. Exact selected-action HSM accepts one already authority-legal selected
action at the unchanged replay boundary and returns only hierarchy-resolved
`(follows, violates)` (`take-action.js:L212-L217`; Phase-1 F27/F29 at
`semantic-matrix-review.md:L68-L70` and invariants 1–2 at `L77-L82`).

**SOURCE FACT:** WillFlame has serious retained-state engineering: stable card
orders, one-word identity domains, private/common thought models, waiting
connections, event-local updates, copy/Good-Touch propagation, hypothetical clue
simulation, and targeted correction replay (`basics/Card.js:L108-L207`;
`basics/Player.js:L20-L78`; `basics/Game.js:L23-L85`, `L275-L469`).

**SOURCE FACT:** its README advertises H-Group levels 1–11 and 13, not level 12,
and says the bot expects convention-following play “within reason.” That support
boundary is not the project's unified exact selected-action contract
(`third_party/willflame-bot/README.md:L6-L23`).

**SOURCE FACT:** Its concrete semantics are intentionally selective. Connection
search returns early and applies Occam reductions; Play can be deleted in favor
of Save; action selection uses candidate filters, numeric value, fixed branch
order, and early returns. The default endgame code seeds its output with all
no-trash arrangements, then appends up to the first three arrangements from
*every* group—including a present no-trash group again—with each group's total
probability redistributed over those appended rows. It also permits a 30-second
search window
(`connecting-cards.js:L397-L453`; `connection-helper.js:L476-L538`;
`focus-possible.js:L398-L415`; `take-action.js:L217-L755`;
`shared/endgame.js:L62-L97`, `L134-L164`, `L462-L574`).

**INFERENCE:** Stable indexing, compact domains, retained dependency records, and
dirty propagation are worth re-deriving. First-match interpretation, mutable
union notes, incomplete invalidation, sampled worlds, policy scoring, dynamic
caches, and replay limits cannot transfer as exact semantics.

## Unified architecture and dataflow

### Retained layers

| Layer | WillFlame representation and role | Source-fidelity boundary |
|---|---|---|
| Physical/public state | `State`: hands of stable orders, deck records, stacks/discards, tokens/strikes, turn/final-round state, variant, and `actionList`. | **SOURCE FACT:** current-game state, not an immutable HSM replay archive/projection (`basics/State.js:L21-L104`). |
| Stable card record | `ActualCard` carries physical identity/order/literal clues; each perspective's `Card` adds `possible`, `inferred`, status, locks, and reasoning metadata. | **SOURCE FACT:** strong literal/convention split, but not the complete Literal/Grounded/Remembered/Derived provenance algebra (`basics/Card.js:L12-L207`). |
| Observer models | One `Player` per seat plus `common`, each with thoughts and summaries. | **SOURCE FACT:** real privacy mechanism; not a typed proof that later outer-observer evidence never enters a historical actor view (`basics/Game.js:L68-L85`; `basics.js:L147-L190`). |
| Identity domain | One JavaScript 32-bit bitmask over suit/rank identities. | **SOURCE FACT:** constant-size set algebra for standard five-suit `I=25`; no joint-world relation (`basics/IdentitySet.js:L7-L101`, `L139-L184`). |
| Dependencies | Dynamic links, play links, waiting connections, old inferences, elimination ledgers, patches, hypothetical stacks/maps. | **SOURCE FACT:** useful retained summaries; no complete Source/justification DAG (`basics/Player.js:L20-L78`; `basics/helper.js:L23-L85`, `L145-L167`). |
| History/correction | Full grouped action list, last actions, clue/reason turns, hand history, base snapshot, and synthetic rewind actions. | **SOURCE FACT:** ordinary updates are incremental, while correction can rebuild and replay; a rewind-count failure is explicit and a depth check exists, although the inspected copying does not establish a clean recursion-depth cap (`action-handler.js:L25-L200`; `basics/Game.js:L133-L139`, `L275-L364`). |
| Counterfactual evaluation | Minimal-copy clue simulation plus process-global `Map` cache keyed by `Game.hash + action`. | **SOURCE FACT:** simulation disables rewind; key omits consumed semantic fields; storage has no fixed capacity (`basics/Game.js:L113-L120`, `L423-L469`; `determine-clue.js:L127-L177`). |
| Bot policy | Believed play/trash sets, clue families, urgency buckets, scalar clue value, fixed early-return ladder, optional endgame worker. | **SOURCE FACT:** chooses one action; it is not an action-license or Follow/Violation evaluator (`take-action.js:L217-L788`; `urgent-actions.js:L203-L343`). |

### Event and query flow

```text
accepted public event
  -> append event to actionList
  -> update physical State and literal card domains
  -> update common and per-player thought models
  -> run card-count / Good-Touch / link / hypothetical-stack maintenance
  -> for clues: choose focus, construct procedural play/save routes,
                reduce routes, write notes and waiting connections
  -> on later turns: scan/advance/remove waiting connections
  -> if targeted undo is inadequate: rewind-count-guarded,
                                        history-dependent synthetic replay

bot action query
  -> read retained thoughts, links, connections, and game state
  -> enumerate/filter clue, play, discard, and special-action candidates
  -> simulate retained clue candidates with rewind disabled
  -> score/bucket candidates and return at the first applicable policy branch
  -> in a narrow endgame: await sampled recursive worker (30-second cutoff)
```

This is a source-order synthesis of `action-handler.js:L25-L200`,
`basics.js:L20-L248`, `interpret-clue.js:L376-L909`,
`update-turn.js:L118-L249`, `clue-finder/clue-finder.js:L327-L484`, and
`take-action.js:L217-L788`.

**INFERENCE:** WillFlame removes unconditional replay from the normal action
query by paying update and retention costs when events arrive. That is a useful
topological pattern, not evidence that all required maintenance is local,
complete, bounded, or included in a sub-second measurement.

## Evidence boundary

| Claim category | What this review establishes | What it does not establish |
|---|---|---|
| Source architecture | **SOURCE FACT:** concrete fields, loops, reductions, cache/replay mechanics, and policy output. | Intended guarantees not encoded by source. |
| Direct tests | **SOURCE FACT:** committed fixtures assert selected WillFlame states/actions. | Executed success here, reachability completeness, exhaustive semantics, or HSM parity. |
| Complexity | **PROVED BOUND:** source-visible call counts and loose branching/history bounds. | XLA cost, wall time, amortized latency, or hardware performance. |
| Exactness | **SOURCE FACT:** several paths are explicitly selective or sampled. | That every unmarked path is sound/complete for HSM. |
| Performance | **MEASURED:** none. | Any sub-second, memory, throughput, or batch claim. |
| JAX | **SOURCE FACT:** concrete code uses Node classes, mutation, recursion, Maps, async workers, and dynamic arrays. | Performance of an original fixed-shape re-derivation. |

## Decisive source-fidelity adjudications

### Identity-correlated connection alternatives

**SOURCE FACT — partial retention:** each retained `WaitingConnection` binds one
focus order, one target `inference` identity, and one ordered `connections[]`
sequence (`types.js:L48-L85`; `interpret-clue.js:L151-L168`). Direct tests retain
simultaneous records for different target identities and different chain lengths
(`test/h-group/level-2.js:L588-L605`, `L674-L692`).

**SOURCE FACT — incomplete relation:** candidate construction does not retain all
identity/route/owner explanations. It returns the first acceptable unknown-owner
route, deduplicates some same-identity symmetric routes, deletes same-identity
Play when Save exists, and prunes by an Occam order
(`connecting-cards.js:L397-L453`; `connection-helper.js:L116-L140`,
`L476-L538`; `focus-possible.js:L398-L415`). Assignment projects route evidence
into mutable per-card sets: it replaces/intersects `inferred` in some branches,
unions it only for existing superposition/uncertainty, and assigns `finesse_ids`
only for uncertainty. It stops writing later notes after an ambiguous next
connector (`connection-helper.js:L252-L404`).

**INFERENCE — decisive answer:** WillFlame preserves a finite dynamic list of
correlated alternatives that survived its reductions. It does **not** preserve or
prove a complete HSM-valid alternative relation. The record shape is transferable;
the construction, flattening, and pruning semantics are not.

### Update and rewind invalidation

**SOURCE FACT:** `update_turn` scans waiting connections and applies domain-
intersection and reaction-specific rules; `remove_finesse` subtracts identities
and may restore `old_inferred`; `rewind` replays with inserted synthetic actions
(`update-turn.js:L24-L90`, `L118-L249`; `update-wcs.js:L23-L77`;
`basics/Game.js:L275-L364`). Rewind throws after more than 100 counted rewinds;
the source also checks `rewindDepth > 3`, but `createBlank` does not visibly carry
that field, so this review does not promote it to a proved nested-depth cap.
`checkFix` explicitly lacks recursive-elimination trigger tracking
(`basics/Game.js:L133-L139`, `L284-L289`; `basics/helper.js:L145-L167`).

**INFERENCE — decisive answer:** no sound-and-complete invalidation proof is
present. Neither local subtraction/snapshot restore nor count-guarded,
history-dependent procedural replay
establishes “retract every and only transitive consequence of this Source.” Direct
regression fixtures show examples, not the HSM Mistaken universal quantifier or
Source-closure invariant.

### Selection versus classification

**SOURCE FACT:** `take_action` never receives the action to classify. It internally
generates restricted candidates, keeps at most one save per target, often stops at
the first expected clue, and returns at the first policy branch
(`clue-finder/clue-finder.js:L121-L149`, `L327-L413`;
`take-action.js:L217-L755`). A weighted clue score and numeric threshold are
strategic ranking, not logical evidence (`action-helper.js:L21-L57`).

**INFERENCE — decisive answer:** choosing an action does not prove Follow;
omitting or not choosing an action does not prove Violation. WillFlame action tests
cannot serve as a differential oracle for either selected-action output bit.

### Counterfactual and endgame exactness

**SOURCE FACT:** ordinary candidate-clue simulation disables rewind, may emulate a
turn update, and increments its local turn (`basics/Game.js:L423-L469`;
`determine-clue.js:L127-L177`). With the default Monte Carlo flag, endgame
arrangement reduction starts with every no-trash arrangement, then appends up to
the first three from each group—including a present no-trash group a second
time—after
redistributing that group's probability across the appended rows. Search stops at
a 30-second deadline
(`shared/endgame.js:L62-L97`, `L134-L164`, `L462-L574`).

**INFERENCE:** both are suitable bot-policy approximations/engineering choices,
not the HSM-contained counterfactual boundary or exact physical-witness proof.

## Missing exact-HSM functions

| Required function | Nearest WillFlame mechanism | Exact missing capability |
|---|---|---|
| Pre-transition selected-action entry point | `take_action` chooses a future action; event handlers interpret accepted actions. | Accept one supplied canonical action without transition and return only `FollowViolation`. |
| Observer replay projection | Private/common thought objects. | Typed evidence projection plus immutable historical-actor boundary and remembered-evidence rules. |
| Literal/Grounded/Remembered/Derived algebra | `possible`, `inferred`, flags, and old domains. | Reason-labelled facts/applications with stable Source identities and exact provenance. |
| Action Licenses and rule rows | Procedural candidate acceptance, urgency, and policy buckets. | Independently computed applicable Follow/Violation contributions for the supplied action. |
| Hierarchy reducer | Source-order early returns and one-hot move labels. | One documented semantic reduction after preserving peer meanings and conflicting principle evidence. |
| Exact Knowledge Frame | Card domains plus copy/Good-Touch elimination. | Complete satisfiability and supported domains over all jointly feasible assignments. |
| Physical witness solver | Concrete current deal; local subset elimination; sampled endgame deals. | Exact copy/cardinality/all-different witness for each retained semantic explanation. |
| Decision/Guard evaluator | JavaScript conditionals and heuristic filters. | Exhaustive exact Decision-domain/Guard semantics whose traversal order cannot change output. |
| Semantic Cell quotient | Per-card union sets and waiting records. | Proved equivalence classes preserving all observable HSM results and physical witnesses. |
| Source/Mistaken fixed point | `old_inferred`, `elims`, WC removal, rewind/mistake flag. | Disable an action only when every complete explanation violates; transitively retract precisely its derived closure. |
| Exact connection relation | Retained WCs after greedy/Occam reductions. | Every result-relevant target/identity/ordered-chain/owner alternative or a proved quotient. |
| Contained clue projection | Minimal-copy simulation with rewind disabled and turn side effects. | Action-local counterfactual containing clue facts/meaning but no future-event leakage or omitted required repair. |
| Static JAX state/update | Dynamic Node objects/arrays/Maps/recursion/workers. | Pure fixed-shape arrays, masks, bounded queues, overflow semantics, `jit`/`vmap`/`scan` compatibility. |

## Feature-gap matrix: all 29 Phase-1 families

Status describes resemblance, never semantic approval.

| ID | WillFlame evidence | Fidelity adjudication |
|---|---|---|
| F01 Physical Hanabi / feasibility | State tracks hands, deck, stacks, discards, copy counts; elimination propagates counts (`State.js:L21-L104`, `L222-L341`; `player-elim.js:L24-L330`). | **Partial.** No complete joint witness; endgame deal reduction is sampled. |
| F02 Stable card continuity | Numeric `order` indexes deck, thoughts, links, and WCs across hand shifts (`Card.js:L54-L84`, `L186-L207`; `basics.js:L147-L190`). | **Strong structural analogue.** Needs fixed-capacity adapter and exact transition proof. |
| F03 Literal versus interpretation | Literal clue list/`possible` separated from conventional `inferred` (`Card.js:L124-L190`; `basics.js:L20-L79`). | **Partial.** Grounded/remembered layers and immutable Source ownership are absent. |
| F04 Current reasoned notes | Per-view thoughts, statuses, locks, links, and reasoning turns persist (`Card.js:L124-L208`; `Game.js:L227-L272`). | **Partial.** Mutable sets/flags do not retain complete reason formulas; notes are not selected-action output. |
| F05 Chop / Trash-before-chop | Chop is last card with undefined thought status; chooser prefers known trash then chop (`h-player.js:L34-L69`; `take-action.js:L774-L788`). | **Partial/different predicate.** All-clued known-Trash and classification semantics are unproved. |
| F06 Single-card focus | Normal chop/new/chop-moved/reclue cases plus rank-1/variant rules (`hanabi-logic.js:L35-L107`). | **Partial.** Must prove standard HSM pre-clue gotten/finessed behavior and tie equivalence. |
| F07 Play Clue | Colour/rank focus search and direct/connected play inference (`focus-possible.js:L101-L205`, `L249-L388`). | **Broad procedural analogue.** Not truth over all feasible worlds and no Follow/Violation result. |
| F08 Delayed Play | Same-suit rank walks construct ordered connections (`focus-possible.js:L101-L205`, `L249-L388`). | **Partial.** Greedy owner/card search and Occam pruning lose complete route correlation. |
| F09 Play/Save coexistence | Both may be generated initially. | **Directly incompatible.** Same-identity Play is deleted by Save and final move label is one-hot Save if any (`focus-possible.js:L410-L415`; `interpret-clue.js:L224-L225`). |
| F10 5 Save | Rank-save paths retain critical 5s and standard color-save path excludes ordinary 5 (`focus-possible.js:L31-L90`, `L216-L238`). | **Substantial analogue.** Focus, Trash, coexistence, and exact application proof remain missing. |
| F11 2 Save | Rank-2 save interpretation; selector/test fixture rejects a visible duplicate (`focus-possible.js:L216-L238`; `test/h-group/level-1.js:L101-L113`). | **Partial and split.** Interpretation lacks the normative visible-twin/double-chop test; chooser filtering in one fixture is not semantic parity. |
| F12 Critical Save | Compatible color/rank critical identities can be save candidates (`focus-possible.js:L31-L90`, `L216-L238`). | **Substantial analogue.** Critical/Trash boundary, reason coexistence, and exact witness proof remain open. |
| F13 Good Touch | Literal update invokes Good-Touch elimination; clue scoring records bad touch/duplicates/trash (`basics.js:L65-L79`; `clue-result.js:L46-L118`). | **Partial/different operation.** Belief mutation/score is not independent focus/side rule evidence plus hierarchy. |
| F14 Save Principle | Urgent-save analysis and action priorities protect threatened cards (`interpret-clue.js:L286-L334`; `urgent-actions.js:L213-L343`). | **Partial chooser analogue.** No exact earlier-discard predicate, application proof, or violation-wins reducer. |
| F15 MCVP / Tempo | Numeric `minimum_clue_value`; Tempo convention appears at level 6 (`hanabi-logic.js:L134-L143`; `h-constants.js:L1-L14`; `take-action.js:L653-L680`). | **Different construct.** Not the project's optional/default-off applicability/value predicate. |
| F16 Early Game | Mutable flag; on the ordinary path, a nonfailed discard of an unclued card ends it, after recognized transfer/special-discard paths have already returned (`interpret-discard.js:L192-L203`). | **Conflicting predicate.** Does not resolve the guide/glossary ambiguity and cannot be imported. |
| F17 Chop triage/delegation | Urgency scans future players, clue opportunities, loaded/locked state, and saves (`urgent-actions.js:L213-L343`). | **Chooser heuristic only.** No authoritative capability horizon or selected-action rule row. |
| F18 Play-over-Save / clue form | Policy priority and score/tie ordering prefer selected alternatives (`h-constants.js:L16-L22`; `action-helper.js:L21-L57`). | **Different.** Strategic total order cannot define the Phase-1 conditional preference or violation. |
| F19 Prompt / unique owner | Prompt searched before Finesse among clued candidates (`h-player.js:L145-L186`; `connecting-cards.js:L189-L240`). | **Incompatible reduction.** Fixed first-owner route does not reject multiple qualifying owners. |
| F20 Prompt candidate sequence | One prompt card is selected by hand order and WCs advance components (`h-player.js:L145-L186`; `update-wcs.js:L322-L363`). | **Partial.** One component is not the complete normative candidate sequence/failure relation. |
| F21 Recipient-owned Prompt | Self connection paths and flags exist (`own-finesses.js:L71-L203`, `L218-L466`). | **Partial.** Terminology/reduction differs; complete connector-target suit correlation is not preserved. |
| F22 Finesse | Ordinary, hidden, bluff, self, and layered procedural paths (`connecting-cards.js:L242-L328`; `own-finesses.js:L218-L466`). | **Broad but non-authoritative.** Feature breadth plus tests does not prove HSM completeness; Occam/actual-route assumptions differ. |
| F23 Prompt-before-Finesse / gotten | Prompt tried first; finesse status contributes touched/saved status (`connecting-cards.js:L205-L240`; `Card.js:L246-L260`). | **Partial directional match.** Unique-owner/complete observer-possible Prompt proof is missing. |
| F24 Finesse urgency | WC deferral rules and queued-finesse ordering drive policy (`update-wcs.js:L129-L295`; `take-action.js:L503-L519`). | **Different chosen exception set.** Phase-1 “usually” remains open; policy cannot close it. |
| F25 Mistaken Action / Sources | Local WC retraction, old-domain restore, synthetic identify/ignore replay (`update-wcs.js:L23-L77`; `Game.js:L275-L364`). | **Incompatible exactness model.** No universal complete-explanation test or precise Source closure; recursive undo is incomplete. |
| F26 Meaning constraints / three-valued applications | Multiple focus possibilities may exist before procedural reductions. | **Absent/incompatible.** No TRUE/FALSE/UNRESOLVED applications; union, Occam, and one-hot reductions lose reason structure. |
| F27 Selected-action operation | Interpreter processes events; policy returns one future action (`h-group.js:L27-L54`; `take-action.js:L212-L217`). | **Absent; different input/output problem.** |
| F28 Counterfactual clue boundary | `simulate_clue` copies state and interprets without draw/reveal, then increments turn; action evaluation emulates turn side effects (`Game.js:L423-L469`; `determine-clue.js:L127-L177`). | **Partial but not contained-equivalent.** Rewind is disabled, persistent fields update, and no exact-boundary proof exists. |
| F29 Follow/Violation hierarchy | One-hot interpretation labels and policy priorities (`h-constants.js:L16-L41`). | **Absent/incompatible.** No independent contributions or hierarchy-resolved Boolean pair. |

Coverage: **29/29 Phase-1 feature families reviewed**. F02 is the strongest
structural analogue. F09 is directly incompatible; F26, F27, and F29 lack the
selected-action-critical operation; all other resemblance remains partial or
procedural.

## Invariant-gap matrix: all 20 Phase-1 invariants

The invariant definitions and normative anchors are in
`semantic-matrix-review.md:L77-L137`. “Partial” means a related mechanism exists;
it never means the invariant is established.

| # | Exact invariant | WillFlame review |
|---:|---|---|
| 1 | Pre-transition boundary | **Absent/different.** `take_action` chooses a future action; accepted-action interpretation mutates retained state. There is no supplied-action classifier on an unchanged boundary (`take-action.js:L212-L217`; `action-handler.js:L25-L200`). |
| 2 | Narrow output | **Absent.** Policy returns `PerformAction`; interpreter stores move labels and beliefs, never only `FollowViolation` (`h-group.js:L27-L54`; `h-constants.js:L24-L55`). |
| 3 | Observer boundary | **Partial.** Private/common models hide live own identity, but visibility depends on object contents and caller flags rather than a typed Observer Replay Projection (`basics.js:L147-L190`; `Card.js:L283-L322`). |
| 4 | Historical actor boundary | **Not established.** Current models persist and replay reruns procedural rules with inserted knowledge; no immutable historical-actor projection prevents later evidence leakage (`Game.js:L275-L364`). |
| 5 | Literal immutability | **Partial.** Physical clue lists and `possible` are separate from `inferred`, but synthetic correction changes interpretation and no formal Source boundary proves literal isolation (`Card.js:L54-L84`, `L124-L190`; `Game.js:L275-L364`). |
| 6 | Exact physical witness | **Absent.** Copy propagation and subset elimination are not a complete joint assignment proof, and endgame normally samples some arrangement groups (`player-elim.js:L24-L330`; `shared/endgame.js:L134-L164`). |
| 7 | Stable card continuity | **Strong analogue.** Stable `order` carries beliefs and obligations across slot changes (`basics.js:L87-L118`, `L147-L190`). A fixed-capacity HSM adapter still needs proof. |
| 8 | Deterministic normative focus | **Partial/different.** A deterministic procedural focus exists, with extra rank-1/variant/status cases; equivalence to pre-clue gotten/chop rules is not proved (`hanabi-logic.js:L35-L107`). |
| 9 | Reason-preserving ambiguity | **Incompatible.** Some WCs preserve route correlation, but card sets flatten provenance and Play/Save/route reductions discard reasons (`focus-possible.js:L398-L415`; `connection-helper.js:L252-L404`). |
| 10 | No implicit one-hot | **Incompatible.** Save deletes same-identity Play and final clue interpretation is one label (`focus-possible.js:L410-L415`; `interpret-clue.js:L224-L225`). |
| 11 | Exact three-valued applications | **Absent.** Domain membership/status flags do not mean TRUE in all, FALSE in none, or UNRESOLVED in some complete worlds. |
| 12 | Complete connection correlation | **Partial but incomplete.** Each retained WC binds identity and sequence, while first-match, symmetric dedupe, and Occam discard alternatives (`types.js:L48-L85`; `connecting-cards.js:L397-L453`; `connection-helper.js:L116-L140`, `L476-L538`). |
| 13 | Prompt determinism | **Incompatible.** Hand/player order selects one prompt/route; multiple qualifying owners are not rejected and the full left-to-right candidate sequence is not represented (`h-player.js:L145-L186`; `connecting-cards.js:L397-L453`). |
| 14 | Prompt-before-Finesse | **Partial directional match.** Prompt is tried first, but incomplete unique-owner/possibility search means the required reduction is not proved (`connecting-cards.js:L189-L240`). |
| 15 | Source-sensitive Finesse | **Partial.** Finesse status/origin and WCs persist, but no stable trusted clue Source/application identity or exact retraction relation exists (`connection-helper.js:L336-L407`; `update-wcs.js:L23-L77`). |
| 16 | Mistaken universal quantifier | **Absent/incompatible.** Mistake flags, local repair, and replay never quantify every complete evidence-compatible explanation; recursive undo triggers are missing (`Game.js:L297-L308`; `helper.js:L145-L167`). |
| 17 | Configured MCVP | **Different.** A numeric clue threshold and level-gated Tempo policy do not implement the project's optional/default-off exact rule (`hanabi-logic.js:L134-L143`; `h-constants.js:L1-L14`). |
| 18 | Independent principle evidence, hierarchy once | **Absent.** Good-Touch mutates domains/scores and Save enters policy buckets; no independent rule rows followed by one violation-wins reducer (`clue-result.js:L46-L118`; `urgent-actions.js:L213-L343`). |
| 19 | Counterfactual containment | **Partial/not proved.** Clue simulation excludes a draw/reveal but increments turn, emulates turn updates, and disables rewind (`Game.js:L423-L469`; `determine-clue.js:L141-L150`). |
| 20 | No invented priority | **Incompatible as authority.** Fixed level gates, numeric score, urgency buckets, and source-order returns intentionally hard-code a bot policy (`h-constants.js:L1-L22`; `take-action.js:L217-L755`). |

Coverage: **20/20 Phase-1 selected-action invariants reviewed**. Only invariant
7 has a strong direct structural analogue. None of the 20 is independently
approved as exact HSM behavior by this review.

## Direct-test concordance and limits

No test was executed. The following are **SOURCE FACTS about committed fixtures**:

- multiple live identity/chain WCs are asserted in
  `test/h-group/level-2.js:L588-L605`, `L674-L692`;
- a false Prompt alternative is removed in
  `test/h-group/level-1/play-clues.js:L132-L159`;
- links are created and cleaned after clues, draws, and bombs in
  `test/h-group/level-1/good-touch-principle.js:L127-L249`;
- queued Finesses persist and affect chosen play order in
  `test/h-group/level-5/queued-finesses.js:L14-L180`;
- Level-1 action fixtures cover selected Play-over-Save, critical-save form,
  unsafe-clue rejection, double saves, double-chop 2, delegation, and urgent
  chop protection (`test/h-group/level-1.js:L17-L61`, `L132-L171`,
  `L242-L258`, `L307-L361`); and
- higher-level fixtures deliberately select Sarcastic, Gentleman's, and Baton
  discards (`test/h-group/level-3.js:L140-L153`;
  `test/h-group/level-10.js:L105-L122`, `L373-L392`).

**SOURCE FACT:** the action dossier's static inventory found 96
`await game.take_action()` occurrences in 16 H-Group test files. The eight
Level-1 complete-action fixtures use two to four players; a five-player Level-1
fixture checks clue finding, not the complete chooser. Some tests allow multiple
answers or assert only action kind (`test/h-group/level-2.js:L885-L900`;
`test/h-group/level-5.js:L378-L390`).

**INFERENCE:** these tests are useful procedural regression examples, but they
do not establish:

- arbitrary selected-action classification or both output masks;
- observer-indistinguishability and historical-actor privacy;
- complete reason provenance, Source closure, or Mistaken fixed-point parity;
- every joint physical witness and exact cardinality support;
- complete convention priority/reduction or deterministic HSM tie behavior;
- reachable five-player corpus coverage; or
- runtime, JAX transformation, memory, or simultaneous-game scaling.

### Normative ambiguities remain external blockers

**SOURCE FACT:** the Phase-1 matrix leaves source-contract questions open,
including Early Game, MCVP, Good-Touch/Trash, Prompt qualification/failure,
Finesse scope/urgency, the complete Follow/Violation hierarchy, all-clued Trash,
criticality boundaries, Save uniqueness, remembered visible duplicates, and the
mapping from advisory prose to classification (`semantic-matrix-review.md`,
discrepancies D01, D03–D04, D07–D10, D15–D20).

**INFERENCE — adjudication:** WillFlame's procedural choices do not resolve those normative
questions. Importing its predicate or priority would silently select a contract
interpretation, so candidate work must carry these blockers explicitly until the
project authorities/current source concordance resolve them.

## Work, growth, and JAX boundary

Let standard five-player `P=5`, live hand size `K=4`, live cards `N<=20`,
identities `I=25`, physical cards `C<=50`, raw clues from one giver `Q<=40`,
retained waiting connections `W`, links `L`, and history events `H`.

**PROVED BOUND:** one direct action query can evaluate at most ten clue labels per
other target, hence `Q<=40`; this bounds the outer clue count, not the interpreter
inside each simulation (`State.js:L295-L313`; `clue-finder.js:L356-L405`).

**PROVED BOUND:** exhausted nested Early-Game safety checks have quadratic outer
clue structure because nested hypothetical calls disable another safety recursion;
the interpreter cost remains symbolic (`determine-clue.js:L188-L220`;
`clue-safe.js:L194-L229`; `urgent-actions.js:L153-L177`).

**PROVED BOUND:** `card_elim` contains include/skip subset generation over up to
`N` ambiguous candidates, so one no-change enumeration has an `O(2^N)` call-tree
envelope before per-node work; successful elimination can cause repetition
(`player-elim.js:L154-L238`, `L314-L316`). This is a state-ambiguity risk, not an
exponent in turn number.

**PROVED BOUND:** correction replay is at least linear in traversed history and
can redispatch expensive event updates (`Game.js:L275-L364`). WC maintenance is
dynamic and contains scans of other WCs; the source declares no static `W` cap.

**SOURCE FACT:** the counterfactual cache is an unbounded process-global `Map`
whose key includes hands, all players' `inferred` strings, logged deck, the latest
turn's action array, clue tokens, and turn, but omits consumed fields including
`possible`, WCs, links, several statuses, stacks, strikes, pace, and H-Group move
state (`Game.js:L113-L120`; `determine-clue.js:L127-L177`). Cache reset occurs in
outer replay/live/self-play/test entrypoints, not as an exact per-update
invalidation protocol (`tools/util.js:L21-L31`; reviewed entrypoints).

**PROVED KEY LIMIT:** the key is non-injective over representable consumed
semantic state. Equal keys can coexist with different omitted inputs that clue
evaluation reads. No reachable stale-hit counterexample was executed, but the key
cannot prove exact cache equality.

**SOURCE FACT:** the concrete code uses JavaScript classes, mutable objects,
dynamic arrays, Maps/Sets, proxies, recursion, exceptions, generators, JSON/string
hashing, Promises, and worker threads. The endgame branch explicitly permits a
30-second deadline (`StateProxy.js:L8-L347`; `Game.js:L23-L173`, `L275-L469`;
`take-action.js:L425-L462`; `shared/endgame.js:L62-L97`).

**INFERENCE:** it is not directly JAX-`jit` compatible, statically shaped,
vmappable, or scannable. It supplies no predictable batch memory, device-only
control path, sub-second hard bound, or measured batch behavior.

**MEASURED:** no latency, compilation, memory, throughput, or batch result exists
in any of the three dossiers or this review.

## Transferable patterns re-derived under exact semantics

These are hypotheses for original prototypes, not permission to copy code.

| Re-derived pattern | Useful WillFlame observation | Exact-HSM proof/engineering obligation |
|---|---|---|
| Stable-card tensor indexing | Card order survives slot shifts and keys thoughts/dependencies. | Fixed `C=50` arrays, active masks, exact slot/order transition proof, invariant 7 differential tests. |
| Collision-free identity bitsets | Standard `I=25` fits one word and supports cheap set algebra. | Declared unsigned representation, exact copy/cardinality witness integration; bitsets cannot stand for joint worlds. |
| Common base plus observer deltas | WillFlame materializes a full thought array for every seat plus `common`; their semantic separation suggests, but does not implement, factorization. | A new base-plus-delta layout must prove structural privacy, historical-actor snapshots, remembered evidence, and equality to full observer replay. |
| Typed connection rows with cursor | WC stores source turn, target identity, ordered chain, and next index. | Include empty/direct and every result-relevant route; stable Source/application IDs, world guards, static capacity, no semantic pruning by order. |
| Dirty dependency propagation | Patches, elimination ledgers, WC/link scans localize some updates. | Complete reason-counted dependency graph; conservative transitive dirty closure; equality against full exact recomputation after every event. |
| Materialized exact summaries | Hypothetical stacks/links reduce repeated local derivation. | Complete semantic key, explicit update/invalidation theorem, fixed memory, safe cache-miss/overflow path. |
| Small direct action table | At most 40 raw clue labels from one five-player giver. | Classify the supplied legal action regardless of policy generation; action table is outer enumeration only. |
| Search order as scheduling | Known/short routes often resolve quickly. | Search order may change latency only; prune solely by proved impossibility or observable-result equivalence. |
| Counterfactual delta transform | Clue simulation starts from retained current state. | Pure action-local projection with every required update inside the timed path and no hidden future side effects. |
| Offline replay oracle | Procedural replay helps debug retained updates. | Use outside the qualified path for differential diagnostics; any runtime fallback must itself meet exactness and latency gates. |

**HYPOTHESIS:** the transferable architectural nucleus is a fixed-capacity,
observer-keyed, reason-counted truth-maintenance state: stable-card identity
bitsets for literal domains; immutable Source/application rows; complete
identity-correlated connection rows; dirty reverse-dependency queues; exact
physical-witness support; and a pure selected-action reducer. This review supplies
neither its proof nor its performance evidence.

## Ideas rejected unchanged

| WillFlame mechanism | Verdict for exact HSM | Concrete reason |
|---|---|---|
| Direct code or architecture transplant | **REJECT** | Different operation/output, dynamic host topology, semantic gaps, GPL boundary. |
| First-owner / first-card connection | **REJECT** | Loses unique-owner Prompt and other valid routes. |
| Occam as semantic pruning | **REJECT** | Pivot is one target card's local `possible` membership, not joint physical feasibility; more complex supported explanations may matter. |
| Save-over-Play deletion / one-hot label | **REJECT** | Violates F09 and invariants 9–10. |
| Per-card union as explanation store | **REJECT** | Loses route/reason/world correlation and cannot support Source retraction. |
| `old_inferred` snapshot/subtraction | **REJECT as invalidation proof** | No support counts, derivation DAG, or recursive trigger closure. |
| Synthetic rewind as exact fallback | **REJECT** | Replays the same procedural interpreter, has failure checks, and costs grow with history. |
| Existing clue cache/key | **REJECT** | Key omits consumed state, Map is dynamic/unbounded, invalidation is not proved. |
| Subset DFS in timed JAX path | **REJECT unchanged** | Dynamic recursion and `O(2^N)` envelope; no static device control or hard latency evidence. |
| Single-path safety forecast | **REJECT as universal proof** | `connectable` returns from the first iterated playable and does not quantify all worlds (`clue-safe.js:L45-L68`). |
| Sampled/30-second endgame | **REJECT** | Explicitly lossy worlds and incompatible latency boundary. |
| Numeric clue value / policy order | **REJECT as semantic hierarchy** | Action utility and source order are not exact Follow/Violation evidence. |
| WillFlame test suite as oracle | **REJECT** | Fixture-local bot behavior, incomplete five-player/action-mask coverage, and some nonunique outputs. |

## Cross-author reconciliation and corrections

### Independent core dossier

The core dossier's principal claims survive review: ordinary event-incremental
retention, stable per-perspective card state, structural sharing, dynamic global
propagation, exponential subset elimination, incomplete recursive repair, and
history replay are directly source-supported. Qualifications retained here:

- structural sharing copies shallow ancestor containers; it is not an `O(1)`
  persistent vector (`StateProxy.js:L25-L235`);
- per-card domains plus selected count/subset rules are not a complete joint-world
  solver;
- “incremental” means no unconditional full replay, not dependency-minimal or
  history-independent work; and
- no core test or source comment supplies an exact invalidation theorem.

### Independent action-selection dossier

The action dossier's different-problem adjudication is confirmed. Precision
points incorporated here:

- **SOURCE-TEXT CORRECTION:** the default endgame first seeds the result with all
  no-trash arrangements, then loops over every group including no-trash and
  appends up to its first three with redistributed group probability. Thus, when
  present, the first no-trash rows are duplicated/reweighted, while nonempty
  trash groups are truncated (`shared/endgame.js:L145-L164`);
- `Game.hash` contains the latest turn's whole action array, not merely one last
  action (`Game.js:L113-L120`);
- candidate clue simulation explicitly disables rewind (`Game.js:L423-L469`);
  this avoids nested history repair but is not exact invalidation; and
- action-policy examples never establish either output bit for an arbitrary
  selected action.

### Author abstention and corrections to `interpretation-connections.md`

I do not approve my own dossier. The independent correlation audit found these
wording errors/overstatements; this synthesis uses the corrected forms:

1. WCs are **not** created for every simplest focus possibility. The guard
   requires a nonempty chain containing Prompt or Finesse
   (`interpret-clue.js:L151-L168`). Direct and known/playable-only possibilities
   need not have explicit WCs.
2. Connection assignment does not always union `inferred` and `finesse_ids`.
   `inferred` is replaced/intersected on several branches, unioned under existing
   superposition/uncertainty, and `finesse_ids` is assigned only in the uncertain
   branch (`connection-helper.js:L316-L397`). Provenance loss remains the correct
   conclusion; the earlier mechanism statement was too broad.
3. The Occam pivot is the first sorted identity present in one target player's
   local per-card `possible` set, **not** joint physical feasibility
   (`connection-helper.js:L526-L536`). Occam is used only at particular
   target/symmetry reductions, not after every first-match search.
4. `waiting_connections` is dynamic and source-uncapped. “Bounded collection” is
   corrected to “finite-at-runtime dynamic list.”
5. A `rewindDepth > 3` check exists, but the inspected `createBlank` copying does
   not establish that it enforces a clean recursive-depth cap
   (`Game.js:L133-L139`, `L281-L295`). The `rewinds > 100` failure is explicit.
6. Cache reset is performed by outer replay/live/self-play/test entrypoints, not
   every Game construction or rewind; the hash contains the latest turn's action
   array (`Game.js:L113-L120`).
7. The ordinary Early-Game end condition occurs after recognized special discard
   interpretations return, so it is not an unqualified rule for every successful
   unclued discard (`interpret-discard.js:L192-L203`).
8. `update_turn` normally scans WCs but can exit early when a handler returns
   `quit` after rewind (`update-turn.js:L132-L161`).

These corrections do not reverse the dossier's disposition. They sharpen the
key conclusion: WillFlame is neither fully flattened nor a complete alternative
store, and its update/replay is neither trivial nor an exact invalidation proof.

## Licence and non-copying boundary

**SOURCE FACT:** the vendored repository contains GNU GPL version 3 text and its
README credits structural ideas from Zamiell's example bot
(`third_party/willflame-bot/LICENSE:L1-L20`;
`third_party/willflame-bot/README.md:L1-L8`). The containing repository is MIT
licensed (`LICENSE:L1-L21`).

**PROCESS REQUIREMENT / INFERENCE:** this review paraphrases architecture and
names source structures only for concordance. Future prototypes should be
original, cite the idea source and pinned commit, and avoid copying/adapting GPL
implementation text unless repository owners obtain a licence-compatibility
decision. This is not legal advice.

## Final fidelity verdict

| Question | Evidence-backed result |
|---|---|
| Same selected-action input/output problem? | **No — SOURCE FACT.** |
| Exact observer/world semantics? | **No evidence; several reductions are incompatible and endgame is sampled.** |
| Complete identity-correlated alternatives? | **No.** Some retained WCs preserve correlation; generation/reduction is incomplete. |
| Exact Source invalidation proof? | **No.** Local ledgers and replay are procedural and explicitly incomplete. |
| Complete 29-feature coverage? | **No semantic parity.** All 29 were reviewed; most are partial/different, F09 incompatible, F26/F27/F29 absent. |
| All 20 selected-action invariants established? | **No.** Stable-card continuity is the strongest analogue; none is approved as full parity. |
| JAX/static batch path? | **No — SOURCE FACT/INFERENCE.** Concrete code is dynamic Node/host control. |
| Sub-second complete-path evidence? | **No — MEASURED evidence absent; endgame permits 30 seconds.** |
| Useful high-level patterns? | **Yes, only after original exact re-derivation and validation.** |
| Candidate-funnel verdict | **`SCREENED OUT` as replacement; retain selected patterns as `CONCEPTUAL`.** |

No unresolved blocking reviewer disagreement remains after this reconciliation.
The source dossiers themselves still contain the eight author-artifact wording
errors and the action dossier's endgame-partition overstatement documented above;
this task's write boundary forbids editing those artifacts, so this synthesis is
the corrective authority. The substantive blockers are capability gaps:
WillFlame cannot supply the missing selected-action operation, complete
world/source semantics, exact invalidation, JAX topology, or latency evidence.
