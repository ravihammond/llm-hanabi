# WillFlame clue interpretation and connections: read-only Phase 3 dossier

## Scope, snapshot, and evidence rules

This dossier is a bounded architectural review of the pinned WillFlame bot. It is
not an HSM algorithm proposal and does not treat WillFlame as a correctness
oracle. The reviewed submodule is pinned at commit
`0e4c0ea8188e3907f408eeb49410e64422141a77` (2026-03-16, “Variant improvements
(v1.11.3)”). The upstream README says the project has been succeeded and is no
longer actively developed (`third_party/willflame-bot/README.md:L3-L4`).

The primary comparison target is the 29-family Phase 1 matrix and its 20 exact
selected-action invariants
(`prototypes/hsm-realtime/evidence/conventions/semantic-matrix-review.md:L42-L134`).
All source and test files cited here were inspected read-only. No WillFlame test,
benchmark, replay, or self-play command was executed for this task.

For compactness, code anchors are relative to
`third_party/willflame-bot/src/` and test anchors to
`third_party/willflame-bot/`. A bare filename resolves to its unique occurrence
within the reviewed `basics`, `conventions/h-group`,
`conventions/h-group/clue-interpretation`, or
`conventions/h-group/clue-finder` scope.

Evidence labels used below:

- **SOURCE FACT**: directly visible in the pinned repository or a direct test.
- **MEASURED**: produced by an executed benchmark. There are no MEASURED claims
  in this dossier.
- **PROVED BOUND**: follows from the cited control flow and stated finite bounds;
  it is not a wall-clock claim.
- **INFERENCE**: a reasoned consequence of source facts.
- **HYPOTHESIS**: a pattern worth re-deriving and testing in an exact HSM design.

## Executive findings

1. **SOURCE FACT:** WillFlame is a deterministic Node.js bot with persistent
   per-card beliefs, per-player and common views, bitmask identity domains,
   explicit waiting connections, and replay-based correction. It advertises
   H-Group levels 1–11 and 13, not level 12, and expects convention-following
   play “within reason” (`README.md:L6-L21`).
2. **SOURCE FACT:** Its ordinary connection interpreter does not enumerate all
   physical deals or proof trees. It scans a small set of focus identities,
   ranks, hands, and ordered connector choices; returns early on the first
   procedural match; then applies an Occam ordering
   (`connecting-cards.js:L32-L176`, `L189-L328`, `L397-L453`;
   `connection-helper.js:L476-L538`).
3. **SOURCE FACT:** That observation is not a blanket “no exhaustive search”
   result. Card elimination contains a recursive include/skip subset generator,
   and correction can rebuild a blank game and replay action history
   (`basics/player-elim.js:L154-L238`, `L314-L316`;
   `basics/Game.js:L275-L364`).
4. **SOURCE FACT:** WillFlame has no selected-action `FollowViolation` operation,
   no HSM Action Licenses, Source graph, complete-explanation quantifier,
   Knowledge Frame supported-domain solve, Semantic Cells, or exact
   physical-witness matching. Its clue result is a bot-action scoring record, and
   clue interpretation commits one procedural interpretation label
   (`basics/clue-result.js:L19-L159`;
   `determine-clue.js:L121-L177`, `L188-L201`;
   `h-constants.js:L24-L41`).
5. **INFERENCE:** WillFlame is therefore an architectural idea source, not a
   semantically equivalent replacement or differential oracle for HSM. Its most
   transferable patterns require new exactness proofs and static JAX data
   structures.

## Architecture and retained state

### State layers

| Layer | Retained representation and role | Exact source anchors |
|---|---|---|
| Physical/public game | `State`, ordered hands of stable card `order` values, deck records, stacks, discards, tokens, current player, and `actionList`. | `basics/Game.js:L23-L47`; `action-handler.js:L25-L34`; `basics.js:L87-L139`, `L147-L178` |
| Observer projections | `players[i]` plus `common`; each owns card thoughts, hypothetical stacks/plays, links, waiting connections, and eliminations. | `basics/Game.js:L36-L40`, `L72-L85`; `basics/Player.js:L20-L77`; `conventions/h-group.js:L73-L87` |
| Literal versus conventional card state | `possible` stores positive/negative information; `inferred` stores convention deductions. Cards also retain literal clue records, status, first touch, old domains, information lock, uncertainty, and reasoning turns. | `basics/Card.js:L124-L190`, `L202-L208`, `L242-L266`, `L365-L401` |
| Identity domain | One JavaScript-number bitmask, one bit per suit/rank identity, with intersection, subtraction, union, membership, and lazily materialized arrays. | `basics/IdentitySet.js:L7-L25`, `L32-L68`, `L88-L101`, `L140-L179` |
| Connection state | `waiting_connections` retain a connection sequence, next index, focus, inferred target identity, giver, target, originating action/turn, and symmetry flag. | `interpret-clue.js:L151-L168`; `basics/Player.js:L53-L77` |
| Derived play state | `links`, promised links, `play_links`, `hypo_stacks`, `hypo_map`, `hypo_plays`, and `unknown_plays` summarize deductions used by later searches and action choice. | `basics/Player.js:L27-L40`, `L57-L77`; `connection-helper.js:L419-L433`; `interpret-clue.js:L203-L216` |
| H-Group history | `moveHistory`, `finesses_while_finessed`, `last_actions`, `handHistory`, per-card clue history, and complete `actionList`. | `conventions/h-group.js:L54-L65`, `L82-L87`, `L144-L165`; `basics/Game.js:L41-L47`; `action-handler.js:L28-L34` |
| Counterfactual clue cache | A process-global `Map` keyed by `game.hash + action`; values contain the hypothetical game and clue result. | `tools/util.js:L22-L30`; `basics/Game.js:L113-L120`; `determine-clue.js:L127-L177` |

**SOURCE FACT:** Stable `order` values, rather than current slots alone, carry
beliefs and connection obligations. A draw inserts a new order into a hand while
card thoughts are indexed by that order (`basics.js:L147-L178`). The test fixture
reverses input only while dealing and then addresses player-facing slots through
hand indices (`test/test-utils.js:L101-L111`, `L270-L320`).

**SOURCE FACT:** Common changes are propagated to every player by patches, then
each player reruns card elimination, optional Good Touch elimination, link
refresh, and hypothetical-stack update (`basics/helper.js:L23-L52`). This is
incremental state retention in the broad sense, but not a dependency-minimal
dirty update: multiple whole-hand passes still occur after actions.

**INFERENCE:** The split between literal `possible` and conventional `inferred`
is conceptually useful, but it is not the HSM four-way distinction among literal,
grounded, remembered, and convention-derived knowledge. `old_inferred`,
`reasoning_turn`, and an `elims` map provide repair hooks, not a complete
justification graph.

### End-to-end clue/update flow

```text
public action
  -> append to actionList / retain last action
  -> snapshot minimal old game and common view
  -> determine pre-clue focus and chop
  -> apply literal clue information
       possible/inferred intersect on touches, subtract on misses
       card-count elimination -> Good Touch elimination -> team propagation
  -> clean or rewind invalidated old waiting connections
  -> early-return interpretation ladder
       fix/mistake -> stall -> distribution -> chop move -> variant fix
  -> enumerate play/save focus possibilities
       known connector -> prompt -> finesse/layer/bluff, rank by rank
  -> procedural simplicity reduction and connection assignment
  -> retain waiting connections, links, notes, and one move label
  -> on each later turn, advance/retract waiting connections
       optionally rewind and replay history
  -> rerun Good Touch/card/link/hypothetical-stack updates
```

The source order is established by `action-handler.js:L25-L61`,
`interpret-clue.js:L376-L461`, `L529-L683`, `L685-L909`, and
`update-turn.js:L118-L249`.

## Focus and clue-result semantics

**SOURCE FACT:** Normal focus selection first uses pre-clue chop if touched, then
leftmost newly clued, leftmost chop-moved, or leftmost reclued card. Rank-1 and
several variant-specific positional/tempo rules precede the normal reduction
(`hanabi-logic.js:L35-L107`). Chop is the last hand card whose thought status is
undefined, not a standalone literal “rightmost unclued” predicate
(`h-player.js:L34-L54`).

**SOURCE FACT:** Literal clue application records giver and turn, intersects the
touched cards' domains, subtracts the same clue domain from untouched cards, and
then invokes card-count and Good Touch elimination (`basics.js:L20-L79`). This is
a compact local propagation path rather than proof enumeration.

**SOURCE FACT:** `ClueResult` is for choosing bot clues. It measures newly touched
cards, fills/eliminations, bad touch/duplicates/trash, new playables/finesses, and
chop moves by comparing current and hypothetical players
(`basics/clue-result.js:L19-L37`, `L46-L118`, `L126-L159`). `evaluate_clue`
simulates a clue, rejects procedural interpretation failures, and caches the
hypothetical state (`determine-clue.js:L121-L177`).

**INFERENCE:** This clue-result path is not analogous to HSM's observable result.
It exposes action-quality features and a hypothetical game; HSM selected-action
evaluation must return only the hierarchy-resolved Follow/Violation pair.

## Connection and finesse construction

### Focus-identity enumeration

**SOURCE FACT:** A colour clue walks forward from the stack in one suit, asking
for the next connector until none exists, and may retain simpler prefixes at a
finesse/layer boundary. It separately adds eligible chop saves
(`focus-possible.js:L101-L205`). A rank clue loops suits and walks each stack to
the clued rank, accumulating connections and detecting certain illegal
self/clandestine shapes (`focus-possible.js:L249-L388`).

**SOURCE FACT:** The final focus-possibility pass deletes a Play row whenever the
same identity also has a Save row (`focus-possible.js:L398-L415`). This is a
material reduction difference from HSM's reason-preserving coexistence.

### Connector search order

**SOURCE FACT:** `find_known_connecting` scans players relative to the giver and
returns the first globally known matching card, promised-link match, visible
unknown playable, or permitted giver-asymmetric match
(`connecting-cards.js:L32-L176`).

**SOURCE FACT:** Unknown connection search computes one hand-order prompt and one
hand-order finesse candidate. Prompt is tried first; a wrong prompt terminates
that route. Only then are finesse, hidden finesse, or bluff cases considered
(`connecting-cards.js:L189-L240`, `L242-L328`; `h-player.js:L145-L186`).

**SOURCE FACT:** With no known connector, the search uses the fixed player order
`target`, players backwards from giver excluding target, then `target` again. It
returns the first non-hidden completed connection chain
(`connecting-cards.js:L394-L455`). This is not an all-owner enumeration.

### Own-hand and multi-rank finesses

**SOURCE FACT:** `find_own_finesses` shallow-copies the game, walks only the
missing same-suit ranks, calls deterministic connector search, and updates
hypothetical stacks/domains after each connector
(`own-finesses.js:L218-L310`). It may retry once under a “truth rather than
bluff” assumption (`own-finesses.js:L312-L340`). Hidden self layers recurse to
the next finesse position (`own-finesses.js:L412-L466`).

**SOURCE FACT:** The connection record distinguishes known, playable, prompt,
and finesse components, with flags such as hidden, bluff, self, asymmetric,
uncertain, and certain. Assigning a connection narrows or unions card inference,
sets finesse status and origin turn, saves `old_inferred`, and may add promised
links (`connection-helper.js:L252-L437`).

### Symmetry and Occam reduction

**SOURCE FACT:** For another target, the bot generates additional symmetric
possibilities by iterating the focused card's current inferred identities and
rerunning own-finesse search. If any non-fake route does not start on self, it
discards the self-starting set (`connection-helper.js:L157-L239`).

**SOURCE FACT:** `isSimpler` is a procedural lexicographic order: fewer asymmetric
components, avoid starting on self, prefer truth to bluff, then fewer self
finesses and prompts. `occams_razor` sorts by that order and keeps entries no more
complex than the first possibility still physically possible for the target
(`connection-helper.js:L476-L538`).

**INFERENCE:** This is the primary way WillFlame avoids exhaustive proof
enumeration, but it is also a semantic incompatibility. It can discard a more
complex yet HSM-supported explanation without proving that the explanation is
impossible or irrelevant to Follow/Violation.

## Decisive correlation and invalidation answers

### Does it retain identity-correlated connection alternatives?

**SOURCE FACT — PARTIALLY:** `resolve_clue` initially keeps separate waiting
connection records for the simplest focus possibilities. Each record binds one
focus card, one target identity, and one ordered connection sequence; generated
symmetric alternatives are also separate records (`interpret-clue.js:L151-L221`).
Direct tests observe multiple live waiting connections for one clue
(`test/h-group/level-2.js:L588-L605`, `L674-L692`). Thus the representation does
retain *some* identity-to-sequence correlation instead of immediately replacing
all alternatives with one union.

**SOURCE FACT:** It does not retain that correlation as a complete relation over
all explanations or worlds. Assignment unions identities into each card's
`inferred` and `finesse_ids`, marks `superposition`, and stops propagating notes
beyond an ambiguous next connector (`connection-helper.js:L252-L437`, especially
`L262-L295` and `L316-L404`). Before that, Save-over-Play removes a same-identity
Play possibility (`focus-possible.js:L398-L415`), fixed connector-player order
returns the first acceptable owner (`connecting-cards.js:L394-L455`), and Occam
reduction removes procedurally more complex alternatives
(`connection-helper.js:L476-L538`).

**INFERENCE — DECISIVE ANSWER:** WillFlame preserves a bounded collection of
correlated `(focus, identity, connection sequence)` alternatives, but its
per-card notes flatten unions and its construction/reduction rules truncate the
underlying alternative relation. Neither the code nor the inspected tests show
that the retained records equal all HSM-valid explanations. This representation
therefore cannot be adopted as an exact HSM alternative store without a new
completeness proof and reason-preserving replacement for those reductions.

### Does update or rewind provide an exact invalidation proof?

**SOURCE FACT — NO:** `update_turn` scans waiting records and applies procedural
contradiction and reaction handlers (`update-turn.js:L24-L90`, `L118-L249`).
Local removal subtracts a connection's identities and may restore a saved
`old_inferred` snapshot (`update-wcs.js:L23-L77`). When those repairs are deemed
insufficient, `rewind` reconstructs a blank game and replays actions with
inserted identify/ignore/finesse actions (`basics/Game.js:L275-L364`). Rewind has
explicit count/depth failure limits (`basics/Game.js:L284-L289`), and elimination
repair contains a TODO for recursively caused deductions
(`basics/helper.js:L145-L167`).

**INFERENCE — DECISIVE ANSWER:** No exact invalidation proof is present. The
implementation has neither a complete justification/Source graph nor an
invariant establishing that local subtraction, snapshot restoration, and bounded
replay retract every and only consequences of a defeated reason. The direct
tests demonstrate selected behaviors, not universal soundness and completeness.
Consequently update/rewind is an efficiency pattern to re-derive, not an exact
HSM cache-invalidation argument.

## Persistent deduction, invalidation, and replay

**SOURCE FACT:** Every later turn scans `common.waiting_connections`. A connection
is removed if a component identity no longer intersects a card's possibilities,
if a revealed play contradicts it, or if the focus can no longer be the target
inference (`update-turn.js:L24-L90`, `L118-L161`).

**SOURCE FACT:** If the reacting player retained, played, discarded, deferred,
stomped, or played another compatible connector, specialized handlers either
keep waiting, advance `conn_index`, record a demonstration, retract notes, or
request a rewind (`update-wcs.js:L100-L315`, `L322-L407`). Deferral rules include
important clues, older/layered finesses, pass-backs, intentional discards, and
rewinded self-finesses (`update-wcs.js:L129-L295`).

**SOURCE FACT:** Retraction subtracts the connection's identities, restores
`old_inferred` when needed, reverts status, removes the focus inference where
possible, and refreshes hypothetical stacks (`update-wcs.js:L23-L77`). A
demonstrated finesse sharpens the focus, writes an information lock, and may
identify a card for replay (`update-turn.js:L163-L212`).

**SOURCE FACT:** Link invalidation is event-driven: promised links are removed
when resolved, target support disappears, or no viable order remains; other links
are removed on reveal or lost inference (`player-elim.js:L699-L771`). Direct tests
exercise link creation and cleanup after clues, draws, and bombs
(`test/h-group/level-1/good-touch-principle.js:L127-L249`).

**SOURCE FACT:** When local undo is considered insufficient, `rewind` creates a
blank game, replays the prefix, inserts identify/ignore/finesse actions, and
replays the future and current actions. It throws after more than 100 rewinds or
depth greater than three (`basics/Game.js:L275-L364`). `checkFix` explicitly has
a TODO for recursively caused elimination undo (`basics/helper.js:L120-L168`).

**INFERENCE:** This is pragmatic truth maintenance, not HSM Source retraction.
There is no explicit derivation DAG proving that every and only transitive
dependent belief was disabled; replay is a repair mechanism and has hard failure
limits.

### Counterfactual cache caveat

**SOURCE FACT:** Candidate-clue evaluation caches by a string hash containing
hands, concatenated inferred thoughts, deck logging, last action, clue tokens,
and turn (`basics/Game.js:L113-L120`; `determine-clue.js:L127-L177`). The cache is
reset at game/replay initialization (`tools/util.js:L22-L30`; `replay.js:L75`;
`self-play.js:L125`).

**INFERENCE:** The key does not explicitly encode every semantic field used by
interpretation, including waiting-connection internals, `possible`, links, and
several flags. Therefore this cache is not transferable to exact HSM without a
complete canonical key, structural equality, and proved invalidation. No stale
cache counterexample was executed here.

## Where work is avoided, and where risk remains

| Mechanism | Evidence-backed effect | Residual risk |
|---|---|---|
| Identity bitmask | Standard five-suit identity intersection/union/membership is constant-size integer algebra. | JavaScript-number/dynamic-object implementation is not JAX; it represents identity sets, not correlated physical worlds. |
| Greedy known/prompt/finesse search | Avoids enumerating all card assignments and all connector-owner combinations. | Fixed first-match player/hand order can remove HSM-valid alternatives. |
| Same-suit rank walk | At most the missing ranks of one suit are connected per target identity. | Called for multiple suits/identities and may scan all hands, links, and waiting connections. |
| Retained waiting connection | Later actions update a small next-index record instead of rebuilding every past connection ordinarily. | The list has dynamic length; several handlers scan other waiting connections, and invalidation can replay history. |
| Good Touch/card-count propagation | Deductions are propagated directly into domains and links. | Whole-hand repeated fixed points occur; card elimination includes subset recursion. |
| Counterfactual cache | Identical string keys can reuse a previously simulated clue result. | Key completeness/collision equivalence is unproved; process-global dynamic map is unsuitable for batched JAX. |

**PROVED BOUND:** In `card_elim`, if `K` cards enter
`cross_elim_candidates`, `gen_subset` has include and skip branches and therefore
has a loose worst-case `O(2^K)` call-tree bound before per-node work
(`player-elim.js:L154-L238`). For standard five-player hands, `K <= 20`; the
source can repeat `cross_elim` while eliminations change domains
(`player-elim.js:L314-L316`). This bound does not establish a bad measured time,
but it disproves a claim that the architecture is uniformly free of subset
search.

**PROVED BOUND:** A rewind reprocesses a prefix and future of the dynamic action
list, so its work is `Omega(H)` in replayed actions for history length `H`
(`basics/Game.js:L311-L359`). Later turns can therefore incur history-dependent
work.

**INFERENCE:** Waiting-connection updates have a quadratic-in-`W` execution path
in branches that, for each of `W` retained connections, search
`common.waiting_connections` for alternatives, linked identities, and deferrals
(`update-wcs.js:L170-L251`). No static source capacity bounds that list.

**MEASURED:** No latency, memory, throughput, or batch measurements were made.
Nothing in this dossier supports a sub-second or JAX-suitability claim for
WillFlame.

## Priority and reduction differences from exact HSM

| Topic | WillFlame source behavior | Required HSM behavior / mismatch |
|---|---|---|
| Top-level clue kind | Procedural early-return ladder: fix/mistake, unanimous stall, distribution, chop move, variant fix, then play/save (`interpret-clue.js:L529-L685`). | Independently establish applicable rule/meaning contributions, then apply the documented Follow/Violation hierarchy once. |
| Play versus Save | Same-identity Play is deleted if a Save exists; any surviving Save makes the one move label `SAVE` (`focus-possible.js:L410-L415`; `interpret-clue.js:L224-L225`). | Preserve simultaneous Play and Save reasons/applications unless a named Meaning Constraint forbids coexistence. |
| Prompt versus Finesse | Prompt is tried before finesse (`connecting-cards.js:L205-L240`). | Direction agrees, but HSM additionally requires one unique qualifying Prompt owner; multiple owners reject Prompt. |
| Multiple owners/routes | Fixed player/hand order and first completed route; Occam drops more complex routes (`connecting-cards.js:L397-L453`; `connection-helper.js:L476-L538`). | Retain every exact supported explanation relevant to the result; search order cannot change semantics. |
| Mistake | Explicit `mistake` flag or rewind-induced reinterpretation can short-circuit other inference (`interpret-clue.js:L529-L561`; `Game.js:L306-L308`). | Mistaken only if every complete observer-compatible explanation violates; retract the complete source closure. |
| Rule levels | Numeric level gates add conventions; level 12 is unsupported (`h-constants.js:L1-L14`; `README.md:L16-L19`). | HSM applicability comes from its configured normative rule set; unsupported family substitution is not allowed. |
| Action priority | Bot chooser has action priorities such as unlock, only-save, fixes, and play-over-save (`h-constants.js:L16-L22`). | Action ranking is not the selected-action Follow/Violation reducer. Advisory preferences cannot become violations without authority. |

## Phase 1 semantic-family coverage and gaps

“Partial” means a recognizably related mechanism exists but does not establish
the exact Phase 1 contract. “Absent” means the selected-action requirement has no
corresponding operation, even if the bot has nearby behavior.

| Phase 1 family | WillFlame coverage | Exact gap or incompatibility |
|---|---|---|
| F01 Base Hanabi / physical feasibility | **Partial.** State and elimination use deck counts, stacks, discards, hands, and exact identity copy counts (`basics/State.js:L21-L45`, `L82-L103`, `L222-L242`; `basics/player-elim.js:L127-L149`). | No complete feasible-world witness/all-different solve for each semantic explanation. Local domain/count propagation is not proof of joint feasibility. |
| F02 Slots / card continuity | **Strong structural analogue.** Stable card `order` indexes thoughts, links, and WCs across hand changes (`basics/Card.js:L198-L205`; `basics.js:L147-L178`). | Slot-coordinate conventions need an explicit adapter and differential proof; stable identity alone does not prove identical transitions/tie-breaking. |
| F03 Literal clue versus interpretation | **Partial.** Literal clues and `possible` are separated from conventional `inferred` (`Card.js:L124-L165`; `basics.js:L20-L63`). | No formal Grounded/Remembered layers or immutable accepted-action Source identity. |
| F04 Current notes/beliefs | **Partial.** Per-view thoughts, reasons by status, locks, links, and update notes persist (`Card.js:L167-L190`; `Game.js:L227-L272`). | Coarse mutable fields do not preserve complete reason formulas or supported-domain provenance. Notes are bot UI/state, not selected-action output. |
| F05 Chop / Trash-before-chop | **Partial.** Chop is derived from first status-free card from the hand end; trash and locked-hand discards exist (`h-player.js:L34-L69`; `Player.js:L296-L358`). | Predicate is status-based and chooser-oriented; exact HSM all-clued/known-Trash intersection and classification are not represented. |
| F06 Single-card focus | **Partial/extended.** Chop-first then new/CM/reclued focus, plus rank-1 and variant rules (`hanabi-logic.js:L35-L107`). | Must prove equivalence to normative pre-clue “gotten” semantics and deterministic tie-breaking for standard five-player HSM. |
| F07 Play Clue | **Covered as bot inference.** Colour/rank focus possibilities and direct play are explicit (`focus-possible.js:L101-L205`, `L249-L388`). | It is not an exact application truth over all feasible worlds and does not produce Follow/Violation. |
| F08 Delayed Play / connection | **Broad procedural support.** Rank walks build ordered known/playable/prompt/finesse chains (`focus-possible.js:L117-L183`, `L295-L384`). | Greedy connector choice and Occam reduction do not preserve every supported correlated alternative. |
| F09 Play/Save coexistence | **Incompatible.** Both can be generated initially. | Same-identity Play is deleted by Save and final clue label is one-hot Save if any Save survives (`focus-possible.js:L410-L415`; `interpret-clue.js:L224-L225`). |
| F10 5 Save | **Substantial standard-game analogue.** Rank saves accept critical identities; colour saves reject ordinary non-variant 5 (`focus-possible.js:L31-L90`, `L216-L238`). | Must differentially prove all focus, known-Trash, coexistence, and clue-form cases; result still lacks reason-preserving HSM applications. |
| F11 2 Save | **Partial.** Rank-2 chop possibilities are saves when not basic trash (`focus-possible.js:L216-L238`). | `rank_save` has no explicit visible-twin/double-chop unique-copy test from the normative family. Chooser behavior elsewhere cannot repair interpretation semantics. |
| F12 Critical Save | **Substantial analogue.** Standard critical identities can be saved by compatible colour/rank paths (`focus-possible.js:L31-L90`, `L216-L238`). | Exact played/unreachable/Trash boundary and reason coexistence need HSM authority, not WillFlame behavior. |
| F13 Good Touch | **Broad heuristic implementation.** Literal clue application invokes card and Good Touch elimination; action scoring records bad touches (`basics.js:L65-L79`; `clue-result.js:L46-L118`). | It infers/chooses rather than producing independent focus/side Follow/Violation contributions under HSM's violation-wins hierarchy. |
| F14 Save Principle | **Partial chooser/interpreter analogue.** Urgent save detection and save priorities exist (`interpret-clue.js:L286-L334`; `h-constants.js:L16-L22`). | No exact “earlier discard option,” independent Save evidence, or selected-action reduction. |
| F15 MCVP / Tempo | **Different construct.** `minimum_clue_value` is a numeric action-value threshold; tempo becomes available at level 6 (`hanabi-logic.js:L134-L143`; `h-constants.js:L5-L9`). | It is not the optional HSM MCVP predicate/configuration or its exact Follow/Violation rule. Shared terminology must not imply equivalence. |
| F16 Early Game | **Explicit but conflicting predicate.** `early_game` ends after a successful discard of an unclued card (`interpret-discard.js:L199-L203`). | This is neither proven “discarded chop” guide wording nor glossary “non-Trash chop” wording. Phase 1 ambiguity remains blocking. |
| F17 Team chop triage/delegation | **Chooser heuristics/tests, not interpretation contract.** Action choice scans players, potential clue givers, saves, and urgent alternatives (`urgent-actions.js:L204-L343`). | No formal teammate-capability horizon or selected-action violation rule; advisory strategy cannot be imported as exact semantics. |
| F18 Play-over-Save / clue form | **Chooser priority analogue.** `PLAY_OVER_SAVE` appears in action priority (`h-constants.js:L16-L22`). | A ranking constant is not the conditional normative preference and cannot define HSM Follow/Violation. |
| F19 Prompt / unique owner | **Partial.** Previously clued candidates are searched and Prompt precedes Finesse (`h-player.js:L145-L173`; `connecting-cards.js:L205-L240`). | Fixed first-owner search does not reject multiple qualifying owners as the HSM glossary requires. |
| F20 Prompt candidate sequence | **Partial.** Hand order selects the first eligible prompt; WCs retain a current component and advance after plays (`h-player.js:L154-L173`; `update-wcs.js:L322-L363`). | A prompt component stores one order, not the complete normative candidate sequence with exact skip/failure semantics. |
| F21 Recipient-owned Prompt | **Broad “self” mechanisms.** Connection records mark self prompts/finesses; own-hand search supports correlated focus routes (`own-finesses.js:L71-L203`). | Terminology and reduction differ; correlations are mutable lists/WCs, not exact world-preserving applications. |
| F22 Finesse | **Broad support.** Core search handles ordinary/hidden/bluff and self/layered paths (`connecting-cards.js:L254-L328`; `own-finesses.js:L218-L466`); direct suites cover reverse, ambiguous, queued, and clandestine cases (`test/h-group/level-2.js:L18-L185`; `test/h-group/level-5/ambiguous-finesses.js:L15-L92`; `test/h-group/level-5/queued-finesses.js:L14-L180`; `test/h-group/level-5/clandestine-finesses.js:L15-L132`). | Broader feature count does not prove normative exactness; actual-route assumptions and Occam pruning can lose valid HSM explanations. |
| F23 Prompt over Finesse / gotten | **Direct analogue.** Prompt priority is explicit and finesse status counts as touched/saved (`connecting-cards.js:L217-L240`; `Card.js:L246-L260`). | Unique-owner and complete observer-possible Prompt tests remain absent. |
| F24 Finesse urgency | **Heuristic deferral system.** WCs allow or reject several deferrals, and queued finesse order affects playability (`update-wcs.js:L129-L295`; `h-player.js:L103-L120`). | Phase 1 says “usually” and leaves exceptions open; WillFlame's chosen exception set is not normative HSM authority. |
| F25 Mistaken Action / Sources | **Partial repair, incompatible semantics.** Undo fields, WC retraction, identify/ignore rewinds, and replay exist (`basics/Game.js:L275-L364`; `update-wcs.js:L23-L77`). | No stable Source DAG or universal complete-explanation test; recursive elimination undo is explicitly incomplete (`basics/helper.js:L145-L167`). |
| F26 Meaning constraints / three-valued applications | **Absent.** Multiple focus possibilities may temporarily coexist before procedural reduction (`focus-possible.js:L101-L205`, `L249-L415`; `connection-helper.js:L476-L538`). | They are not TRUE/FALSE/UNRESOLVED applications over exact worlds; Occam and one-hot reductions are incompatible. |
| F27 Selected-action operation/result | **Absent.** Bot interprets accepted actions and chooses a future action; `ClueResult` is a scoring payload (`conventions/h-group.js:L27-L52`; `basics/clue-result.js:L19-L159`). | No unchanged pre-transition `evaluate_selected_action` and no narrow FollowViolation return shared with training/timing. |
| F28 Counterfactual clue boundary | **Partial architectural analogue.** `simulate_clue` uses a minimal copy and interprets a clue without draw/reveal, then advances its local turn (`Game.js:L423-L469`). | It returns/mutates a hypothetical bot state, uses procedural semantics, and is not contained exact HSM classification. |
| F29 Follow/Violation hierarchy | **Absent.** Interpreter emits labels such as PLAY, SAVE, STALL, FIX, or NONE (`h-constants.js:L24-L41`). | No independent rule rows, no hierarchy-resolved Boolean pair, and no violation-wins reducer. |

Coverage summary: **29/29 Phase 1 families were checked**. There are strong,
broad, or substantial structural analogues for F02, F07, F08, F10, F12, F22,
and F23; partial/different analogues for 18 families; and the
selected-action-critical F26, F27, and F29 are absent. F09 is directly
incompatible. These counts describe source resemblance, not semantic parity.

## Direct-test evidence inspected (not executed)

| Behavior asserted by the test source | Test anchors | Review use |
|---|---|---|
| Colour Play clue and through-hand connection narrow focus inference. | `test/h-group/level-1/play-clues.js:L15-L88` | Basic interpretation/connection evidence. |
| A false Prompt alternative is later undone while the remaining inference survives. | `test/h-group/level-1/play-clues.js:L132-L159` | WC invalidation/retraction evidence. |
| Good Touch generates a link, then clues/draws/bombs clean it up. | `test/h-group/level-1/good-touch-principle.js:L127-L249` | Persistent link lifecycle evidence. |
| Prompt is preferred over self-Finesse; simpler route preferences affect result. | `test/h-group/level-2.js:L333-L392`, `L848-L870` | Procedural priority/Occam evidence. |
| Multiple waiting interpretations can coexist, including different chain lengths. | `test/h-group/level-2.js:L588-L605`, `L674-L692` | Confirms some ambiguity retention, not completeness. |
| Failure to play removes finesse alternatives; direct clue cancels observer-local ambiguous self-Finesse. | `test/h-group/level-5.js:L222-L253`, `L625-L654` | Event-driven and observer-asymmetric repair evidence. |
| Queued Finesses persist and are ordered across turns. | `test/h-group/level-5/queued-finesses.js:L14-L123`, `L148-L180` | Persistent obligation/order evidence. |
| Ambiguous pass-back, hidden, and layered Finesses have targeted regression cases. | `test/h-group/level-5/ambiguous-finesses.js:L15-L92`; `test/h-group/level-5/hidden-finesses.js:L15-L115`; `test/h-group/level-5/layered-finesses.js:L16-L110` | Breadth evidence only; no HSM-parity claim. |

**SOURCE FACT:** These are deterministic example/regression tests built with
Node's test runner (`package.json:L12-L20`). They are not a five-player exhaustive
corpus, exact selected-action differential suite, property proof, performance
benchmark, or JAX test.

## Concrete incompatibilities and counterexample classes

1. **Play/Save reason loss.** A chop clue whose same focus identity has both
   supported Play and Save reasons loses the Play row in WillFlame. HSM F09/F26
   requires both reasons unless a named constraint removes one.
2. **Multiple Prompt owners.** If two players each visibly have a qualifying
   clued connector, WillFlame's fixed player order can return the first route.
   HSM F19 requires unique owner and therefore no Prompt. This is a source-level
   counterexample class; no synthetic game was executed.
3. **Complex but valid explanation.** If a simple route and a more complex
   physically feasible route imply different rule contributions, Occam can drop
   the latter solely by asymmetric/self/finesse/prompt count. HSM may prune it
   only after proving result irrelevance or impossibility.
4. **Local versus joint feasibility.** Per-card domains can each contain an
   identity although no global exact-copy assignment satisfies all cards. Local
   count/subset propagation is serious but is not a complete physical-witness
   proof for every convention application.
5. **Mistake quantifier.** A deeper replay may mark a pivotal clue `mistake`, while
   HSM must preserve it whenever any complete following explanation remains.
   WillFlame has no representation over which to evaluate that universal test.
6. **Early Game.** A successful unclued non-chop discard ends WillFlame Early
   Game. That conflicts with both candidate Phase 1 predicates unless further
   facts make the discarded card the relevant chop.
7. **Visible-twin 2.** `rank_save` accepts any non-trash rank-2 focus possibility
   without an explicit other-visible-copy/double-chop check. HSM's 2-Save family
   requires that distinction.
8. **Cache-equivalent states.** Two states equal under `Game.hash` but different
   in an omitted WC/link/possible field can in principle reuse one hypothetical
   result. Exact HSM cannot accept this without a complete key proof.
9. **Replay limit.** A repair requiring more than the hard rewind count/depth
   throws rather than taking an exact fallback. That is incompatible with an
   exact total selected-action evaluator.

## JAX and parallel-game implications

**SOURCE FACT:** The implementation requires Node 22 and uses JavaScript classes,
dynamic arrays, `Map`, `Set`, object cloning/patching, exceptions, recursion,
sorting, logging mode changes, and mutation (`package.json:L13-L20`;
`Player.js:L20-L77`; `own-finesses.js:L412-L466`; `Game.js:L275-L364`). Waiting
connections and history are dynamically sized.

**INFERENCE:** The code is not directly JAX-jittable, vmappable, or suitable for
device-resident batched turns. Porting syntax is insufficient: dynamic lists,
host control, recursive rewind, subset DFS, process-global caches, and exceptions
would need algorithmic replacement with static-capacity arrays and masks.

**HYPOTHESIS:** A JAX re-derivation could represent the 25-identity domain as
`uint32`, cards as fixed arrays indexed by stable card ID, and WCs as a bounded
struct-of-arrays plus active/dirty masks. That transfers a representation pattern,
not WillFlame semantics or code.

## Transferable high-level patterns, with required proof obligations

1. **HYPOTHESIS — bit-parallel literal domains.** Use one collision-free bit per
   standard identity. Prove every operation and deck-count interaction against
   HSM's exact witness solver; never treat independent bitsets as joint worlds.
2. **HYPOTHESIS — common plus observer delta.** Retain common public deductions
   and compact observer-specific differences. Prove that private visibility,
   remembered evidence, and historical actor boundaries are identical to HSM.
3. **HYPOTHESIS — stable-card event records.** Persist focus, target, ordered
   prerequisites, next index, source action, and dependent cards. Replace mutable
   prose statuses with exact application/source IDs and static masks.
4. **HYPOTHESIS — bounded rank transducer.** Compile same-suit rank progression
   into a small static transition system. Unlike first-match search, retain every
   result-relevant exact route or a proved quotient of them.
5. **HYPOTHESIS — watched dependency invalidation.** Dirty only applications
   watching changed card domains, stack ranks, copies, or source status. Prove
   transitive Source retraction and compare against full exact recomputation.
6. **HYPOTHESIS — canonical counterfactual memoization.** Cache only with a
   complete immutable semantic key and exact equality, fixed capacity, explicit
   invalidation, and safe miss fallback. The current string cache is not the key.
7. **HYPOTHESIS — deterministic search order as performance only.** Known cards,
   prompts, and low-cost routes may be explored first, but pruning is permitted
   only after proof of impossibility or result equivalence. WillFlame's Occam
   ordering can inspire scheduling, not semantic selection.
8. **HYPOTHESIS — replay as offline oracle.** Retain replay for prototype
   differential/debugging outside the timed path; do not make history replay the
   required exact fallback for a sub-second turn.

Patterns that cannot transfer unchanged are first-owner Prompt selection,
same-identity Save-over-Play deletion, one-hot clue labels, unproved string-cache
reuse, dynamic recursive subset search, limited rewind repair, and mutable
observer state without explicit Source provenance.

## Licence and attribution boundary

**SOURCE FACT:** The submodule contains GNU GPL version 3 text
(`third_party/willflame-bot/LICENSE:L1-L20`). Its section 5 describes conditions
for conveying modified source versions, including modification notices and
licensing of the covered work (`LICENSE:L208-L243`); sections 15–16 disclaim
warranty and limit liability (`LICENSE:L589-L619`).

**INFERENCE:** Any code copying or adaptation requires a project/legal licence
review. This dossier copies no implementation body; it paraphrases architecture,
names functions/data structures only as necessary for source concordance, and
proposes independently re-derived patterns. This is not legal advice. A future
prototype should be original, cite this architectural inspiration, and avoid
copying GPL implementation text unless the repository owners explicitly accept
the resulting obligations.

## Verdict

**SOURCE FACT:** WillFlame has substantial, tested engineering for persistent
deductions, focus, play/save interpretation, prompts, many finesse variants,
Good Touch elimination, and later connection repair. It should not be dismissed
as a trivial heuristic bot.

**INFERENCE — `SCREENED OUT` as an algorithm transplant:** its observable
operation, reduction rules, exactness model, failure paths, dynamic state, and
runtime topology do not satisfy HSM's selected-action contract or JAX target.

**HYPOTHESIS — retain as an architecture-pattern source:** bit-parallel identity
sets, stable-card retained state, explicit connection cursors, and watched
invalidation deserve independent exact/JAX prototypes. Candidate authors must
rederive them under all Phase 1 invariants, preserve Play/Save and route
ambiguity, add exact physical feasibility and Source truth maintenance, and
benchmark the complete selected-action path rather than a WillFlame-like local
kernel.
