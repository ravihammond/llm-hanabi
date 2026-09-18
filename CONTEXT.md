# LLM Hanabi

This glossary defines the shared domain language for reproducible Hanabi
training, evaluation, profiling, and live research sessions in this repository.

## Reproducibility and game layout

**JAXMARL Seed Contract**:
The deterministic mapping from a Game Seed to a Seeded Initial Layout for a
JAXMARL-backed game.
_Avoid_: Generic seed, random seed

**Game Seed**:
The public value that identifies one reproducible Hanabi game layout.
_Avoid_: Base seed, replay seed, server seed

**Run Seed**:
The stable seed anchor for a live run; adding a Game Index produces that
game's Game Seed.
_Avoid_: Random seed, current seed, Game Seed

**Game Index**:
The non-negative offset from a Run Seed that identifies a game in the run's
reproducible sequence.
_Avoid_: Attempt number, round number, seed counter

**Seeded Initial Layout**:
The Deck Order and Seat Order associated with one Game Seed.
_Avoid_: Metadata, shuffled setup, random layout

**Deck Order**:
The ordered card identities in deal and draw order for a Seeded Initial Layout.
_Avoid_: Card IDs, server deck, shuffled deck

**Seat Order**:
The assignment of stable Roster Players to physical game seats for one game.
_Avoid_: Player shuffle, controller order, agent list

## Participants and seating

**Roster Player**:
A stable participant in a configured game roster that may be controlled by a
human or a bot and may occupy different seats across games.
_Avoid_: Seat, username, display name

**Roster Player Type**:
The kind of participant controlling a Roster Player, such as a human, random
bot, Willflame Bot, or Trained Model Bot.
_Avoid_: Bot runtime, model selector, player profile

**Trained Model Bot**:
A Roster Player controlled by a trained policy produced or evaluated by this
repository.
_Avoid_: Bot model profile, generic bot

**Seat ID**:
The identifier of a physical seat in one Hanabi game.
_Avoid_: Player ID, username, roster index

**Identity Display Mode**:
The session rule that determines whether player identities or anonymous seat
labels are displayed.
_Avoid_: Blinded mode, transparent mode, username mode

## Live research sessions

**Single Game**:
A persistent live run with one active Hanabi game at a time and manual
controller-driven continuation.
_Avoid_: One-off game, Pregame Table, temporary room

**Game Attempt**:
One play of a Game Seed within a Single Game; the same Game Seed may have
multiple completed attempts.
_Avoid_: Game Index, run, replay

**Restart Controller**:
The human solely authorized to choose how the current Game Attempt is replaced
for the whole Single Game: the first configured human Roster Player, or the
local viewer when every Roster Player is a bot.
_Avoid_: Table owner, current player, replay leader

**HSM Debug Participant**:
The historical live-session role for an HSM inspector. Live HSM debug is not a
supported runtime pathway and this role grants no HSM calculation capability.
_Avoid_: Profiler consumer, acting player, admin player

**HSM Debug Spectator**:
The historical seatless live HSM role. It is not a current profiler or
training consumer.
_Avoid_: Profiler observer, ordinary spectator, supported HSM consumer

**HSM Debug Capability**:
Historical server authorization vocabulary for removed live HSM debug.
Retained configuration provenance cannot enable a calculation or transport.
_Avoid_: Supported runtime mode, profiler permission, UI-only toggle

**Single-Game Attendance Lock**:
The session rule that keeps every joined human Roster Player attached to the
current Single Game until run shutdown.
_Avoid_: Hidden Lobby button, client-only lock, table ownership

**Same-Seed Restart**:
A replacement Game Attempt using the current Game Index and exact Seeded
Initial Layout.
_Avoid_: Rematch, reshuffle, new seed

**Next-Index Game**:
A replacement game whose Game Index is one greater than the current game under
the same Run Seed.
_Avoid_: Random game, fresh seed, next attempt

**Pregame Table**:
A live session with a stable roster that plays a reproducible sequence of
games without using the public lobby workflow.
_Avoid_: Research Table, lobby table, public table, room

**Roster-Player Join Link**:
A session-scoped bearer link that grants one human access to a specific Roster
Player identity across that session's games.
_Avoid_: Seat-scoped link, shared room link, lobby link

**Research Bot Join Session**:
A session-scoped authorization that binds an external bot client to one Bot
Roster Player.
_Avoid_: Bot account, PM invite, credentialed bot login

**Remote Human Public Tunnel**:
The session-scoped public route through which remote humans reach the local
Hanabi.live UI.
_Avoid_: Port forward, public control API, permanent deployment

## Bot integration

**Bot Game Mirror**:
A policy-facing reconstruction of a live game initialized from a Seeded
Initial Layout and advanced by Canonical Public Events.
_Avoid_: Local game state, shadow state, replicated server

**Canonical Public Event**:
A repository-owned, adapter-facing protocol message describing public game
progress independently of a game authority's raw transport.
_Avoid_: Raw WebSocket message, transport event, server packet

**Canonical Transition**:
One accepted, turn-advancing, non-NOOP player action together with its real
pre- and post-action authority facts. The forward HSM consumes the transition
once; it does not retain a Canonical Transition tape.
_Avoid_: Candidate action, lifecycle message, action attempt

**Canonical Action ID**:
A topology-specific action-space index that identifies a discard, play, clue,
or NOOP in the JAXMARL authority schema.
_Avoid_: Source action ID, transport action value, semantic meaning

## H-Group semantics

**H-Group Semantic Model (HSM)**:
The bounded forward Level-1 H-Group convention transducer shared by training
and profiler. It classifies current actions and advances only from real
transitions.
_Avoid_: Replay engine, solver, H-Group Semantic Memory

**HSM Topology**:
The statically compiled player count, hand size, action width, and NOOP ID.
Two-, three-, four-, and five-player games compile separately.
_Avoid_: Dynamic player axis, reusable all-player executable

**HSMState**:
The bounded persistent current convention state for a batch of games,
including stable hand card IDs, symbolic observer variants, compact Good Touch
facts, membership-tagged Routes, one public Early Game bit per game, and a
sticky Capacity Overflow bit. Literal knowledge and current public board facts
are projected from authority rather than duplicated. Grounded beliefs,
semantic support, and matching witnesses are
transient; the state contains none of them, replay history, or search state.
_Avoid_: HSM Archive State, event log, checkpoint tape

**Safe Projection**:
The authority-firewalled, observer-relative Grounded facts and internal
semantic support supplied to semantic rules. It combines literal owner
knowledge and public copy capacities without exposing hidden Physical Card
Identity.
_Avoid_: Raw authority state, persistent physical truth table

**Observer Variant**:
One bounded symbolic possibility for an outer observer's current hidden hand,
stored as Candidate Identity Masks with exact remaining-copy and Hall
constraints. Facts and Routes identify the variants under which they apply.
One variant is a conjunction of independent trusted Clue Groups; compatible
meanings within one group form a disjunction. Conditional meanings keep their
focus and prerequisite identities paired. All surviving
variants form a disjunction. Variants are neither ranked nor intersected.
_Avoid_: Complete world, deck world, marginal-only observer row

**HSM Classification**:
The three same-shape Boolean masks returned for a fixed action catalogue:
Follow, Violation, and Capacity Overflow. Candidate inspection returns these
masks through the narrow interface; the profiler may retain bounded evidence
from the same forward calculation.
_Avoid_: Candidate state, explanation tree, diagnostic result

**Follow**:
A hierarchy-resolved Boolean stating that an authority-legal action follows
the active Level-1 H-Group convention state.
_Avoid_: Reward, policy preference, action legality

**Violation**:
A hierarchy-resolved Boolean stating that an authority-legal action violates
the active Level-1 H-Group convention state.
_Avoid_: Illegal action, negative reward, failed transition

**Implicit Unclassified**:
The `False/False` Follow/Violation pair. There is no named or stored `Unknown`
classification field.
_Avoid_: Unknown, neutral enum, unresolved result

**Capacity Overflow**:
The explicit signal that fixed-capacity current state cannot represent a
required observer variant, Good Touch fact, or Route update. The overflowing
action is `False/False`; no partial convention interpretation is committed,
and the accepted lane records overflow as sticky operational evidence.
_Avoid_: Unknown classification, silent truncation, verifier failure

**Forward Classifier**:
The single production classification implementation used by both training and
profiler for current action masks and selected actions.
_Avoid_: Profiler evaluator, training-only semantics, replay solve

**Candidate Inspection**:
One read-only `[B,A]` HSM call over action IDs and authority legality. Its
narrow result contains masks only; the profiler-only projection may retain
current explanation evidence from that call. It creates no hypothetical
post-action states.
_Avoid_: Candidate rollout, counterfactual transition, search

**Selected-Action Advancement**:
The operation that classifies one real selected action from pre-action state,
then advances `HSMState` using the real post-action authority facts.
_Avoid_: Replay append, candidate step, retrospective reclassification

**HSM Hand Slot**:
A canonical hand position in which slot zero is the oldest/rightmost card and
increasing slots progress toward the newest/leftmost card.
_Avoid_: Authority-specific hand position, transport order

**Stable Card ID**:
A semantically opaque identity assigned to a physical card and preserved
across hand compaction and zones in current HSM state.
_Avoid_: HSM Hand Slot, Physical Card Identity, deck index

**Physical Card Identity**:
The normalized color-and-rank identity of a card as physical truth,
independent of what an observer knows.
_Avoid_: Stable Card ID, inferred identity, Deck Order position

**Candidate Identity Mask**:
The packed set of possible Physical Card Identities currently retained for a
valid card.
_Avoid_: Probability distribution, invalid identity sentinel

**Grounded Belief**:
The identities supported for a card by literal positive and negative clues,
public facts, and physical copy capacities. It excludes convention promises.
_Avoid_: Convention-conditioned belief, Physical Card Identity

**Semantic Support**:
The internal identities retained for a card by at least one exact joint
assignment in one trusted Observer Variant. It conditions Grounded domains on
accepted meanings and shared capacities solely to derive concrete semantic
notes and action classifications; it is not a displayed belief.
_Avoid_: Public card note, probability distribution, independent filtering

**Convention Trash**:
A Grounded identity made redundant by other cards' trusted promises. A
target-relative comparison omits the target's own convention restrictions and
asks whether it can be an ordinary physical copy and whether it can supply an
additional useful copy. One exact repaired matching supplies both supports
through its shared residual graph. Convention Trash contains identities
possible in the first comparison but unsupported in the second across
surviving Observer Variants.
The comparison preserves physical capacities, other cards' promises, and
unrelated Prompt groups, including correlations between ambiguous cards. A
card never makes itself redundant; its own Play, Prompt, Finesse, Save, or Good
Touch identification alone cannot create Trash. Comparison support is
transient, leaves Grounded and actual meanings unchanged, and cannot prune
Observer Variants. These notes accompany public or literal Trash.
_Avoid_: Semantic exclusion, identity useful in another comparison variant

**Route**:
A bounded current Save, Play, Prompt, or Finesse prescription with a stable
focus, candidates, prerequisites, cursor, and exact Observer Variant
membership. Routes from one accepted clue share a compact Clue Group ID.
Conditional finesse connections retain their original eligible
cards and response window in this bounded machinery; waiting cannot recruit a
replacement draw or turn every possible supplier into a promise.
_Avoid_: Search path, action sequence, replay connection graph

**Clue Group**:
The compatible Route alternatives retained from one accepted clue. Immediate
Play and Save alternatives combine through identity union; independent clue
groups constrain each other through intersection. Each meaning retains its own
identity mask. A conditional alternative pairs its focus identity with the
earlier established Plays that would enable it; all independent groups must
have a jointly compatible explanation. Group IDs come from bounded Route storage and may be reused only
after no live Route refers to them.
_Avoid_: Observer Variant, clue history, independent meaning conjunction

**Good Touch Fact**:
A compact stable-card identity support record tagged with exact Observer
Variant membership. It retains useful newly touched card meaning without a
Source or dense card-meaning table.
_Avoid_: Clue history, Source, untagged observer meaning

**Early Game**:
The public period before an accepted discard of any literally unclued card.
The per-game `early_game_active` bit ends even when that card is known Trash
or is not chop, and even when the discard violates conventions. Discarding a
literally clued card does not end it. Candidate inspection never changes it;
reset starts it again. Sharing this public phase shares no private knowledge.
_Avoid_: Observer-relative phase, first non-Trash chop, no-discard opening

**Chop**:
The occupied HSM Hand Slot with the lowest slot number among literally
unclued cards. It depends on slot position and positive literal clues, not
Stable Card ID, card age, Trash, or retained convention meanings. A known-Trash
card can also be chop. An entirely literally clued hand has no chop.
_Avoid_: Oldest Stable Card ID, first non-Trash card, preferred discard

**Actions Available**:
The transient per-actor `actions_available` Boolean indicating that an
authority-legal action has final Follow and is either a play or a clue meeting
Minimum Value. This includes Prompt and Finesse plays and all following Save
clues. One action must qualify across every surviving actor interpretation.
The flag is independent of the public phase and proposed discard target.
During Early Game it blocks a non-known-Trash chop discard; known-Trash
discards are exempt, although an accepted unclued Trash discard ends the phase.
This exemption applies to the opening restriction. A Required Finesse Response
blocks every competing discard in every phase.
_Avoid_: Legal action count, public phase flag, passing discard check

**Good Touch**:
The clue principle requiring newly touched cards to be supported as useful or
known Trash under the current forward state. Its displayed identities are the
semantically supported identities carrying a Good Touch promise in at least one
surviving Observer Variant.
_Avoid_: Focus-only clue validation, MCVP

**Save Principle**:
The priority rule recognizing a clue that newly protects a meaningful chop
when the current route and Trash conditions justify it.
_Avoid_: Generic clue usefulness, combined Good Touch exception

**Play Connection**:
The bounded ordered prerequisites currently retained for a Play route. Each
prerequisite is an established Play dependency, a Prompt, or a Finesse.
Established dependencies follow from the modeled owner's knowledge before the
new clue and create no new Prompt obligation. Successful intermediate plays
advance the connection; only completion of the final focus completes its Route.
_Avoid_: Historical explanation tree, connector guess

**Prompt**:
A retained Play Connection obligation assigned to the unique owner of
qualifying already-clued connector candidates. It communicates a play that
the owner would otherwise hold. Waiting candidates retain their meanings;
only the current stage's effective candidate supplies an actionable response.
_Avoid_: Possible-owner Prompt, search branch

**Finesse**:
A Play route that asks an unclued connector candidate to play before the focus
becomes ready. An eligible Prompt takes precedence when interpreting the same
missing connector; an unrelated Prompt cannot displace a Required Finesse
Response.
_Avoid_: Generic play order, hypothetical candidate state

**Required Finesse Response**:
The finesse play the acting player infers they must make now from their own
information and observed actions. Among multiple required cards, the highest
current HSM Hand Slot is leftmost and takes priority; Stable Card IDs preserve
the obligations but do not order them. Only that play Follows. Every competing
legal action violates with finesse-block evidence, without urgency or endgame
exceptions. Refusal alone never removes an established obligation, including
one deferred by another required finesse. Authority legality stays unchanged.
_Avoid_: Highest Stable Card ID, oldest obligation, every possible connector

**Conditional Finesse**:
An observer-relative connection whose possible finesse response depends on an
earlier player's response opportunity. Keep the identity and blocking Stable
Card ID together; the condition alone creates no unconditional identity
restriction, useful-copy promise, gotten status, or required response. The
same connection can preserve a recipient's lower or higher focus identity
until observed actions resolve it, subject to Grounded Belief. A successful
connecting play advances the prerequisite independently of Follow. The
profiler displays a structured note such as "R1 if Cathy does not play Card x",
resolving the original reference to its current owner and HSM Hand Slot.
_Avoid_: Unconditional Finesse note, hidden-owner hypothesis, fixed slot label

**Connection Candidate**:
A current card that could satisfy one Prompt or Finesse prerequisite.
Participation in a Prompt group does not force every candidate to the required
identity. Readiness determines which candidate the owner should try next.
_Avoid_: Whole Play Connection, possible-world row

**Minimum Clue Value Principle (MCVP)**:
The requirement that a clue get at least one previously ungotten useful card,
including a recipient side card or a new Finesse connector. Minimum Value
states whether the clue meets this requirement in every surviving interpretation
of the giver's knowledge. A useful re-clue may fail this minimum even when it
communicates a new play or Prompt on already gotten cards.
_Avoid_: Clue legality, Good Touch alias, numerical clue score

## HSM profiler

**HSM Profiler Run**:
One invocation of `uv run hsm-profiler` performing Selected Rollout Timing or
Boundary Catalogue Inspection. Boundary commands can use an independent
`hsm-profiler --serve` process through `HSM_PROFILER_SOCKET`; that worker owns
the compiled operations, current forward state, and completed host reports.
Without that environment variable, a boundary command runs standalone.
Neither pathway asks a policy to choose an action.
_Avoid_: Training run, live HSM debug, policy evaluation

**Boundary Catalogue Inspection**:
The workload that advances an explicit real action prefix, then makes one
read-only complete-width Candidate Inspection at the resulting current state.
Its host report shows current game facts, Grounded beliefs, concrete convention
notes, legal action masks, capacity, and timings, with no search or candidate
advancement.
_Avoid_: Selected Rollout Timing, counterfactual rollout, replay solver

**Selected Rollout Timing**:
The workload that completes topology-specific Preset Game Corpus histories and
times one compiled selected-action HSM call per synchronized turn. Authority
steps occur outside the timer and completed lanes freeze.
_Avoid_: Boundary Catalogue Inspection, policy evaluation, compilation timing

**Preset Game Corpus**:
Four versioned compact resources for two through five players. Entry `N` is
Game Seed `N`, with the same Deck Order, initial hands, Seat Order, and
Willflame action prefix as plain Hanabi.live for that topology.
_Avoid_: Model checkpoint, arbitrary preset prefix, synthetic game

**Preset Action Prefix**:
An explicit ordered sequence of Canonical Action IDs played from a Game Seed's
Seeded Initial Layout to reach a chosen boundary. It specifies the complete
played history up to that boundary.
_Avoid_: Preset Game Corpus, saved board, selected next action

**Timed Turn**:
The host-observed synchronized duration of one compiled selected-action HSM
call for the timing workload's fixed-width game batch. Compilation and raw
authority advancement are excluded. All HSM inputs are synchronized before
the timer starts, and all HSM outputs are synchronized before it stops.
Every measured warmed HSM call in the acceptance workloads must take less than
100 milliseconds; an average over turns or games cannot hide a failing call.
The user deferred this runtime gate for the finesse changes; measured calls
still exceeded 100 milliseconds, so completion does not claim the target passed.
_Avoid_: Per-game latency, pure device-kernel time, rollout step duration

**Physical Truth Overlay**:
Host-only profiler display data for authority-known card identities. It cannot
change HSM state, beliefs, classification, reward, or cost.
_Avoid_: Classifier input, corrected belief, omniscient HSM

## Evaluation and replay

**Saved Replay**:
A completed Hanabi.live artifact containing its resolved Seeded Initial Layout
and action history. For an audited profiler corpus case, that history is an
exact prefix of the same-topology, same-seed corpus history.
_Avoid_: Seed contract, profiler corpus, generated game

**Willflame Bot**:
The external open-source Hanabi convention agent used as a fixed reference
partner and live bot runtime.
_Avoid_: WillFlame, hanabi-bot, the JS bot, the proxy

**Willflame Cross-play Eval**:
A headless evaluation in which a trained policy plays against the Willflame
Bot to measure cross-play score.
_Avoid_: Bot eval, proxy eval, self-play eval
