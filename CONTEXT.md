# LLM Hanabi

This glossary defines the shared domain language for reproducible Hanabi training, evaluation, replay, and live research sessions in this repository.

## Reproducibility and game layout

**JAXMARL Seed Contract**:
The deterministic mapping from a Game Seed to a Seeded Initial Layout for a JAXMARL-backed game.
_Avoid_: Generic seed, random seed

**Game Seed**:
The public value that identifies one reproducible Hanabi game layout.
_Avoid_: Base seed, replay seed, server seed

**Run Seed**:
The stable seed anchor for a live run; adding a Game Index produces that game's Game Seed.
_Avoid_: Random seed, current seed, Game Seed

**Game Index**:
The non-negative offset from a Run Seed that identifies a game in the run's reproducible sequence.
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
A stable participant in a configured game roster that may be controlled by a human or a bot and may occupy different seats across games.
_Avoid_: Seat, username, display name

**Roster Player Type**:
The kind of participant controlling a Roster Player, such as a human, random bot, Willflame Bot, or Trained Model Bot.
_Avoid_: Bot runtime, model selector, player profile

**Trained Model Bot**:
A Roster Player controlled by a trained policy produced or evaluated by this repository.
_Avoid_: Bot model profile, generic bot

**Seat ID**:
The identifier of a physical seat in one Hanabi game.
_Avoid_: Player ID, username, roster index

**Identity Display Mode**:
The session rule that determines whether player identities or anonymous seat labels are displayed.
_Avoid_: Blinded mode, transparent mode, username mode

## Live research sessions

**Single Game**:
A persistent live run with one active Hanabi game at a time and manual controller-driven continuation.
_Avoid_: One-off game, Pregame Table, temporary room

**Game Attempt**:
One play of a Game Seed within a Single Game; the same Game Seed may have multiple completed attempts.
_Avoid_: Game Index, run, replay

**Restart Controller**:
The first configured human Roster Player, solely authorized to choose how the current Game Attempt is replaced for the whole Single Game. Other Roster Players have no continuation authority.
_Avoid_: Table owner, current player, replay leader

**HSM Debug Participant**:
A human Roster Player whose run-scoped authorization permits optional HSM inspection at their own observer perspective or, when explicitly configured, at switchable player perspectives without granting authority to act for another player.
_Avoid_: Lead human, debug player, admin player

**HSM Debug Spectator**:
A seatless, read-only live-session participant with run-scoped authorization to inspect HSM diagnostics from switchable player perspectives without gaining Roster Player, Restart Controller, action, chat-as-player, or Grounded Repair authority.
_Avoid_: Debug participant, ordinary spectator, admin spectator

**HSM Debug Capability**:
The server-enforced, run-scoped authorization level assigned by resolved configuration to a human participant or dedicated debug spectator.
_Avoid_: UI flag, debug mode toggle, admin token

**Single-Game Attendance Lock**:
The session rule that keeps every joined human Roster Player attached to the current Single Game until run shutdown; lobby and unattend transitions are unavailable.
_Avoid_: Hidden Lobby button, client-only lock, table ownership

**Same-Seed Restart**:
A replacement Game Attempt using the current Game Index and exact Seeded Initial Layout.
_Avoid_: Rematch, reshuffle, new seed

**Next-Index Game**:
A replacement game whose Game Index is one greater than the current game under the same Run Seed.
_Avoid_: Random game, fresh seed, next attempt

**Pregame Table**:
A live session with a stable roster that plays a reproducible sequence of games without using the public lobby workflow.
_Avoid_: Research Table, lobby table, public table, room

**Roster-Player Join Link**:
A session-scoped bearer link that grants one human access to a specific Roster Player identity across that session's games.
_Avoid_: Seat-scoped link, shared room link, lobby link

**Research Bot Join Session**:
A session-scoped authorization that binds an external bot client to one Bot Roster Player.
_Avoid_: Bot account, PM invite, credentialed bot login

**Remote Human Public Tunnel**:
The session-scoped public route through which remote humans reach the local Hanabi.live UI.
_Avoid_: Port forward, public control API, permanent deployment

## Bot integration

**Bot Game Mirror**:
A policy-facing reconstruction of a live game initialized from a Seeded Initial Layout and advanced by Canonical Public Events.
_Avoid_: Local game state, shadow state, replicated server

**Canonical Public Event**:
A repository-owned, adapter-facing protocol message describing public game progress independently of a game authority's raw transport. It is source input to, and distinct from, an authoritative Canonical Transition.
_Avoid_: Raw WebSocket message, transport event, server packet

**Canonical Transition**:
The immutable shared replay unit for one accepted, turn-advancing, non-NOOP player action whose public consequences are reconstructed deterministically from its pre-boundary HSM Archive State.
_Avoid_: Canonical Public Event, lifecycle message, action attempt

**Canonical Action ID**:
A schema-versioned action-space index derived from a Canonical Transition's decomposed action facts; it is not an independent source of semantic meaning.
_Avoid_: Source action ID, transport action value, alternate action description

## H-Group semantics

**H-Group Semantic Model (HSM)**:
The observer-relative representation of Level-1 H-Group convention meaning for interpreting public game history and classifying actions.
_Avoid_: H-Group Semantic Memory, H-Group convention engine

**HSM Classification Row**:
A fixed rule-and-action entry that records two hierarchy-resolved Boolean results: follow and violation. When both are false, no additional classification state is stored or named; peer semantic meanings are not independent violations.
_Avoid_: Semantic meaning row, strategy score, neutral classification, unresolved classification

**HSM Semantic Evidence**:
Fixed-shape explanatory evidence describing which peer meanings or derived properties support an HSM Classification Row, without independently classifying or ranking the action.
_Avoid_: Classification row, action preference

**Archive Generation**:
One HSM archive lifetime covering a single initialized game from its initial deal through its final validated Replay Boundary, whether that boundary is terminal or nonterminal.
_Avoid_: Episode identity, Game Seed, Game Attempt

**Archive Generation ID**:
The sole opaque identity of an Archive Generation and the identity paired with every persisted Replay Boundary.
_Avoid_: Episode ID, game ID, boundary number alone

**HSM Archive State**:
The authority-neutral physical history and status of one Archive Generation that forms the persistent input to HSM replay.
_Avoid_: Saved Replay, Archive Provenance, semantic memory

**Archive Provenance**:
Non-semantic source and audit metadata associated with an Archive Generation without participating in HSM replay.
_Avoid_: HSM Archive State, replay input

**Replay Boundary**:
A zero-based position within one HSM archive after a specific number of accepted Canonical Transitions; boundary zero follows the initial deal and precedes the first action.
_Avoid_: Environment turn number, rollout step, transport sequence number

**HSM Hand Slot**:
A canonical hand position in which slot zero is the oldest/rightmost card and increasing slots progress toward the newest/leftmost card.
_Avoid_: Authority-specific hand position, transport order

**Stable Card ID**:
A semantically opaque, Archive-Generation-local identity assigned once at a physical card's birth and preserved across slot changes and zones.
_Avoid_: HSM Hand Slot, card identity, source card order

**Stable Card Registry**:
The Archive-Generation-local record of every born card's immutable birth facts and current physical location, keyed by Stable Card ID.
_Avoid_: Canonical Transition tape, semantic state, hand-location history

**Physical Card Identity**:
The normalized color-and-rank identity of a born card as physical truth, independent of what any observer knows.
_Avoid_: Stable Card ID, inferred identity, Deck Order position

**Candidate Identity Mask**:
The nonempty set of possible Physical Card Identities for a valid semantic card or constraint; invalid or padded entries use structural validity rather than an uncertainty value.
_Avoid_: Invalid identity sentinel, scalar physical identity

**Grounded Repair**:
A card-local restriction on latent Physical Card Identity, justified only by grounded facts available by a Replay Boundary and used during later retrospective replay without changing public history or historical player knowledge.
_Avoid_: Corrected event, convention inference, retroactive clue

**Literal Fact**:
An observer-independent fact reconstructed directly from immutable HSM Archive State, including a clue's public action and touch geometry, that no convention interpretation may retract or rewrite.
_Avoid_: Convention meaning, inferred belief, retractable fact

**Grounded Fact**:
An authority-validated physical restriction supplied by a Grounded Repair and available from its declared Replay Boundary, independently of convention interpretation.
_Avoid_: Convention inference, semantic assumption, corrected history

**Convention Application**:
An observer-relative claim that a named H-Group rule gives one particular meaning to one historical action under a symbolic possible-world guard, including a teammate action whose classification depends on the observing player's still-hidden cards. Its identity remains stable as later evidence re-evaluates that guard.
_Avoid_: Literal clue fact, authority action legality, globally accepted meaning

**Convention Application State**:
The exact three-valued status of a structurally valid Convention Application: `TRUE` when its guard holds in every represented possible world, `FALSE` when it holds in none, and `UNRESOLVED` when it holds in some but not others. An unresolved application remains symbolic until the distinction affects a required result.
_Avoid_: Storage-row validity, probability, preferred interpretation

**Mistaken Action**:
A Canonical Transition for which every complete evidence-compatible HSM explanation proves at least one explicit H-Group convention violation after rule applicability, priority, and authorized exceptions are resolved. If any complete explanation remains convention-following, the action is not a Mistaken Action. Once established, its Literal Facts remain, but every Convention Application and Derived Belief sourced from that action is disabled.
_Avoid_: False Convention Application, partially trusted action, minimum-relaxation source

**Meaning Constraint**:
An explicit H-Group-rule requirement over a named set of peer Convention Applications that states the minimum and maximum number permitted to be `TRUE`. Without such a rule-justified constraint, meanings are independent and may coexist.
_Avoid_: Default one-hot meaning, preferred meaning, search heuristic

**Justification Formula**:
A canonical, shared, acyclic logical expression that records the exact facts and Convention Application states supporting a Derived Belief without expanding possible worlds or alternative explanations into separate search branches.
_Avoid_: Flattened support list, enumerated world branch, mutable retraction chain

**Derived Belief**:
A convention-dependent card belief, Play Connection, Connection Obligation, or action-classification contribution whose Justification Formula determines whether it survives later evidence.
_Avoid_: Literal Fact, Grounded Fact, unsupported semantic state

**Observer Replay Projection**:
The Replay-Boundary-specific and observer-specific view that exposes accessible physical facts while representing inaccessible identities symbolically; it is the only archive view semantic rules consume.
_Avoid_: Raw archive state, omniscient game state

**Observer-Legal Evidence**:
Literal or grounded physical evidence available by an evidence Replay Boundary that the selected outer observer could genuinely possess, including remembered visible identities and later public reveals, while excluding actual still-hidden identities, Physical Truth Overlays, convention-derived assumptions, and assumed convention compliance.
_Avoid_: Archive truth, hindsight omniscience, inferred compliance

**HSM Result**:
The complete observer-relative HSM interpretation for one target Replay Boundary, evidence boundary, and player perspective, produced by the single evaluation path shared by training, evaluation, and live diagnostics.
_Avoid_: HSMTurnResult, separate diagnostic result, workflow-specific HSM result

**HSM Debug Perspective**:
The selected Roster Player whose Observer Replay Projection and observer-relative HSM diagnostics are being inspected, independently of who owns the debug session.
_Avoid_: Acting player, camera seat, impersonated player

**Physical Truth Overlay**:
An explicitly enabled omniscient debug display of authority-known card identities that never changes the selected HSM Debug Perspective, HSM result, historical knowledge, classification, reward, or cost.
_Avoid_: Revealed perspective, corrected HSM, omniscient classification

**HSM Historical Viewpoint**:
A diagnostic interpretation of a target Replay Boundary using only grounded evidence available at that same boundary, from one selected HSM Debug Perspective.
_Avoid_: Original HSM version, recorded action-time classification, hindsight view

**HSM Hindsight Viewpoint**:
A diagnostic reinterpretation of immutable history from one selected HSM Debug Perspective, using evidence legally available by a selected later Replay Boundary to prune impossible observer-relative worlds and reconsider convention meanings from their originating events. It neither exposes still-secret identities nor grants later evidence to historical actors.
_Avoid_: Rewritten history, retroactive knowledge, omniscient classification

**Action-Time Classification Record**:
The immutable selected-action classification captured before a Canonical Transition and retained as the result actually used by training or live diagnostics at that time.
_Avoid_: Recomputed classification, hindsight classification, Diagnostic Snapshot

**Diagnostic Snapshot**:
A cached HSM Result for one target Replay Boundary, evidence boundary, and HSM Debug Perspective, containing one or more HSM Diagnoses and retained separately from the immutable Action-Time Classification Record.
_Avoid_: Saved Replay, action-time classification, solver branch

**HSM Diagnosis**:
One complete evidence-compatible semantic world after shared Mistaken Actions have been applied, preserving a convention-source applicability assignment together with its correlated card beliefs, connections, obligations, and action classifications.
_Avoid_: Diagnostic Snapshot, unguarded aggregate, source assignment alone

**HSM Consensus Projection**:
The explicitly labelled portion of an HSM Result that is true in every surviving HSM Diagnosis, excluding existential unions and diagnosis-dependent classifications.
_Avoid_: Merged interpretation, best diagnosis, minimum-relaxation result

**HSM Evaluation Failure**:
A typed failure outcome produced instead of an HSM Result when Observer-Legal Evidence is physically unsatisfiable, the compiled semantic program is unsatisfiable, or a structural invariant fails; no partial HSM Result or Action-Time Classification Record is published.
_Avoid_: Empty HSM Result, partial diagnosis, Mistaken Action

**HSM Unsatisfiable Core**:
One deterministic subset-minimal set of logical facts and constraints proving an observer-evidence or semantic-program contradiction, with stable coordinates back to its originating transition, H-Group rule, affected action, Stable Card, Play Connection, or Connection Obligation, and evidence availability.
_Avoid_: Smallest possible core, search trace, structural error

**HSM Invariant Failure**:
The non-logical HSM Evaluation Failure payload for malformed compiled structure or exceeded correctness-bearing capacity, distinct from an HSM Unsatisfiable Core.
_Avoid_: Convention violation, unsatisfiable core, partial result

**HSM Profiler Run**:
A one-game performance run that replays exactly its explicit preset history without convention evaluation, stops at the resulting Replay Boundary, performs exactly one read-only diagnosis-free complete-action calculation there, and explains the observer's beliefs and every action before reporting whole-program timing and non-additive named-region attribution. An explicitly supplied policy may add one hypothetical proposal without advancing the game.
_Avoid_: Training run, live HSM debugging, warm benchmark

**HSM Profile Telemetry**:
The fixed-shape, saturating, same-run sidecar retained from an HSM Profiler Run's single complete-action calculation, containing structured program/search work, a bounded optional per-Decision ledger, observer coordinates, public game state, legal actions, aggregate all-action classifications, aggregate HSM Card Notes, and a separately valid optional policy proposal without HSM Diagnosis worlds or a selected-action HSM result.
_Avoid_: Search event stream, second diagnostic evaluation, diagnosis table, probability distribution

**Counterfactual Post-Clue Projection**:
The transient observer-relative knowledge state formed by hypothetically applying a candidate clue's literal information and jointly supported HSM interpretation before classifying that clue. It is not a Replay Boundary and excludes reveal, draw, turn-advance, and future-event consequences.
_Avoid_: Post-action state, post-transition state, hindsight state

**Guarded Temporal Constraint Program**:
The transient replay model that preserves alternative H-Group interpretations, joint card relationships, temporal prerequisites, action licensing, source trust, and provenance until exact solving and projection.
_Avoid_: Semantic tree, flattened card domains, persistent convention memory

**Tempo Clue**:
A clue with a supported Play meaning that touches only previously touched cards and causes no Prompt or Finesse connector to play.
_Avoid_: Tempo meaning, Tempo note

**Minimum Clue Value Principle (MCVP)**:
An optional, default-off clue-value rule requiring a clue either to newly touch a non-Trash card with a surviving Play, Save, or Good Touch explanation or to create a new Prompt or Finesse connection.
_Avoid_: Always-on clue efficiency, Tempo ban

**Early Game**:
The period before any current non-Trash chop card has been discarded. Known-Trash discards remain legal and do not end it.
_Avoid_: Period before any discard, no-discard opening

**Good Touch**:
The clue-legality principle that checks every newly touched card: a newly touched focus is justified by its supported Play or Save meaning, while a newly touched non-focused card must have a supported future-play explanation or be known Trash. Known-Trash side touches are always permitted.
_Avoid_: Focus-only clue validation

**Save Principle**:
The priority rule that recognizes an authority-valid clue which newly protects the recipient's meaningful pre-clue chop with a supported direct or connected Play or Save meaning when no known-Trash discard is available. It may override side Bad Touch, but never focus Bad Touch, an already clued or obligated focus, a non-chop focus, or a known-Trash focus.
_Avoid_: Generic clue usefulness, combined Good Touch exception

**Play Connection**:
The complete ordered prerequisite relationship retained by one Play explanation and required before its target card becomes ready. Its current readiness or loss of support is derived by replay rather than stored as connection state.
_Avoid_: Individual prerequisite edge, connector guess

**Prompt**:
A Play Connection whose current obligation is assigned to the unique player with qualifying already-clued Connection Candidates, including when that player is the clue recipient. A clue cannot create a Prompt when multiple players visibly hold qualifying clued connectors.
_Avoid_: Self-Prompt, possible-owner Prompt

**Prompt Candidate Sequence**:
The left-to-right sequence of qualifying clued cards that the unique Prompt owner plays until the required connector is found.
_Avoid_: Prompt branches, possible owners

**Connection Obligation**:
A card-level Prompt or Finesse expectation associated with satisfying one prerequisite in a Play Connection.
_Avoid_: Stored connection status, whole connection, generic action requirement

**Connection Candidate**:
A card that could satisfy the current Connection Obligation; a candidate is not itself a Play Connection.
_Avoid_: Possible-owner connection, connection branch

## Evaluation and replay

**Saved Replay**:
A completed-game artifact containing enough resolved game data to inspect the game without resolving its Game Seed again.
_Avoid_: Live replay, seed replay, replayed game

**Willflame Bot**:
The external open-source Hanabi convention agent used as a fixed reference partner and live bot runtime.
_Avoid_: WillFlame, hanabi-bot, the JS bot, the proxy

**Willflame Cross-play Eval**:
A headless evaluation in which a trained policy plays against the Willflame Bot to measure cross-play score.
_Avoid_: Bot eval, proxy eval, self-play eval
