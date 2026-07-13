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
A repository-owned description of publicly visible game progress that is independent of Hanabi.live transport details and hidden state.
_Avoid_: Raw WebSocket message, transport event, server packet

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
