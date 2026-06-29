# LLM Hanabi

This context names the domain concepts used to train, evaluate, and inspect Hanabi agents in this repository.

## Language

**Bot Game Mirror**:
A policy-facing reconstruction of a Hanabi.live game initialized from a Seeded Initial Layout and updated from Canonical Public Events. It is used to interpret the live game consistently for a bot without making the training environment the source of truth.
_Avoid_: Local game state, shadow state, replicated server

**Canonical Public Event**:
A repo-owned event describing publicly visible Hanabi game progress without exposing Hanabi.live wire-protocol details or hidden/private state.
_Avoid_: Raw WebSocket message, transport event, server packet

**Single Game**:
A one-off live Hanabi game launched directly for play or inspection, without returning players to a table after the game ends.
_Avoid_: One-shot table, seed replay table, temporary room

**Pregame Table**:
A fixed roster for repeated live Hanabi games that does not expose the public lobby as part of the research workflow.
_Avoid_: Research Table, lobby table, public table, room

**Pregame Ready Screen**:
The private Pregame Table screen where Roster Players return after reviewing a completed game and mark ready for the next game.
_Avoid_: Lobby, public lobby, table browser

**JAXMARL Seed Contract**:
The rule that maps a Game Seed to a Seeded Initial Layout for a JAXMARL-backed game.
_Avoid_: Generic seed, random seed

**Game Seed**:
The single public seed for a Hanabi game. It identifies the Seeded Initial Layout used for that game.
_Avoid_: Base seed, replay seed, server seed

**Seeded Initial Layout**:
The initial deck order and Seat Order resolved from a Game Seed.
_Avoid_: Metadata, shuffled setup, random layout

**Deck Order**:
The ordered card identities in draw/deal order for a Seeded Initial Layout.
_Avoid_: Card IDs, server deck, shuffled deck

**Seat Order**:
The seat-indexed permutation in a Seeded Initial Layout: each game seat points to the stable Roster Player assigned to that seat for this game. JAXMARL uses this mapping when exposing observations, legal moves, and actions so stable player keys can control different seats across resets.
_Avoid_: Player shuffle, controller order, agent list, player-indexed order

**Roster Player**:
A stable participant slot in the configured game roster, controlled by either a human or a bot, identified by roster position, and mapped to a Seat ID for each Seeded Initial Layout.
_Avoid_: Seat, username, display name, explicit player ID

**Roster Player Type**:
The kind of participant configured for a Roster Player, such as a local human, remote human, random bot, Willflame Bot, or trained model bot.
_Avoid_: Bot runtime, model selector, player profile

**Trained Model Bot**:
A bot Roster Player controlled by a trained policy loaded from a filesystem path on the host.
_Avoid_: Bot model profile, generic bot, model path player

**Identity Display Mode**:
The session setting that controls whether the UI uses anonymous seat labels such as `Player 1` or shows player/model display names.
_Avoid_: Blinded mode, transparent mode, username mode

**Seat ID**:
The identifier for a physical game seat, such as seat index `0` or the display label `Player 1`. In JAXMARL training APIs, `agent_0`, `agent_1`, and so on identify stable Roster Players/models whose current physical seats are resolved by Seat Order.
_Avoid_: Player ID, username, configured player index

**Roster-Player Join Link**:
A player join URL that grants access to one configured roster player in a live Hanabi session; that roster player may be assigned to different Seat IDs across games.
_Avoid_: Seat-scoped link, shared room link, table link, lobby link

**Research Magic Join Link**:
The concrete realization of a Roster-Player Join Link in the fork: a research-mode URL that auto-provisions a guest session bound to one Roster Player, skips the login screen and public lobby, and redirects straight into the game table. Opened in the local browser for local humans; carried over the Remote Human Public Tunnel for remote humans.
_Avoid_: Login link, lobby invite, account link

**Remote Join Smoke Test**:
A check that a Remote Human URL opens through the Remote Human Public Tunnel from a clean browser context that is not already authenticated to the local Hanabi.live session.
_Avoid_: Different-IP test, VPN test, localhost test

**Research Bot Join Session**:
A research-mode authenticated session that binds an external bot client to one Roster Player without requiring a public account login, lobby invite, or private-message command flow.
_Avoid_: Bot account, PM invite, credentialed bot login

**Remote Human Public Tunnel**:
The session-scoped Cloudflare Quick Tunnel that exposes only the Hanabi.live UI port to the public internet for a remote-human session, using a generated HTTPS/WSS URL each run. It never exposes the localhost research control API.
_Avoid_: retired provider names, custom domain, public tunnel, port forward, reverse proxy

**Seed-Resolved Game**:
A game whose Seeded Initial Layout has already been resolved from its Game Seed.
_Avoid_: Seeded Hanabi.live game, matching server seed

**Saved Replay**:
A completed game artifact opened for local step-through inspection, addressed by a replay file path rather than by seed resolution.
_Avoid_: Live replay, seed replay, replayed game

**Vanilla Hanabi.live Stack**:
The local Docker Compose stack that runs the forked Hanabi.live server/UI and its Postgres database for ordinary browser play before research control, bot injection, or seed-layout features are involved.
_Avoid_: Research stack, scaffold server, fake server

**Standard Sandcastle Sandbox**:
The lightweight Sandcastle agent environment that does not provide an inner Docker daemon to the agent.
_Avoid_: Normal sandbox, non-Docker sandbox, untrusted sandbox

**Docker-capable Sandcastle Sandbox**:
The trusted Sandcastle agent environment that provides an inner Docker daemon so agent commands can use Docker and Docker Compose as they would on a developer machine.
_Avoid_: Docker Sandcastle, DinD mode, trusted sandbox

**Willflame Bot**:
An external open-source Hanabi convention agent (the `will-hanabi-bot`) used as a fixed reference partner and live bot runtime. Spelled "Willflame" in user-facing repo language.
_Avoid_: WillFlame, lowercase names, hanabi-bot, the JS bot, the proxy

**Willflame Cross-play Eval**:
A headless evaluation in which a trained policy plays live games against the Willflame Bot to measure cross-play score, with JAXMARL authoritative over game truth rather than Hanabi.live.
_Avoid_: bot eval, proxy eval, self-play eval
