# Hanabi.live Architecture

The `hanabi-live` workflow connects reproducible JAXMARL layouts and trained policies to the real Hanabi.live server and UI. The architecture deliberately separates game authority, research control, participant identity, and bot runtime concerns.

## Authority boundaries

- Interactive live play is Hanabi.live-authoritative. The server owns game progress while repository-owned bot code reconstructs policy inputs from public events.
- Headless cross-play evaluation is JAXMARL-authoritative. It queries Willflame as a decision oracle without starting Hanabi.live.
- JAXMARL owns the deterministic Game Seed to Seeded Initial Layout mapping in both research workflows.

See [ADR-0001](../adr/0001-game-authority-is-workflow-specific.md) and [ADR-0002](../adr/0002-jaxmarl-owns-seeded-initial-layout.md).

## Live-play flow

1. The CLI loads YAML, applies named, numbered-player, and dot-path overrides, and resolves stable Roster Players.
2. The JAXMARL adapter resolves the Game Seed into Deck Order and seat-indexed Seat Order.
3. The CLI starts the Docker Compose stack with ordinary image reuse and waits for the localhost research control API. Image building and refresh are a separate, intentional CLI operation.
4. The control API creates a Single Game or Pregame Table from the resolved layout and roster.
5. Humans receive Roster-Player Join Links. External bot clients receive separately minted Research Bot Join Sessions.
6. Repository-owned bot runtimes receive explicit game boundaries and Canonical Public Events. Their Bot Game Mirrors reconstruct policy-facing state from the injected layout.
7. Completed Single Game attempts and Pregame Table games write Saved Replays containing the resolved layout and runtime metadata. Human-only Single Games use the same completion monitor, while unfinished attempts replaced by the Restart Controller are discarded.

## Component responsibilities

**Python orchestration** owns configuration, seed resolution, local process and Compose lifecycle, runtime-specific bot settings, artifact writing, and failure reporting.

For an HSM-enabled run, Python orchestration also owns the sole live HSM archive
and diagnostic cache for each active game. At the accepted-action boundary it
evaluates the acting player's pre-action archive with the authority legal-action
projection, detaches the selected Action-Time Classification Record, and only
then advances the archive. Historical and explicit later-evidence hindsight
coordinates enter one lazy, exact-key cache; duplicate in-flight requests stay
pending instead of receiving stale data. Fatal HSM defects clear current
availability and terminate later requests.

**JAXMARL adapter** owns the dependency boundary for translating a Game Seed into the canonical layout contract. CLI and Hanabi.live code do not depend directly on JAX internals.

**Hanabi.live fork** owns interactive game truth, participant connections, seat enforcement, UI behavior, and validation of injected layouts. For a persistent Single Game it also enforces the Single-Game Attendance Lock at both the client navigation and server table-membership boundaries. It sees humans and a uniform bot-player interface rather than repository runtime kinds.

**Bot subprocess bridge** isolates repository-owned random and trained-model runtimes behind a JSON-lines protocol. It translates failures into auditable session failures.

**Vendored Willflame client** is used for live play because its native client owns websocket and per-player state. The separate oracle adapter remains dedicated to JAXMARL-authoritative headless evaluation. The CLI starts the base stack, creates the research session and scoped bot credentials, and only then starts the generated Willflame services.

## Identity and seating

A Roster Player is stable for a session; a Seat ID is stable only within one game. Seat Order is a seat-indexed list whose value is the roster index assigned to that seat. The derived Roster Player-to-Seat ID mapping may be transported for convenience but is never a second source of truth.

Display names are cosmetic. Join credentials, protocol messages, artifacts, and seat routing use stable Roster Player identity rather than usernames or display names.

## Security boundary

The research control API listens only on localhost and requires a per-run admin token. Participant join credentials do not grant control-plane access. Remote-human play tunnels only the Hanabi.live UI; neither the control port nor admin token is exposed.

HSM diagnostics use a separate run-scoped bearer capability. Links bind either
one stable human Roster Player identity or the dedicated seatless HSM Debug
Spectator. Perspective checks are performed by the diagnostic authority; bearer
links do not carry or imply any game, chat, restart, repair, or control-plane
authority. Requests without a valid bearer capability are treated as an absent
diagnostic endpoint.

See [ADR-0004](../adr/0004-research-control-plane-is-local.md) and [ADR-0011](../adr/0011-remote-human-tunnel-uses-cloudflare-quick-tunnel.md).
