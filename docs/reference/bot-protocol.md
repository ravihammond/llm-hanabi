# Live Bot Protocol Reference

Repository-owned random and trained-model bots communicate with the live orchestrator through one JSON object per line on standard input and output. The protocol is scoped to one stable Bot Roster Player; the player's current Seat ID may change between games.

Willflame live clients do not use this protocol. They use the vendored Hanabi.live client and Research Bot Join Sessions described in [ADR-0010](../adr/0010-willflame-live-clients-are-compose-managed.md).

## Process boundary

The subprocess sends `{"type": "ready"}` after startup. The orchestrator then sends one or more complete game lifecycles followed by `shutdown`.

### `start_game`

Every game begins with an explicit `start_game` message containing:

- Game and session identifiers
- `seed`, `game_index`, and `game_seed`
- `deck_order` and seat-indexed `seat_order`
- The derived `roster_player_to_seat_id` mapping
- Stable Roster Player identity and roster index
- Current Seat ID
- Runtime metadata and the known Roster Player IDs

The bot replies with `started`. This message resets the Bot Game Mirror, recurrent policy state, legal-action caches, and per-game logs.

### Public progress

`public_event` carries one Canonical Public Event. The event contains public game information without raw Hanabi.live websocket messages or hidden state. The bot replies with `event_received`.

`policy_observation` may advance model state from a JAXMARL observation and legal-action mask without requesting an action. The bot replies with `policy_observed`.

### Action request

`action_request` contains a unique request ID, timeout metadata, legal actions, and optional policy observation data. The bot replies with `action_response` using the same request ID and one of the supplied legal actions.

### `end_game`

Every Game Attempt ends with `end_game`, including final score, terminal reason, replay path or identifier, and summary metadata. An unfinished attempt replaced by the Restart Controller uses terminal reason `restarted` and has no replay path. The bot replies with `ended`. A persistent Single Game or Pregame Table subprocess may then receive another `start_game`, which resets all per-game state.

## Layout contract

Deck Order contains the complete 50-card deck in deal and draw order using zero-based JAXMARL color and rank indices. Seat Order must be a permutation of the roster indexes. The Roster Player-to-Seat ID mapping must be derived from Seat Order.

The live control boundary rejects layouts with invalid deck length, card ranges, card multiplicities, Seat Order, or assignment mappings.

## Failure behavior

Startup failures, readiness and action timeouts, malformed responses, mismatched request IDs, illegal actions, and Bot Game Mirror inconsistencies fail the session. Failure artifacts retain request, response, process, and partial replay context where available. The orchestrator does not silently select a fallback action.
