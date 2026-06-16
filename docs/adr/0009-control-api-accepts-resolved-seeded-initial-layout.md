# Control API Accepts Resolved Seeded Initial Layout

The `hanabi-live` CLI resolves `seed + game_index` into a Game Seed and then into a Seeded Initial Layout before creating each live game. The localhost research control API receives the concrete deck order, canonical seat-indexed Seat Order, and derived Roster Player-to-Seat ID assignment map; Hanabi.live binds authenticated human sockets and bot bridges to their current Seat ID for that game, records the Game Seed for display and replay metadata, and does not independently shuffle from it.
