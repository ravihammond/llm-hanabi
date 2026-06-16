# Hanabi.live Has Single Game and Pregame Table Modes

The MVP `hanabi-live` CLI will expose two first-class launch modes: `single_game` for one-off seeded games that open directly in the game UI and do not return players to a table, and `pregame_table` for a fixed roster that can play repeated games without exposing the public lobby workflow. This keeps table semantics out of seed replay and makes repeated research play explicit rather than an accidental consequence of Hanabi.live internals.
