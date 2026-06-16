# Replays Store Resolved Seeded Initial Layout

Every completed `single_game` and `pregame_table` game writes one replay file containing the resolved Seeded Initial Layout, including `seed`, `game_index`, `game_seed`, Deck Order, Seat Order, and players by seat. For `pregame_table`, MVP may also write a minimal session manifest listing completed games, scores, and replay paths, but should avoid a replay database or richer indexing until needed; this keeps replay inspection independent of future JAXMARL RNG behavior, dependency versions, or adapter changes.
