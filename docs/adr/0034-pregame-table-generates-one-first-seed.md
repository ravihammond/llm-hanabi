# Pregame Table Generates One First Seed

For `pregame_table`, if the initial `game.seed` is omitted, the CLI should generate one random first seed at table creation, print it, and persist it in the resolved config and session artifacts. All games in that Pregame Table then use `Game Seed = seed + game_index` with monotonically increasing game indexes, so randomness is introduced once at table initialization rather than before each game.
