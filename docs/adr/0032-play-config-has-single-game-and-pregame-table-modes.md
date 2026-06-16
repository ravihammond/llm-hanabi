# Play Config Has Single Game and Pregame Table Modes

`hanabi-live play` configs should use exactly two MVP mode values: `single_game` and `pregame_table`. A `single_game` may accept explicit `game.seed` and `game.game_index` for seeded live inspection, while a `pregame_table` is initialized with its first seed and advances `game_index` internally so table players cannot choose the next game mid-session.
