# Pregame Table Advances Game Index

A Pregame Table is initialized with either a configured first seed or a generated random first seed, then derives each game's Game Seed as `seed + game_index`, starting with `game_index = 0`. After each completed game, the Pregame Table increments `game_index` monotonically; mid-table players do not choose, override, or reset which game comes next.
