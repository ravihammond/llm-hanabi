# Single Game Generates Reproducible Random Seed

For `single_game`, if `game.seed` is omitted, the CLI should generate a random seed, print it, persist it in the resolved config and replay artifacts, and default `game_index` to `0`. Even randomly requested live games must become reproducible Seed-Resolved Games with stored `seed`, `game_index`, `game_seed`, Deck Order, and Seat Order.
