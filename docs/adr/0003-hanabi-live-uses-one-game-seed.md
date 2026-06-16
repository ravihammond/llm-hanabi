# Hanabi.live Uses One Game Seed

For the MVP `hanabi-live play` command, live games expose one user-facing seed and an optional game index: `Game Seed = seed + game_index`. The CLI should not expose separate `base_seed`, `layout_seed`, `deck_seed`, `seat_seed`, `reset_key`, or `seed_contract` fields, because researchers need to say "play seed 1234 game 7" and get the same Seeded Initial Layout without knowing internal RNG splitting; `hanabi-live replay` is reserved for opening Saved Replays by file path.
