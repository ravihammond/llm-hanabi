# JAXMARL Seat Order Is a Prerequisite

The `hanabi-live` implementation depends on an upstream JAXMARL Hanabi change that resolves Seat Order as part of the Seeded Initial Layout. That JAXMARL ticket should be completed before the `hanabi-live` layout adapter is considered production-ready, with acceptance criteria: `shuffle_player_order=True` by default, `shuffle_player_order=False` preserving existing fixed-order deck behavior, env state exposing seat-indexed `seat_order`, stable `env.agents` keys, and tests proving deck compatibility plus deterministic Seat Order from the same Game Seed.
