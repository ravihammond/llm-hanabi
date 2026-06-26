# Doctor Checks Seeded Layout First

`hanabi-live doctor` should first validate the core seed-parity invariant: importing the JAXMARL layout adapter, resolving `seed + game_index` into Deck Order and Seat Order, validating Deck Order against variant/card counts, and validating Seat Order as a permutation. Docker, the Hanabi.live fork, remote tunnel, and model runtime checks should follow because no live or replay workflow is trustworthy if Seeded Initial Layout resolution is broken.
