# Control API Validates Seeded Initial Layout

The Hanabi.live fork must validate Seeded Initial Layout payloads before creating a live session. It should reject layouts whose Deck Order length does not match the expected deck size, whose card identities are out of range or have incorrect per-color rank counts, or whose Seat Order is not a permutation of `0..num_players-1`.
