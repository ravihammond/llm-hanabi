---
status: accepted
---

# JAXMARL Owns the Seeded Initial Layout

JAXMARL owns the deterministic mapping from a Game Seed to a Seeded Initial Layout containing Deck Order and Seat Order. Stable Roster Player identities remain independent of physical seats, while the seat-indexed Seat Order assigns those players for each game. Live orchestration resolves this layout through a JAXMARL adapter and passes the concrete, validated layout to Hanabi.live, which records the Game Seed but does not reshuffle from it.
