# Deck Order Uses JAXMARL Card Identities

The Seeded Initial Layout represents Deck Order as an ordered list of card identities in draw/deal order, using zero-based JAXMARL `color` and `rank` indices. `deck_order[0]` is dealt first to `agent_0`, `deck_order[hand_size]` is dealt first to `agent_1`, and the draw pile continues after `num_players * hand_size`, avoiding dependence on Hanabi.live internal card IDs.
