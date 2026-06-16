# JAXMARL Owns the Seeded Initial Layout

For seed-parity live play, the Game Seed must resolve to a Seeded Initial Layout in the JAXMARL Hanabi environment: deck order plus Seat Order. Stable seat IDs such as `agent_0` and `agent_1` remain the API keys for observations, legal moves, and actions; runners and the Hanabi.live CLI assign humans or bots to those resolved seats so hidden state, logs, vectorized training, replay conversion, and live inspection all refer to the same seeded game.

## Consequences

JAXMARL Hanabi should expose a `shuffle_player_order` option that defaults to resolving a shuffled Seat Order and can be disabled for fixed-order compatibility. The environment owns the Seeded Initial Layout; runners own controller-to-seat assignment and should not remap `env.agents` keys across resets.

To preserve fixed-order deck compatibility, JAXMARL should split the reset key into `seat_key, deck_key`, continue using `deck_key` for deck order, and use `seat_key` only when resolving shuffled Seat Order.
