# JAXMARL Owns the Seeded Initial Layout

For seed-parity live play and training, the Game Seed must resolve to a Seeded Initial Layout in the JAXMARL Hanabi environment: deck order plus Seat Order. Stable API keys such as `agent_0` and `agent_1` identify roster-player/model slots. Seat Order determines which physical game seat each roster player controls for a reset, so the same model key can receive observations and legal moves from different seats across games while hidden state, logs, vectorized training, replay conversion, and live inspection all refer to the same seeded game.

## Consequences

JAXMARL Hanabi should expose a `shuffle_player_order` option that defaults to resolving and applying a shuffled Seat Order and can be disabled for fixed-order compatibility. The environment owns Deck Order, Seat Order, and the player-to-seat routing used by observations, legal moves, and actions. Runners should keep `env.agents` keys stable as roster-player/model keys and should not bolt on their own post-reset seat shuffle.

To preserve fixed-order deck compatibility, JAXMARL should split the reset key into `seat_key, deck_key`, continue using `deck_key` for deck order, and use `seat_key` only when resolving shuffled Seat Order.
