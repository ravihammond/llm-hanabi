# Resolve Layout in a JAXMARL Adapter

The `hanabi-live` CLI resolves Seeded Initial Layouts through a small adapter at `src/hanabi_live/adapters/jaxmarl_layout.py`. That adapter is the boundary that imports JAXMARL and converts `seed`, `game_index`, environment kwargs, and `shuffle_player_order` into a concrete deck order and Seat Order, keeping CLI orchestration and the Hanabi.live fork free of JAX/JAXMARL dependencies.
