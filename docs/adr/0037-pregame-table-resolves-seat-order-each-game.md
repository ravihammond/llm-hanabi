# Pregame Table Resolves Seat Order Each Game

In `pregame_table`, Seat Order should be resolved independently for each completed game's successor from that game's Seeded Initial Layout. The roster remains stable for the Pregame Table, but each game uses its own `Game Seed = seed + game_index`, so player-to-seat assignment can change deterministically from game to game. The stable identities are roster-player/model slots such as `agent_0`, `agent_1`, and so on; their current physical seats come from Seat Order.
