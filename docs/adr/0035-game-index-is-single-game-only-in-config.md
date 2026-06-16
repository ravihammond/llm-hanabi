# Game Index Is Single Game Only in Config

`game.game_index` should be accepted in `single_game` configs and rejected in `pregame_table` configs. In `single_game`, it means "play this indexed game from this seed sequence"; in `pregame_table`, the table owns `game_index`, starts at `0`, and increments internally, so accepting a configured `game_index` would imply unsupported mid-table game selection.
