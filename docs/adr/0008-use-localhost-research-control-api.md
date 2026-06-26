# Use a Localhost Research Control API

The Hanabi.live fork used by `hanabi-live` will expose a localhost-only research control API for creating `single_game` and `pregame_table` sessions with stable Roster Players. The API accepts the resolved game config, session roster, chat setting, mode, and each game's resolved Seeded Initial Layout with its derived Roster Player-to-Seat ID assignment; it is protected by a per-run admin token, and remote human users receive only normal Roster-Player Join Links and must not be able to access the control API.
