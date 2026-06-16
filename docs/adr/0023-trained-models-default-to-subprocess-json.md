# Bot Model Paths Use Subprocess JSON

Bot Model Paths should run through the subprocess JSON protocol rather than exposing runtime selection in player config. This isolates JAX and model dependencies, bot crashes, working directories, environment variables, and logs from the `hanabi-live` CLI. In `single_game`, subprocess bots should shut down after `end_game`; in `pregame_table`, they should stay alive across games as stable Roster Players and receive per-game Seat ID assignments, avoiding repeated model startup cost while resetting hidden or recurrent policy state at each game boundary.
