# Pregame Table Game Index Is Read-Only Status

`pregame_table` should expose the current `game_index` only as read-only status in CLI output, session artifacts, replay metadata, and any Pregame Table UI. It must not be player-editable, because the Pregame Table seed sequence is monotonic and owned by the session rather than by mid-table player choice.
