# Willflame Crashes Fail the Live Session

If a Willflame native client process crashes during `single_game` or `pregame_table`, the runner fails the session loudly and writes a failure artifact using the existing live bot failure pattern. The runner does not silently restart and reattach the bot because doing so could change bot memory, notes, convention restoration, and current game interpretation in ways that are difficult to audit.
