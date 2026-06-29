# Willflame Crashes Fail the Live Session

If a Willflame Compose service exits during `single_game` or `pregame_table`, the CLI fails the session loudly and writes a failure artifact using the existing live bot failure pattern. The CLI does not silently restart and reattach the bot because doing so could change bot memory, notes, convention restoration, and current game interpretation in ways that are difficult to audit.
