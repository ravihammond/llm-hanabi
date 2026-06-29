# Willflame Pregame Table Processes Live for the Session

In Pregame Table mode, each Willflame Roster Player's generated Compose service stays alive for the whole table session rather than restarting per game. This lets the upstream Hanabi.live client handle table restart and rejoin state through its existing flow, and keeps live Willflame lifecycle semantics aligned with stable Roster Player identity across repeated games.
