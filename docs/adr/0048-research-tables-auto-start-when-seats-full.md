# Research Tables Auto-Start When Seats Are Full

Research-mode tables in the Hanabi.live fork start the game automatically the moment every seat is occupied, rather than waiting for a table owner to click "Start Game". We chose this because a frictionless run — especially the remote case, where the human arrives at an unknown time — has no natural owner to press start, and the bot is always immediately ready.

## Consequences

- The CLI creates the table with the injected layout and brings up the RCPO bot client (which connects and is ready); the game starts when the human occupies their seat (local: when the browser opens; remote: when someone opens the tunnel URL). If the human never joins, the session simply waits.
- This is a deliberate deviation from stock Hanabi.live's owner-initiated start, scoped to research mode only.
