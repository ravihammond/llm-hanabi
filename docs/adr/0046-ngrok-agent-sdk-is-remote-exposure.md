# ngrok Agent SDK Is Remote Exposure

Remote-human play exposes the Hanabi.live UI through an ngrok Agent SDK listener created by the Python `hanabi-live` process. We chose this because the SDK needs no separate tunnel binary, can create generated HTTPS/WSS endpoints for each play session, keeps the auth token out of subprocess command lines, and lets the CLI own first-run token setup.

## Consequences

- Remote-human sessions require an ngrok account authtoken. The CLI resolves `NGROK_AUTHTOKEN` from the environment, then repo-root `.env`, then an interactive hidden prompt; non-interactive missing-token runs fail before starting a new play session.
- The token is stored only in repo-root `.env` when prompted. It is not written to tracked Hanabi.live config, global tunnel config, command lines, artifacts, or setup output.
- The tunnel targets only the Hanabi.live UI port. The localhost research control API and admin token are never tunneled.
- The CLI withholds the printed Remote Human URL until HTTP and WebSocket reachability are verified through the ngrok URL.
- One ngrok listener is shared by all remote humans in a play command. In `pregame_table`, the listener remains alive across repeated games and shuts down when the table session exits.
- Normal shutdown disconnects only the listener created for the current session. Broad tunnel cleanup is a last-resort teardown fallback.
