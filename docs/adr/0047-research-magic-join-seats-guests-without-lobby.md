# Research Magic-Join Seats Guests Without a Lobby

The Hanabi.live fork gains a research-mode "magic join" endpoint (e.g. `…/research/join/<seat-token>`) that auto-provisions a guest session bound to one Roster Player's seat, skips the login screen and public lobby, and redirects straight into the game table. We chose this because both the auto-opened local browser and the shared remote URL must drop a player directly into their seat with zero typing, and Hanabi.live's stock flow forces account creation + lobby/table selection.

## Consequences

- Local humans: the CLI opens the magic URL in the browser. Remote humans: the CLI hands out the magic URL over the Remote Human Public Tunnel. Either way, opening it = seated.
- Identity stays anonymous by default (seat labels `Player 1` / `Player 2`), so the guest needs no username; a display-name prompt would only ever apply under `show_display_names`.
- This is the concrete realization of the PRD's Roster-Player Join Link ([ADR-0017](0017-human-join-links-are-roster-player-scoped.md)) and "no public lobby" decisions.
