# Compose Willflame Uses Session Override Services

For `--runner compose`, the committed compose file provides the common Hanabi.live stack and Willflame image/runtime definition, while the CLI creates a temporary compose override for the current play session with one service per configured Willflame Roster Player. Each service uses the same Willflame build/runtime but receives per-player command or environment values, making logs and failure reporting player-specific without predeclaring every possible bot seat or relying on Compose replica indexing.
