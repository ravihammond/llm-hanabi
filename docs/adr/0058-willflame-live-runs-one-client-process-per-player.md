# Willflame Live Runs One Client Process Per Player

Each Willflame Roster Player in live UI play runs in its own native client process under the selected runner's Willflame runtime. The vendored client is centered on one websocket identity and one `ourPlayerIndex`, so a per-player process model matches the upstream design and avoids building a shared multi-seat controller around state that is intended to be local to one bot player.
