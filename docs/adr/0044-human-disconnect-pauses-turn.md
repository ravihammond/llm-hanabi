# Human Disconnect Pauses Turn

If a human Roster Player disconnects during their turn, the live game should pause until that player reconnects through their session-scoped Roster-Player Join Link. MVP should not time out, auto-play, or otherwise mutate game state on behalf of a disconnected human; any future turn timer must be an explicit config option.
