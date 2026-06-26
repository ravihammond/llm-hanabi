# Single Game Ends on an Inspection Screen

When a `single_game` session ends, the browser should remain on a completed game or replay-style inspection screen so players can review the game without being redirected to a table, lobby, or Pregame Ready Screen. The CLI writes replay artifacts, prints their paths, shuts down bot processes and any remote tunnel, and then applies the configured Hanabi.live Docker stack shutdown policy.
