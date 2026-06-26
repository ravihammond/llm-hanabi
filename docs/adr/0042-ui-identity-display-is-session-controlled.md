# UI Identity Display Is Session Controlled

The live UI should use an `anonymous` boolean, defaulting to `false`. With the default visible identity mode, humans are shown as `Human 1`, `Human 2`, and bots are shown by bot/model name where available. Setting `anonymous: true` or passing `--anonymous` maps the session to `game.identity_display: anonymous`, so players see seat labels such as `Player 1` and `Player 2` and do not learn whether another seat is controlled by a bot or human.
