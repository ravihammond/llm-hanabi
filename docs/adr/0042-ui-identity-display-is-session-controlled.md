# UI Identity Display Is Session Controlled

The live UI should use `game.identity_display` with values `anonymous` or `show_display_names`, defaulting to `anonymous`: players see shuffled seat labels such as `Player 1`, `Player 2`, and do not learn whether another seat is controlled by a bot or human. `show_display_names` may be enabled by CLI/config to show actual model or human identities for debugging and research inspection; human configs should not require display names for MVP.
