# Chat Is Session-Level and Disabled by Default

For the MVP `hanabi-live` CLI, chat is controlled by one session-level setting, `game.chat_enabled`, and defaults to `false`. When disabled for a `single_game` or `pregame_table` session, the Hanabi.live UI should hide chat and the server should reject or ignore chat commands everywhere in that session, including live games, completed-game inspection, and the Pregame Ready Screen; MVP does not include per-player chat controls.
