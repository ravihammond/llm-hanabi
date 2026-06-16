# Bot Game Mirror Initializes from Layout

Each bot bridge initializes or resets its Bot Game Mirror for a stable Roster Player only when it receives the explicit `start_game` boundary for a live Hanabi.live game, using the Game Seed, game index, Deck Order, Seat Order, and current assigned Seat ID. A new Seeded Initial Layout also requires fresh model hidden or recurrent state, even when the bot subprocess and loaded model stay alive; the mirror validates startup events against that layout and current Roster Player-to-seat assignment before the bot begins making policy decisions.
