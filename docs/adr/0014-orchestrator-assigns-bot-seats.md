# Orchestrator Assigns Bot Seats Per Game

The `hanabi-live` orchestrator starts each bot bridge for a stable Roster Player, then resolves that Roster Player through each game's Seat Order to the current stable Seat ID. Bot bridges receive the Roster Player identity and current seat assignment for each game, and their Bot Game Mirrors validate Hanabi.live events against that assignment; bridges must not infer seating from usernames, table join order, or lobby events.
