# Hanabi.live Session Lifecycle

This document records current user-visible session behavior. Architectural rationale lives in [ADR-0003](adr/0003-live-play-has-two-session-lifecycles.md).

## Single Game

A Single Game is a persistent run with one active Game Attempt at a time. It resolves an initial Game Seed and Seeded Initial Layout, keeps its roster and participant links stable, and remains alive after a game finishes. If no Run Seed is supplied, the generated value is printed and persisted.

The first configured human is the Restart Controller. The circular-arrow control remains the in-game Replay control. In a Single Game, the controller instead receives a **New Game** button in the former Lobby slot; it remains available during active play, Replay and hypothetical views, and on the finished board. Other participants have no third bottom-left control. New Game opens the Cancel, Restart this seed, and Start new game choices. A Same-Seed Restart immediately replaces the current attempt with the exact same Game Index, Deck Order, and Seat Order. Starting a new game increments the Game Index once, derives `game_seed = seed + game_index`, and resolves that Seeded Initial Layout through the JAXMARL Seed Contract. Both choices automatically move connected participants into the replacement game; the same join links remain valid.

The Single-Game Attendance Lock keeps every joined human attached to the run until shutdown. Single Game clients expose no Lobby button or pause-menu home action, lobby keyboard shortcuts do nothing, and the server rejects direct unattend commands. Non-Single-Game Hanabi.live sessions retain their ordinary lobby navigation.

Every normally completed Game Attempt writes a distinct Saved Replay, including repeated completions of the same Game Seed. Restarting an unfinished attempt discards its partial replay data. Human-only games use the same completion monitor and replay path as bot games.

Repository-owned bot subprocesses and Willflame clients stay alive across replacement games. Each replacement sends a fresh game lifecycle and resets policy and Bot Game Mirror state. The CLI, owned local stack, bot runtimes, and any remote-human tunnel remain active until the operator presses Ctrl-C. A bot-only Single Game has no Restart Controller and therefore waits for Ctrl-C after completion.

## Pregame Table

A Pregame Table creates one stable roster and one initial seed. Its games use indexes beginning at `0`; the Game Seed for each game is `seed + game_index`, and Seat Order is independently resolved for that game.

Repository-owned bot subprocesses and Willflame clients retain their Roster Player identity across the table session. Each game begins with a fresh seat assignment and policy-state reset. The CLI writes one Saved Replay per completed game plus a session manifest listing game indexes, scores, and replay paths.

Research-mode tables bypass the public lobby and start once every reserved participant is connected. The current CLI acceptance path runs the configured number of Pregame Table games directly; there is no implemented user-controlled ready-screen transition between those games.

## Participant access

Human join links bind to a Roster Player rather than a Seat ID, allowing the same identity to follow a new Seat Order. Reopening the same link restores that session participant rather than creating a new roster entry. Connected participants transition automatically when a Single Game replacement starts.

Local-human links open in the local browser. Remote-human links use the session's Cloudflare Quick Tunnel. External bots receive separate Research Bot Join Sessions and never receive the research control API admin token.

## Session settings

Chat is a session-level setting and defaults to disabled. Identity display is also session-level and either shows runtime/display names or anonymous seat labels.

Human disconnects do not transfer identity or seat ownership to another participant. Reconnection uses the same Roster-Player Join Link.

## Replay inspection

`hanabi-live replay open` is local. It starts the local stack when needed, imports the Saved Replay from host storage, and opens the stored layout for inspection. Replay opening never recomputes a layout from seed metadata.
