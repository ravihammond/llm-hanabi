# Hanabi.live Session Lifecycle

This document records current user-visible session behavior. Architectural rationale lives in [ADR-0004](adr/0004-live-play-has-two-session-lifecycles.md).

## Single Game

A Single Game resolves one Game Seed and layout and creates one live research game. If no seed is supplied, the generated seed is printed and persisted. A bot-driven Single Game writes a Saved Replay after the live runner observes completion; a human-only game currently waits until the operator interrupts the command and does not write a replay.

Repository-owned bot subprocesses receive one game lifecycle and then shut down. Willflame services, an owned local stack, and any remote-human tunnel stop when the command exits.

## Pregame Table

A Pregame Table creates one stable roster and one initial seed. Its games use indexes beginning at `0`; the Game Seed for each game is `seed + game_index`, and Seat Order is independently resolved for that game.

Repository-owned bot subprocesses and Willflame clients retain their Roster Player identity across the table session. Each game begins with a fresh seat assignment and policy-state reset. The CLI writes one Saved Replay per completed game plus a session manifest listing game indexes, scores, and replay paths.

Research-mode tables bypass the public lobby and start once every reserved participant is connected. The current CLI acceptance path runs the configured number of Pregame Table games directly; there is no implemented user-controlled ready-screen transition between those games.

## Participant access

Human join links bind to a Roster Player rather than a Seat ID, allowing the same identity to follow a new Seat Order. Reopening the same link restores that session participant rather than creating a new roster entry.

Local-human links open in the local browser. Remote-human links use the session's Cloudflare Quick Tunnel. External bots receive separate Research Bot Join Sessions and never receive the research control API admin token.

## Session settings

Chat is a session-level setting and defaults to disabled. Identity display is also session-level and either shows runtime/display names or anonymous seat labels.

Human disconnects do not transfer identity or seat ownership to another participant. Reconnection uses the same Roster-Player Join Link.

## Replay inspection

`hanabi-live replay open` is local. It starts the local stack when needed, imports the Saved Replay from host storage, and opens the stored layout for inspection. Replay opening never recomputes a layout from seed metadata.
