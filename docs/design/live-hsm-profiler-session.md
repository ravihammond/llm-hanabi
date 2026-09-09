# Live HSM Profiler Session

Status: implemented and verified with focused Python, Go, and client tests.
The execution architecture is accepted in
[ADR 0030](../adr/0030-live-profiler-commands-share-a-session-worker.md).

## Agreed behavior

### Player-independent profiling

Retain the existing Single Game scope. Pregame Table is outside this change.

`--hsm-profiler` works with or without `--unified`, regardless of who controls
the players. Support human games, mixed human/bot games, and bot-only games
through the same profiler commands and terminal behavior. Profiler startup,
calculation, and report access must not require a human player in the roster.

Keep profiler inputs based on the game layout and accepted action prefix;
player runtime kinds do not change the profiler protocol or calculation.
Do not introduce a unified-only restriction for this work.

In bot-only Single Games, the local viewer is the Restart Controller and has
the existing same-seed restart and next-seed controls. Bots continue to occupy
every player seat. Reuse the existing controls and session lifecycle.

### Turn and worker terminal tabs

Show two terminal tabs: the current turn on the left, titled `Turn x`, and
`Worker` on the right. The turn tab selects the existing independent,
interactive shell for the visible game boundary. Navigating between turns
changes which turn terminal appears in that tab; it does not replace the
independent shells with a shared shell or a report viewer. Use the UI's turn
number in the tab title.

The worker tab contains an ordinary interactive shell running the worker CLI.
It continues to show that same terminal when navigating between turns.
Scrolling, copying, shell commands, and normal command output remain available
in both tabs. Restart replaces the worker terminal along with the turn
terminals and reports.

Each new turn's terminal executes the existing standalone command spelling,
with the latest accepted action included in `--preset-actions`. Its CLI process
discovers the session's warm worker through a shell-inherited socket address,
requests calculation, and prints the result. Outside that session, the copied
command performs standalone calculation.

Both the worker and boundary client are ordinary CLI commands that can run
outside Hanabi.live. The worker must not depend on the Hanabi.live UI or its
control API. The live integration launches the commands, supplies their
connection environment and action prefixes, and displays their terminals.
Keep calculation and command behavior within the profiler.

A boundary command supplies its complete action prefix through the same
interface inside or outside the UI. The worker serves matching historical
reports from its cache or advances through a requested extension, generating
every missing boundary in order. There is no separate Hanabi.live-specific
history-ingestion protocol.

The connection path must avoid importing JAX in each CLI client. The worker
owns compiled operations and advances current state through accepted actions.
Historical report requests must not rewind that state. Terminal output remains
complete reproduction evidence, including the command and its full report.

### Profiler failures

Keep profiler execution separate from Hanabi.live UI behavior. Each turn's
command reports its own failure output and exit status in that turn's
independent terminal. The shell remains usable after the command exits, and
other terminals retain their own output.

Do not add profiler error dialogs, gameplay changes, automatic recovery, or a
UI failure state. If the shared worker exits, commands unable to obtain their
reports fail in their own terminals. Profiler failures do not interrupt the
Hanabi.live application.

Worker output, including its normal failure output, appears in the worker
terminal. Invalid preset actions follow the existing command and authority
error behavior. Do not introduce a special crash handler, custom failure
report, or partial-prefix recovery workflow for illegal presets.

### Preset startup and report history

`hanabi-live --preset-actions` accepts the same Canonical Action IDs as the
standalone profiler. The requested prefix is played from the exact Seeded
Initial Layout, leaving a live game that can continue from the resulting
boundary. Preset actions are a game-startup feature and work without
`--hsm-profiler`; profiling remains independently optional.

The preset option is available only for all-human Single Games, after all
configuration and player overrides are resolved. Any bot makes the option
unavailable. The server enforces the same restriction on injected prefixes.

Queue every report automatically and generate them sequentially during one
forward traversal, including boundary zero and each subsequent decision
boundary reached by the prefix. Report generation runs in the background and
does not wait for a user to visit a historical turn. Later accepted actions
join the same ordered work.

Preserve the existing end-of-game behavior: do not create an additional turn
terminal, command, or report for the position after the game-ending action.

Gameplay and navigation remain responsive during worker startup, preset report
generation, restart, and ordinary play. They never wait for profiler reports
to finish. A terminal clearly indicates when its report is pending and prints
the report when available. Keep this indication in the existing terminal flow;
do not introduce a report-readiness gate or a blocking loading screen.

Optimize execution to make ordinary turns feel immediate through compilation
reuse, incremental advancement, and lightweight commands. Do not introduce
latency thresholds or speed gates.

### Same-seed restart

For all-human games, offer restart from the start of the game or from the
currently visible UI boundary. Capture the selected boundary when the restart dialog opens and use
exactly that prefix of authoritative actions. Discard subsequent actions from
the replacement attempt, even when the live game had progressed further.
Use the existing zero-based UI boundary directly: displayed Turn 1 is boundary
zero, and displayed Turn 12 is boundary eleven.

Use the existing restart dialog with three choices: "Restart from start",
"Restart from Turn x", and "Start next game". Substitute the currently viewed
UI turn number for `x` when the dialog opens. Keep that label and restart
target fixed until the dialog closes, even if the live game progresses.
Gameplay continues normally while the dialog is open.

When any player is a bot, show only "Restart from start" and "Start next game".
The server rejects a viewed-boundary restart for that roster. Bot attempts
always restart at boundary zero, using their existing agent startup behavior.

Both same-seed choices replace the Game Attempt using the same Seeded Initial
Layout and work without `--hsm-profiler`. Keep the Hanabi.live application and
browser running.

When profiling is enabled, terminate the old worker before starting a fresh
worker under the current code. Regenerate decision-boundary reports from
boundary zero through the chosen prefix in the background under the same
nonblocking behavior as preset startup.

Replace the previous attempt's terminals and reports with fresh ones, matching
the existing restart behavior. Do not retain an archive of old profiler
reports or terminal sessions. Users copy any output they want to preserve
before restarting.

### Next seed

Choosing "Next game" starts the next Game Seed at boundary zero with no preset
actions. The launch-time preset belongs to the original game and is not
carried into a different seed. All-human same-seed restart retains its
start-of-game and currently visible boundary options.

## Accepted clarifications

The execution architecture and the following product decisions are approved:

1. Keep gameplay and navigation responsive, queue every report in order, and
   show pending reports in their terminals. This also applies to preset
   startup and restart, replacing the earlier requirement that all historical
   reports finish before play becomes available.
2. Profiler failures are ordinary command failures shown only in each affected
   turn's independent terminal. Keep failure handling separate from the
   Hanabi.live UI, with no automatic recovery or gameplay changes.
3. Restart replaces the old terminals and reports with fresh ones. Preserve
   the existing behavior without adding report archives; users copy any
   output they want to keep before restarting.
4. Illegal presets use ordinary failure behavior without bespoke handling.
   Show two real terminal tabs, `Turn x` on the left and `Worker` on the right.
   Both profiler commands run independently of Hanabi.live.
5. Profiling works with and without `--unified`, independently of the player
   roster, including mixed human/bot and bot-only games. Do not restrict this
   work to unified manual play.
6. Preserve the existing end-of-game behavior. Do not add a turn terminal or
   profiler report after the game-ending action.
7. Make execution as fast as possible without latency thresholds or speed
   gates. Continue the design interview without further speed-gate questions.
8. `--preset-actions` works without `--hsm-profiler`. Presets belong to game
   startup, and profiling remains independently optional.
9. "Next game" starts the next seed with no actions played. Do not carry the
   original preset into a different seed; keep both same-seed restart options.
10. In bot-only games, the local viewer gets the same restart and next-seed
    controls while bots continue to occupy every player seat.
11. Retain the existing Single Game scope for human, mixed, and bot-only
    rosters. Do not expand this work into Pregame Table scheduling.
12. Use the existing restart dialog with "Restart from start", "Restart from
    Turn x" using the currently viewed UI turn number, and "Start next game".
13. Capture the viewed turn when the restart dialog opens and keep its label
    and target fixed. Gameplay continues normally behind the dialog.
14. "Restart from Turn x" works without `--hsm-profiler`. Use the same game
    restart behavior, involving the profiler worker only when enabled.

15. The final scope makes presets and viewed-boundary restart all-human only.
    Profiling, restart from start, and next-seed controls remain available for
    every Single Game roster.

## Ordinary command interface

Start a worker in any terminal:

```sh
uv run hsm-profiler --serve --socket /tmp/hsm-session.sock --num-players 5 --seed 0
```

Use its compiled runtime from another terminal:

```sh
HSM_PROFILER_SOCKET=/tmp/hsm-session.sock uv run hsm-profiler --inspect-boundary --preset-actions 28,7 --num-players 5 --seed 0 --turn 2
```

Without `HSM_PROFILER_SOCKET`, the same boundary command runs independently.
An unavailable configured worker causes a normal command failure. The client
does not fall back to a fresh compilation.

For all-human live play with an injected prefix:

```sh
uv run hanabi-live --unified --hsm-profiler --num-players 5 --seed 0 --preset-actions 28,7
```
