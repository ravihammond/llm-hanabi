# Approved H-Group regressions

These fixtures preserve game prefixes personally reviewed by the user in Hanabi
Live and the HSM profiler. Capture produces the shared semantic data; approval
is a separate, explicitly requested edit to `games/`.

## Protection

- Never add, edit, delete, rename, or regenerate approved game JSON without an explicit user request identifying the game or expectations to change.
- Never change or weaken the verifier, fixture discovery, comparisons, failure handling, or these protection rules without explicit user authorization. Never skip a failing approved game to make implementation changes pass.
- Fix implementation regressions against the existing expectations. If the expectations need correction, report the discrepancy and obtain explicit authorization before changing them.
- Verification must only read approved files. It must have no update or approval flag. Keep expected data independent of mutable production projection logic: parse it literally and compare complete structures, including types and missing or extra fields.
- These are agent instructions, not filesystem enforcement. Use the Git diff to make every authorized expectation change reviewable; do not add elaborate approval infrastructure.

## Command interface

Explicit capture through the profiler:

```sh
uv run hsm-profiler --capture-game --num-players P --seed S --preset-actions IDS --turn N --json-output PATH
```

Read-only verification through a dedicated script:

```sh
uv run python tests/obl/obl_train/conventions/h_group/approved/verify.py [--verbose]
```

- Capture uses the existing action-ID argument syntax. Require exactly N completed actions and export all decision boundaries from 0 through N, inclusive.
- Capture requires an explicit new output path outside `approved/`. It refuses existing destinations and never writes approved expectations directly. Capture runs independently of `HSM_PROFILER_SOCKET`.
- Capture is a dedicated profiler mode. Normal profiling, boundary inspection, server operation, and Hanabi Live play must not automatically save this JSON.
- Keep the usual terminal presentation largely unchanged, while exposing the additional semantic facts below. JSON is a separate complete representation of the same semantic results.
- The verifier generates actual results in memory and never automatically saves JSON.

## Saving a reviewed prefix

1. The user reviews a game in Hanabi Live with `--hsm-profiler`, copies the profiler command containing player count, seed, and played actions, and explicitly requests that prefix be saved.
2. Codex captures to an explicitly chosen new path outside `approved/` and checks existing JSON under `games/` for the same seed and player count.
3. Unless the user's request says otherwise, extend the longest existing exact ordered action prefix of the requested trajectory. Preserve every previously approved boundary unchanged and rename the file to match the extended trajectory. If old boundaries differ, report the regression instead of replacing them.
4. Create a new JSON for a divergent trajectory. If a longer approved trajectory already covers the requested prefix, leave it unchanged and identify that file.
5. Review the resulting diff. Do not build automatic promotion, draft storage, or prefix-management machinery; Codex performs this workflow when asked.

Use one file per trajectory with this exact filename:

```text
<seed>-<player-count>-<first-action-id>-...-<nth-action-id>.json
```

An empty action prefix uses `<seed>-<player-count>.json`. Do not invent additional
game IDs, hashes, or metadata. Do not create initial approved games without review.

## Canonical game data

- Store player count, Game Seed, complete resolved Deck Order, Seat Order, one exact ordered Canonical Action ID history, and reviewed boundary results.
- Always generate the actual game from its seed. Stored deck and seat ordering are expectations to verify, never inputs used to force replay to match.
- Approval covers every decision boundary 0 through N. Boundary N is after N completed actions and before the next action. Stop at the last decision boundary; omit post-terminal snapshots.
- Fix each boundary's observer to the acting player. Preserve each player's hand separately from that observer's perspective.
- Record physical card identities, Stable Card IDs, and current zero-based hand slots separately from observer knowledge.
- Record complete Grounded and convention identity sets, including Good Touch, Play, Prompt, Finesse, 5 Save, 2 Save, Critical Save, and Trash. Preserve associated conditions and their referenced Stable Card IDs and current seat/slot associations.
- Include every supported meaning even when empty, for example `"play": []`. Use readable identity lists such as `["R1", "Y2", "B3"]`, with deterministic ordering for sets. Preserve meaningful order in actions, deck, seats, and hands.
- Include every Canonical Action ID, including illegal actions and NOOP, with legality, exact Follow and Violation values, and named semantic sub-flags. Do not invent an Unknown category for false/false. Illegal actions have false final and reduced rule flags.
- Include focus and any paired alternatives, Minimum Value, Chop, Known Trash, Early Game, Actions Available, and relevant public board facts.
- Include ready Play/Prompt/Finesse identity sets, required finesse cards and the prioritized card, known-playable reasons, literal-clued versus conventionally gotten status, focus/side Bad Touch, and necessary-save exceptions. Expose these semantic results in the profiler as well as JSON.
- Gotten records the classifier's effective status, including literal clues and convention deductions. `possible` means any active actor interpretation; `established` means every active actor interpretation. Bad Touch and applied necessary-save exceptions retain evidence from any active actor interpretation, independently of final Follow/Violation.
- Preserve all applicable semantic results and conditions, not private algorithm arrays, intermediate routes, or temporary variables. Exclude Capacity Overflow values from approved expectations.
- Use readable, indented JSON without redundant rendered text or unnecessary metadata. JSON data has no code-size limit.

## Shared implementation and verification

- Use one shared production replay runtime and canonical semantic projection for profiler presentation, JSON capture, and verification. Do not implement convention rules again in the verifier.
- Keep the verifier beside these instructions. Import the shared Python runtime directly; do not invoke a profiler subprocess or start a server per game.
- Run games sequentially in one process at batch width one. Compile each required operation once per player count/topology and reuse it across seeds and trajectories. Reset game and HSM state freshly for every replay.
- Give replay only the seed, player count, and action history. Expected layouts and semantic values must never influence actual results.
- Compare the complete document. A field mismatch includes its game, boundary, observer where relevant, field path, expected value, and actual value. Count a changed identity set as one field mismatch.
- Replay authority-legal actions even when they violate a convention. A recorded illegal action or replay error fails and stops that game; continue with the remaining games and return an overall failure. NOOP is not a completed acting-player move.
- Use concise colored pass/fail output and mismatch totals. `--verbose` adds diagnostic context. An empty suite succeeds with `0 approved games — no reviewed coverage yet`.
- Timing and memory measurements, budgets, and checks are entirely out of scope for this verifier.
- Keep the implementation small and cohesive. For code introduced or changed for this feature, limit files to 800 lines of code and functions to 50, excluding blanks, comments, and docstrings. Use Google-style docstrings, clear names, and narrative comments explaining each function's steps; centralize shared decisions.
