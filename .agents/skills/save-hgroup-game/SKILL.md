---
name: save-hgroup-game
description: Save a personally reviewed Hanabi game prefix as approved H-Group JSON.
disable-model-invocation: true
---

# Save H-Group game

Invocation approves saving the supplied game prefix. The seed, number of
players, and ordered action IDs are passed as skill arguments. Ask only for
missing or conflicting game details.

1. Read the repository instructions and
   [approved-game workflow](../../../tests/obl/obl_train/conventions/h_group/approved/AGENTS.md).

2. From the repository root, run the installed CLI with `--capture-game` and
   the supplied game arguments. For example:

   ```sh
   uv run hsm-profiler --capture-game --preset-actions '' --num-players 5 --seed 0 --turn 0
   ```

   Preserve empty histories, repeated action IDs, and any `--game-index`.
   Replace a copied `--inspect-boundary` mode with `--capture-game`.
   Omit `--json-output` to use approved storage. The CLI infers an omitted
   `--turn` from the action count and validates any explicit boundary.
   Use the CLI directly; do not write a Python wrapper or intermediate capture.

3. The command names the game, detects covered prefixes, and extends the longest
   matching trajectory only when previously approved values are unchanged.
   If capture, serialization, or comparison fails, report the error and stop;
   implementation fixes and expectation corrections are separate tasks.
   A suite run is not a prerequisite for saving.

4. Review the resulting diff and report the saved file and final reviewed
   boundary, or identify the existing file that already covers the prefix.
   The verifier discovers game JSON automatically; no registration is needed.
