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
   [approved-game workflow](../../../tests/src/rl/hgroup_verifier/approved/AGENTS.md).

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

3. The command names the game and asks before replacing an exact existing game
   or extending its longest shorter prefix. Confirmation approves the complete
   fresh document, including changes to previously saved values. A strictly
   shorter request fails and identifies the existing file that covers it.
   Extensions save successfully before removing the longest shorter file.
   Custom `--json-output` files use the same replacement confirmation, but
   custom paths inside approved storage are prohibited.
   If capture, serialization, or saving fails, report the error and stop;
   implementation fixes and expectation corrections are separate tasks.
   A suite run is not a prerequisite for saving.

4. Review the resulting diff and report the saved file and final reviewed
   boundary, or report cancellation or the file covering a rejected prefix.
   The verifier discovers game JSON automatically; no registration is needed.
