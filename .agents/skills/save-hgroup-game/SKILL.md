---
name: save-hgroup-game
description: Save a personally reviewed Hanabi game prefix as approved H-Group JSON.
disable-model-invocation: true
---

# Save H-Group game

Invocation approves saving the supplied game prefix. Use the pasted seed,
player count, and ordered action IDs, or extract them from a copied profiler
command. Ask only for missing or conflicting game details.

1. Read the repository instructions and
   [approved-game workflow](../../../tests/obl/obl_train/conventions/h_group/approved/AGENTS.md).
   Use its filename and longest-prefix extension rules as the source of truth.
   Finish with the exact game coordinates, action history, and destination selected.

2. From the repository root, run Python through `uv run` using the existing
   `obl.obl_train.conventions.h_group.profiler.capture.capture_game` API.
   Build its configuration with the existing profiler argument parser in
   `--inspect-boundary` mode, with `--turn` equal to the action count; preserve
   `--game-index` when present in a copied command. Call `capture_game(config)`
   directly to produce every boundary in memory. Serialize the complete result
   with `json.dumps(game, indent=2, allow_nan=False) + "\n"` before opening any
   destination. If generation or serialization fails, report the error and stop
   with approved files unchanged; fixing the implementation is a separate task.

3. Save the completed JSON directly into
   `tests/obl/obl_train/conventions/h_group/approved/games/`, creating the directory
   if needed. For an extension, preserve previously approved values according to
   the linked workflow and remove the shorter file only after the extended file
   is successfully written. An already covered prefix needs no write. Store the
   game only in its JSON file; no registry, intermediate capture file, or separate
   game configuration is needed. A suite run is not a prerequisite for saving.

4. Report the saved file and final reviewed boundary, or identify the existing
   file that already covers the prefix. The existing verifier discovers game
   JSON files automatically; saving requires no verifier registration or changes.
