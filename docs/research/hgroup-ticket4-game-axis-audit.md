# Ticket 4 game-axis source audit

This is a source audit on 2026-10-03, not a new batched execution or latency
measurement. It corrects the earlier assumption that a flattened frame loop
necessarily serializes the production game axis.

`HSM.step_selected` and `HSM.evaluate_actions` call `batching.map_games`.
For multiple games, that helper applies `jax.vmap` to a function restoring a
singleton game axis before entering the ordinary implementation. Consequently,
`route_support._collect_memberships` sees B=1 in each mapped lane: its flattened
loop visits observer variants within that game. The analogous grouped-owner
loop visits that game's observer/owner coordinates. Neither loop visits the
outer mapped games one after another.

Training reaches the same public selected interface through
`src/rl/training/production_step.py` and the H-Group training adapter. The
profiler's `compilation._profile_catalogue` also wraps complete game evaluation
in `batching.map_games`. Initialization allocates and broadcasts the game axis
without a per-game traversal. Source inspection found no H-Group host callback
and no sequential custom batching rule; the compiler barrier's custom rule
preserves mapped axes.

The direct `semantic_model.evaluate_actions_profiled` helper is an exception:
it passes the caller's full B axis directly to `_classify_action_matrix`.
Its internal flattened frame loops therefore serialize games when B>1. No
production caller was found under `src/rl`, but `test_batch_interface.py`
exercises its two-game contract. That distinction must remain explicit in a
complete caller audit.

Mapped variable-bound loops can run until their slowest lane finishes. This is
not serial execution of each game, but it can still make whole-batch latency
unacceptable. Source-level vmap structure alone proves neither the memory gate
nor GPU performance.

The existing 1,024-game compilation case performs reset-boundary plays and
checks shapes and overflow. It does not establish the required mixed
inference-heavy states, independent resets, singleton equivalence, or actual
GPU timing. No new tests or lowered-IR audit were run here. Criteria 4.47–4.51
remain open.
