# HGroupRewardMachine

Status: exploratory fixed-shape prototype.

The public interface remains:

```python
result = machine.update(previous_summary, public_turn_evidence, selected_action)
next_summary, follows, violates = result
```

Classification reads only the pre-action summary, pre-action evidence, and
selected action. Accepted outcome evidence is used only after classification
to advance the returned summary.

## Implemented bounded semantics

The compiled forward pass now includes:

- separate static topology compilation for standard two- through five-player
  games, including canonical hand sizes, action offsets, targets, and NOOP IDs;
- nine independent hierarchy rows with one final violation-wins reduction;
- complete unreachable-identity and exact-known-duplicate Trash masks;
- observer-relative Play-ready, Play-waiting, Save, Good Touch, Prompt, and
  Finesse identity masks;
- up to five focus-identity lanes, four ordered connection prerequisites, five
  candidates per prerequisite, unique Prompt/Finesse ownership, and
  Prompt-before-Finesse precedence;
- retained relationship cursors that advance candidates and prerequisites,
  notice early card removal/public firework progress, resolve the focus, and
  retract impossible relationships;
- canonical route merging within one Source, immediate inactive-slot reuse, 64
  bounded accepted-clue Sources, compact per-card Source references, and Source
  reclamation;
- documented Save Principle predicates over pre-clue chop, new touch, focus Bad
  Touch, prior known Trash, and direct/connected/Five/Two/Critical meanings;
- exact hand-local Good Touch feasibility over all 32 subsets of the actor's
  five-card hand, with feasible duplicate worlds treated as violations;
- source-local recipient/outside Good Touch notes that include the focus,
  retract with their Stable Cards, and rebuild from active Sources;
- independent Play and Save meanings on the same focus, including the
  documented unavoidable-side-Bad-Touch Save override; and
- a fixed `[game, target, 10 clue components]` Early Game reducer covering
  canonical focus, the same exact Good Touch kernel, direct Play, Play
  Connections, focused Saves, and Tempo.

Prompt/Finesse candidates count as effectively gotten. Stable Card IDs own
notes and obligations, so slot compaction and draws do not transfer meaning.

## Boundedness

All persistent and temporary structures have static maxima. There is no replay
history, dynamically growing collection, DFS, or general solver fallback. The
only correlated enumeration is the fixed 32-subset Hall proof for at most five
hidden cards. At route capacity 64, the logical `RewardSummary` payload is
15,461 bytes per game (about 15.1 MiB for 1,024 games), below the 20 KB/game
design ceiling. Source-local Good Touch state accounts for exactly 3,008 of
those bytes.

Route overflow is sticky and produces Unknown. Compatible route identities
merge only when their complete future behavior and Source match; unrelated
Sources are never merged.

## Deliberate Unknown cases

This prototype still does not claim exact protected-HSM equivalence. Correlated
reasoning outside the hand-local Good Touch problem, Mistaken/repair behavior,
and the Minimum Clue Value Principle remain outside this implementation.
Contradictory evidence and fixed-capacity overflow remain Unknown.

## Targeted validation

Run through the repository environment, one file at a time:

```text
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_reward_machine.py -q
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_good_touch_semantics.py -q
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_good_touch_documented_examples.py -q
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_connection_lifecycle.py -q
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_early_game_semantics.py -q
uv run pytest prototypes/hsm-realtime/candidates/forward-reward-machine/test_rollout.py -q
```

The implementation audit also read all Markdown guides under
`docs/h-group/`. Tests cover topology, hierarchy, Trash, observer-relative
meanings, multi-owner/multi-rank connections, lifecycle, Source/route storage,
Save Principle, Early Game, and authoritative rollout synchronization.

## Final CPU microbenchmark

Environment: JAX 0.4.33 CPU, route capacity 64. Compilation is excluded from
the warm timings. Each number is the mean of ten synchronized compiled calls
on synthetic fixed-shape inputs; these are path microbenchmarks, not complete
environment rollouts.

| Batch width | Summary bytes/game | Mid-game discard | Early discard | Accepted clue |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 15,461 | 0.138 ms | 0.222 ms | 0.420 ms |
| 2 | 15,461 | 0.207 ms | 0.371 ms | 0.708 ms |
| 1,024 | 15,461 | 22.66 ms | 107.12 ms | 233.20 ms |

The width-1 and width-2 CPU paths remain sub-millisecond. Exact Early Game and
accepted-clue analysis cost more than the former marginal approximation, while
mid-game discard is faster because homogeneous non-clue batches bypass clue
analysis. The 1,024-game batch is memory-safe and genuinely parallel, but this
CPU measurement does **not** meet a low-single-digit-millisecond whole-batch
target; accelerator timing is still required before making a training
throughput claim.
