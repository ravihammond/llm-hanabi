# HSM profiler Preset Game Corpus

Selected Rollout Timing uses four committed Willflame H-Group Level-1 corpora:

- `willflame_hgroup_level1_2p_v1.json`
- `willflame_hgroup_level1_3p_v1.json`
- `willflame_hgroup_level1_4p_v1.json`
- `willflame_hgroup_level1_5p_v1.json`

Each resource is a compact top-level list of ten nonempty Canonical Action ID
lists. Corpus entry `N` is Game Index `N` and Game Seed `N`. Seed and topology
are intentionally implicit in the resource position and filename.

## Hanabi.live parity contract

For every topology from two through five players and every seed `0..9`, plain
`uv run hanabi-live` and `uv run hsm-profiler` resolve exactly the same Deck
Order, initial hands, and physical Seat Order. The Saved Replay action history,
after the existing Hanabi.live-color to JAXMARL-color conversion, is an exact
prefix of the corresponding committed corpus history. There is no first-action
divergence in any of the 40 cases.

This is the operational meaning of “the same game”: while Hanabi.live is
running, both tools have the same physical layout, actor order, and Willflame
Level-1 action sequence for `--seed N` and topology `P`.

Hanabi.live can declare a normal end earlier than raw JAXMARL when no remaining
card can increase its dynamic maximum score. The profiler must still reach raw
JAXMARL terminal chronology. Where that occurs, the corpus suffix contains
only genuine Willflame H-Group Level-1 actions obtained by continuing the exact
bot state; no action is invented or selected by the profiler. This matches the
existing five-player corpus authority.

Suffix lengths after the fresh Saved Replay, ordered by Game Seed `0..9`, are:

| Players | Suffix lengths |
| ---: | --- |
| 2 | `[0,0,0,0,0,0,0,0,0,0]` |
| 3 | `[0,0,0,0,0,1,0,0,1,0]` |
| 4 | `[3,0,0,0,2,4,0,0,1,0]` |
| 5 | `[3,0,0,2,1,0,3,1,0,0]` |

Three-player seed 9 deliberately uses the validated 61-action plain-live
history. An independently generated native path diverged at action 54, so it
was rejected rather than allowed to replace the live sequence.

## Published facts

| Players | Action counts by seed | Terminal scores by seed | SHA-256 |
| ---: | --- | --- | --- |
| 2 | `[60,60,63,68,59,67,62,63,63,64]` | `[25,25,22,22,25,23,25,25,25,22]` | `9334595f1908ad1654c6496b1c2f162dd88ba3a4a8a662206e7101fa542283b3` |
| 3 | `[57,54,57,63,52,59,59,53,61,61]` | `[25,25,24,22,25,23,25,25,22,24]` | `64f08c427ec8bd9e9ff3440db9ed08335d74cbe6fe54c1f7cf656ab493451e43` |
| 4 | `[57,52,57,61,58,56,60,55,61,58]` | `[23,25,24,22,23,24,21,25,23,22]` | `64d6847d364187a03ac2b852181a00975796aae3b084c7e35809d6b72d15b4a9` |
| 5 | `[53,51,55,56,55,54,52,53,54,54]` | `[23,22,22,19,22,23,23,23,23,20]` | `126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e` |

## Independent validation

The runtime loader trusts committed bytes and materializes the requested
synchronized width. Widths above ten repeat exact seed/history pairs; they do
not invent or mutate corpus games. Verification deliberately remains outside
runtime HSM code:

```text
uv run python scripts/validate_hsm_profiler_corpora.py
```

That script independently checks all 40 histories against raw JAXMARL: resource
digests, Game Seed resets, Deck Order and Seat Order, actor mapping, natural
action range, authority legality, terminal-only final chronology, and physical
score parity. The HSM then has one responsibility during profiling: fold each
real transition forward and classify it. It stores no replay history and runs
no verification or search machinery.
