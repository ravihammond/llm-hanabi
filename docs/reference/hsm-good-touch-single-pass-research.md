# HSM Good Touch in One Forward Pass

## Conclusion

Full action-time Good Touch does not require waiting for future turns or running a
second environment pass. "Eventually playable" is represented by a current
identity mask: an identity is useful when it is not unreachable and is not a
duplicate of another gotten card. The only difficult part is preserving joint
identity feasibility; Standard Hanabi bounds that work to 25 identities, five
hand slots, and at most 125 clue-local correlated-duplicate rows.

The current forward prototype is incomplete because a possible duplicate is
classified as `Unknown`, not as a Bad Touch, and because its Good Touch notes
are one-time marginal masks rather than retractable source-local constraints.
Both gaps can be closed in the existing compiled `update` call with fixed-shape
JAX arrays.

## Normative Good Touch Semantics

- The focus and side cards have different requirements: a new focus needs a
  non-redundant Play or Save meaning; every newly touched side card needs a
  future-play explanation or must be known Trash. A focus Bad Touch is never
  excused. ([guide](../h-group/good-touch-principle.md), lines 3-11)
- Trash includes identities that can no longer reach the stacks and identities
  duplicated by two or more gotten copies; a card can be both currently
  playable and Trash. ([guide](../h-group/good-touch-principle.md), lines 13-18)
- "Future play" is an identity-domain deduction, not a rollout. The guide
  narrows a white clue to white 5 using the current stack, and narrows a yellow
  side touch to yellow 4 or yellow 5. ([guide](../h-group/good-touch-principle.md),
  lines 67-112)
- A merely possible duplicate is sufficient to reject a clue: Question 3 says
  Alice must not clue yellow 2 because her own saved 2 *could* be yellow 2.
  ([guide](../h-group/good-touch-principle.md), lines 248-310)
- Two copies newly touched by the same clue are Bad Touch even if either copy
  would otherwise be useful. ([guide](../h-group/good-touch-principle.md), lines
  312-374)

There is one specification seam to resolve before claiming exact doc
equivalence. The guide says Save Principle may override an *unavoidable* side
Bad Touch ([guide](../h-group/good-touch-principle.md), lines 3-7), while the
current canonical workflow test says an urgent 5 Save does not erase an
independent side Bad Touch
([test_workflow_scenarios.py](../../tests/obl/obl_train/conventions/h_group/test_workflow_scenarios.py),
lines 915-937). The canonical rule code emits only a Save Follow row and has no
side-Bad-Touch retraction, so current code does not implement the documented
override.

## Canonical Code Trace

The selected-action call graph is:

1. `evaluate_selected_action` prepares one observer-relative boundary, compiles
   chronological knowledge, resolves historical source trust, compiles the
   selected current action, and invokes the exact action solver.
   ([selected.py](../../src/obl/obl_train/conventions/h_group/projections/selected.py),
   lines 31-126)
2. `prepare_clue_context` constructs post-clue actor and outer-observer domains,
   literal positive/negative clue restrictions, `already_gotten`, `newly_touched`,
   focus, and chop geometry.
   ([context.py](../../src/obl/obl_train/conventions/h_group/rules/clues/context.py),
   lines 250-339 and 423-443)
3. `compile_clue_action_plan` computes Play/Save/connection peer meanings, then
   calls `append_good_touch` before Save, Tempo, MCVP, relationships, and outputs.
   ([action_plan.py](../../src/obl/obl_train/conventions/h_group/rules/clues/action_plan.py),
   lines 80-249)
4. `append_good_touch` partitions each post-clue domain into useful, Trash, and
   duplicate masks. It emits one Follow row, focus and side Violation rows, and
   correlated duplicate Violation rows, then emits Good Touch card-note masks.
   ([good_touch.py](../../src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py),
   lines 192-214 and 262-457)
5. The exact solver activates those rows against feasible physical identity
   cells; its selected fold ANDs Follow over cells and ORs final Violation over
   cells. Therefore a feasible Bad Touch world makes the selected clue violate,
   while Follow requires all represented worlds to follow.
   ([activation.py](../../src/obl/obl_train/conventions/h_group/solver/activation.py),
   lines 421-507; [fold.py](../../src/obl/obl_train/conventions/h_group/solver/fold.py),
   lines 56-91)
6. Accepted historical clues are recompiled chronologically. Their Good Touch
   acceptance gates the retained clue source and its Play Connection.
   ([source_graph.py](../../src/obl/obl_train/conventions/h_group/history/source_graph.py),
   lines 270-321)

### Duplicate and Trash details

- Known-Trash side slots use the recipient's literal domain and are exempt only
  when the whole domain is Trash. ([good_touch.py](../../src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py),
  lines 35-44)
- Unary duplicates combine the clue giver's identity domains, post-clue gotten
  state, distinct Stable Card IDs, hidden cards in the giver's hand, and exact
  identities proven to the outer observer. ([good_touch.py](../../src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py),
  lines 63-110)
- Correlated duplicate rows preserve cases in which a newly touched card and an
  unresolved gotten card can jointly have the same clue identity.
  ([good_touch.py](../../src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py),
  lines 113-189)
- Copy cardinality and matching reject locally plausible but globally impossible
  identity pairs. The solver's witness search is iterative, fixed-depth, and
  immediately rechecks cardinality and complete-copy feasibility.
  ([knowledge.py](../../src/obl/obl_train/conventions/h_group/solver/knowledge.py),
  lines 296-470)

### What "bounded time" actually means

It means statically bounded computation, not delayed semantic resolution. The
canonical Good Touch license count is:

```text
ordinary rows = 2 + hand_size
correlated rows (2 players) = 5 * H * (H - 1) / 2
correlated rows (3-5 players) = 5 * H * H
maximum correlated rows = 125
```

The formula is owned by `good_touch_license_capacity`
([good_touch.py](../../src/obl/obl_train/conventions/h_group/rules/clues/good_touch.py),
lines 21-32) and included in the selected clue capacity
([licenses.py](../../src/obl/obl_train/conventions/h_group/rules/clues/licenses.py),
lines 25-33). Thus full GTP can run inside one JIT-compiled forward call; the
runtime must merely cap and vectorize its pair/copy-feasibility work.

## Prototype Gaps

1. `clue_quality.py` counts possible duplicates but returns them separately as
   unresolved; `classify_good_touch` suppresses Follow yet reports Violation
   only for proven Bad Touch. This contradicts guide Question 3 and the
   canonical any-feasible-bad-world fold.
   ([clue_quality.py](../../prototypes/hsm-realtime/candidates/forward-reward-machine/clue_quality.py),
   lines 19-57 and 91-105)
2. Duplicate counting uses independent marginal masks and does not check whether
   the two identity assignments coexist under deck copy counts. It can therefore
   reject an impossible rank-5 duplicate or accept/reject the wrong correlated
   case. (same source, lines 28-45)
3. Good Touch notes are written once as `literal & ~Trash & ~focus_play_mask`.
   They do not use joint duplicate feasibility, are not dynamically refreshed as
   stacks/copies change, and cannot widen after a source is retracted.
   ([reward_machine.py](../../prototypes/hsm-realtime/candidates/forward-reward-machine/reward_machine.py),
   lines 530-566)
4. The Early Game candidate reducer has a second, different Good Touch
   implementation based on exact marginal counts. It must use the same kernel
   or current-action and counterfactual clue classification will disagree.
   ([early_game_semantics.py](../../prototypes/hsm-realtime/candidates/forward-reward-machine/early_game_semantics.py),
   lines 151-185)
5. Save Principle consumes the conservative focus/recipient helpers from
   `clue_quality.py`, so fixing only `_classify_clue` would leave Save and Early
   Game inconsistent.
   ([save_semantics.py](../../prototypes/hsm-realtime/candidates/forward-reward-machine/save_semantics.py),
   lines 1-9 and 120-139)

## Required Single-Pass Changes

### 1. Add one shared exact `good_touch_semantics.py`

Replace the three public helpers in `clue_quality.py` with one fixed-shape
projection returning:

```text
follow
violation
focus_bad
side_bad_by_card
known_trash_by_card
useful_identity_mask_by_card
```

Inputs should be the pre-action summary, clue geometry, focus Play/Save support,
and topology. `reward_machine.py`, `save_semantics.py`, and
`early_game_semantics.py` must all consume this projection.

### 2. Build observer-effective domains before checking duplicates

For each current hand card:

1. start with that observer's literal positive/negative clue mask;
2. intersect the constraints from every still-active source attached to the
   card;
3. apply the hypothetical clue restriction;
4. retain zero as contradiction, never as unconstrained.

For one source, the focus constraint is the union of all supported Play and Save
meanings; each side constraint is its future-useful Good Touch domain. Constraints
from different sources intersect.

### 3. Use a hand-size exact feasibility kernel, not world enumeration

Only the observer's hidden hand is ambiguous; other live hands are visible. Derive
the remaining identity capacity from standard copy counts minus public discards,
played copies, and visible live copies. For a proposed duplicate pair, fix the two
cards to the same identity, decrement that capacity by two, and test whether the
remaining at-most-three hand cards admit a complete assignment.

A compact implementation can use capacitated Hall checks over all subsets of the
five hand slots: only 32 subset rows exist, and fixing a pair leaves at most eight
relevant subsets. Evaluate only the five identities named by the clue. This gives
at most `5 * H * H <= 125` pair queries, matching the canonical bound, with no DFS,
dynamic allocation, or replay.

### 4. Apply exact Good Touch reduction

```text
new = touched & ~effective_gotten
known_trash_side = side & literal_domain_is_subset_of_current_trash
focus_bad = new_focus & exists_feasible(unreachable_or_duplicate identity)
side_bad = new_side & ~known_trash_side & exists_feasible(bad identity)
violation = focus_bad | any(side_bad)
follow = clue_valid & focus_has_Play_or_Save
         & every checked card has a feasible useful identity & ~violation
```

Do not preserve the current `unresolved_bad -> Unknown` branch: if a duplicate
pair or Trash identity has a feasible joint assignment, it is a Violation even
when a useful identity is feasible in another world. Use `Unknown` only for
structural overflow or inconsistent/missing evidence.

### 5. Store source-local card constraints

Add these fixed fields to `RewardSummary` and the source allocator/reclaimer:

```text
source_recipient                [B, S]       int8
source_note_card_ids            [B, S, H]    int8
source_recipient_note_masks     [B, S, H]    uint32
source_outside_note_masks       [B, S, H]    uint32
```

At `S=64`, `H=5`, this costs about 2.9 KB/game including recipient IDs, keeping
the measured 12.45 KB summary near 15.4 KB/game. Card validity is `card_id >= 0`,
so no extra table is needed. Rebuild the consolidated Good Touch note by reducing
active source rows; this permits source retraction and slot reuse without stale
or destructively narrowed notes.

### 6. Refresh deductions once per accepted transition

After literal facts, route lifecycle, and source reclamation are known, refresh
Good Touch masks for live cards from source constraints plus current reachability
and copy feasibility. Perform this in the existing `update` call before returning
`next_summary`. Gate clue-only pair work with `jax.lax.cond`; play/discard updates
need only the cheaper note refresh.

### 7. Lock it with targeted tests and benchmarks

Add tests for all four guide questions, especially possible self-duplicate
Question 3; focus versus side Bad Touch; known-Trash side exemption; two newly
touched copies; one-copy rank-5 infeasible duplicate; dynamically narrowing
white-to-white-5; source retraction; and equality between Early Game and selected
clue GTP. Benchmark accepted clues at batch widths 1 and 1024 and assert summary
bytes/game remains below the existing ceiling.

No tests were run for this research-only audit.
