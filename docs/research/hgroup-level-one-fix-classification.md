# Level one H Group fix clue classification

The current working tree of `src/rl/conventions/h_group` does not give a clue a special Fix Clue exemption. Correcting an earlier inference does not remove the requirement for an ordinary, recognized meaning on the clue's focus. The tracker can nevertheless learn the literal correction, including when it classifies the clue as a violation. This matches the broad distinction in [Willflame's level-one behavior](willflame-fix-clues.md), without establishing identical accepted clue sets.

This analysis includes the working-tree scope recovery and touch retention changes present on 2026-10-25. It is source and existing-test inspection; no games or tests were executed.

## Classification rules

The public result contains `follows`, `violations`, `capacity_overflow`, and `unresolved`, rather than an exclusive clue-type label. Retained meanings are Play and Save alternatives. See [hsm_types.py](../../src/rl/conventions/h_group/hsm_types.py), lines 392–425.

The decisive rule is in [clue_rules.py](../../src/rl/conventions/h_group/clue_rules.py), lines 669–704. For the actual giver, `recognized` is the union of supported Play connection identities and Save identities. A nonempty visible focus domain disjoint from that union establishes `focused_violation`. That violation vetoes `follows`, even when the independent Good Touch check passes. There is no branch saying that a corrected old inference cancels this focus requirement. Missing source evidence instead remains neutral, and numerical or storage failures have their separate status; these are not repair permissions.

Focus selection also remains ordinary: multiple new touches including Chop focus Chop, otherwise the newest new card is focused; when all touches are old, the newest touched card is focused. An old card whose inference is corrected is not automatically designated a special fix target. The newness calculation uses positive literal clues or established roles. See [clue_rules.py](../../src/rl/conventions/h_group/clue_rules.py), lines 155–178 and 265–283.

Good Touch violation checks examine newly promised cards. Consequently, an already touched bad side card is not penalized again as a new bad touch merely because the clue re-touches it. The ordinary focus and connection requirements still apply. See [clue_rules.py](../../src/rl/conventions/h_group/clue_rules.py), lines 411–445 and 468–497.

For otherwise resolved cases with a known actor-visible focus and no unrelated obligation or safety failure, the implications are:

| Situation | Classification consequence |
| --- | --- |
| Re-touch an old card to correct it, but its actual identity has no recognized ordinary Play or Save meaning | Violation. Repair alone does not justify the focus. |
| Correct an old side card while the new focus has a valid Play or Save meaning | Can Follow under the ordinary rules; the correction gives no special waiver. |
| Correct an old card while the new focus has no recognized Play or Save meaning | Violation from the focus, despite the useful correction. |
| Correct the focused card itself, and its actual identity supports an ordinary Play meaning | Can Follow. Repairs are not restricted to ancillary cards. |
| Repeat a clue without new literal information | No Stop Clue inference is created merely from repetition. An ordinary valid repeat can Follow, often without Minimum Value. |

The last row follows the unchanged ordinary interpretation path and the separate Minimum Value rule in [clue_rules.py](../../src/rl/conventions/h_group/clue_rules.py), lines 707–742. Existing [tempo-clue tests](../../tests/src/rl/conventions/h_group/test_tracker_minimum_value.py), lines 61–76, explicitly expect following repeated clues with false Minimum Value.

## Correction and acceptance are separate

Candidate classification conditions the literal possibilities before constructing meanings. Contradictory convention assumptions can trigger temporary scope simplification, which replaces affected support with Grounded knowledge and withdraws dependent roles and permissions. This makes the knowledge calculation usable; it does not itself establish that the clue follows conventions. See [clue_rules.py](../../src/rl/conventions/h_group/clue_rules.py), lines 221–283, and [scope_recovery.py](../../src/rl/conventions/h_group/scope_recovery.py), lines 113–169.

For an actual action, the verdict is frozen before the public update. Literal information is then applied independently of convention acceptance and the next boundary is prepared. A helpful correction therefore does not retroactively turn a violating clue into a following one. See [semantic_model.py](../../src/rl/conventions/h_group/semantic_model.py), lines 55–73 and 93–107; [authority.py](../../src/rl/conventions/h_group/authority.py), lines 258–262 and 306–346.

Two existing tests make this separation concrete:

- [test_tracker_literal_identity_refutation.py](../../tests/src/rl/conventions/h_group/test_tracker_literal_identity_refutation.py), lines 38–82, supplies Bob with an incorrect private R2 interpretation of a red card. Alice's rank-one clue is expected to Follow, establishes actual R1, and simplifies Bob's contradicted scope. The repaired card itself is the ordinary playable focus. This is an explicit counterexample to saying that every accepted repair must occur on a side card.
- [test_tracker_prompt_deferral.py](../../tests/src/rl/conventions/h_group/test_tracker_prompt_deferral.py), lines 127–153, expects a rank-five re-touch of an old blue card off Chop to violate conventions while still learning its B5 identity and the clue's negative information. This is evidence for rejected re-touches learning facts, not a claim that the fixture was constructed as a Fix Clue test.

## Comparison with Willflame

Both implementations lack the general level-three rule that a recognized repair exempts the clue from ordinary play/save meaning at level one. Willflame's dedicated fix search skips levels below three, and its special incoming fix interpretation is gated at level three. See [fix-clues.js](../../third_party/willflame-bot/src/conventions/h-group/clue-finder/fix-clues.js), lines 34–40; [interpret-clue.js](../../third_party/willflame-bot/src/conventions/h-group/clue-interpretation/interpret-clue.js), lines 529–561.

The systems expose different decisions: this HSM judges whether an action follows conventions; Willflame also interprets received clues and decides which candidates it will give. In particular, Willflame's normal candidate-acceptance check rejects a focus whose inference was newly reset, even before checking whether its new inference contains the actual identity. The local classifier has no equivalent blanket reset veto. See [determine-clue.js](../../third_party/willflame-bot/src/conventions/h-group/clue-finder/determine-clue.js), lines 47–59, versus the local classification rule above. Bob's private-inference test does not establish a matched Willflame counterexample because its observer-specific prior is not Willflame's common focus state.

Thus the supported comparison is that both require ordinary level-one justification rather than accepting repair as a new clue purpose. Their exact candidate acceptance and recovery behavior must not be treated as identical.
