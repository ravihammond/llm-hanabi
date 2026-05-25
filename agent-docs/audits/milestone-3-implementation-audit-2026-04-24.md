# Milestone 3 Implementation Audit

## Verdict

`PARTIALLY COMPLETE`

The repository has a real Milestone 3 semantic path: focus is resolved before clue mutation, focused clue transitions append play/save family rows, and note projection reads those rows back into Play / Delayed Play / 5 Save / 2 Save / Critical Save masks. That path is exercised by targeted and broader `h_group` tests. However, the milestone is not complete against the plan because two core design requirements are still violated: delayed play is stored as a separate family kind instead of as branches inside one play-clue family, and the repository's main `h-group` verifier entry point still routes through the old flat `play.py` / `save.py` / `chop.py` heuristics instead of the new semantic-memory path. Chop is also only partially implemented because the docs' trash-before-chop semantics are neither implemented nor tested. Evidence: [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1294](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1294), [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1307](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1307), [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1363](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1363), [src/obl/obl_train/conventions/h_group/semantic_memory.py:554](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L554), [src/obl/obl_train/conventions/utils.py:17](../src/obl/obl_train/conventions/utils.py#L17).

## Checklist Audit

- `Single-card focus resolution from the four doc rules` — `Implemented`
  Evidence: docs require the four-step rule in [docs/h-group/single-card-focus.md:15](../docs/h-group/single-card-focus.md#L15); `resolve_clue_focus()` implements the same four cases in [src/obl/obl_train/conventions/h_group/rules/focus.py:38](../src/obl/obl_train/conventions/h_group/rules/focus.py#L38); tests cover all four cases in [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:139](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L139).
  Reasoning: the helper is doc-faithful and is used by the reducer before public clue mutation in [src/obl/obl_train/conventions/h_group/semantic_memory.py:862](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L862).

- `Actual chop and no-chop resolution` — `Implemented`
  Evidence: docs define chop and no-chop in [docs/h-group/chop.md:4](../docs/h-group/chop.md#L4); `resolve_public_chop()` returns the lowest unclued live slot or `NULL_SLOT` in [src/obl/obl_train/conventions/h_group/rules/chop.py:35](../src/obl/obl_train/conventions/h_group/rules/chop.py#L35); tests cover unclued, partially clued, interleaved, and no-chop cases in [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:55](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L55).
  Reasoning: the public chop helper matches the milestone's focus/save interpretation needs.

- `Trash-before-chop semantics` — `Missing`
  Evidence: the docs explicitly require trash-before-chop in [docs/h-group/chop.md:9](../docs/h-group/chop.md#L9); the `h_group` chop module contains only actual-chop resolution plus `is_discard_of_actual_chop()` in [src/obl/obl_train/conventions/h_group/rules/chop.py:35](../src/obl/obl_train/conventions/h_group/rules/chop.py#L35); the chop test file only covers actual chop and non-chop discard distinction in [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:123](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L123).
  Reasoning: there is no H-group rule or test that models "discard known trash first, but do not move chop."

- `Non-chop clues always interpret as play clues` — `Implemented`
  Evidence: the docs say non-chop clues are always play clues in [docs/h-group/clue-interpretation.md:15](../docs/h-group/clue-interpretation.md#L15); save masks are gated on `is_focus_card_on_chop()` in [src/obl/obl_train/conventions/h_group/rules/save_clues.py:34](../src/obl/obl_train/conventions/h_group/rules/save_clues.py#L34); a dedicated four-player test checks that non-chop clues emit no save families in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:620](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L620).
  Reasoning: this requirement is implemented cleanly.

- `Chop-focused clues preserve simultaneous play/save ambiguity when both readings are live` — `Implemented`
  Evidence: the plan requires ambiguity preservation in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1309](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1309); `_apply_clue_semantics()` appends every non-empty play and save mask for the same focused card in [src/obl/obl_train/conventions/h_group/semantic_memory.py:634](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L634); tests cover rank-2 save-or-play and rank-3 critical-save-or-play cases in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:426](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L426) and [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:549](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L549).
  Reasoning: ambiguity is preserved by multiple active family rows rather than early collapse.

- `Unified play-clue family with immediate and delayed branches inside one family` — `Partially implemented`
  Evidence: the plan requires one play-clue family with immediate and delayed branches plus obligation/support links in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:375](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L375); `PlayClueInterpretation` returns both direct and delayed masks together in [src/obl/obl_train/conventions/h_group/rules/play_clues.py:13](../src/obl/obl_train/conventions/h_group/rules/play_clues.py#L13), but storage splits them into separate `FamilyKind.PLAY` and `FamilyKind.DELAYED_PLAY` rows in [src/obl/obl_train/conventions/h_group/types.py:104](../src/obl/obl_train/conventions/h_group/types.py#L104) and [src/obl/obl_train/conventions/h_group/semantic_memory.py:635](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L635).
  Reasoning: interpretation is unified at helper level, but the persisted model is the exact "disconnected side system" the plan said to avoid.

- `Delayed-play waiting/support semantics are represented in semantic state` — `Missing`
  Evidence: the plan requires waiting obligations and prerequisite support references for delayed branches in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:387](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L387); `ObligationKind.WAIT_BEFORE_PLAY` and `ObligationKind.DELAYED_BRANCH` exist only as enums in [src/obl/obl_train/conventions/h_group/types.py:165](../src/obl/obl_train/conventions/h_group/types.py#L165); the only `append_obligation_row` definition is in [src/obl/obl_train/conventions/h_group/obligations.py:64](../src/obl/obl_train/conventions/h_group/obligations.py#L64) and there are no call sites in the `h_group` code search; `delayed_support_card_ids` are computed in [src/obl/obl_train/conventions/h_group/rules/play_clues.py:188](../src/obl/obl_train/conventions/h_group/rules/play_clues.py#L188) but never used outside that file.
  Reasoning: the code can identify support cards for delayed branches, but it does not store a waiting obligation or per-branch support structure.

- `5-save family creation` — `Implemented`
  Evidence: docs require chop-focused rank-5 saves in [docs/h-group/5-save.md:3](../docs/h-group/5-save.md#L3); `compute_five_save_mask()` enforces chop + rank-5 in [src/obl/obl_train/conventions/h_group/rules/save_clues.py:40](../src/obl/obl_train/conventions/h_group/rules/save_clues.py#L40); tests cover pure 5-save interpretation and reducer-created five-save notes in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:389](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L389) and [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:316](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L316).
  Reasoning: this slice is implemented and wired through clue transitions.

- `2-save family creation, including visible-duplicate rule and save/play ambiguity` — `Implemented`
  Evidence: docs require rank-2 chop saves, ambiguity with play, and the visible-duplicate exception in [docs/h-group/2-save.md:3](../docs/h-group/2-save.md#L3); `compute_two_save_mask()` plus `_visible_duplicate_two_filter()` implement those constraints in [src/obl/obl_train/conventions/h_group/rules/save_clues.py:58](../src/obl/obl_train/conventions/h_group/rules/save_clues.py#L58) and [src/obl/obl_train/conventions/h_group/rules/save_clues.py:100](../src/obl/obl_train/conventions/h_group/rules/save_clues.py#L100); tests cover both ambiguity and double-chop exception in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:426](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L426) and [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:490](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L490).
  Reasoning: the implementation matches the milestone baseline here.

- `Critical-save family creation, including save/play ambiguity` — `Implemented`
  Evidence: docs require critical-save ambiguity on chop in [docs/h-group/critical-save.md:7](../docs/h-group/critical-save.md#L7); `compute_critical_save_mask()` derives chop-focused non-5 critical saves from public discard counts in [src/obl/obl_train/conventions/h_group/rules/save_clues.py:145](../src/obl/obl_train/conventions/h_group/rules/save_clues.py#L145); tests cover mixed play/delay/critical-save interpretation in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:549](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L549).
  Reasoning: the basic family creation is present.

- `Baseline note projection for Play / Delayed Play / 5 Save / 2 Save / Critical Save and combined ambiguous cases` — `Partially implemented`
  Evidence: note projection maps those five family kinds into projected note kinds in [src/obl/obl_train/conventions/h_group/notes.py:91](../src/obl/obl_train/conventions/h_group/notes.py#L91) and renders all non-empty categories in [src/obl/obl_train/conventions/h_group/notes.py:242](../src/obl/obl_train/conventions/h_group/notes.py#L242); tests confirm multiple masks can coexist in projection in [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:387](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L387) and [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:482](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L482).
  Reasoning: the category projection exists, but exact doc-language fidelity is not demonstrated. The renderer uses `Label: [ids]` with `R/Y/G/B/P` identity labels in [src/obl/obl_train/conventions/h_group/notes.py:245](../src/obl/obl_train/conventions/h_group/notes.py#L245), while the docs use `Play: {r1, y1, ...}` style note language such as [docs/h-group/critical-save.md:19](../docs/h-group/critical-save.md#L19). Tests only check label presence, not exact note strings.

- `Full clue transition updates HSM and note projection across multiple observers` — `Implemented but not adequately tested`
  Evidence: `update_hgroup_state()` is the internal canonical HSM reducer and invokes clue semantics plus note recomputation in [src/obl/obl_train/conventions/h_group/semantic_memory.py:816](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L816); tests verify support/family rows for each observer in [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:136](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L136) and [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:149](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L149).
  Reasoning: there is real reducer coverage, but many delayed-play and ambiguity cases are still assembled by manually seeding family rows rather than by replaying a multi-turn clue history through the reducer.

- `Scenario fixtures cover the milestone docs in substance` — `Implemented but not adequately tested`
  Evidence: the plan requires doc-derived scenarios from six docs in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1338](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1338); `fixtures/doc_cases.py` provides only two scenario builders, `make_first_hint_scenario()` and `make_rank5_chop_clue_scenario()`, in [tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py:102](../tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py#L102) and [tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py:149](../tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py#L149).
  Reasoning: several tests are clearly doc-inspired, but the dedicated doc-case fixture layer is much thinner than the plan called for.

- `Integration tests exist at the milestone level rather than only fixture/regression level` — `Implemented but not adequately tested`
  Evidence: the file named `test_integration_cases.py` is only a fixture-regression suite in [tests/obl/obl_train/conventions/h_group/test_integration_cases.py:1](../tests/obl/obl_train/conventions/h_group/test_integration_cases.py#L1); the reducer-level integration file explicitly says clue transitions are covered elsewhere in [tests/obl/obl_train/conventions/h_group/test_update_hgroup_state.py:1](../tests/obl/obl_train/conventions/h_group/test_update_hgroup_state.py#L1).
  Reasoning: integration coverage exists, but it is distributed and shallow for the specific Milestone 3 semantic risks.

- `Canonical H-group behavior is independent from legacy flat play/save/chop heuristics` — `Missing`
  Evidence: the milestone success criteria explicitly forbid dependence on old flat heuristics in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1363](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1363); the repository's `get_verifier()` still wires `VERIFIER_TYPE` containing `"h-group"` to `ChopConventionVerifier`, `PlayConventionVerifier`, and the flat save verifiers from `conventions/chop.py`, `conventions/play.py`, and `conventions/save.py` in [src/obl/obl_train/conventions/utils.py:17](../src/obl/obl_train/conventions/utils.py#L17); the old `PlayConventionVerifier` still computes focus directly from flat hint-state heuristics in [src/obl/obl_train/conventions/play.py:39](../src/obl/obl_train/conventions/play.py#L39).
  Reasoning: the new semantic-memory path exists, but the repository's normal H-group verifier entry point still depends on the legacy flat modules.

## Test Audit

### Existing milestone-relevant tests

- `tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py` covers actual chop, no-chop, and the four focus rules. Evidence: [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:55](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L55).
- `tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py` covers direct play, delayed play, 5-save, 2-save ambiguity, visible duplicate 2 rule, critical-save ambiguity, and non-chop no-save behavior. Evidence: [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:143](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L143).
- `tests/obl/obl_train/conventions/h_group/test_notes_projection.py` covers support/family row creation, note masks, ambiguous projection, some cross-observer assertions, and note-string labels. Evidence: [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:136](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L136).
- `tests/obl/obl_train/conventions/h_group/test_update_hgroup_state.py` covers reducer wiring generally, but not the missing delayed-play branch/obligation design. Evidence: [tests/obl/obl_train/conventions/h_group/test_update_hgroup_state.py:1](../tests/obl/obl_train/conventions/h_group/test_update_hgroup_state.py#L1).

### Missing or weak tests

- There is no test for trash-before-chop despite the plan requiring it. Evidence: requirement in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1333](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1333); chop tests stop at actual chop vs non-chop discard in [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:123](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L123).
- There is no test proving delayed-play waiting obligations, because no such obligation is created. Evidence: obligation enums only in [src/obl/obl_train/conventions/h_group/types.py:165](../src/obl/obl_train/conventions/h_group/types.py#L165); no `append_obligation_row()` call sites in the `h_group` code search.
- Several delayed-play and ambiguity tests manually seed prerequisite families with `_append_family()` instead of constructing the prior clue history through the reducer. Evidence: [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:248](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L248), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:348](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L348), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:443](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L443), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:573](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L573).
- `fixtures/doc_cases.py` does not provide doc-case builders for 2-save, critical-save, or clue-interpretation scenarios, even though the plan asked for them. Evidence: [tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py:102](../tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py#L102), [tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py:149](../tests/obl/obl_train/conventions/h_group/fixtures/doc_cases.py#L149).
- Note-string tests check label presence rather than doc-faithful full strings. Evidence: [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:335](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L335), [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:370](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L370), [tests/obl/obl_train/conventions/h_group/test_notes_projection.py:387](../tests/obl/obl_train/conventions/h_group/test_notes_projection.py#L387).
- The file named `test_integration_cases.py` is not a semantic integration suite; it is fixture regression. Evidence: [tests/obl/obl_train/conventions/h_group/test_integration_cases.py:1](../tests/obl/obl_train/conventions/h_group/test_integration_cases.py#L1).

### Commands run

- `uv run pytest tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/test_notes_projection.py -q`
- `uv run python -c "import jax; print('JAX:', jax.__version__)"`
- `uv run pytest tests/obl/obl_train/conventions/h_group/ -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py --collect-only -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py --collect-only -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/test_notes_projection.py --collect-only -q`
- `uv run pytest tests/obl/obl_train/conventions/h_group/ --collect-only -q`

### Actual results

- Milestone-targeted results: all three targeted files passed.
  - `test_focus_and_chop.py`: 9 collected / 9 passed.
  - `test_play_save_interpretation.py`: 10 collected / 10 passed.
  - `test_notes_projection.py`: 20 collected / 20 passed.
- Broader `h_group` results: the full `tests/obl/obl_train/conventions/h_group/` directory passed cleanly.
  - 431 collected / 431 passed.
- JAX verification for the broader run succeeded: `JAX: 0.4.33`.

## Findings

- `Blocker` — Delayed play is still modeled as a separate family kind, not as branches inside one play-clue family.
  Why it matters: this is an explicit Milestone 3 design requirement, and later prompt / finesse / contradiction work depends on branch-oriented play-clue storage rather than disjoint family kinds.
  Evidence: requirement in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:375](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L375); separate enum kinds in [src/obl/obl_train/conventions/h_group/types.py:104](../src/obl/obl_train/conventions/h_group/types.py#L104); separate row appends in [src/obl/obl_train/conventions/h_group/semantic_memory.py:635](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L635).

- `Blocker` — Delayed-play waiting semantics are not represented as obligations or branch-linked support state.
  Why it matters: the docs require the recipient to wait when direct and delayed meanings coexist, and the plan requires that waiting requirement to be explicit semantic state rather than an implicit convention comment.
  Evidence: requirement in [agent-docs/plans/h-group-convention-injector-implementation-plan.md:389](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L389) and [docs/h-group/delayed-play-clues.md:13](../docs/h-group/delayed-play-clues.md#L13); only generic clue support is allocated in [src/obl/obl_train/conventions/h_group/semantic_memory.py:623](../src/obl/obl_train/conventions/h_group/semantic_memory.py#L623); no obligation append call sites beyond the helper definition search.

- `Blocker` — Canonical repository H-group behavior still routes through legacy flat verifiers.
  Why it matters: the plan's success criteria say Milestone 3 should no longer depend on old flat `play.py` / `save.py` heuristics. As long as `get_verifier()` keeps selecting those modules for `"h-group"`, the new semantic engine is not the repository's canonical H-group behavior.
  Evidence: [agent-docs/plans/h-group-convention-injector-implementation-plan.md:1363](../agent-docs/plans/h-group-convention-injector-implementation-plan.md#L1363); [src/obl/obl_train/conventions/utils.py:17](../src/obl/obl_train/conventions/utils.py#L17); [src/obl/obl_train/conventions/play.py:39](../src/obl/obl_train/conventions/play.py#L39); [src/obl/obl_train/conventions/save.py:37](../src/obl/obl_train/conventions/save.py#L37), [src/obl/obl_train/conventions/save.py:151](../src/obl/obl_train/conventions/save.py#L151), [src/obl/obl_train/conventions/save.py:291](../src/obl/obl_train/conventions/save.py#L291).

- `Should fix before next milestone` — Trash-before-chop semantics are absent from both implementation and tests.
  Why it matters: chop is one of the baseline semantic inputs for save interpretation and future discard-pressure reasoning; leaving part of the chop contract unmodeled invites later milestone drift.
  Evidence: docs in [docs/h-group/chop.md:9](../docs/h-group/chop.md#L9); code limited to actual-chop lookup in [src/obl/obl_train/conventions/h_group/rules/chop.py:35](../src/obl/obl_train/conventions/h_group/rules/chop.py#L35); tests stop at actual-chop cases in [tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py:55](../tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py#L55).

- `Should fix before next milestone` — Milestone tests do not prove the hardest reducer-level delayed-play cases through real clue history.
  Why it matters: later milestones will depend on branch persistence across multiple turns. Manual family seeding shows local helper behavior, but it does not prove that the reducer builds the same semantic state from actual earlier clues.
  Evidence: manual seeding in [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:248](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L248), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:348](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L348), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:443](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L443), [tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py:573](../tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py#L573).

- `Non-blocking follow-up` — The note renderer is semantically useful but not yet doc-language faithful.
  Why it matters: this is mostly a diagnostic/UI concern, but the plan did call for baseline note language to match the docs. The current renderer uses bracketed uppercase labels rather than the docs' brace-formatted card notes.
  Evidence: renderer in [src/obl/obl_train/conventions/h_group/notes.py:242](../src/obl/obl_train/conventions/h_group/notes.py#L242); doc note examples in [docs/h-group/critical-save.md:19](../docs/h-group/critical-save.md#L19).

## What Counts As Done vs Not Done

- Successfully implemented Milestone 3 in substance: `No`.
  The repo has a substantial subset implemented, but the unified play-clue family model, delayed waiting obligations, trash-before-chop, and canonical legacy-independence criteria are not all satisfied.

- Successfully tested Milestone 3: `Partially`.
  There is strong local coverage and the full `h_group` test directory passes, but the required trash-before-chop and branch-oriented delayed-play integration cases are not proved.

- Done everything the docs and plan say to do for Milestone 3: `No`.
  The remaining blockers are directly called out by the plan and docs.

## Verification Appendix

- Environment:
  - Repo root: `/Users/ravi/Documents/research/llm-hanabi`
  - Python/test runner: `uv run`
  - JAX: `0.4.33`

- Exact commands run:
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_notes_projection.py -q`
  - `uv run python -c "import jax; print('JAX:', jax.__version__)"`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/ -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_focus_and_chop.py --collect-only -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_play_save_interpretation.py --collect-only -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/test_notes_projection.py --collect-only -q`
  - `uv run pytest tests/obl/obl_train/conventions/h_group/ --collect-only -q`

- Test totals:
  - Milestone-targeted: 39 passed / 0 failed / 0 skipped.
  - Broader `h_group` suite: 431 passed / 0 failed / 0 skipped.

- Failure output:
  - None. All executed pytest commands exited with code 0.

- Targeted vs broader results:
  - No divergence. The milestone-targeted files passed, and the broader `h_group` directory also passed.

- Limitations / assumptions:
  - The repo skill `milestone-audit` referenced by `AGENTS.md` was not available in this session, so this audit used a manual workflow.
  - The judgment that the new semantic-memory path is not yet the repository's canonical H-group behavior is based on direct inspection of `src/obl/obl_train/conventions/utils.py` plus a repository search showing no external `src/obl` consumers of `initialize_hgroup_state` / `update_hgroup_state` outside the `h_group` package itself.
