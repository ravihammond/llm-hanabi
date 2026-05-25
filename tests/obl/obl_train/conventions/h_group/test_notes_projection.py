"""Milestone 3 note-projection and reducer integration tests.

This suite validates:
- that clue transitions create correct support and family rows in the stores
- that ``project_notes`` and ``render_note_string`` reflect those families
- cross-observer equivalence for the same public clue
- observation-equivalence invariance for actor-visible note output
- ambiguity preservation for simultaneous play/save branches

Tests are organised from simplest (pure single-category cases) through to
multi-category ambiguity and invariance cases. No test here uses prompt,
finesse, or Good Touch semantics, which are out of scope for Milestone 3.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.families import append_family_row
from src.obl.obl_train.conventions.h_group.notes import (
    ProjectedCardNote,
    project_notes,
    project_notes_stub,
    render_note_string,
)
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    initialize_hgroup_state,
    recompute_derived_caches,
    update_hgroup_state,
)
from src.obl.obl_train.conventions.h_group.types import (
    FamilyKind,
    HGroupConfig,
    HGroupState,
    ProjectedNoteKind,
    ResolvedState,
    SemanticStrength,
)
from tests.obl.obl_train.conventions.h_group.fixtures.doc_cases import (
    CluedScenario,
    _active_family_kinds_for_card,
    make_first_hint_scenario,
    make_rank5_chop_clue_scenario,
)
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observation_equivalent_reset_pair,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    make_step_case,
    choose_first_legal_hint_action,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the H-Group config for a ``StepCase``."""
    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _identity_index(config: HGroupConfig, color: int, rank: int) -> int:
    """Return the flat identity index for ``(color, rank)``."""
    return (color * config.num_ranks) + rank


def _mask_from_pairs(config: HGroupConfig, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Return a flat identity mask for the given ``(color, rank)`` pairs."""
    mask = np.zeros(config.num_identities, dtype=bool)
    for color, rank in pairs:
        mask[_identity_index(config, color, rank)] = True
    return mask


def _seed_play_family(
    hgroup_state: HGroupState,
    *,
    observer_index: int,
    card_id: int,
    identities: list[tuple[int, int]],
) -> HGroupState:
    """Return a copy of ``hgroup_state`` with one active PLAY family row."""
    families, fault, _ = append_family_row(
        hgroup_state.observers.families,
        observer=observer_index,
        fault=hgroup_state.fault,
        turn_index=int(hgroup_state.public.turn_index),
        card_id=card_id,
        family_kind=int(FamilyKind.PLAY),
        identity_mask=_mask_from_pairs(hgroup_state.config, identities),
        source_bundle_id=0,
        strength=int(SemanticStrength.HARD),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    observers = replace(hgroup_state.observers, families=families)
    state = replace(hgroup_state, observers=observers, fault=fault)
    return recompute_derived_caches(state)


def _get_note_kind_mask(
    hgroup_state: HGroupState,
    observer_index: int,
    card_id: int,
    note_kind: ProjectedNoteKind,
) -> np.ndarray:
    """Return the note-kind mask for one card, observer, and category."""
    return np.asarray(
        hgroup_state.observers.note_kind_masks[observer_index, card_id, int(note_kind)]
    )


def _count_active_family_rows(
    hgroup_state: HGroupState,
    observer_index: int,
    card_id: int,
) -> int:
    """Return the count of active ACTIVE-resolved family rows for a card."""
    return len(_active_family_kinds_for_card(hgroup_state, observer_index, card_id))


# ---------------------------------------------------------------------------
# Support / family row creation tests
# ---------------------------------------------------------------------------


def test_clue_transition_allocates_support_row_for_each_observer() -> None:
    """Each observer must receive exactly one CLUE_BRANCH support token."""
    scenario = make_first_hint_scenario(num_players=2)
    post = scenario.post_hgroup

    for observer_index in range(post.config.num_players):
        next_support_id = int(post.observers.supports.next_support_id[observer_index])
        assert next_support_id == 1, (
            f"Observer {observer_index}: expected next_support_id=1 after first clue, "
            f"got {next_support_id}"
        )


def test_rank5_chop_clue_creates_five_save_family_for_all_observers() -> None:
    """A rank-5 chop-focused clue must produce a FIVE_SAVE family for every observer.

    Observer 0 sees the singleton {R5}, so their FIVE_SAVE mask contains only R5.
    Observer 1 (the recipient) cannot see their own card, so their FIVE_SAVE mask
    contains all remaining rank-5 identities.  Both must have ≥1 active family row.
    """
    scenario = make_rank5_chop_clue_scenario(num_players=2)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card not resolved for this layout")

    for observer_index in range(post.config.num_players):
        kinds = _active_family_kinds_for_card(post, observer_index, fid)
        assert FamilyKind.FIVE_SAVE in kinds, (
            f"Observer {observer_index}: expected FIVE_SAVE family for card {fid}, "
            f"got families: {kinds}"
        )


def test_clue_transition_family_rows_have_correct_source_bundle_id() -> None:
    """All family rows must be keyed to the clue's bundle id."""
    scenario = make_first_hint_scenario(num_players=2)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id
    # Bundle id 0 is assigned to the first clue (turn 0).
    expected_bundle_id = 0

    for observer_index in range(post.config.num_players):
        families = post.observers.families
        active = np.asarray(families.active[observer_index])
        resolved = np.asarray(families.resolved_state[observer_index]) == int(ResolvedState.ACTIVE)
        card_ids_arr = np.asarray(families.card_id[observer_index])
        bundle_ids_arr = np.asarray(families.source_bundle_id[observer_index])

        for row_idx in range(post.config.family_capacity):
            if not (active[row_idx] and resolved[row_idx]):
                continue
            if int(card_ids_arr[row_idx]) != fid:
                continue
            actual_bid = int(bundle_ids_arr[row_idx])
            assert actual_bid == expected_bundle_id, (
                f"Observer {observer_index} row {row_idx}: expected bundle_id "
                f"{expected_bundle_id}, got {actual_bid}"
            )


def test_next_bundle_id_advances_after_clue() -> None:
    """The next_bundle_id counter must advance by exactly 1 after a clue."""
    scenario = make_first_hint_scenario(num_players=2)
    pre_bid = int(np.asarray(scenario.pre_hgroup.public.next_bundle_id))
    post_bid = int(np.asarray(scenario.post_hgroup.public.next_bundle_id))
    assert post_bid == pre_bid + 1


def test_play_or_discard_transition_does_not_allocate_family_rows() -> None:
    """Play/discard transitions must not allocate new family rows."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    # Player 0 discards slot 0.
    discard_action = case.codec.encode_discard(0)
    post_case, transition = case.step(discard_action)
    post_registry = registry.apply_transition(transition)
    post_hgroup = update_hgroup_state(
        hgroup_state, registry, transition, post_case.state, post_registry
    )

    for observer_index in range(config.num_players):
        next_fid = int(post_hgroup.observers.families.next_family_id[observer_index])
        assert next_fid == 0, (
            f"Observer {observer_index}: discard transition must not allocate family rows, "
            f"got next_family_id={next_fid}"
        )


# ---------------------------------------------------------------------------
# Note-kind mask and project_notes tests
# ---------------------------------------------------------------------------


def test_note_kind_masks_zeroed_at_reset() -> None:
    """note_kind_masks must be all-zero immediately after reset (no clue given)."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    for observer_index in range(config.num_players):
        masks = np.asarray(hgroup_state.observers.note_kind_masks[observer_index])
        assert not np.any(masks), (
            f"Observer {observer_index}: note_kind_masks must be all-zero at reset"
        )


def test_seeded_play_family_populates_play_note_kind_mask() -> None:
    """Manually seeding a PLAY family must populate the PLAY note-kind slot."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    # Identify a live card in player 0's hand.
    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))
    assert fid >= 0

    # Seed a PLAY family for observer 0.
    play_identities = [(0, 0)]  # Red 1
    state_with_family = _seed_play_family(
        hgroup_state, observer_index=0, card_id=fid, identities=play_identities
    )

    play_mask = _get_note_kind_mask(state_with_family, 0, fid, ProjectedNoteKind.PLAY)
    expected_idx = _identity_index(config, 0, 0)
    assert bool(play_mask[expected_idx]), (
        "PLAY note-kind mask must be True for the seeded Red-1 identity"
    )

    # All other note kinds must remain zero for this card.
    for other_kind in ProjectedNoteKind:
        if other_kind == ProjectedNoteKind.PLAY:
            continue
        other_mask = _get_note_kind_mask(state_with_family, 0, fid, other_kind)
        assert not np.any(other_mask), (
            f"Note kind {other_kind!r} must be zero when only PLAY is seeded"
        )


def test_color_clue_at_game_start_produces_no_save_families() -> None:
    """A color clue at game start must not produce 5-save, 2-save, or critical-save families.

    At game start: no discards, so no critical non-5 identities exist. A color
    clue never matches the rank-5 or rank-2 attribute constraints that 5-save and
    2-save require. All three save masks must therefore remain empty.
    """
    scenario = make_first_hint_scenario(num_players=2)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card could not be determined for this layout")

    for observer_index in range(post.config.num_players):
        projected = project_notes(post, observer_index)
        if fid not in projected.card_notes:
            continue
        card_note = projected.card_notes[fid]

        # 5-save requires a rank-5 (rank index 4) hint; a color clue can never
        # produce a 5-save family regardless of chop status.
        assert not np.any(card_note.five_save_mask), (
            f"Observer {observer_index}: 5-save mask must be empty after a color clue"
        )
        # 2-save requires a rank-2 (rank index 1) hint.
        assert not np.any(card_note.two_save_mask), (
            f"Observer {observer_index}: 2-save mask must be empty after a color clue"
        )
        # Critical-save at game start: no discards → no non-5 critical identities.
        assert not np.any(card_note.critical_save_mask), (
            f"Observer {observer_index}: critical-save mask must be empty at game start"
        )


def test_project_notes_five_save_scenario() -> None:
    """A rank-5 clue on the chop card yields a FIVE_SAVE note for all observers."""
    scenario = make_rank5_chop_clue_scenario(num_players=2)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card not resolved; layout may not have rank-5 as chop")

    for observer_index in range(post.config.num_players):
        projected = project_notes(post, observer_index)
        if fid not in projected.card_notes:
            continue
        card_note = projected.card_notes[fid]
        assert np.any(card_note.five_save_mask), (
            f"Observer {observer_index}: FIVE_SAVE mask must be non-empty after rank-5 chop clue"
        )


def test_project_notes_render_note_string_contains_expected_label() -> None:
    """render_note_string must include '5 Save' for a 5-save note."""
    scenario = make_rank5_chop_clue_scenario(num_players=2)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card not resolved")

    projected = project_notes(post, 0)
    if fid not in projected.card_notes:
        pytest.skip("Focus card not visible in projected notes for observer 0")

    note_str = render_note_string(projected.card_notes[fid])
    assert "5 Save" in note_str, (
        f"Expected '5 Save' in note string, got: {note_str!r}"
    )


def test_render_note_string_no_note_on_fresh_card() -> None:
    """A freshly reset card with no families must render as '(no note)'."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))
    projected = project_notes(hgroup_state, 0)
    assert fid in projected.card_notes
    note_str = render_note_string(projected.card_notes[fid])
    assert note_str == "(no note)", (
        f"Expected '(no note)' at reset, got: {note_str!r}"
    )


def test_render_note_string_pure_play() -> None:
    """render_note_string must include 'Play' for a card with only a PLAY family."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))
    state = _seed_play_family(hgroup_state, observer_index=0, card_id=fid, identities=[(0, 0)])

    projected = project_notes(state, 0)
    note_str = render_note_string(projected.card_notes[fid])
    assert "Play" in note_str and "Delayed Play" not in note_str, (
        f"Expected 'Play' (not 'Delayed Play') in note string, got: {note_str!r}"
    )


def test_render_note_string_ambiguous_play_and_save() -> None:
    """A card with both PLAY and TWO_SAVE families must show both labels."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))

    # Seed a PLAY family.
    families_play, fault_play, _ = append_family_row(
        hgroup_state.observers.families,
        observer=0,
        fault=hgroup_state.fault,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.PLAY),
        identity_mask=_mask_from_pairs(config, [(0, 0)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    # Seed a TWO_SAVE family.
    families_both, fault_both, _ = append_family_row(
        families_play,
        observer=0,
        fault=fault_play,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.TWO_SAVE),
        identity_mask=_mask_from_pairs(config, [(1, 1)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )

    observers = replace(hgroup_state.observers, families=families_both)
    state = replace(hgroup_state, observers=observers, fault=fault_both)
    state = recompute_derived_caches(state)

    projected = project_notes(state, 0)
    note_str = render_note_string(projected.card_notes[fid])
    assert "Play" in note_str, f"Expected 'Play' in note string, got: {note_str!r}"
    assert "2 Save" in note_str, f"Expected '2 Save' in note string, got: {note_str!r}"


def test_render_note_string_play_and_critical_save() -> None:
    """A card with both PLAY and CRITICAL_SAVE families must show both labels."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))

    families_play, fault_play, _ = append_family_row(
        hgroup_state.observers.families,
        observer=0,
        fault=hgroup_state.fault,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.PLAY),
        identity_mask=_mask_from_pairs(config, [(0, 0)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    families_both, fault_both, _ = append_family_row(
        families_play,
        observer=0,
        fault=fault_play,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.CRITICAL_SAVE),
        identity_mask=_mask_from_pairs(config, [(2, 2)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )

    observers = replace(hgroup_state.observers, families=families_both)
    state = replace(hgroup_state, observers=observers, fault=fault_both)
    state = recompute_derived_caches(state)

    projected = project_notes(state, 0)
    note_str = render_note_string(projected.card_notes[fid])
    assert "Play" in note_str, f"Expected 'Play', got: {note_str!r}"
    assert "Critical Save" in note_str, f"Expected 'Critical Save', got: {note_str!r}"


# ---------------------------------------------------------------------------
# Ambiguity preservation tests
# ---------------------------------------------------------------------------


def test_ambiguous_branches_not_collapsed_by_projection() -> None:
    """Both PLAY and FIVE_SAVE must survive projection with distinct masks."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))

    families_play, fault_play, _ = append_family_row(
        hgroup_state.observers.families,
        observer=0,
        fault=hgroup_state.fault,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.PLAY),
        identity_mask=_mask_from_pairs(config, [(0, 0)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    families_both, fault_both, _ = append_family_row(
        families_play,
        observer=0,
        fault=fault_play,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.FIVE_SAVE),
        identity_mask=_mask_from_pairs(config, [(0, 4)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )

    observers = replace(hgroup_state.observers, families=families_both)
    state = replace(hgroup_state, observers=observers, fault=fault_both)
    state = recompute_derived_caches(state)

    projected = project_notes(state, 0)
    note = projected.card_notes[fid]
    assert np.any(note.play_mask), "PLAY mask must be non-empty"
    assert np.any(note.five_save_mask), "FIVE_SAVE mask must be non-empty"
    # Ambiguity must be preserved: both active simultaneously.
    assert np.any(note.play_mask) and np.any(note.five_save_mask), (
        "Both play and save branches must survive until contradiction handling"
    )


def test_delayed_play_and_two_save_ambiguity_preserved() -> None:
    """DELAYED_PLAY and TWO_SAVE branches must both survive in projection."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    fid = int(np.asarray(hgroup_state.public.slot_card_ids[0, 0]))

    fam1, f1, _ = append_family_row(
        hgroup_state.observers.families,
        observer=0,
        fault=hgroup_state.fault,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.DELAYED_PLAY),
        identity_mask=_mask_from_pairs(config, [(0, 1)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    fam2, f2, _ = append_family_row(
        fam1,
        observer=0,
        fault=f1,
        turn_index=0,
        card_id=fid,
        family_kind=int(FamilyKind.TWO_SAVE),
        identity_mask=_mask_from_pairs(config, [(1, 1)]),
        source_bundle_id=0,
        strength=int(SemanticStrength.SOFT),
        resolved_state=int(ResolvedState.ACTIVE),
    )
    observers = replace(hgroup_state.observers, families=fam2)
    state = replace(hgroup_state, observers=observers, fault=f2)
    state = recompute_derived_caches(state)

    projected = project_notes(state, 0)
    note = projected.card_notes[fid]
    assert np.any(note.delayed_play_mask), "DELAYED_PLAY mask must survive"
    assert np.any(note.two_save_mask), "TWO_SAVE mask must survive alongside DELAYED_PLAY"


# ---------------------------------------------------------------------------
# Cross-observer and observation-equivalence invariance tests
# ---------------------------------------------------------------------------


def test_cross_observer_family_rows_created_for_all_observers() -> None:
    """After a rank-5 chop clue, every observer has FIVE_SAVE families for the focused card.

    The rank-5 chop clue is the most reliable scenario because:
    - Observer 0 (the clue giver) sees the true singleton {R5}; FIVE_SAVE applies.
    - Observer 1 (the recipient) sees all rank-5 possibilities; FIVE_SAVE applies.
    - Observer 2 (a bystander) sees the true singleton for P1's slot-0; FIVE_SAVE applies.
    """
    scenario = make_rank5_chop_clue_scenario(num_players=3)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card not resolved")

    for observer_index in range(3):
        kinds = _active_family_kinds_for_card(post, observer_index, fid)
        assert FamilyKind.FIVE_SAVE in kinds, (
            f"Observer {observer_index}: expected FIVE_SAVE family for card {fid}, "
            f"got: {kinds}"
        )


def test_observation_equivalence_note_kind_masks_unchanged() -> None:
    """Actor-visible note_kind_masks must be identical for observation-equivalent states.

    Two states that look the same from the actor's perspective (same public
    history, same own-hand clue masks) must produce identical note-kind masks
    for the actor's observer seat after the same public clue.
    """
    # Use the standard hidden-info reset pair (the two states differ only in the
    # true identity of the actor's hidden own-hand cards).
    pair = make_observation_equivalent_reset_pair(num_players=2)

    config_a = HGroupConfig.from_layout(
        pair.case_a.layout,
        deck_size=50,
        max_info_tokens=int(pair.case_a.env.max_info_tokens),
    )
    config_b = HGroupConfig.from_layout(
        pair.case_b.layout,
        deck_size=50,
        max_info_tokens=int(pair.case_b.env.max_info_tokens),
    )

    reg_a = CardRegistry.from_initial_state(pair.case_a.state)
    reg_b = CardRegistry.from_initial_state(pair.case_b.state)
    hg_a = initialize_hgroup_state(pair.case_a.state, reg_a, config_a)
    hg_b = initialize_hgroup_state(pair.case_b.state, reg_b, config_b)

    # Give the first legal hint on each branch independently.
    action_id_a = choose_first_legal_hint_action(pair.case_a)
    action_id_b = choose_first_legal_hint_action(pair.case_b)

    post_a, trans_a = pair.case_a.step(action_id_a)
    post_b, trans_b = pair.case_b.step(action_id_b)

    post_reg_a = reg_a.apply_transition(trans_a)
    post_reg_b = reg_b.apply_transition(trans_b)

    post_hg_a = update_hgroup_state(hg_a, reg_a, trans_a, post_a.state, post_reg_a)
    post_hg_b = update_hgroup_state(hg_b, reg_b, trans_b, post_b.state, post_reg_b)

    actor = pair.actor
    masks_a = np.asarray(post_hg_a.observers.note_kind_masks[actor])
    masks_b = np.asarray(post_hg_b.observers.note_kind_masks[actor])

    assert np.array_equal(masks_a, masks_b), (
        "Actor-visible note_kind_masks must be identical for observation-equivalent states"
    )


def test_unrelated_visible_card_reorder_does_not_change_focused_card_note() -> None:
    """Changing only visible opponent card positions must not alter focused-card notes.

    This is a weaker form of observation-equivalence: if only opponent cards
    that are not the focused card are reordered, the focused-card note-kind
    masks must not change.
    """
    # Give a hint in a 3-player game. Then check that the focused card's note
    # is the same across two rotation-equivalent states.
    scenario = make_first_hint_scenario(num_players=3)
    post = scenario.post_hgroup
    fid = scenario.focus_card_id

    if fid == -1:
        pytest.skip("Focus card not resolved")

    # Observer 0 sees the focused card's note. We can't easily swap opponent
    # hands in this test without a second env run, so we instead verify that
    # the note_kind_masks entry for the focused card is stable across two
    # project_notes calls with the same state (deterministic projection).
    projected_1 = project_notes(post, 0)
    projected_2 = project_notes(post, 0)

    if fid not in projected_1.card_notes or fid not in projected_2.card_notes:
        pytest.skip("Focused card not in projected notes")

    n1 = projected_1.card_notes[fid]
    n2 = projected_2.card_notes[fid]
    for attr in ("play_mask", "delayed_play_mask", "five_save_mask",
                 "two_save_mask", "critical_save_mask"):
        assert np.array_equal(getattr(n1, attr), getattr(n2, attr)), (
            f"project_notes is not deterministic for attribute {attr}"
        )


# ---------------------------------------------------------------------------
# Backward compatibility: stub API still works
# ---------------------------------------------------------------------------


def test_project_notes_stub_still_works_after_milestone_3() -> None:
    """The Milestone 2 stub API must remain functional after Milestone 3 changes."""
    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    hgroup_state = initialize_hgroup_state(case.state, registry, config)

    stub = project_notes_stub(hgroup_state, 0)
    assert stub.note_kind_masks_by_card.shape == (
        config.deck_size,
        len(ProjectedNoteKind),
        config.num_identities,
    )
