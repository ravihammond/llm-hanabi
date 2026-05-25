"""Contract scaffolding for Milestone 2 HSM core types.

This suite intentionally locks the Milestone 2 schema contract before the
production HSM modules exist. Fixture-only tests run immediately. Contract
tests that target future production modules use ``pytest.importorskip`` so the
current suite remains green while later implementation slices fill in the HSM
files.
"""

from __future__ import annotations

from dataclasses import fields
import importlib

import jax
import jax.numpy as jnp
import pytest

from src.obl.obl_train.conventions.h_group.config import HanabiGameLayout
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observation_equivalent_reset_pair,
    make_observer_visibility_reset_case,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import make_step_case

_EXPECTED_TYPES_FIELD_SETS = {
    "HGroupConfig": {
        "num_players",
        "hand_size",
        "num_colors",
        "num_ranks",
        "deck_size",
        "num_identities",
        "max_turns",
        "max_families_per_card",
        "max_exclusions_per_card",
        "family_capacity",
        "exclusion_capacity",
        "max_support_refs",
        "max_parent_support_refs",
        "max_chain_len",
        "max_obligations",
        "max_support_tokens",
        "max_contradictions",
        "max_touched_cards",
        "max_affected_cards",
    },
    "HGroupFaultState": {
        "has_capacity_fault",
        "overflow_store_kind",
        "overflow_observer",
        "overflow_card_id",
        "overflow_turn_index",
        "overflow_requested_count",
    },
    "HGroupState": {"config", "public", "observers", "fault"},
    "HGroupPublicState": {
        "turn_index",
        "current_player",
        "early_game_active",
        "info_tokens",
        "life_tokens",
        "fireworks",
        "discard_counts",
        "slot_card_ids",
        "card_owner",
        "card_slot",
        "card_zone",
        "card_destination_index",
        "card_has_positive_clue",
        "card_color_possible_mask",
        "card_rank_possible_mask",
        "first_touch_bundle_id",
        "last_touch_bundle_id",
        "touch_count",
        "touched_this_turn_mask",
        "newly_touched_this_turn_mask",
        "chop_when_first_touched",
        "revealed_identity_mask",
        "next_bundle_id",
        "action_trace_valid",
        "action_trace_bundle_id",
        "action_trace_actor",
        "action_trace_action_kind",
        "action_trace_target",
        "action_trace_focus_card_id",
        "action_trace_touched_card_ids",
    },
    "HGroupObserverBatchState": {
        "observer_index",
        "visible_to_observer",
        "visible_identity_mask",
        "base_possible",
        "active_possible_cache",
        "active_inferred_cache",
        "note_kind_masks",
        "note_status",
        "families",
        "exclusions",
        "obligations",
        "supports",
        "contradictions",
    },
}

_EXPECTED_STORE_FIELD_SETS = {
    "SupportStore": {
        "active",
        "support_id",
        "support_kind",
        "source_bundle_id",
        "parent_support_ids",
        "state",
        "break_reason",
        "next_support_id",
    },
    "FamilyStore": {
        "active",
        "family_id",
        "card_id",
        "family_kind",
        "identity_mask",
        "source_bundle_id",
        "support_token_ids",
        "obligation_id",
        "strength",
        "display_priority",
        "resolved_state",
        "visibility_scope",
        "next_family_id",
    },
    "ExclusionStore": {
        "active",
        "exclusion_id",
        "card_id",
        "identity_mask",
        "reason_kind",
        "source_bundle_id",
        "support_token_ids",
        "strength",
        "next_exclusion_id",
    },
    "ObligationStore": {
        "active",
        "obligation_id",
        "obligation_kind",
        "source_bundle_id",
        "focus_card_id",
        "focus_family_id",
        "reacting_player",
        "chain_card_ids",
        "chain_identity_masks",
        "current_index",
        "state",
        "support_token_ids",
        "prompt_status_projection",
        "next_obligation_id",
    },
    "ContradictionStore": {
        "active",
        "contradiction_id",
        "trigger_turn",
        "contradiction_kind",
        "trigger_bundle_id",
        "affected_card_ids",
        "affected_support_ids",
        "affected_obligation_ids",
        "resolution_kind",
        "next_contradiction_id",
    },
}

_EXPECTED_ENUM_MEMBERS = {
    "SupportKind": [
        "NONE",
        "CLUE_BRANCH",
        "FOCUS_RULE",
        "GOOD_TOUCH_PURITY",
        "SAVE_OVERRIDE",
        "STACK_DEPENDENCY",
        "OBLIGATION_STEP",
        "PUBLIC_REVEAL",
        "PUBLIC_COUNT",
        "DUPLICATE_VISIBILITY",
    ],
    "SupportState": ["INACTIVE", "ACTIVE", "SATISFIED", "BROKEN"],
    "FamilyKind": [
        "NONE",
        "PLAY",
        "DELAYED_PLAY",
        "TWO_SAVE",
        "FIVE_SAVE",
        "CRITICAL_SAVE",
        "GOOD_TOUCH",
        "PROMPT_TARGET",
        "PROMPT_CONNECTOR",
        "SELF_PROMPT_TARGET",
        "FINESSE_TARGET",
        "FINESSE_CONNECTOR",
        "TRASH",
        "PUBLIC_LOCK",
    ],
    "SemanticStrength": ["NONE", "HARD", "SOFT", "PROVISIONAL", "FORCED"],
    "ResolvedState": ["INACTIVE", "ACTIVE", "SATISFIED", "INVALIDATED", "SUPERSEDED", "CONSUMED"],
    "VisibilityScope": ["PUBLIC_COMMON", "OBSERVER_LOCAL"],
    "ExclusionReasonKind": [
        "NONE",
        "GOOD_TOUCH_ELIM",
        "DUPLICATE_ELIM",
        "PUBLIC_COUNT_ELIM",
        "PROMPT_ELIM",
        "FINESSE_ELIM",
        "SAVE_OVERRIDE_ELIM",
        "PUBLIC_LOCK_ELIM",
        "CONTRADICTION_ELIM",
    ],
    "ObligationKind": ["NONE", "WAIT_BEFORE_PLAY", "PROMPT", "SELF_PROMPT", "FINESSE", "DELAYED_BRANCH"],
    "ObligationState": [
        "INACTIVE",
        "ACTIVE",
        "WAITING",
        "SATISFIED",
        "FAILED",
        "INVALIDATED",
        "AMBIGUOUS_PASSBACK",
        "SELF_PASSBACK",
    ],
    "PromptStatus": ["NONE", "CURRENT", "WAITING"],
    "ContradictionKind": [
        "NONE",
        "PUBLIC_IDENTITY_CONTRADICTION",
        "BROKEN_PROMPT",
        "BROKEN_FINESSE",
        "FORCED_SIDE_TOUCH_FAILURE",
        "DUPLICATE_INVALIDATION",
        "PUBLIC_COUNT_INVALIDATION",
        "EMPTY_INTERSECTION",
    ],
    "ResolutionKind": ["NONE", "INVALIDATE_FAMILIES", "DROP_EXCLUSIONS", "CLOSE_OBLIGATION", "DOWNGRADE_TO_BASE_DOMAIN"],
    "NoteStatus": ["EMPTY", "HIDDEN_BASE_ONLY", "VISIBLE_EXACT", "PUBLIC_REVEALED"],
    "ProjectedNoteKind": [
        "PLAY",
        "DELAYED_PLAY",
        "FIVE_SAVE",
        "TWO_SAVE",
        "CRITICAL_SAVE",
        "GOOD_TOUCH",
        "PROMPT",
        "FINESSE",
        "TRASH",
    ],
}

_EXPECTED_SENTINELS = {
    "NULL_CARD_ID": -1,
    "NULL_SLOT": -1,
    "NULL_OWNER": -1,
    "NULL_BUNDLE_ID": -1,
    "NULL_RECORD_ID": -1,
    "NULL_DESTINATION_INDEX": -1,
}

_FORBIDDEN_REPLAY_FIELD_NAMES = {
    "event_log",
    "replay_log",
    "checkpoint_index",
    "checkpoint_valid",
    "previous_inferred",
    "old_inferred",
    "previous_possible",
    "repair_epoch",
    "rewind_turn",
    "restore_snapshot",
    "note_history",
    "semantic_history",
    "recompute_from_turn",
}


def _require_types_module():
    """Import the Milestone 2 types module."""

    return importlib.import_module("src.obl.obl_train.conventions.h_group.types")


def _build_config(*, num_players: int = 5, deck_size: int = 50, max_info_tokens: int = 8):
    """Return a canonical Milestone 2 config for schema and capacity tests."""

    types_module = _require_types_module()
    hand_size = 5 if num_players < 4 else 4
    layout = HanabiGameLayout(
        num_players=num_players,
        hand_size=hand_size,
        num_colors=5,
        num_ranks=5,
    )
    return types_module.HGroupConfig.from_layout(layout, deck_size=deck_size, max_info_tokens=max_info_tokens)


def test_observation_equivalent_reset_pair_keeps_public_and_visible_state_equal_for_actor() -> None:
    """Fixture scaffold should vary only actor-hidden cards."""

    pair = make_observation_equivalent_reset_pair(num_players=2)

    assert pair.actor == 0
    assert pair.case_a.layout == pair.case_b.layout
    assert pair.case_a.state.turn == 0
    assert pair.case_b.state.turn == 0
    assert pair.case_a.state.score == pair.case_b.state.score
    assert pair.case_a.state.player_hands[1].tolist() == pair.case_b.state.player_hands[1].tolist()
    assert pair.case_a.state.player_hands[0].tolist() != pair.case_b.state.player_hands[0].tolist()


@pytest.mark.parametrize("num_players", [2, 5])
def test_observer_visibility_reset_case_exposes_same_live_card_as_visible_and_hidden_by_seat(
    num_players: int,
) -> None:
    """Fixture scaffold should provide the required reset cases for 2-player and 5-player games."""

    reset_case = make_observer_visibility_reset_case(num_players=num_players)

    owner_card = reset_case.case.state.player_hands[reset_case.owner, reset_case.slot]
    visible_card = reset_case.case.state.player_hands[reset_case.owner, reset_case.slot]

    assert reset_case.owner == reset_case.hidden_observer
    assert reset_case.observer != reset_case.owner
    assert owner_card.tolist() == visible_card.tolist()
    assert any(any(row) for row in owner_card.tolist())


def test_hidden_info_fixture_rejects_unsupported_topology_requests() -> None:
    """Fixture scaffolds should stay explicit about which matrices they currently cover."""

    with pytest.raises(ValueError, match="locked to 2P and 4P"):
        make_observation_equivalent_reset_pair(num_players=3)

    with pytest.raises(ValueError, match="locked to 2P, 3P, and 5P"):
        make_observer_visibility_reset_case(num_players=4)


def test_types_module_is_present_for_slice_2() -> None:
    """Slice 2 should provide the production HSM types module."""

    assert importlib.util.find_spec("src.obl.obl_train.conventions.h_group.types") is not None


@pytest.mark.parametrize("type_name", sorted(_EXPECTED_TYPES_FIELD_SETS))
def test_hsm_dataclass_field_sets_are_locked(type_name: str) -> None:
    """Milestone 2 schema locks should fail if the production contract drifts."""

    types_module = _require_types_module()
    type_obj = getattr(types_module, type_name)

    assert {field.name for field in fields(type_obj)} == _EXPECTED_TYPES_FIELD_SETS[type_name]


@pytest.mark.parametrize("type_name", sorted(_EXPECTED_STORE_FIELD_SETS))
def test_hsm_store_dataclass_field_sets_are_locked(type_name: str) -> None:
    """Milestone 2 record-store schemas should stay fixed once introduced."""

    types_module = _require_types_module()
    type_obj = getattr(types_module, type_name)

    assert {field.name for field in fields(type_obj)} == _EXPECTED_STORE_FIELD_SETS[type_name]


@pytest.mark.parametrize("enum_name", sorted(_EXPECTED_ENUM_MEMBERS))
def test_hsm_enum_member_names_are_locked(enum_name: str) -> None:
    """Milestone 2 enum names should stay exactly aligned with the plan contract."""

    types_module = _require_types_module()
    enum_obj = getattr(types_module, enum_name)

    assert [member.name for member in enum_obj] == _EXPECTED_ENUM_MEMBERS[enum_name]


@pytest.mark.parametrize("sentinel_name,expected_value", sorted(_EXPECTED_SENTINELS.items()))
def test_hsm_sentinel_constants_are_locked(sentinel_name: str, expected_value: int) -> None:
    """Milestone 2 sentinels should stay stable across future slices."""

    types_module = _require_types_module()

    assert getattr(types_module, sentinel_name) == expected_value


def test_hsm_types_forbid_replay_first_field_names() -> None:
    """Milestone 2 root schemas must not reintroduce replay-centered fields."""

    types_module = _require_types_module()

    all_field_names = set()
    for type_name in _EXPECTED_TYPES_FIELD_SETS:
        type_obj = getattr(types_module, type_name)
        all_field_names.update(field.name for field in fields(type_obj))
    for type_name in _EXPECTED_STORE_FIELD_SETS:
        type_obj = getattr(types_module, type_name)
        all_field_names.update(field.name for field in fields(type_obj))

    assert _FORBIDDEN_REPLAY_FIELD_NAMES.isdisjoint(all_field_names)


@pytest.mark.parametrize(
    ("num_players", "hand_size"),
    [(2, 5), (3, 5), (4, 4), (5, 4)],
)
def test_hgroup_config_from_layout_locks_capacity_formulas(num_players: int, hand_size: int) -> None:
    """Config construction should use the exact capacity formulas from the Milestone 2 contract."""

    types_module = _require_types_module()
    layout = HanabiGameLayout(
        num_players=num_players,
        hand_size=hand_size,
        num_colors=5,
        num_ranks=5,
    )

    config = types_module.HGroupConfig.from_layout(layout, deck_size=50, max_info_tokens=8)

    assert config.num_players == num_players
    assert config.hand_size == hand_size
    assert config.num_colors == 5
    assert config.num_ranks == 5
    assert config.deck_size == 50
    assert config.num_identities == 25
    assert config.max_turns == 108
    assert config.max_families_per_card == 12
    assert config.max_exclusions_per_card == 24
    assert config.family_capacity == 600
    assert config.exclusion_capacity == 1200
    assert config.max_support_refs == 4
    assert config.max_parent_support_refs == 4
    assert config.max_chain_len == hand_size
    assert config.max_obligations == 50
    assert config.max_support_tokens == 400
    assert config.max_contradictions == 100
    assert config.max_touched_cards == hand_size
    assert config.max_affected_cards == num_players * hand_size


def test_hgroup_config_is_a_jax_pytree() -> None:
    """The Milestone 2 config should remain JAX-tree compatible."""

    config = _build_config(num_players=4)
    leaves = jax.tree_util.tree_leaves(config)

    assert len(leaves) == len(fields(type(config)))
    assert all(isinstance(leaf, int) for leaf in leaves)


@pytest.mark.parametrize(
    ("module_name", "factory_name", "type_name"),
    [
        ("support", "allocate_support_store", "SupportStore"),
        ("families", "allocate_family_store", "FamilyStore"),
        ("exclusions", "allocate_exclusion_store", "ExclusionStore"),
        ("obligations", "allocate_obligation_store", "ObligationStore"),
        ("contradictions", "allocate_contradiction_store", "ContradictionStore"),
    ],
)
def test_store_allocators_create_fixed_shape_zeroed_rows(
    module_name: str,
    factory_name: str,
    type_name: str,
) -> None:
    """Each store allocator should return the exact padded schema contract."""

    types_module = _require_types_module()
    config = _build_config(num_players=4)
    module = importlib.import_module(f"src.obl.obl_train.conventions.h_group.{module_name}")
    store = getattr(module, factory_name)(config)

    assert isinstance(store, getattr(types_module, type_name))

    if type_name == "SupportStore":
        assert store.active.shape == (4, 400)
        assert store.support_id.shape == (4, 400)
        assert store.parent_support_ids.shape == (4, 400, 4)
        assert store.next_support_id.shape == (4,)
        assert jnp.count_nonzero(store.active) == 0
        assert jnp.all(store.support_id == types_module.NULL_RECORD_ID)
        assert jnp.all(store.parent_support_ids == types_module.NULL_RECORD_ID)
    elif type_name == "FamilyStore":
        assert store.active.shape == (4, 600)
        assert store.identity_mask.shape == (4, 600, 25)
        assert store.support_token_ids.shape == (4, 600, 4)
        assert store.next_family_id.shape == (4,)
        assert jnp.count_nonzero(store.active) == 0
        assert jnp.all(store.family_id == types_module.NULL_RECORD_ID)
        assert jnp.all(store.card_id == types_module.NULL_CARD_ID)
        assert jnp.all(store.support_token_ids == types_module.NULL_RECORD_ID)
    elif type_name == "ExclusionStore":
        assert store.active.shape == (4, 1200)
        assert store.identity_mask.shape == (4, 1200, 25)
        assert store.support_token_ids.shape == (4, 1200, 4)
        assert store.next_exclusion_id.shape == (4,)
        assert jnp.count_nonzero(store.active) == 0
        assert jnp.all(store.exclusion_id == types_module.NULL_RECORD_ID)
        assert jnp.all(store.card_id == types_module.NULL_CARD_ID)
        assert jnp.all(store.support_token_ids == types_module.NULL_RECORD_ID)
    elif type_name == "ObligationStore":
        assert store.active.shape == (4, 50)
        assert store.chain_card_ids.shape == (4, 50, 4)
        assert store.chain_identity_masks.shape == (4, 50, 4, 25)
        assert store.prompt_status_projection.shape == (4, 50, 4)
        assert store.next_obligation_id.shape == (4,)
        assert jnp.count_nonzero(store.active) == 0
        assert jnp.all(store.obligation_id == types_module.NULL_RECORD_ID)
        assert jnp.all(store.chain_card_ids == types_module.NULL_CARD_ID)
        assert jnp.all(store.support_token_ids == types_module.NULL_RECORD_ID)
    else:
        assert store.active.shape == (4, 100)
        assert store.affected_card_ids.shape == (4, 100, 16)
        assert store.affected_support_ids.shape == (4, 100, 4)
        assert store.affected_obligation_ids.shape == (4, 100, 4)
        assert store.next_contradiction_id.shape == (4,)
        assert jnp.count_nonzero(store.active) == 0
        assert jnp.all(store.contradiction_id == types_module.NULL_RECORD_ID)
        assert jnp.all(store.affected_card_ids == types_module.NULL_CARD_ID)
        assert jnp.all(store.affected_support_ids == types_module.NULL_RECORD_ID)
        assert jnp.all(store.affected_obligation_ids == types_module.NULL_RECORD_ID)


def test_initialize_fault_state_starts_clear_with_null_metadata() -> None:
    """Fault initialization should start in the explicit non-fault state."""

    types_module = _require_types_module()
    fault = types_module.initialize_fault_state()

    assert fault.has_capacity_fault is False
    assert fault.overflow_store_kind == ""
    assert fault.overflow_observer == types_module.NULL_OWNER
    assert fault.overflow_card_id == types_module.NULL_CARD_ID
    assert fault.overflow_turn_index == 0
    assert fault.overflow_requested_count == 0


def test_record_capacity_fault_sets_sticky_first_fault_metadata() -> None:
    """The first overflow should become the sticky fault contract."""

    types_module = _require_types_module()
    fault = types_module.initialize_fault_state()

    updated = types_module.record_capacity_fault(
        fault,
        store_kind="families",
        observer=2,
        card_id=17,
        turn_index=9,
        requested_count=601,
    )

    assert updated.has_capacity_fault is True
    assert updated.overflow_store_kind == "families"
    assert updated.overflow_observer == 2
    assert updated.overflow_card_id == 17
    assert updated.overflow_turn_index == 9
    assert updated.overflow_requested_count == 601


def test_record_capacity_fault_is_sticky_after_first_overflow() -> None:
    """Later overflow attempts should preserve the first fault exactly."""

    types_module = _require_types_module()
    first = types_module.record_capacity_fault(
        types_module.initialize_fault_state(),
        store_kind="supports",
        observer=1,
        card_id=8,
        turn_index=4,
        requested_count=401,
    )

    second = types_module.record_capacity_fault(
        first,
        store_kind="families",
        observer=3,
        card_id=11,
        turn_index=7,
        requested_count=999,
    )

    assert second == first


@pytest.mark.parametrize(
    ("module_name", "factory_name", "append_name", "overflow_kind", "record_kwargs"),
    [
        (
            "support",
            "allocate_support_store",
            "append_support_row",
            "supports",
            {
                "support_kind": 1,
                "source_bundle_id": 3,
                "parent_support_ids": (5,),
            },
        ),
        (
            "families",
            "allocate_family_store",
            "append_family_row",
            "families",
            {
                "card_id": 9,
                "family_kind": 1,
                "identity_mask": jnp.ones((25,), dtype=bool),
                "source_bundle_id": 2,
            },
        ),
        (
            "exclusions",
            "allocate_exclusion_store",
            "append_exclusion_row",
            "exclusions",
            {
                "card_id": 6,
                "identity_mask": jnp.ones((25,), dtype=bool),
                "reason_kind": 1,
                "source_bundle_id": 4,
            },
        ),
        (
            "obligations",
            "allocate_obligation_store",
            "append_obligation_row",
            "obligations",
            {
                "obligation_kind": 1,
                "source_bundle_id": 7,
                "focus_card_id": 5,
                "focus_family_id": 2,
                "reacting_player": 1,
            },
        ),
        (
            "contradictions",
            "allocate_contradiction_store",
            "append_contradiction_row",
            "contradictions",
            {
                "trigger_turn": 5,
                "contradiction_kind": 1,
                "trigger_bundle_id": 2,
            },
        ),
    ],
)
def test_store_append_helpers_record_explicit_sticky_overflow_without_partial_write(
    module_name: str,
    factory_name: str,
    append_name: str,
    overflow_kind: str,
    record_kwargs: dict[str, object],
) -> None:
    """Store append helpers should refuse overflow by recording a sticky fault."""

    types_module = _require_types_module()
    config = _build_config(num_players=2, deck_size=1)
    module = importlib.import_module(f"src.obl.obl_train.conventions.h_group.{module_name}")
    store = getattr(module, factory_name)(config)
    fault = types_module.initialize_fault_state()
    id_field_name = {
        "support": "support_id",
        "families": "family_id",
        "exclusions": "exclusion_id",
        "obligations": "obligation_id",
        "contradictions": "contradiction_id",
    }[module_name]
    capacity = int(getattr(store, id_field_name).shape[1])

    filled_store = store
    clear_fault = fault
    first_id = types_module.NULL_RECORD_ID
    for turn_index in range(capacity):
        filled_store, clear_fault, record_id = getattr(module, append_name)(
            filled_store,
            observer=1,
            fault=clear_fault,
            turn_index=turn_index,
            **record_kwargs,
        )
        if turn_index == 0:
            first_id = record_id

    overflow_store, overflow_fault, second_id = getattr(module, append_name)(
        filled_store,
        observer=1,
        fault=clear_fault,
        turn_index=capacity,
        **record_kwargs,
    )

    assert first_id == 0
    assert second_id == types_module.NULL_RECORD_ID
    assert overflow_store == filled_store
    assert overflow_fault.has_capacity_fault is True
    assert overflow_fault.overflow_store_kind == overflow_kind
    assert overflow_fault.overflow_observer == 1
    assert overflow_fault.overflow_turn_index == capacity
    assert overflow_fault.overflow_requested_count == capacity + 1


# ---------------------------------------------------------------------------
# P1: Store append success-path and validation tests (M2-AUDIT-006)
# ---------------------------------------------------------------------------


def test_append_support_row_writes_exact_payload_and_increments_id() -> None:
    """Successful support append must write all fields and increment next_support_id."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=3)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.support")
    store = module.allocate_support_store(config)
    fault = types_module.initialize_fault_state()

    updated_store, returned_fault, row_id = module.append_support_row(
        store,
        observer=1,
        fault=fault,
        turn_index=2,
        support_kind=int(__import__("src.obl.obl_train.conventions.h_group.types", fromlist=["SupportKind"]).SupportKind.CLUE_BRANCH),
        source_bundle_id=7,
        parent_support_ids=(3, 5),
    )

    assert row_id == 0
    assert returned_fault.has_capacity_fault is False
    assert bool(updated_store.active[1, 0]) is True
    assert int(updated_store.support_id[1, 0]) == 0
    assert int(updated_store.source_bundle_id[1, 0]) == 7
    assert int(updated_store.next_support_id[1]) == 1
    # Other observers must remain untouched.
    assert int(updated_store.next_support_id[0]) == 0
    assert int(updated_store.next_support_id[2]) == 0


def test_append_family_row_writes_exact_payload_and_increments_id() -> None:
    """Successful family append must write all fields and increment next_family_id."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.families")
    store = module.allocate_family_store(config)
    fault = types_module.initialize_fault_state()

    identity_mask = jnp.zeros(25, dtype=bool).at[3].set(True)
    updated_store, returned_fault, row_id = module.append_family_row(
        store,
        observer=0,
        fault=fault,
        turn_index=1,
        card_id=5,
        family_kind=int(__import__("src.obl.obl_train.conventions.h_group.types", fromlist=["FamilyKind"]).FamilyKind.PLAY),
        identity_mask=identity_mask,
        source_bundle_id=4,
        support_token_ids=(10,),
    )

    assert row_id == 0
    assert returned_fault.has_capacity_fault is False
    assert bool(updated_store.active[0, 0]) is True
    assert int(updated_store.family_id[0, 0]) == 0
    assert int(updated_store.card_id[0, 0]) == 5
    assert bool(updated_store.identity_mask[0, 0, 3]) is True
    assert int(updated_store.source_bundle_id[0, 0]) == 4
    assert int(updated_store.support_token_ids[0, 0, 0]) == 10
    assert int(updated_store.next_family_id[0]) == 1
    # Other observer unchanged.
    assert int(updated_store.next_family_id[1]) == 0


def test_append_exclusion_row_writes_exact_payload_and_increments_id() -> None:
    """Successful exclusion append must write all fields and increment next_exclusion_id."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.exclusions")
    store = module.allocate_exclusion_store(config)
    fault = types_module.initialize_fault_state()

    identity_mask = jnp.zeros(25, dtype=bool).at[7].set(True).at[8].set(True)
    updated_store, returned_fault, row_id = module.append_exclusion_row(
        store,
        observer=1,
        fault=fault,
        turn_index=3,
        card_id=11,
        identity_mask=identity_mask,
        reason_kind=int(__import__("src.obl.obl_train.conventions.h_group.types", fromlist=["ExclusionReasonKind"]).ExclusionReasonKind.GOOD_TOUCH_ELIM),
        source_bundle_id=6,
    )

    assert row_id == 0
    assert returned_fault.has_capacity_fault is False
    assert bool(updated_store.active[1, 0]) is True
    assert int(updated_store.card_id[1, 0]) == 11
    assert bool(updated_store.identity_mask[1, 0, 7]) is True
    assert bool(updated_store.identity_mask[1, 0, 8]) is True
    assert int(updated_store.next_exclusion_id[1]) == 1
    # Other observer unchanged.
    assert int(updated_store.next_exclusion_id[0]) == 0


def test_append_obligation_row_writes_exact_payload_and_increments_id() -> None:
    """Successful obligation append must write all fields and increment next_obligation_id."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.obligations")
    store = module.allocate_obligation_store(config)
    fault = types_module.initialize_fault_state()

    chain_mask = jnp.zeros(25, dtype=bool).at[2].set(True)
    updated_store, returned_fault, row_id = module.append_obligation_row(
        store,
        observer=0,
        fault=fault,
        turn_index=5,
        obligation_kind=int(__import__("src.obl.obl_train.conventions.h_group.types", fromlist=["ObligationKind"]).ObligationKind.PROMPT),
        source_bundle_id=9,
        focus_card_id=4,
        focus_family_id=1,
        reacting_player=1,
        chain_card_ids=(4,),
        chain_identity_masks=(chain_mask,),
    )

    assert row_id == 0
    assert returned_fault.has_capacity_fault is False
    assert bool(updated_store.active[0, 0]) is True
    assert int(updated_store.focus_card_id[0, 0]) == 4
    assert int(updated_store.reacting_player[0, 0]) == 1
    assert int(updated_store.chain_card_ids[0, 0, 0]) == 4
    assert bool(updated_store.chain_identity_masks[0, 0, 0, 2]) is True
    assert int(updated_store.next_obligation_id[0]) == 1
    assert int(updated_store.next_obligation_id[1]) == 0


def test_append_contradiction_row_writes_exact_payload_and_increments_id() -> None:
    """Successful contradiction append must write all fields and increment next_contradiction_id."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.contradictions")
    store = module.allocate_contradiction_store(config)
    fault = types_module.initialize_fault_state()

    updated_store, returned_fault, row_id = module.append_contradiction_row(
        store,
        observer=0,
        fault=fault,
        turn_index=6,
        trigger_turn=6,
        contradiction_kind=int(__import__("src.obl.obl_train.conventions.h_group.types", fromlist=["ContradictionKind"]).ContradictionKind.BROKEN_PROMPT),
        trigger_bundle_id=12,
        affected_card_ids=(3, 7),
    )

    assert row_id == 0
    assert returned_fault.has_capacity_fault is False
    assert bool(updated_store.active[0, 0]) is True
    assert int(updated_store.trigger_turn[0, 0]) == 6
    assert int(updated_store.trigger_bundle_id[0, 0]) == 12
    assert int(updated_store.affected_card_ids[0, 0, 0]) == 3
    assert int(updated_store.affected_card_ids[0, 0, 1]) == 7
    assert int(updated_store.next_contradiction_id[0]) == 1
    assert int(updated_store.next_contradiction_id[1]) == 0


@pytest.mark.parametrize(
    ("module_name", "factory_name", "append_name", "record_kwargs"),
    [
        ("support", "allocate_support_store", "append_support_row",
         {"support_kind": 1, "source_bundle_id": 3}),
        ("families", "allocate_family_store", "append_family_row",
         {"card_id": 9, "family_kind": 1, "identity_mask": jnp.ones(25, dtype=bool), "source_bundle_id": 2}),
        ("exclusions", "allocate_exclusion_store", "append_exclusion_row",
         {"card_id": 6, "identity_mask": jnp.ones(25, dtype=bool), "reason_kind": 1, "source_bundle_id": 4}),
        ("obligations", "allocate_obligation_store", "append_obligation_row",
         {"obligation_kind": 1, "source_bundle_id": 7, "focus_card_id": 5, "focus_family_id": 2, "reacting_player": 1}),
        ("contradictions", "allocate_contradiction_store", "append_contradiction_row",
         {"trigger_turn": 5, "contradiction_kind": 1, "trigger_bundle_id": 2}),
    ],
)
def test_store_append_rejects_out_of_range_observer_with_value_error(
    module_name: str,
    factory_name: str,
    append_name: str,
    record_kwargs: dict,
) -> None:
    """Each append helper must raise ValueError for an out-of-range observer index."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=3)
    module = importlib.import_module(f"src.obl.obl_train.conventions.h_group.{module_name}")
    store = getattr(module, factory_name)(config)
    fault = types_module.initialize_fault_state()

    with pytest.raises(ValueError):
        getattr(module, append_name)(
            store,
            observer=99,  # Well out of bounds.
            fault=fault,
            turn_index=0,
            **record_kwargs,
        )


@pytest.mark.parametrize(
    ("module_name", "factory_name", "append_name", "record_kwargs"),
    [
        ("support", "allocate_support_store", "append_support_row",
         {"support_kind": 1, "source_bundle_id": 3}),
        ("families", "allocate_family_store", "append_family_row",
         {"card_id": 9, "family_kind": 1, "identity_mask": jnp.ones(25, dtype=bool), "source_bundle_id": 2}),
        ("exclusions", "allocate_exclusion_store", "append_exclusion_row",
         {"card_id": 6, "identity_mask": jnp.ones(25, dtype=bool), "reason_kind": 1, "source_bundle_id": 4}),
        ("obligations", "allocate_obligation_store", "append_obligation_row",
         {"obligation_kind": 1, "source_bundle_id": 7, "focus_card_id": 5, "focus_family_id": 2, "reacting_player": 1}),
        ("contradictions", "allocate_contradiction_store", "append_contradiction_row",
         {"trigger_turn": 5, "contradiction_kind": 1, "trigger_bundle_id": 2}),
    ],
)
def test_store_append_skips_when_fault_already_set(
    module_name: str,
    factory_name: str,
    append_name: str,
    record_kwargs: dict,
) -> None:
    """When a fault is already recorded, append helpers must return unchanged state."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2)
    module = importlib.import_module(f"src.obl.obl_train.conventions.h_group.{module_name}")
    store = getattr(module, factory_name)(config)

    # Record an initial fault first.
    pre_fault = types_module.record_capacity_fault(
        types_module.initialize_fault_state(),
        store_kind="families",
        observer=0,
        card_id=1,
        turn_index=1,
        requested_count=999,
    )

    returned_store, returned_fault, row_id = getattr(module, append_name)(
        store,
        observer=0,
        fault=pre_fault,
        turn_index=2,
        **record_kwargs,
    )

    assert row_id == types_module.NULL_RECORD_ID
    assert returned_store is store  # Must be the exact same object.
    assert returned_fault is pre_fault  # Fault must be unchanged.


def test_store_appends_are_independent_across_observers() -> None:
    """Appending to observer 0 must not affect observer 1 rows or counters."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=3)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.support")
    store = module.allocate_support_store(config)
    fault = types_module.initialize_fault_state()

    # Append two rows for observer 0.
    store, fault, id0a = module.append_support_row(
        store, observer=0, fault=fault, turn_index=0, support_kind=1, source_bundle_id=10
    )
    store, fault, id0b = module.append_support_row(
        store, observer=0, fault=fault, turn_index=1, support_kind=1, source_bundle_id=11
    )

    # Append one row for observer 2.
    store, fault, id2a = module.append_support_row(
        store, observer=2, fault=fault, turn_index=2, support_kind=1, source_bundle_id=20
    )

    # Observer 0 should have 2 rows, observer 1 none, observer 2 one row.
    assert int(store.next_support_id[0]) == 2
    assert int(store.next_support_id[1]) == 0
    assert int(store.next_support_id[2]) == 1

    # IDs are monotonic within each observer.
    assert id0a == 0
    assert id0b == 1
    assert id2a == 0

    # Observer 1 rows must remain all-inactive/null.
    assert not bool(store.active[1, 0])
    assert not bool(store.active[1, 1])


def test_store_append_id_monotonicity_across_repeated_appends() -> None:
    """Repeated successful appends must produce strictly increasing row ids."""
    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2, deck_size=10)
    module = importlib.import_module("src.obl.obl_train.conventions.h_group.support")
    store = module.allocate_support_store(config)
    fault = types_module.initialize_fault_state()

    ids = []
    for turn in range(5):
        store, fault, row_id = module.append_support_row(
            store, observer=0, fault=fault, turn_index=turn, support_kind=1, source_bundle_id=turn
        )
        ids.append(row_id)

    # IDs must be 0, 1, 2, 3, 4 in order.
    assert ids == list(range(5))


def test_hgroup_fault_state_uses_only_jax_legal_pytree_leaves() -> None:
    """HGroupFaultState must pass jax.jit with its string field in meta."""
    import jax

    types_module = _require_types_module()

    fault = types_module.initialize_fault_state()
    result = jax.jit(lambda x: x)(fault)

    # The string field is metadata; jit must succeed and numeric leaves must be traceable.
    assert result.has_capacity_fault == fault.has_capacity_fault
    assert result.overflow_observer == fault.overflow_observer


@pytest.mark.parametrize("num_players", [2, 3, 4, 5])
def test_initialize_hgroup_state_is_jittable_across_supported_player_counts(
    num_players: int,
) -> None:
    """The full HGroupState must pass jax.jit for every supported player count."""
    import jax

    from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
    from src.obl.obl_train.conventions.h_group.semantic_memory import initialize_hgroup_state

    types_module = _require_types_module()
    case = make_step_case(num_players=num_players)
    hs = 5 if num_players < 4 else 4
    layout = HanabiGameLayout(num_players=num_players, hand_size=hs, num_colors=5, num_ranks=5)
    config = types_module.HGroupConfig.from_layout(layout, deck_size=50, max_info_tokens=8)
    registry = CardRegistry.from_initial_state(case.state)
    hstate = initialize_hgroup_state(case.state, registry, config)

    result = jax.jit(lambda s: s)(hstate)

    # Verify jit succeeded: the result must have the same number of pytree leaves
    # as the input, and every array leaf must preserve its shape.
    import numpy as np

    result_leaves = jax.tree_util.tree_leaves(result)
    input_leaves = jax.tree_util.tree_leaves(hstate)
    assert len(result_leaves) == len(input_leaves)
    for r_leaf, i_leaf in zip(result_leaves, input_leaves):
        if hasattr(i_leaf, "shape"):
            assert r_leaf.shape == i_leaf.shape, (
                f"Shape mismatch after jit: {r_leaf.shape} != {i_leaf.shape}"
            )


@pytest.mark.parametrize(
    ("module_name", "factory_name", "append_name", "id_field_name", "record_kwargs_factory"),
    [
        (
            "support",
            "allocate_support_store",
            "append_support_row",
            "support_id",
            lambda i: {"support_kind": 1, "source_bundle_id": i},
        ),
        (
            "families",
            "allocate_family_store",
            "append_family_row",
            "family_id",
            lambda i: {
                "card_id": i % 5,
                "family_kind": 1,
                "identity_mask": jnp.zeros((25,), dtype=bool).at[i % 25].set(True),
                "source_bundle_id": i,
            },
        ),
        (
            "exclusions",
            "allocate_exclusion_store",
            "append_exclusion_row",
            "exclusion_id",
            lambda i: {
                "card_id": i % 5,
                "identity_mask": jnp.zeros((25,), dtype=bool).at[i % 25].set(True),
                "reason_kind": 1,
                "source_bundle_id": i,
            },
        ),
        (
            "obligations",
            "allocate_obligation_store",
            "append_obligation_row",
            "obligation_id",
            lambda i: {
                "obligation_kind": 1,
                "source_bundle_id": i,
                "focus_card_id": i % 5,
                "focus_family_id": -1,
                "reacting_player": 1,
            },
        ),
        (
            "contradictions",
            "allocate_contradiction_store",
            "append_contradiction_row",
            "contradiction_id",
            lambda i: {
                "trigger_turn": i,
                "contradiction_kind": 1,
                "trigger_bundle_id": i,
            },
        ),
    ],
)
def test_store_capacity_allows_near_full_append_run(
    module_name: str,
    factory_name: str,
    append_name: str,
    id_field_name: str,
    record_kwargs_factory,
) -> None:
    """Appending to 90% capacity must succeed without setting a sticky fault."""

    import importlib

    types_module = _require_types_module()
    config = _build_config(num_players=2, deck_size=5)
    module = importlib.import_module(f"src.obl.obl_train.conventions.h_group.{module_name}")
    store = getattr(module, factory_name)(config)
    fault = types_module.initialize_fault_state()

    capacity = int(getattr(store, id_field_name).shape[1])
    near_capacity = max(1, int(capacity * 0.9))
    last_id = None
    for i in range(near_capacity):
        store, fault, row_id = getattr(module, append_name)(
            store,
            observer=0,
            fault=fault,
            turn_index=i,
            **record_kwargs_factory(i),
        )
        last_id = row_id

    next_field_name = {
        "support_id": "next_support_id",
        "family_id": "next_family_id",
        "exclusion_id": "next_exclusion_id",
        "obligation_id": "next_obligation_id",
        "contradiction_id": "next_contradiction_id",
    }[id_field_name]

    assert fault.has_capacity_fault is False
    assert last_id == near_capacity - 1
    assert int(getattr(store, next_field_name)[0]) == near_capacity
