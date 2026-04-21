"""Observer-specific base-domain tests for Milestone 2 semantic memory.

This suite locks the slice-4 contract for per-observer base identity domains.
It focuses on the hidden-information boundary: own-hand domains must depend
only on public clues and visible copy counts, while visible opponent cards must
collapse to exact singleton identities for the observer who can see them.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.obl.obl_train.conventions.h_group.card_registry import CardRegistry
from src.obl.obl_train.conventions.h_group.public_state import (
    apply_public_transition,
    initialize_public_state,
)
from src.obl.obl_train.conventions.h_group.semantic_memory import (
    compute_base_identity_domain_for_observer,
    compute_base_identity_domains,
)
from src.obl.obl_train.conventions.h_group.types import HGroupConfig
from tests.obl.obl_train.conventions.h_group.fixtures.hidden_info_cases import (
    make_observation_equivalent_reset_pair,
    make_observer_visibility_reset_case,
)
from tests.obl.obl_train.conventions.h_group.fixtures.integration_cases import (
    first_legal_discard_action,
    make_step_case,
    step_first_legal_hint,
)


def _make_config(case, deck_size: int = 50) -> HGroupConfig:
    """Return the Milestone 2 config for a deterministic StepCase."""

    return HGroupConfig.from_layout(
        case.layout,
        deck_size=deck_size,
        max_info_tokens=int(case.env.max_info_tokens),
    )


def _identity_index(card_one_hot: np.ndarray) -> int:
    """Return the semantic identity index encoded by a one-hot card tensor."""

    color, rank = np.argwhere(card_one_hot == 1)[0]
    return (int(color) * card_one_hot.shape[1]) + int(rank)


@pytest.mark.parametrize("num_players", [2, 5])
def test_visible_opponent_card_collapses_to_singleton_but_owner_domain_remains_broad(
    num_players: int,
) -> None:
    """A visible opponent card must be exact for one observer and hidden for its owner.

    Parameterized over 2P and 5P to cover the required reset-time topology matrix.
    """

    reset_case = make_observer_visibility_reset_case(num_players=num_players)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    domains = np.asarray(
        compute_base_identity_domains(case.state, public_state, registry, config)
    )

    card_id = registry.card_at(reset_case.owner, reset_case.slot)
    assert card_id is not None

    true_identity = _identity_index(np.asarray(case.state.player_hands[reset_case.owner, reset_case.slot]))

    visible_domain = domains[reset_case.observer, card_id]
    hidden_domain = domains[reset_case.hidden_observer, card_id]

    assert visible_domain.dtype == np.bool_
    assert int(visible_domain.sum()) == 1
    assert bool(visible_domain[true_identity]) is True

    assert bool(hidden_domain[true_identity]) is True
    assert int(hidden_domain.sum()) > 1


@pytest.mark.parametrize("num_players", [2, 4])
def test_observation_equivalent_hidden_cards_keep_actor_domains_identical(
    num_players: int,
) -> None:
    """Changing only actor-hidden true cards must not change that actor's base domains.

    Parameterized over 2P and 4P to cover the required topology matrix.
    """

    pair = make_observation_equivalent_reset_pair(num_players=num_players)

    case_a = pair.case_a
    config_a = _make_config(case_a)
    registry_a = CardRegistry.from_initial_state(case_a.state)
    public_state_a = initialize_public_state(case_a.state, registry_a, config_a)
    domains_a = np.asarray(
        compute_base_identity_domains(case_a.state, public_state_a, registry_a, config_a)
    )

    case_b = pair.case_b
    config_b = _make_config(case_b)
    registry_b = CardRegistry.from_initial_state(case_b.state)
    public_state_b = initialize_public_state(case_b.state, registry_b, config_b)
    domains_b = np.asarray(
        compute_base_identity_domains(case_b.state, public_state_b, registry_b, config_b)
    )

    assert np.array_equal(domains_a[pair.actor], domains_b[pair.actor])

    varied_card_ids = [registry_a.card_at(pair.actor, slot) for slot in pair.varied_card_slots]
    varied_card_ids = [card_id for card_id in varied_card_ids if card_id is not None]

    # Pick a non-actor observer to verify that their domain does change when
    # the actor's hidden cards are varied (since they can see those cards).
    other_observer = (pair.actor + 1) % num_players
    changed_for_other_observer = [
        not np.array_equal(domains_a[other_observer, card_id], domains_b[other_observer, card_id])
        for card_id in varied_card_ids
    ]
    assert any(changed_for_other_observer)


def test_publicly_revealed_removed_card_recomputes_to_exact_domain_for_every_observer() -> None:
    """Discarded cards should use the public revealed singleton for all observers."""

    case = make_step_case(num_players=2)
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    case_after_hint, hint_transition = step_first_legal_hint(case)
    public_state_after_hint = apply_public_transition(
        public_state,
        hint_transition,
        registry,
        case_after_hint.state,
        config,
    )
    registry_after_hint = registry.apply_transition(hint_transition)

    discard_action = first_legal_discard_action(case_after_hint)
    assert discard_action is not None

    case_after_discard, discard_transition = case_after_hint.step(discard_action)
    removed_card_id = registry_after_hint.card_at(
        discard_transition.actor,
        discard_transition.action.slot,
    )
    assert removed_card_id is not None

    public_state_after_discard = apply_public_transition(
        public_state_after_hint,
        discard_transition,
        registry_after_hint,
        case_after_discard.state,
        config,
    )
    registry_after_discard = registry_after_hint.apply_transition(discard_transition)

    domains = np.asarray(
        compute_base_identity_domains(
            case_after_discard.state,
            public_state_after_discard,
            registry_after_discard,
            config,
        )
    )
    revealed_mask = np.asarray(public_state_after_discard.revealed_identity_mask[removed_card_id])

    assert int(revealed_mask.sum()) == 1
    assert np.all(domains[:, removed_card_id] == revealed_mask)


def test_single_observer_domain_shape_matches_contract() -> None:
    """Per-observer computation should return one domain row per stable card id."""

    reset_case = make_observer_visibility_reset_case(num_players=3)
    case = reset_case.case
    config = _make_config(case)
    registry = CardRegistry.from_initial_state(case.state)
    public_state = initialize_public_state(case.state, registry, config)

    observer_domain = np.asarray(
        compute_base_identity_domain_for_observer(
            reset_case.hidden_observer,
            case.state,
            public_state,
            registry,
            config,
        )
    )

    assert observer_domain.shape == (config.deck_size, config.num_identities)
