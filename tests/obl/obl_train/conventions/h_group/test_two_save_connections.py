"""Established delayed plays take precedence over rank-two Save meanings."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from llm_hanabi.game_seed import key_from_game_seed, runtime_key_from_game_seed
from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.profile_evidence import _ProfiledClassification
from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.execution import compile_selected_step
from obl.obl_train.conventions.h_group.profiler.inspection import (
    _replay_prefix,
    inspect_boundary,
)
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import (
    ROUTE_KIND_MASK,
    SAVE_TWO_FLAG,
    CardNoteKind,
    HSMState,
    RouteKind,
)
from tests.obl.obl_train.conventions.h_group.test_semantic_examples import (
    _after_clue,
    _authority_boundary,
)

_profile_actions = jax.jit(_evaluate_actions_profiled, static_argnames=("topology",))


def _profile_action(
    authority: object, action_id: int, state: HSMState | None = None
) -> _ProfiledClassification:
    """Classify one legal action at a constructed three-player boundary."""

    machine = HSM(Topology.standard(3))
    return _profile_actions(
        machine.initialize(authority) if state is None else state,
        authority,
        jnp.asarray([[action_id]], dtype=jnp.int32),
        jnp.asarray([[True]]),
        machine.topology,
    )


@pytest.fixture(scope="module")
def donald_clue_states() -> tuple[HSMState, HSMState]:
    """Return the real convention states before and after Donald's clue."""

    environment = jaxmarl.make("hanabi", num_agents=5)
    _, authority = environment.reset(key_from_game_seed(0))
    machine = HSM(Topology.standard(5))
    batched = jax.tree.map(lambda value: value[None], authority)
    state = machine.initialize(batched)
    selected_step = compile_selected_step(machine, state, batched)
    authority, before, rng = _replay_prefix(
        environment,
        selected_step,
        authority,
        state,
        (28, 7, 9, 4, 14),
        runtime_key_from_game_seed(0),
    )
    _, after, _ = _replay_prefix(
        environment, selected_step, authority, before, (39,), rng
    )
    return before, after


@pytest.mark.jax
def test_established_blue_one_connection_excludes_two_save() -> None:
    """Donald's chop clue reuses Bob's B1 Play without gaining a 2 Save meaning."""

    config = parse_args(
        [
            "--inspect-boundary",
            "--preset-actions",
            "28,7,9,4,14",
            "--num-players",
            "5",
            "--seed",
            "0",
            "--turn",
            "5",
        ]
    )
    report = inspect_boundary(config)
    action = next(row for row in report.actions if row["action_id"] == 39)
    expected = {
        "focus_slot": 0,
        "follows": True,
        "violations": False,
        "capacity_overflow": False,
        "play_meaning": True,
        "prompt_route": False,
        "direct_route": True,
        "finesse_route": False,
        "five_save_meaning": False,
        "two_save_meaning": False,
        "critical_save_meaning": False,
        "good_touch": True,
        "save_principle": True,
    }

    assert {name: action[name] for name in expected} == expected
    assert report.hsm_call_count == 1


@pytest.mark.jax
def test_selected_two_clue_preserves_established_play_without_alice_save(
    donald_clue_states: tuple[HSMState, HSMState],
) -> None:
    """Alice retains Bob's B1 connection without saving Donald's B2."""

    before, after = donald_clue_states
    alice_membership = jnp.bitwise_or.reduce(
        jnp.where(
            after.variant_outer[0] == 0,
            jnp.uint32(1) << jnp.arange(after.variant_outer.shape[1], dtype=jnp.uint32),
            jnp.uint32(0),
        )
    )
    focus_routes = (
        (after.route_variant_bits[0] & alice_membership != 0)
        & (after.route_focus_card_id[0] == before.hand_card_ids[0, 3, 0])
        & (after.route_identity_mask[0] & (1 << 21) != 0)
    )
    play_routes = focus_routes & (
        after.route_final_kind[0] & ROUTE_KIND_MASK == int(RouteKind.PLAY)
    )
    bob_connector = jnp.any(
        after.route_candidate_card_ids[0, :, 0] == before.hand_card_ids[0, 1, 2],
        axis=1,
    )

    assert bool(jnp.any(play_routes & bob_connector))
    assert bool(
        jnp.any(
            play_routes
            & (after.route_prerequisite_kinds[0, :, 0] == int(RouteKind.PLAY))
            & (after.route_prerequisite_identity_masks[0, :, 0] == 1 << 20)
        )
    )
    assert not bool(
        jnp.any(focus_routes & (after.route_final_kind[0] & SAVE_TWO_FLAG != 0))
    )
    assert not bool(jnp.any(after.capacity_overflow))


@pytest.mark.jax
def test_collectively_known_ones_establish_delayed_play() -> None:
    """Two ambiguous playable cards guarantee R1 without identifying a slot."""

    authority = _authority_boundary(
        3,
        {
            0: (0, 5, 12, 17, 22),
            1: (1, 0, 0, 5, 5),
            2: (11, 12, 16, 17, 21),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_or_yellow_one = jax.nn.one_hot(0, 25) + jax.nn.one_hot(5, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(red_or_yellow_one),
        ranks_revealed=authority.ranks_revealed.at[0, 0, :2, 0].set(1),
    )

    profiled = _profile_action(authority, 21)

    grounded = profiled.evidence.card_note_masks[0, 0, :2, int(CardNoteKind.GROUNDED)]
    assert grounded.tolist() == [(1 << 0) | (1 << 5)] * 2
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.play_meaning.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]
    assert profiled.evidence.direct_route.tolist() == [[True]]
    assert profiled.evidence.two_save_meaning.tolist() == [[False]]


@pytest.mark.jax
def test_collectively_known_one_still_requires_ready_candidates() -> None:
    """Knowing some red card is R1 does not make unknown R1/R3 cards playable."""

    authority = _authority_boundary(
        3,
        {
            0: (0, 2, 8, 13, 24),
            1: (1, 0, 0, 6, 11),
            2: (16, 21, 7, 12, 17),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_one_or_three = jax.nn.one_hot(0, 25) + jax.nn.one_hot(2, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :2].set(red_one_or_three),
        colors_revealed=authority.colors_revealed.at[0, 0, :2, 0].set(1),
        discard_pile=authority.discard_pile.at[0, 0, 0, 2].set(1),
    )

    profiled = _profile_action(authority, 21)

    grounded = profiled.evidence.card_note_masks[0, 0, :2, int(CardNoteKind.GROUNDED)]
    assert grounded.tolist() == [(1 << 0) | (1 << 2)] * 2
    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[True]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]


@pytest.mark.jax
@pytest.mark.parametrize("owner_knows_one", [False, True])
def test_visible_connector_requires_owner_play_readiness(owner_knows_one: bool) -> None:
    """A visible R1 cancels the save only when Bob can already play it."""

    authority = _authority_boundary(
        3,
        {
            0: (2, 8, 13, 18, 23),
            1: (0, 7, 12, 17, 22),
            2: (1, 6, 11, 16, 21),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    knowledge = jax.nn.one_hot(0, 25)
    if not owner_knows_one:
        knowledge += jax.nn.one_hot(1, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 1, 0].set(knowledge),
        colors_revealed=authority.colors_revealed.at[0, 1, 0, 0].set(1),
    )

    profiled = _profile_action(authority, 26)

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.two_save_meaning.tolist() == [[not owner_knows_one]]


@pytest.mark.jax
def test_unclued_finesse_candidate_preserves_two_save() -> None:
    """An unclued B1 supports a blue finesse while rank 2 remains a save."""

    authority = _authority_boundary(
        3,
        {
            0: (3, 8, 13, 18, 23),
            1: (2, 7, 12, 17, 20),
            2: (21, 1, 6, 11, 16),
        },
        fireworks=(0, 0, 0, 0, 0),
    )

    rank_clue = _profile_action(authority, 26)
    blue_clue = _profile_action(authority, 19)

    assert rank_clue.result.follows.tolist() == [[True]]
    assert rank_clue.evidence.two_save_meaning.tolist() == [[True]]
    assert blue_clue.result.follows.tolist() == [[True]]
    assert blue_clue.evidence.finesse_route.tolist() == [[True]]
    assert blue_clue.evidence.two_save_meaning.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("hidden_one", [0, 5], ids=["red", "yellow"])
def test_uncertain_hidden_connector_preserves_two_save(hidden_one: int) -> None:
    """An unknown R1/Y1 cannot cancel a save using its hidden physical color."""

    authority = _authority_boundary(
        3,
        {
            0: (hidden_one, 2, 12, 17, 22),
            1: (1, 6, 11, 16, 21),
            2: (3, 8, 13, 18, 23),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    red_or_yellow_one = jax.nn.one_hot(0, 25) + jax.nn.one_hot(5, 25)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(red_or_yellow_one),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )

    profiled = _profile_action(authority, 21)

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert profiled.evidence.two_save_meaning.tolist() == [[True]]
    assert profiled.evidence.prompt_route.tolist() == [[False]]


@pytest.mark.jax
def test_delayed_play_preserves_other_recipient_save_identities() -> None:
    """Bob keeps R2 as delayed Play and other colors as possible 2 Saves."""

    authority = _authority_boundary(
        3,
        {
            0: (0, 2, 3, 14, 19),
            1: (1, 24, 23, 22, 20),
            2: (7, 8, 12, 13, 17),
        },
        fireworks=(0, 0, 0, 0, 0),
    )
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(jax.nn.one_hot(0, 25)),
        ranks_revealed=authority.ranks_revealed.at[0, 0, 0, 0].set(1),
    )
    machine = HSM(Topology.standard(3))
    after = _after_clue(authority, target=1, rank=1)
    update = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([21], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    profiled = _profile_action(after, 5, update.next_state)

    bob_focus = profiled.evidence.card_note_masks[0, 1, 0]
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    red_two = 1 << 1
    assert update.follows.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert int(bob_focus[int(CardNoteKind.GROUNDED)]) == rank_twos
    assert int(bob_focus[int(CardNoteKind.PLAY)]) == red_two
    assert int(bob_focus[int(CardNoteKind.TWO_SAVE)]) == rank_twos ^ red_two
