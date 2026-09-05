"""Good Touch play justifications through the HSM and profiler contracts."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.machine import _evaluate_actions_profiled
from obl.obl_train.conventions.h_group.profiler.configuration import parse_args
from obl.obl_train.conventions.h_group.profiler.inspection import inspect_boundary
from obl.obl_train.conventions.h_group.topology import Topology
from obl.obl_train.conventions.h_group.types import (
    FULL_IDENTITY_MASK,
    CardNoteKind,
    HSMState,
    RouteKind,
)

_TOPOLOGY = Topology.standard(2)
_MACHINE = HSM(_TOPOLOGY)
_classify = jax.jit(_MACHINE.evaluate_actions)
_profile = jax.jit(partial(_evaluate_actions_profiled, topology=_TOPOLOGY))


@pytest.fixture(scope="module")
def unknown_hand() -> tuple[HSMState, object]:
    """Provide broad owner knowledge with physically possible rank-one plays."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    identities = jnp.asarray([[0, 5, 10, 15, 20], [1, 6, 11, 16, 21]])
    hands = jax.nn.one_hot(identities, 25, dtype=jnp.float32).reshape(2, 5, 5, 5)
    authority = authority.replace(player_hands=hands)
    authority = jax.tree.map(lambda value: value[None], authority)
    return _MACHINE.initialize(authority), authority


def _promise(
    state: HSMState, mask: int, *, slot: int = 0, record: int = 0, variants: int = 1
) -> HSMState:
    """Attach one trusted Good Touch promise to a current actor card."""

    return state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, record].set(
            state.hand_card_ids[0, 0, slot]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[0, record].set(mask),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, record].set(
            variants if mask else 0
        ),
    )


def _inspect(state: HSMState, authority: object, actions=(5,), *, legal=True):
    """Inspect actions and check their classification against the narrow API."""

    action_ids = jnp.asarray([actions], dtype=jnp.int32)
    legal_mask = jnp.full_like(action_ids, legal, dtype=jnp.bool_)
    narrow = _classify(state, authority, action_ids, legal_mask)
    profiled = _profile(state, authority, action_ids, legal_mask)
    assert all(
        jnp.array_equal(actual, expected)
        for actual, expected in zip(
            jax.tree.leaves(profiled.result), jax.tree.leaves(narrow)
        )
    )
    return profiled


@pytest.mark.jax
@pytest.mark.parametrize(
    "mask, playable",
    [(0, False), (1, True), (1 | (1 << 20), True), (3, False), (2, False)],
    ids=["empty", "one-playable", "several-playable", "mixed", "future"],
)
def test_good_touch_play_requires_every_identity_playable(unknown_hand, mask, playable):
    """Only a nonempty, entirely playable promise can justify the play."""

    state, authority = unknown_hand
    profiled = _inspect(_promise(state, mask), authority)

    assert profiled.evidence.good_touch_playable.tolist() == [[playable]]
    assert profiled.result.follows.tolist() == [[playable]]
    assert profiled.result.violations.tolist() == [[not playable]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert int(profiled.evidence.card_note_masks[0, 0, 0, CardNoteKind.PLAY]) == 0


@pytest.mark.jax
def test_retracting_good_touch_removes_the_only_play_justification(unknown_hand):
    """Good Touch establishes a play that literal knowledge cannot establish."""

    state, authority = unknown_hand
    promised = _promise(state, 1)
    accepted = _inspect(promised, authority)
    retracted = promised.replace(
        good_touch_variant_bits=jnp.zeros_like(promised.good_touch_variant_bits)
    )
    unsupported = _inspect(retracted, authority)
    notes = accepted.evidence.card_note_masks[0, 0, 0]

    assert int(notes[CardNoteKind.GOOD_TOUCH]) == 1
    assert int(notes[CardNoteKind.GROUNDED]) != 1
    assert [
        int(notes[kind])
        for kind in (CardNoteKind.PLAY, CardNoteKind.PROMPT, CardNoteKind.FINESSE)
    ] == [0, 0, 0]
    assert accepted.result.follows.tolist() == [[True]]
    assert accepted.evidence.good_touch_playable.tolist() == [[True]]
    assert unsupported.result.follows.tolist() == [[False]]
    assert unsupported.result.violations.tolist() == [[True]]
    assert unsupported.evidence.good_touch_playable.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "second_promise, second_domain, follows, tick",
    [
        (0, FULL_IDENTITY_MASK, False, False),
        (2, FULL_IDENTITY_MASK, False, False),
        (1, FULL_IDENTITY_MASK, True, True),
        (0, 1, True, False),
    ],
    ids=["missing", "future", "both-playable", "independently-known"],
)
def test_good_touch_play_requires_justification_in_every_variant(
    unknown_hand, second_promise, second_domain, follows, tick
):
    """A marginal Good Touch note cannot authorize an uncertain interpretation."""

    state, authority = unknown_hand
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0].at[0].set(second_domain)
        ),
        variant_early_game=state.variant_early_game.at[0, 2].set(True),
    )
    state = _promise(_promise(state, 1), second_promise, record=1, variants=4)
    profiled = _inspect(state, authority)

    assert profiled.result.follows.tolist() == [[follows]]
    assert profiled.result.violations.tolist() == [[not follows]]
    assert profiled.evidence.good_touch_playable.tolist() == [[tick]]
    assert int(profiled.evidence.card_note_masks[0, 0, 0, CardNoteKind.GOOD_TOUCH]) == (
        1 | second_promise
    )


@pytest.mark.jax
@pytest.mark.parametrize("response", [RouteKind.PROMPT, RouteKind.FINESSE])
def test_mandatory_response_vetoes_an_unrelated_good_touch_play(unknown_hand, response):
    """A useful R1 cannot interrupt the required B1 response to a B2 route."""

    state, authority = unknown_hand
    state = _promise(state, 1).replace(
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(9),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, 0].set(int(RouteKind.PLAY)),
        route_candidate_card_ids=state.route_candidate_card_ids.at[0, 0, 0, 0].set(4),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=state.route_prerequisite_identity_masks.at[
            0, 0, 0
        ].set(1 << 20),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(response)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[0, 0, 0].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    profiled = _inspect(state, authority, actions=(5, 9))

    assert profiled.result.follows.tolist() == [[False, True]]
    assert profiled.result.violations.tolist() == [[True, False]]
    assert profiled.evidence.good_touch_playable.tolist() == [[False, False]]
    assert int(profiled.evidence.card_note_masks[0, 0, 0, CardNoteKind.GOOD_TOUCH]) == 1


@pytest.mark.jax
def test_good_touch_play_blocks_early_game_chop_until_retracted(unknown_hand):
    """The shared play decision supplies the Early Game discard alternative."""

    state, authority = unknown_hand
    authority = authority.replace(info_tokens=jnp.zeros_like(authority.info_tokens))
    promised = _promise(state, 1 << 20, slot=4)
    protected = _inspect(promised, authority, actions=(0, 9))
    retracted = promised.replace(
        good_touch_variant_bits=jnp.zeros_like(promised.good_touch_variant_bits)
    )
    unprotected = _inspect(retracted, authority, actions=(0, 9))

    assert protected.result.follows.tolist() == [[False, True]]
    assert protected.result.violations.tolist() == [[True, False]]
    assert protected.evidence.good_touch_playable.tolist() == [[False, True]]
    assert unprotected.result.follows.tolist() == [[True, False]]
    assert unprotected.result.violations.tolist() == [[False, True]]
    assert unprotected.evidence.good_touch_playable.tolist() == [[False, False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "legal, overflow, follows, reported_overflow",
    [
        (True, False, True, False),
        (False, False, False, False),
        (True, True, False, True),
        (False, True, False, False),
    ],
    ids=["accepted", "illegal", "overflow", "illegal-overflow"],
)
def test_unclassified_actions_cannot_claim_good_touch_playability(
    unknown_hand, legal, overflow, follows, reported_overflow
):
    """Legality and capacity gate both the Follow mask and its explanation."""

    state, authority = unknown_hand
    state = _promise(state, 1).replace(capacity_overflow=jnp.asarray([overflow]))
    profiled = _inspect(state, authority, legal=legal)

    assert profiled.result.follows.tolist() == [[follows]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[reported_overflow]]
    assert profiled.evidence.good_touch_playable.tolist() == [[follows]]


@pytest.mark.jax
def test_literal_certainty_follows_without_claiming_good_touch(unknown_hand) -> None:
    """A known R1 remains playable even when no convention promise exists."""

    state, authority = unknown_hand
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(
            jax.nn.one_hot(0, 25, dtype=jnp.float32)
        )
    )
    profiled = _inspect(state, authority)

    assert profiled.result.follows.tolist() == [[True]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.evidence.good_touch_playable.tolist() == [[False]]


@pytest.mark.jax
def test_good_touch_uses_the_current_firework_height(unknown_hand) -> None:
    """An R2 promise becomes playable after R1 reaches the public board."""

    state, authority = unknown_hand
    state = _promise(state, 2)
    waiting = _inspect(state, authority)
    advanced = authority.replace(
        fireworks=authority.fireworks.at[0, 0, 0].set(1),
        score=jnp.asarray([1], dtype=jnp.int32),
    )
    ready = _inspect(state, advanced)

    assert waiting.result.follows.tolist() == [[False]]
    assert waiting.evidence.good_touch_playable.tolist() == [[False]]
    assert ready.result.follows.tolist() == [[True]]
    assert ready.evidence.good_touch_playable.tolist() == [[True]]


@pytest.mark.jax
def test_yellow_side_card_has_no_good_touch_play_reason() -> None:
    """Future yellow identities remain useful without justifying a play."""

    config = parse_args(
        [
            "--inspect-boundary",
            "--preset-actions",
            "28,7,9",
            "--num-players",
            "5",
            "--seed",
            "0",
            "--turn",
            "3",
        ]
    )
    report = inspect_boundary(config)
    actions = {row["action_id"]: row for row in report.actions}
    facts = {
        action_id: {
            fact["label"]: fact["established"]
            for fact in actions[action_id]["explanations"][0]["facts"]
        }
        for action_id in range(4, 8)
    }
    side_card = next(
        card for card in report.beliefs if card["seat"] == 3 and card["hand_slot"] == 2
    )
    notes = {note["label"]: note["possibilities"] for note in side_card["notes"]}

    assert [facts[action]["Good Touch"] for action in range(4, 8)] == [
        True,
        False,
        False,
        False,
    ]
    assert actions[4]["follows"] is True
    assert actions[6]["violations"] is True
    assert notes["Good Touch"] == "Y2,Y3,Y4,Y5"
    assert report.hsm_call_count == 1
