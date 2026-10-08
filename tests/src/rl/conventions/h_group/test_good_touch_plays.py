# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Check when Good Touch supplies a valid reason to play.

Add controlled useful promises to unknown hands and compare ordinary
classification with profiler evidence. Check playability, agreement across
interpretations, mandatory responses, and the effect on Early Game discards.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from rl.conventions import h_group
from rl.conventions.h_group import candidate_storage
from rl.conventions.h_group import game_topology
from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import semantic_model
from rl.hsm_profiler import boundary_inspection
from rl.hsm_profiler import configuration

_TOPOLOGY = game_topology.Topology.standard(2)
_MACHINE = h_group.HSM(_TOPOLOGY)
_classify = jax.jit(_MACHINE.evaluate_actions)
_profile = jax.jit(
    functools.partial(
        semantic_model.evaluate_actions_profiled, topology=_TOPOLOGY
    )
)


@pytest.fixture(scope="module")
def unknown_hand() -> tuple[hsm_types.HSMState, object]:
    """Build a physically playable hand with broad owner knowledge.

    Reset a two-player game and replace the hands with one of each color's one
    and two. Keep the reset's broad card knowledge and initialize the HSM for
    the resulting batch.

    Returns:
        A tuple (state, authority) containing the initial HSM and size-one
        batched engine states.
    """

    # Build playable physical cards while leaving their owner’s knowledge broad.
    environment = jaxmarl.make(
        "hanabi", num_agents=2, shuffle_player_order=False
    )
    _, authority = environment.reset(jax.random.PRNGKey(0))
    identities = jnp.asarray([[0, 5, 10, 15, 20], [1, 6, 11, 16, 21]])
    hands = jax.nn.one_hot(identities, 25, dtype=jnp.float32).reshape(
        2, 5, 5, 5
    )
    authority = authority.replace(player_hands=hands)
    authority = jax.tree.map(lambda value: value[None], authority)
    return _MACHINE.initialize(authority), authority


def _promise(
    state: hsm_types.HSMState,
    mask: int,
    *,
    slot: int = 0,
    record: int = 0,
    variants: int = 1,
) -> hsm_types.HSMState:
    """Add a Good Touch promise to one current actor card.

    Write the card's stable ID and allowed useful identities into the selected
    Good Touch row. Assign the requested interpretation bits, or clear
    membership when the identity mask is empty.

    Args:
        state: HSM memory whose actor-card promise or action result is being
            checked.
        mask: Useful identity bits to promise for the selected actor card; zero
            removes membership.
        slot: Actor hand slot receiving the Good Touch fact.
        record: Good Touch storage row to write.
        variants: Bit mask selecting the observer interpretations that keep the
            fact.

    Returns:
        A new HSM state with the selected Good Touch storage row replaced.
    """

    # Attach the Good Touch promise to the selected current actor card.
    return state.replace(
        good_touch_card_id=state.good_touch_card_id.at[0, record].set(
            state.hand_card_ids[0, 0, slot]
        ),
        good_touch_identity_mask=state.good_touch_identity_mask.at[
            0, record
        ].set(mask),
        good_touch_variant_bits=state.good_touch_variant_bits.at[0, record].set(
            variants if mask else 0
        ),
    )


def _inspect(
    state: hsm_types.HSMState, authority: object, actions=(5,), *, legal=True
):
    """Compare ordinary and profiled classification for the same actions.

    Build a size-one action list and fill its legality flags. Run both compiled
    evaluators, compare every classification array, and return the richer result
    for checks of card notes and explanations.

    Args:
        state: HSM memory whose actor-card promise or action result is being
            checked.
        authority: Size-one batched engine state matching the HSM memory.
        actions: Action IDs to evaluate together for the current actor.
        legal: Whether all queried actions are enabled by the legality mask.

    Returns:
        ProfiledClassification for the requested actions after checking equality
        with the ordinary HSM result.
    """

    # Classify the same actions through ordinary and profiled paths before comparing
    # their evidence.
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
def test_good_touch_play_requires_every_identity_playable(
    unknown_hand, mask, playable
):
    """Check that every useful possibility must be playable now.

    Install the selected Good Touch mask on the actor's first card and inspect
    its play. Compare Follow and the displayed Good Touch reason with the
    expected playability, and confirm no separate Play note is needed.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
        mask: Useful identity bits to promise for the selected actor card; zero
            removes membership.
        playable: Expected playability of every identity in the chosen nonempty
            promise.
    """

    # Vary the promised identities and accept the play only when every useful
    # possibility is ready.
    state, authority = unknown_hand
    profiled = _inspect(_promise(state, mask), authority)

    assert profiled.evidence.good_touch_playable.tolist() == [[playable]]
    assert profiled.result.follows.tolist() == [[playable]]
    assert profiled.result.violations.tolist() == [[not playable]]
    assert profiled.result.capacity_overflow.tolist() == [[False]]
    assert (
        int(
            profiled.evidence.card_note_masks[
                0, 0, 0, hsm_types.CardNoteKind.PLAY
            ]
        )
        == 0
    )


@pytest.mark.jax
def test_retracting_good_touch_removes_the_only_play_justification(
    unknown_hand,
):
    """Check that removing Good Touch removes an otherwise unsupported play.

    Give the unknown first card an R1 useful promise, inspect it, and clear the
    promise's memberships. Check the original reason and broad Grounded
    knowledge, then require Violation and no Good Touch reason after removal.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
    """

    # Remove the sole Good Touch promise and recheck the formerly supported play.
    state, authority = unknown_hand
    promised = _promise(state, 1)
    accepted = _inspect(promised, authority)
    retracted = promised.replace(
        good_touch_variant_bits=jnp.zeros_like(promised.good_touch_variant_bits)
    )
    unsupported = _inspect(retracted, authority)
    notes = accepted.evidence.card_note_masks[0, 0, 0]

    assert int(notes[hsm_types.CardNoteKind.GOOD_TOUCH]) == 1
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) != 1
    assert [
        int(notes[kind])
        for kind in (
            hsm_types.CardNoteKind.PLAY,
            hsm_types.CardNoteKind.PROMPT,
            hsm_types.CardNoteKind.FINESSE,
        )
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
        (0, hsm_types.FULL_IDENTITY_MASK, False, False),
        (2, hsm_types.FULL_IDENTITY_MASK, False, False),
        (1, hsm_types.FULL_IDENTITY_MASK, True, True),
        (0, 1, True, False),
    ],
    ids=["missing", "future", "both-playable", "independently-known"],
)
def test_good_touch_play_requires_justification_in_every_variant(
    unknown_hand, second_promise, second_domain, follows, tick
):
    """Check play support and Good Touch agreement across interpretations.

    Add a second actor interpretation with its own first-card restriction and
    useful promise. Check the final play decision, the stricter Good Touch
    explanation flag, and the combined displayed promise identities.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
        second_promise: Useful identity mask in the added actor interpretation,
            or zero for no promise.
        second_domain: Allowed identities of the first card in the added
            interpretation.
        follows: Expected final Follow result across the actor's
            interpretations.
        tick: Expected profiler Good Touch playability flag across all actor
            interpretations.
    """

    # Compare actor interpretations and require each one to justify the Good Touch play.
    state, authority = unknown_hand
    state = state.replace(
        variant_outer=state.variant_outer.at[0, 2].set(0),
        variant_guard_masks=state.variant_guard_masks.at[0, 2].set(
            state.variant_guard_masks[0, 0].at[0].set(second_domain)
        ),
    )
    state = _promise(_promise(state, 1), second_promise, record=1, variants=4)
    profiled = _inspect(state, authority)

    assert profiled.result.follows.tolist() == [[follows]]
    assert profiled.result.violations.tolist() == [[not follows]]
    assert profiled.evidence.good_touch_playable.tolist() == [[tick]]
    assert int(
        profiled.evidence.card_note_masks[
            0, 0, 0, hsm_types.CardNoteKind.GOOD_TOUCH
        ]
    ) == (1 | second_promise)


@pytest.mark.jax
@pytest.mark.parametrize(
    "response", [hsm_types.RouteKind.PROMPT, hsm_types.RouteKind.FINESSE]
)
def test_only_finesse_blocks_an_unrelated_good_touch_play(
    unknown_hand, response
):
    """Allow another useful play under a Prompt, but not a required Finesse.

    Give the first card a playable R1 promise and a B1 Prompt or Finesse
    elsewhere. The Prompt permits both plays, while the Finesse requires B1.
    Retain the R1's stored Good Touch note in either case.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
        response: B1 response role, either Prompt or Finesse.
    """

    # Compare an optional prompt with a finesse that must be answered first.
    state, authority = unknown_hand
    prerequisite_masks = state.route_prerequisite_identity_masks
    state = candidate_storage.update(_promise(state, 1),
        route_variant_bits=state.route_variant_bits.at[0, 0].set(1),
        route_focus_card_id=state.route_focus_card_id.at[0, 0].set(9),
        route_identity_mask=state.route_identity_mask.at[0, 0].set(1 << 21),
        route_final_kind=state.route_final_kind.at[0, 0].set(
            int(hsm_types.RouteKind.PLAY)
        ),
        route_candidate_card_ids=state.route_candidate_card_ids.at[
            0, 0, 0, 0
        ].set(4),
        route_candidate_counts=state.route_candidate_counts.at[0, 0, 0].set(1),
        route_prerequisite_identity_masks=prerequisite_masks.at[0, 0, 0].set(
            1 << 20
        ),
        route_prerequisite_kinds=state.route_prerequisite_kinds.at[0, 0, 0].set(
            int(response)
        ),
        route_prerequisite_owners=state.route_prerequisite_owners.at[
            0, 0, 0
        ].set(0),
        route_prerequisite_count=state.route_prerequisite_count.at[0, 0].set(1),
    )
    profiled = _inspect(state, authority, actions=(5, 9))

    other_play_allowed = response == hsm_types.RouteKind.PROMPT
    assert profiled.result.follows.tolist() == [[other_play_allowed, True]]
    assert profiled.result.violations.tolist() == [[not other_play_allowed, False]]
    assert profiled.evidence.good_touch_playable.tolist() == [
        [other_play_allowed, False]
    ]
    assert (
        int(
            profiled.evidence.card_note_masks[
                0, 0, 0, hsm_types.CardNoteKind.GOOD_TOUCH
            ]
        )
        == 1
    )


@pytest.mark.jax
def test_good_touch_play_blocks_early_game_chop_until_retracted(unknown_hand):
    """Check that a useful play blocks Chop only while its promise remains.

    Disable clues and promise the last card as playable B1. Compare the Chop
    discard and B1 play before and after clearing Good Touch membership,
    checking that their Follow and Violation decisions reverse.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
    """

    # Compare Chop before and after retracting the promise that supports a useful play.
    state, authority = unknown_hand
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens)
    )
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
    """Check that legality and overflow limit the Good Touch explanation.

    Give the first card a playable promise and vary legality and stored
    overflow. Compare final Follow and reported overflow, and require the Good
    Touch explanation only when the action can actually follow.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
        legal: Whether all queried actions are enabled by the legality mask.
        overflow: Whether HSM state already carries a storage-overflow flag.
        follows: Expected final Follow result across the actor's
            interpretations.
        reported_overflow: Expected action-level overflow after applying
            legality.
    """

    # Inspect masked and overflowed actions and require their Good Touch explanation to
    # stay inactive.
    state, authority = unknown_hand
    state = _promise(state, 1).replace(
        capacity_overflow=jnp.asarray([overflow])
    )
    profiled = _inspect(state, authority, legal=legal)

    assert profiled.result.follows.tolist() == [[follows]]
    assert profiled.result.violations.tolist() == [[False]]
    assert profiled.result.capacity_overflow.tolist() == [[reported_overflow]]
    assert profiled.evidence.good_touch_playable.tolist() == [[follows]]


@pytest.mark.jax
def test_literal_certainty_follows_without_claiming_good_touch(
    unknown_hand,
) -> None:
    """Check that literal play knowledge needs no Good Touch reason.

    Make the first card literally known R1 without adding a promise. Inspect its
    play and require Follow with neither Violation nor a Good Touch playability
    explanation.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
    """

    # Make playability certain from literal knowledge and check that no Good Touch
    # reason is invented.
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
    """Check that an R2 promise becomes playable after R1 is played.

    Inspect the same promised R2 before and after adding R1 to the public
    fireworks. Check that both Follow and the Good Touch reason become true only
    at the later height.

    Args:
        unknown_hand: Shared (state, authority) fixture with a size-one
            two-player game and broad actor-hand knowledge.
    """

    # Advance the red firework and recheck whether the promised red two is now playable.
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
    """Check that useful future yellow cards do not justify a play.

    Replay the reported yellow clue and inspect all four play explanations.
    Check that only the ready card follows by Good Touch and that the side card
    keeps Y2 through Y5 as useful but unplayable possibilities.
    """

    # Inspect the useful future yellow side card and reject an immediate Good Touch play
    # reason.
    config = configuration.parse_args(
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
    report = boundary_inspection.inspect_boundary(config)
    actions = {row["action_id"]: row for row in report.actions}
    facts = {
        action_id: {
            fact["label"]: fact["established"]
            for fact in actions[action_id]["explanations"][0]["facts"]
        }
        for action_id in range(4, 8)
    }
    side_card = next(
        card
        for card in report.beliefs
        if card["seat"] == 3 and card["hand_slot"] == 2
    )
    notes = {
        note["label"]: note["possibilities"] for note in side_card["notes"]
    }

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
