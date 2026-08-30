"""Documented Level-1 semantics through the public forward-HSM interface."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jaxmarl
import pytest

from obl.obl_train.conventions.h_group import HSM
from obl.obl_train.conventions.h_group.meaning_state import MeaningKind
from obl.obl_train.conventions.h_group.topology import Topology


def _card(identity: int) -> jax.Array:
    """Return one JAXMARL physical card tensor for an identity index."""

    return jax.nn.one_hot(identity, 25, dtype=jnp.float32).reshape(5, 5)


def _boundary(
    recipient_identities: tuple[int, ...], *, fireworks: tuple[int, ...]
) -> object:
    """Build a two-player authority boundary with one documented visible hand."""

    environment = jaxmarl.make("hanabi", num_agents=2, shuffle_player_order=False)
    _, authority = environment.reset(jax.random.PRNGKey(0))
    recipient = jnp.stack([_card(identity) for identity in recipient_identities])
    stacks = jnp.zeros_like(authority.fireworks)
    for color, height in enumerate(fireworks):
        stacks = stacks.at[color, :height].set(1)
    authority = authority.replace(
        player_hands=authority.player_hands.at[1].set(recipient),
        fireworks=stacks,
        score=jnp.asarray(sum(fireworks), dtype=jnp.int32),
    )
    return jax.tree.map(lambda value: value[None], authority)


def _after_clue(authority: object) -> object:
    """Advance public turn and information-token facts after an accepted clue."""

    return authority.replace(
        cur_player_idx=jnp.asarray([[0.0, 1.0]], dtype=jnp.float32),
        info_tokens=authority.info_tokens.at[:, -1].set(0),
        turn=authority.turn + 1,
    )


def _after_play(authority: object, *, color: int, rank: int) -> object:
    """Build public post-state facts for a no-draw successful slot-zero play."""

    shifted = authority.player_hands.at[:, 1, :-1].set(authority.player_hands[:, 1, 1:])
    shifted = shifted.at[:, 1, -1].set(0)
    return authority.replace(
        player_hands=shifted,
        fireworks=authority.fireworks.at[:, color, rank].set(1),
        cur_player_idx=jnp.asarray([[1.0, 0.0]], dtype=jnp.float32),
        score=authority.score + 1,
        turn=authority.turn + 1,
    )


@pytest.mark.jax
def test_duplicate_green_three_clues_violate_documented_good_touch() -> None:
    """Both color and rank clues fail when they newly touch duplicate green 3s."""

    authority = _boundary((12, 18, 12, 1, 17), fireworks=(0, 0, 2, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[12, 17]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert result.follows.tolist() == [[False, False]]
    assert result.violations.tolist() == [[True, True]]
    assert result.capacity_overflow.tolist() == [[False, False]]


@pytest.mark.jax
def test_playable_chop_clue_licenses_play_and_protects_against_discard() -> None:
    """A direct clue to playable chop follows, licenses play, and forbids discard."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after = _after_clue(authority)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    response = machine.evaluate_actions(
        clue.next_state,
        after,
        jnp.asarray([[0, 5]], dtype=jnp.int32),
        jnp.ones((1, 2), dtype=jnp.bool_),
    )

    assert clue.follows.tolist() == [True]
    assert clue.violations.tolist() == [False]
    assert response.follows.tolist() == [[False, True]]
    assert response.violations.tolist() == [[True, False]]


@pytest.mark.jax
def test_early_game_chop_discard_is_vetoed_while_a_play_clue_remains() -> None:
    """Early Game requires giving the visible direct-play clue before discard."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    machine = HSM(Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_prompt_can_be_proven_across_multiple_hidden_candidates() -> None:
    """Copy capacity can prove a Prompt without identifying its exact slot."""

    authority = _boundary((2, 24, 23, 22, 21), fireworks=(1, 0, 0, 0, 0))
    red_or_yellow_two = _card(1) + _card(6)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, :3].set(
            jnp.broadcast_to(red_or_yellow_two.reshape(25), (3, 25))
        )
    )
    machine = HSM(Topology.standard(2))
    state = machine.initialize(authority)
    state = state.replace(literal_gotten=state.literal_gotten.at[0, :3].set(True))

    result = machine.evaluate_actions(
        state,
        authority,
        jnp.asarray([[10]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_waiting_play_meaning_is_not_a_current_response() -> None:
    """PLAY_WAITING remains invalid until its public prerequisites complete."""

    authority = _boundary((24, 23, 22, 21, 19), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    state = machine.initialize(authority)
    waiting = state.meaning_identity_masks.at[
        0, 0, 0, int(MeaningKind.PLAY_WAITING)
    ].set(jnp.uint32(1))

    result = machine.evaluate_actions(
        state.replace(meaning_identity_masks=waiting),
        authority,
        jnp.asarray([[topology.hand_size]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[False]]
    assert result.violations.tolist() == [[True]]


@pytest.mark.jax
def test_owner_known_dead_card_is_trash_and_may_be_discarded() -> None:
    """Literal owner knowledge recognizes a previously played identity as Trash."""

    authority = _boundary((24, 23, 22, 21, 19), fireworks=(1, 0, 0, 0, 0))
    known_red_one = jnp.zeros((25,), dtype=jnp.float32).at[0].set(1)
    authority = authority.replace(
        card_knowledge=authority.card_knowledge.at[0, 0, 0].set(known_red_one)
    )
    machine = HSM(Topology.standard(2))

    result = machine.evaluate_actions(
        machine.initialize(authority),
        authority,
        jnp.asarray([[0]], dtype=jnp.int32),
        jnp.asarray([[True]]),
    )

    assert result.follows.tolist() == [[True]]
    assert result.violations.tolist() == [[False]]


@pytest.mark.jax
def test_play_meaning_moves_stable_card_and_reclaims_relationship_storage() -> None:
    """A licensed play resolves its routes, Source, notes, and stable-card zone."""

    authority = _boundary((0, 24, 23, 22, 21), fireworks=(0, 0, 0, 0, 0))
    topology = Topology.standard(2)
    machine = HSM(topology)
    after_clue = _after_clue(authority)
    clue = machine.step_selected(
        machine.initialize(authority),
        authority,
        after_clue,
        jnp.asarray([15], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )
    focus = topology.hand_size
    observer_notes = jnp.bitwise_or.reduce(
        clue.next_state.meaning_identity_masks[0, :, focus], axis=1
    )

    play = machine.step_selected(
        clue.next_state,
        after_clue,
        _after_play(after_clue, color=0, rank=0),
        jnp.asarray([topology.hand_size], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
    )

    assert observer_notes.tolist() == [1, 1_082_401]
    assert int(jnp.sum(clue.next_state.source_active)) == 1
    assert play.follows.tolist() == [True]
    assert play.next_state.hand_card_ids[0, 1].tolist() == [6, 7, 8, 9, -1]
    assert int(play.next_state.card_zone[0, focus]) == 3
    assert not bool(jnp.any(play.next_state.route_active))
    assert not bool(jnp.any(play.next_state.source_active))
