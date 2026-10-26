"""Declare original weak R3 records beside a genuinely played Red stack."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, provenance
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_PREPARE = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def original_weak_red_three_boundary(ambiguous):
    """Keep the original R3/R3-or-B3 source controls in a valid physical game.

    Args:
        ambiguous: Allow B3 on Alice's original R3, without revealing its face.

    Returns:
        Genuine current authority with explicitly declared weak source premises.
    """
    # Real clues and plays remove R1/R2 from the actual deck and advance Red.
    # Only the later weak notes are supplied component premises.
    game = scenario_support.Scenario(2, {
        0: (0, 6, 2, 11, 16), 1: (1, 7, 2, 12, 17)}, draws=(21, 22))
    for action in (16, 15, 5, 5):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[2, 0, 0, 0, 0]]
    assert game.state.hand_card_ids[0, :, 1].tolist() == [2, 7]
    word = 4 | ((1 << 22) if ambiguous else 0)
    _declare_original_weak_notes(game, (word, 4))
    prepared = _PREPARE(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


def _declare_original_weak_notes(game, words):
    """Supply the source's original literal and weak-positive component inputs.

    Args:
        game: Genuine two-player boundary after the real R1/R2 departures.
        words: Independently specified Alice and Bob original R3 possibilities.
    """
    # These are inputs, never supplied support, duplicate or ready answers.
    # Each weak record keeps its own original-card dependency for both observers.
    state, bank = game.state, game.state.clues
    group = int(bank.count[0])
    originals = jnp.asarray((2, 7), jnp.int32)
    masks = jnp.asarray(words, jnp.uint32)
    slots = slice(group, group + 2)
    bank = bank.replace(count=bank.count.at[0].set(group + 2),
        accepted=bank.accepted.at[0, :, slots].set(True),
        touched_card_ids=bank.touched_card_ids.at[0, slots, 0].set(originals),
        touch_masks=bank.touch_masks.at[0, :, slots, 0].set(masks),
        touch_strength=bank.touch_strength.at[0, :, slots, 0].set(jnp.uint8(1)),
        touch_dependencies=bank.touch_dependencies.at[0, :, slots, 0].set(
            provenance.card_bits(originals)))
    allowed = ((masks[:, None] >> jnp.arange(25, dtype=jnp.uint32)) & 1) != 0
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, jnp.arange(2), 1].set(allowed))
    game.state = state.replace(clues=bank,
        literal_masks=state.literal_masks.at[0, originals].set(masks),
        literal_positive=state.literal_positive.at[0, originals].set(True))
