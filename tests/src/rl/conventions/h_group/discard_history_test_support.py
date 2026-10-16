"""Declare original discard premises beside genuine public card histories."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import authority, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, record_support,
    retained_clue_test_support, scenario_support,
)


def set_literal_hand(game, owner, words, positive=()):
    """Supply the source's explicit ordinary knowledge and positive marks.

    Args:
        game: Genuine authority with the original supplied physical hand.
        owner: Current physical hand owner.
        words: Explicit source unary words, each including its actual card face.
        positive: Positions having the source's earlier positive rank literal.
    """
    # These ordinary component premises are inputs, not inferred hidden faces.
    # Both matching inputs and public marks describe the same original slots.
    words = jnp.asarray(words, jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    marked = jnp.asarray(tuple(slot in positive for slot in range(5)))
    cards = game.state.hand_card_ids[0, owner]
    ranks = tuple((int(word) & -int(word)).bit_length() - 1 for word in words)
    flags = jax.nn.one_hot(jnp.asarray(ranks) % 5, 5) * marked[:, None]
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, owner].set(
            ((words[:, None] & bits) != 0).astype(game.authority.card_knowledge.dtype)),
        ranks_revealed=game.authority.ranks_revealed.at[0, owner].set(
            flags.astype(game.authority.ranks_revealed.dtype)))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, cards].set(words),
        literal_positive=game.state.literal_positive.at[0, cards].set(marked))


def add_original_touch(game, card, word, *, strong=False):
    """Insert an explicitly supplied original touch through the current plan seam.

    Args:
        game: Current original component records and physical geometry.
        card: Held original card receiving this independent positive meaning.
        word: Supplied same-rank alternatives for that one original.
        strong: Whether the source supplies a separate useful-copy promise.
    """
    # Reuse the ordinary typed plan constructor while naming the actual owner
    # and original ID. Its own card dependency prevents accidental self-donation.
    owner, slot = assertion_support.card_location(game.state, card)
    words = jnp.zeros(5, jnp.uint32).at[slot].set(word)
    strength = jnp.zeros(5, jnp.uint8).at[slot].set(2 if strong else 1)
    plan = record_support.touch_only_plan(game.state, words, strength)
    touched = jnp.full((1, 5), -1, jnp.int32).at[0, slot].set(card)
    dependencies = jnp.broadcast_to(provenance.card_bits(touched)[:, None], (1, 2, 5, 2))
    plan = plan.replace(giver=jnp.asarray([1 - owner]), target=jnp.asarray([owner]),
        kind=jnp.ones(1, jnp.int8),
        value=jnp.asarray([((word & -word).bit_length() - 1) % 5], jnp.int8),
        touched_card_ids=touched, touch_dependencies=dependencies)
    game.state = records.insert(game.state, plan, jnp.asarray([True]))


def independent_sources_after_public_blue_one(word, mixed, unrelated_strong):
    """Earn public Blue1 before declaring the original independent weak pair.

    Args:
        word: Original weak1025 or widened1057 source alternatives.
        mixed: Bob's physical originals are R1/G1 rather than R1/R1.
        unrelated_strong: Retain the separate original Alpha2 R3 useful promise.

    Returns:
        Actual Alpha boundary before her independent public-Trash B1 discard.
    """
    # A real last-slot B1 play earns Blue1 while retaining Alpha0/1/2 and Bob5/6.
    # The unrelated W3 draw restores the source's exact current physical hand.
    game = scenario_support.Scenario(2, {
        0: (0, 20, 2, 7, 20), 1: (0, 10 if mixed else 0, 6, 16, 21)},
        draws=(17, 1, 1))
    played = game.advance(9)
    assert played.capacity_overflow.tolist() == played.unresolved.tolist() == [False]
    players, actions, legal = clue_rule_test_support._clue_request(game, 14)
    clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                Topology.standard(players))
    assert (int(clue.giver[0]), int(clue.target[0]), int(clue.kind[0]), int(clue.value[0])) == (1, 0, 0, 4)
    assert clue.touched_card_ids.tolist() == [[-1, 1, -1, -1, -1]]
    filler = game.advance(14)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 0, 0, 1]]

    # The source separately supplies these earlier ordinary and weak meanings.
    # Its later-phase premise makes no claim that the incidental clue ended it.
    set_literal_hand(game, 0, (1025, 1 << 20, 4, 1 << 7, 1 << 17),
                     (0, 1, 2) if unrelated_strong else (0, 1))
    set_literal_hand(game, 1, (word, word, 1 << 6, 1 << 16, 1 << 21), (0, 1))
    game.state = game.state.replace(early_game=jnp.zeros((1, 2), jnp.bool_))
    for card in (5, 6):
        add_original_touch(game, card, word)
    if unrelated_strong:
        add_original_touch(game, 2, 4, strong=True)
    retained_clue_test_support.refresh(game)
    return game
