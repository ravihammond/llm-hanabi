"""Keep one tentative connection relative to its original observer and owner."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology


def _rotated_original_premises(color_shift, seat_shift):
    """Rotate the original copy-consistent deal, public stacks and clue meanings.

    Args:
        color_shift: Original cyclic color change preserving ranks and copies.
        seat_shift: Original cyclic seat change preserving the response order.

    Returns:
        Physical identities, public counts, heights and the original native bank.
    """
    # Source connection_perspectives115 supplies these retained alternatives.
    # This component checks their real readers; it does not claim admission.
    original = ((4, 6, 21, 1), (7, 13, 23, 18), (3, 2, 17, 16),
                (8, 14, 24, 19), (9, 12, 22, 5))
    actual = np.empty((5, 4), np.int32)
    for seat, hand in enumerate(original):
        actual[(seat + seat_shift) % 5] = [
            ((identity // 5 + color_shift) % 5) * 5 + identity % 5
            for identity in hand]
    heights = np.roll(np.asarray((1, 0, 2, 2, 0)), color_shift)
    played = np.concatenate([np.arange(5 * color, 5 * color + height)
                             for color, height in enumerate(heights)])
    counts = np.tile((3, 2, 2, 2, 1), 5) - np.bincount(played, minlength=25)
    assert played.size == 5
    assert np.all(np.bincount(actual.reshape(-1), minlength=25) <= counts)
    bank = _original_future_meanings(color_shift, seat_shift)
    return actual.reshape(-1), counts, heights, bank


def _original_future_meanings(color_shift, seat_shift):
    """Retain a delayed Red-like Three beside its directly ready White-like Three.

    Args:
        color_shift: Original cyclic offset for both focus meanings.
        seat_shift: Original cyclic offset for all stable-card owners.

    Returns:
        One native accepted clue group with its original tentative supplier.
    """
    # Only the delayed alternative requests this original Finesse. The ready
    # sibling supplies the essential counterexample to an unconditional duty.
    supplier, recipient = seat_shift, (seat_shift + 2) % 5
    bank = records.empty(1, Topology.standard(5))
    route = records.empty_play_routes((1, 5))
    identities = (5 * color_shift + 2, 5 * ((color_shift + 3) % 5) + 2)
    route = records.make_play_routes(
        route.identities.at[..., :2].set(jnp.asarray(identities, jnp.int8)),
        route.alive.at[..., :2].set(True),
        route.stage_identity_masks.at[..., 0, 0].set(1 << (5 * color_shift + 1)),
        route.stage_roles.at[..., 0, 0].set(3),
        route.candidate_ids.at[..., 0, 0, 0].set(supplier * 4 + 3), route.conditional)
    stored = jax.tree.map(lambda old, new: old.at[:, :, 0].set(new), bank.play_routes, route)
    return bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set((supplier - 1) % 5),
        target=bank.target.at[0, 0].set(recipient),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(recipient * 4 + 2),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=stored)


def _original_masked_scope(premises, observer, owner):
    """Hide exactly the observer and modeled owner's hands from this reader.

    Args:
        premises: Original physical identities, public counts, stacks and bank.
        observer: Actual reader of the supplied retained relationship.
        owner: Player whose current hand that observer is modeling.

    Returns:
        Current scope inputs with independently masked visible identities.
    """
    # Visible cards consume physical copies but cannot reveal either hidden
    # hand. The old rank-three literal belongs only to the original focus.
    actual, counts, heights, bank = premises
    cards = jnp.arange(20, dtype=jnp.int32)
    hidden = (np.arange(20) // 4 == observer) | (np.arange(20) // 4 == owner)
    capacity = counts - np.bincount(actual[~hidden], minlength=25)
    focus = int(bank.focus_card_ids[0, observer, 0])
    word = int(bank.play_routes.masks[0, observer, 0])
    raw = jnp.full(20, (1 << 25) - 1, jnp.uint32).at[focus].set(word)
    concrete = jnp.uint32(1) << jnp.asarray(actual, jnp.uint32)
    available = sum(1 << identity for identity, count in enumerate(capacity) if count > 0)
    ground = jnp.where(jnp.asarray(hidden), jnp.uint32(available), concrete)
    dead = sum((1 << (5 * color + rank)) for color, height in enumerate(heights)
               for rank in range(height))
    playable = sum(1 << (5 * color + int(height)) for color, height in enumerate(heights))
    proof = jnp.zeros((20, 2), jnp.uint32)
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, ground,
        jnp.zeros(20, jnp.uint32).at[focus].set(word), cards == focus, proof,
        jnp.asarray(hidden), cards // 4 == owner, jnp.asarray(capacity, jnp.int32),
        jnp.uint32(dead), jnp.uint32(playable), provenance.card_bits(cards))


@jax.jit
def _actual_future_group_facts(bank, observer, scope):
    """Read local support and semantic laws without supplying expected notes.

    Args:
        bank: The original accepted group shared across observer controls.
        observer: Current observer's own retained record row.
        scope: Correctly hidden original reader and public copy premises.

    Returns:
        Actual semantic roles, responses and independently certified sources.
    """
    # Each consumer reads the same necessary local alternatives. No convenient
    # whole-game interpretation or concealed physical assignment is selected.
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, bank, 0, observer, scope)
    roles, ready, _ = scope_records.project_clues(
        support, proof, sources, bank, 0, observer, scope)
    return roles, ready, sources.masks


@pytest.mark.jax
@pytest.mark.parametrize("color_shift,seat_shift", ((0, 0), (1, 3), (2, 2)),
                         ids=("red-white", "yellow-blue", "green-red"))
def test_future_finesse_keeps_all_original_observer_and_seat_controls(color_shift, seat_shift):
    """Keep all three rotations and both visible-focus observers.

    Args:
        color_shift: Original Red/White, Yellow/Blue or Green/Red identity pair.
        seat_shift: Original supplier seat0,3 or2 in unchanged clockwise order.
    """
    # The supplier and outside observer see the ready physical focus, so neither
    # can infer a blind duty or a new identity certificate on the supplier.
    premises = _rotated_original_premises(color_shift, seat_shift)
    bank, supplier, recipient = premises[3], seat_shift, (seat_shift + 2) % 5
    original = supplier * 4 + 3
    for observer in (supplier, (supplier + 3) % 5):
        scope = _original_masked_scope(premises, observer, supplier)
        roles, ready, sources = _actual_future_group_facts(bank, observer, scope)
        assert int(roles[original, 2]) == int(ready[original, 2]) == 0
        assert int(sources[original]) == 0

    # The recipient cannot see their own focus. Its two original possible Play
    # meanings survive together without creating combinations with other clues.
    scope = _original_masked_scope(premises, recipient, recipient)
    roles, _, _ = _actual_future_group_facts(bank, recipient, scope)
    expected = (1 << (5 * color_shift + 2)) | (1 << (5 * ((color_shift + 3) % 5) + 2))
    assert int(roles[recipient * 4 + 2, 0]) == expected
