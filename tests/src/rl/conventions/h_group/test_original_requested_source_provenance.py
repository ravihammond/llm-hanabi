"""Keep original requested-card readers distinct from their modeled owners.

This fixture supplies runtime card registries, rather than a public history. Fresh
native component groups retain that provenance without old omission jobs, wave
coordinates, or a claim that replacements inherit prior supplier obligations.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    clue_sources, knowledge, matching, provenance, records, scope_records,
)
from tests.src.rl.conventions.h_group import record_support


def _original_requested_source_inputs(cards, observer, target_owner, slot):
    """Declare current local alternatives around one original requested card.

    Args:
        cards: One original three-hand registry, including any changed IDs.
        observer: Actual observer whose SELF hand supplies the candidate.
        target_owner: Distinct modeled owner of the requested original card.
        slot: Original requested target slot, also used to challenge SELF confusion.

    Returns:
        Native state, actual unary producer facts, physical words and donor slot.
    """
    # The SELF donor and foreign focus share a slot number, never a stable ID.
    # A visible Red2 selects Red1; a concealed Red2/Yellow2 keeps both meanings.
    state = record_support.prepared_state(3).replace(hand_card_ids=cards[None])
    donor, focus = int(cards[observer, slot]), int(cards[target_owner, slot])
    bank, old = state.clues, state.clues.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, observer, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, observer, 0, :2].set(True),
        old.stage_identity_masks.at[0, observer, 0, :2, 0].set(jnp.asarray((1, 32), jnp.uint32)),
        old.stage_roles.at[0, observer, 0, :2, 0].set(2),
        old.candidate_ids.at[0, observer, 0, :2, 0, 0].set(donor), old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, observer, 0].set(focus),
        accepted=bank.accepted.at[0, observer, 0].set(focus >= 0), play_routes=routes)
    literal = state.literal_masks.at[0, donor].set(33)
    if focus >= 0:
        literal = literal.at[0, focus].set(66)
    state = state.replace(clues=bank, literal_masks=literal)
    base = knowledge._base_facts(state, jnp.asarray(((observer,),), jnp.int32))

    # Independent visible cards use a copy-consistent rank-per-seat deal. The
    # requested current focus is Red2; absent slots carry no physical identity.
    identities = jnp.asarray(
        tuple(color * 5 + rank for rank in range(3) for color in range(5)), jnp.uint32)
    physical = (jnp.uint32(1) << identities).at[target_owner * 5 + slot].set(jnp.uint32(2))
    physical = jnp.where(cards.reshape(-1) >= 0, physical, jnp.uint32(0))
    return state, base, physical, observer * 5 + slot


def _original_modeled_owner_sources(state, base, physical, observer, owner):
    """Produce one owner's original sources using its own concealed geometry.

    Args:
        state: Current native record and original-card registry inputs.
        base: Original unary facts from the same actual observer.
        physical: Independently supplied visible physical card words.
        observer: Actual observer whose hand is always concealed.
        owner: Modeled owner whose own hand must also remain concealed.

    Returns:
        Current immutable scope, actual supported words and source packets.
    """
    # Visible originals pay their standard physical copies before the shared
    # ordinary calculation. Both concealed hands retain their own literal words.
    cards = state.hand_card_ids[0].reshape(-1)
    seats = jnp.repeat(jnp.arange(3), 5)
    hidden = ((seats == observer) | (seats == owner)) & (cards >= 0)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    visible = ~hidden & (cards >= 0)
    consumed = jnp.sum(visible[:, None] & ((physical[:, None] & bits) != 0), axis=0)
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32) - consumed
    ordinary = matching.support(base.raw[0, 0], hidden, capacity)
    assert bool(ordinary.feasible)
    ground = jnp.where(hidden, ordinary.masks, physical)
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], base.raw[0, 0], ground,
        base.positive[0, 0], base.strong[0, 0], base.dependencies[0, 0],
        hidden, seats == owner, capacity, jnp.uint32(0), jnp.uint32(1082401),
        provenance.card_bits(cards))
    assert scope.raw.dtype == scope.ground.dtype == scope.playable.dtype == jnp.uint32
    support, _, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, state.clues, 0, observer, scope)
    return scope, support, sources


def _original_owner_source_windows(state, base, physical, observer, target_owner):
    """Import the same SELF proof into concealed and visible target frames.

    Args:
        state: Current native group and original registry inputs.
        base: Original actual observer's prepared unary facts.
        physical: Independent physical reader words for all occupied cards.
        observer: Actual SELF owner supplying the original source proof.
        target_owner: Different modeled owner who conceals its requested card.

    Returns:
        SELF scope/support/proof, foreign scope, blocked window and visible control.
    """
    # Every modeled owner reads the same actual SELF packet. Only the owner
    # concealing its original physical reader must reject that imported proof.
    own, support, source = _original_modeled_owner_sources(
        state, base, physical, observer, observer)
    foreign, words, previous = _original_modeled_owner_sources(
        state, base, physical, observer, target_owner)
    imported = knowledge.import_self_sources(previous, source, own.owned, clue_sources.empty(15))
    blocked = scope_records.window_readers(words, imported, foreign)
    control_owner = 3 - observer - target_owner
    control, words, previous = _original_modeled_owner_sources(
        state, base, physical, observer, control_owner)
    imported = knowledge.import_self_sources(previous, source, own.owned, clue_sources.empty(15))
    visible = scope_records.window_readers(words, imported, control)
    return own, support, source, foreign, blocked, visible


@pytest.mark.jax
@pytest.mark.parametrize("changed", (False, True), ids=("original-ids", "new-ids-and-absent"))
def test_original_requested_sources_keep_foreign_card_provenance_across_owners(changed):
    """Retain the original requests and changed-ID/absent-card controls.

    Args:
        changed: Replace original7/48 by37/5 and remove original4 when true.
    """
    # Preserve the exact two original registries. Retired interpretation holes
    # and wave coordinates do not become new tracker state or query schedules.
    original = jnp.asarray((
        ((11, 7, 3, 2, 0), (9, 8, 6, 1, 4), (19, 14, 13, 10, 12)),
        ((41, 17, 31, 21, 1), (8, 19, 39, 7, 4), (3, 2, 48, 11, 12))), jnp.int32)
    cards = original
    if changed:
        cards = cards.at[0, 0, 1].set(37).at[1, 2, 2].set(5).at[0, 1, 4].set(-1)
    targets = (37, 5, -1) if changed else (7, 48, 4)
    readers = ((0, 32), (32, 0), (0, 0)) if changed else ((128, 0), (0, 65536), (16, 0))
    requests = ((0, 2, 0, 1), (1, 0, 2, 2), (0, 0, 1, 4))
    for index, (game, observer, owner, slot) in enumerate(requests):
        state, base, physical, donor = _original_requested_source_inputs(
            cards[game], observer, owner, slot)
        own, support, source, foreign, blocked, visible = _original_owner_source_windows(
            state, base, physical, observer, owner)
        assert observer != owner
        assert int(state.hand_card_ids[0, owner, slot]) == targets[index]
        assert int(state.clues.focus_card_ids[0, observer, 0]) == targets[index]
        assert own.owned.reshape(3, 5)[:, slot].tolist() == [seat == observer for seat in range(3)]
        assert foreign.owned.reshape(3, 5)[:, slot].tolist() == [seat == owner for seat in range(3)]
        assert source.readers[donor].tolist() == list(readers[index])
        if targets[index] >= 0:
            assert int(source.masks[donor]) == 1 and bool(source.established[donor])
            assert not bool(provenance.intersects(source.readers[donor], own.bits[donor]))
            assert int(support[donor]) == int(visible[donor]) == 1
            assert int(blocked[donor]) == 33
        else:
            # The fresh absent request cannot borrow the old original4 reader.
            assert not bool(source.masks.any()) and not bool(source.readers.any())
            assert int(support[donor]) == int(blocked[donor]) == int(visible[donor]) == 33
    assert original[0, 0, 1].item() == 7
    assert original[1, 2, 2].item() == 48
    assert original[0, 1, 4].item() == 4
