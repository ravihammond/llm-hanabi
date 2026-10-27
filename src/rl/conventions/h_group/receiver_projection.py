"""Project rejected clue beliefs without adding a deduction or source engine."""

import jax
import jax.numpy as jnp

from . import hsm_types, provenance


INCOMPLETE_FOCUS = 1
INCOMPLETE_PRIORITY = 2


def empty(shape):
    """Allocate a receiver overlay for the requested owner-card shape.

    Args:
        shape: Existing owner-card output dimensions.

    Returns:
        Empty focus, independent side, and uncertainty fields.
    """
    # A zero focus word leaves the factual domain available to decision readers.
    words = jnp.zeros(shape, jnp.uint32)
    return hsm_types.ReceiverOverlay(
        words, jnp.zeros(shape + (4,), jnp.uint32), words,
        jnp.zeros(shape, jnp.uint8))


def condition(receiver, grounded):
    """Restrict cached receiver words by a candidate's literal information.

    Args:
        receiver: Existing overlay after prospective response processing.
        grounded: Already-computed conditioned owner Grounded words.

    Returns:
        The filtered overlay, retaining unresolved interactions and priorities.
    """
    # Literals only remove possibilities. Independent side words stay separate
    # from reservations, so the decision reader can release a corrected focus.
    domains = receiver.focus_domains & grounded
    excluded = (receiver.focus_domains != 0) & (domains == 0)
    keep = jnp.where(excluded, jnp.uint8(255 ^ INCOMPLETE_FOCUS), jnp.uint8(255))
    return receiver.replace(
        focus_domains=domains,
        focus_roles=receiver.focus_roles & grounded[..., None],
        side_beliefs=receiver.side_beliefs & grounded,
        uncertainty=receiver.uncertainty & keep)


def _focus_words(bank, index):
    """Read possible focus meanings separately from unsupported connections.

    Args:
        bank: Original retained records, without factual admission masking.
        index: Shared game, observer, and original group coordinates.

    Returns:
        Compatible identity words, four active focus roles, and unknown words.
    """
    # Rejected connectors remain uncertainty. They cannot gain a response role
    # merely because their original focus is still literally possible.
    play = jax.tree.map(lambda value: value[index], bank.play_routes)
    save = jax.tree.map(lambda value: value[index], bank.save_routes)
    # A lower focus can share a conditional window for its own identity. That
    # identity is still an immediate reading, not a missing prerequisite.
    connected = jnp.any((play.stage_identity_masks & ~play.identity_masks[..., None]) != 0, -1)
    play_words = provenance.union(jnp.where(play.alive, play.identity_masks, 0), 0)
    save_words = provenance.union(jnp.where(save.alive, save.identity_masks, 0), 0)
    unknown = bank.unresolved_focus_masks[index]
    unknown |= provenance.union(jnp.where(play.alive & connected, play.identity_masks, 0), 0)
    active_play = provenance.union(jnp.where(play.alive & ~play.retired, play.identity_masks, 0), 0)
    active_save = save.alive & ~save.retired
    save_roles = provenance.union(jnp.where(
        active_save[:, None] & (save.kinds[:, None] == jnp.arange(3, 6)),
        save.identity_masks[:, None], 0), 0)
    return play_words | save_words | unknown, jnp.concatenate((active_play[None], save_roles)), unknown


def _side_words(current, bank, index, scope, targets, admitted):
    """Keep independent side positivity after its original focus is corrected.

    Args:
        current: Overlay accumulated from earlier original clue groups.
        bank: Immutable original clue records.
        index: Shared game, observer, and original group coordinates.
        scope: Masked Grounded words and current Stable Card IDs.
        targets: Current owner-card positions requested by this projection.
        admitted: Whether this rejected clue has a receiver interpretation.

    Returns:
        Independent side words with replacements and literal exclusions removed.
    """
    # Stable IDs preserve the original side while keeping its replacement out.
    game, _, group = index
    touched = bank.touched_card_ids[game, group]
    here = (scope.cards[targets, None] == touched[None]) & (touched[None] >= 0)
    here &= scope.owned[targets, None] & admitted
    words = provenance.union(jnp.where(here, bank.touch_belief_masks[index][None], 0), -1)
    return current.side_beliefs | (words & scope.ground[targets])


def _priority_unknown(bank, index, scope, targets, unknown):
    """Retain possible blind-response priority when its geometry is unsupported.

    Args:
        bank: Immutable original giver and recipient seats.
        index: Shared game, observer, and original group coordinates.
        scope: Current modeled-owner membership and public card positions.
        targets: Requested current owner-card positions.
        unknown: Whether a compatible unsupported focus reading remains.

    Returns:
        Priority uncertainty on intervening owners, without naming a responder.
    """
    # The cheap model does not select an original blind card or invent a duty.
    game, _, group = index
    hand = bank.touched_card_ids.shape[-1]
    players = scope.cards.shape[0] // hand
    owner = jnp.argmax(scope.owned) // hand
    giver, target = bank.giver[game, group], bank.target[game, group]
    distance = (owner - giver) % players
    between = (distance > 0) & (distance < (target - giver) % players)
    return scope.owned[targets] & unknown & between


def add_group(current, bank, game, observer, group, scope, targets):
    """Add one rejected clue's unary receiver interpretation to owner output.

    Args:
        current: Overlay accumulated in the existing chronological projection.
        bank: Original records shared by the current observer's owner scopes.
        game: Original game index in this bank.
        observer: Original observer index in this bank.
        group: Original chronological group index.
        scope: Already-masked Grounded and public premises for this owner.
        targets: Current positions of the owner cards requested by the caller.

    Returns:
        Updated overlay without changing factual domains or supplier evidence.
    """
    # Factual projection keeps accepted groups. This small packet adds only
    # rejected interpretations, using no intermediate semantic conclusions.
    index = game, observer, group
    admitted = bank.interpreted[index] & ~bank.accepted[index]
    live = admitted & ~bank.belief_retired[index]
    focus = bank.focus_card_ids[index]
    present = (scope.cards == focus) & (focus >= 0)
    ground = provenance.union(jnp.where(present, scope.ground, 0), 0)
    words, roles, unknown = _focus_words(bank, index)
    words &= ground
    roles &= ground & ~scope.dead
    here = present[targets] & scope.owned[targets] & live & (words != 0)
    previous = current.focus_domains
    joined = jnp.where(previous != 0, previous & words, words)
    conflict = here & (previous != 0) & (joined == 0)
    domains = jnp.where(here, joined, previous)
    focus_roles = current.focus_roles | jnp.where(here[:, None], roles[None], 0)
    focus_roles &= domains[:, None]
    uncertain = current.uncertainty | jnp.where(
        conflict | (here & ((unknown & ground) != 0)), jnp.uint8(INCOMPLETE_FOCUS), jnp.uint8(0))
    priority = _priority_unknown(bank, index, scope, targets, live & ((unknown & ground) != 0))
    uncertain |= jnp.where(priority, jnp.uint8(INCOMPLETE_PRIORITY), jnp.uint8(0))
    sides = _side_words(current, bank, index, scope, targets, admitted)
    return hsm_types.ReceiverOverlay(domains, focus_roles, sides, uncertain)
