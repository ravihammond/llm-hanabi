"""Project rejected clue beliefs without adding a deduction or source engine."""

import jax
import jax.numpy as jnp

from . import hsm_types, provenance


def empty(shape):
    """Allocate a receiver overlay for the requested owner-card shape.

    Args:
        shape: Existing owner-card output dimensions.

    Returns:
        Empty focus, independent side, and local withdrawal fields.
    """
    # A zero focus word leaves the factual domain available to decision readers.
    words = jnp.zeros(shape, jnp.uint32)
    return hsm_types.ReceiverOverlay(
        words, jnp.zeros(shape + (4,), jnp.uint32), words,
        jnp.zeros(shape, jnp.bool_), hsm_types.PromptPlayFacts(words, words, words))


def condition(receiver, grounded):
    """Restrict cached receiver words by a candidate's literal information.

    Args:
        receiver: Existing overlay after prospective response processing.
        grounded: Already-computed conditioned owner Grounded words.

    Returns:
        The filtered overlay with independent side history preserved.
    """
    # Literals only remove possibilities. Independent side words stay separate
    # from reservations, so the decision reader can release a corrected focus.
    domains = receiver.focus_domains & grounded
    return receiver.replace(
        focus_domains=domains,
        focus_roles=receiver.focus_roles & grounded[..., None],
        prompt_plays=receiver.prompt_plays.restrict(grounded),
        side_beliefs=receiver.side_beliefs & grounded)


def _focus_words(bank, index, possible):
    """Read surviving focus meanings without inventing unsupported connections.

    Args:
        bank: Original retained records, without factual admission masking.
        index: Shared game, observer, and original group coordinates.
        possible: Current compatibility from the existing Play-then-Save lanes.

    Returns:
        Compatible identity words and four active focus roles.
    """
    # Waiting remains a valid interpretation, but a disproved connection does
    # not. Reuse factual meanings' compatibility check without requiring the
    # supplier certificates that rejected clues cannot provide.
    play = jax.tree.map(lambda value: value[index], bank.play_routes)
    save = jax.tree.map(lambda value: value[index], bank.save_routes)
    play_possible = possible[:hsm_types.MAX_PLAY_ROUTES]
    save_possible = possible[hsm_types.MAX_PLAY_ROUTES:]
    play_words = provenance.union(jnp.where(play_possible, play.identity_masks, 0), 0)
    save_words = provenance.union(jnp.where(save_possible, save.identity_masks, 0), 0)
    active_play = provenance.union(jnp.where(play_possible & ~play.retired, play.identity_masks, 0), 0)
    active_save = save_possible & ~save.retired
    save_roles = provenance.union(jnp.where(
        active_save[:, None] & (save.kinds[:, None] == jnp.arange(3, 6)),
        save.identity_masks[:, None], 0), 0)
    return play_words | save_words, jnp.concatenate((active_play[None], save_roles))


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


def add_group(current, bank, game, observer, group, scope, targets, possible,
              prompt_plays):
    """Add one rejected clue's unary receiver interpretation to owner output.

    Args:
        current: Overlay accumulated in the existing chronological projection.
        bank: Original records shared by the current observer's owner scopes.
        game: Original game index in this bank.
        observer: Original observer index in this bank.
        group: Original chronological group index.
        scope: Already-masked Grounded and public premises for this owner.
        targets: Current positions of the owner cards requested by the caller.
        possible: Current compatibility from the existing Play-then-Save lanes.
        prompt_plays: Focus readiness and blockers from the same local lane rows.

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
    words, roles = _focus_words(bank, index, possible)
    words &= ground
    roles &= ground & ~scope.dead
    here = present[targets] & scope.owned[targets] & live & (words != 0)
    previous = current.focus_domains
    joined = jnp.where(previous != 0, previous & words, words)
    conflict = here & (previous != 0) & (joined == 0)
    withdrawn = current.withdrawn | conflict
    domains = jnp.where(withdrawn, 0, jnp.where(here, joined, previous))
    focus_roles = current.focus_roles | jnp.where(here[:, None], roles[None], 0)
    focus_roles &= domains[:, None]
    sides = _side_words(current, bank, index, scope, targets, admitted)
    # A current receiver meaning keeps its own readiness and counterexamples.
    selected = jax.tree.map(lambda previous, added: jnp.where(here, added, previous),
                            current.prompt_plays, prompt_plays)
    return hsm_types.ReceiverOverlay(
        domains, focus_roles, sides, withdrawn, selected.restrict(domains))
