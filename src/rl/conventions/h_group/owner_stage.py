"""Reuse chronological lane closure for the final owner projections."""

from types import SimpleNamespace

import jax.numpy as jnp

from . import join_kernel, round_kernel
from .matching_kernel import union


class _Support:
    """Read factual or independent Grounded words for this group only."""

    def __init__(self, frame, accepted):
        """Keep the original evidence frame with its qualification."""
        # The same owner can have accepted and rejected groups.
        self.frame = frame
        self.accepted = accepted

    def __getitem__(self, index):
        """Apply the original projection premises before reading any card."""
        # Rejected clues must never borrow a convention restriction.
        return jnp.where(self.accepted, self.frame.support[index], self.frame.ground[index])


class _Factual:
    """Guard useful-copy promises independently of ordinary physical counts."""

    def __init__(self, field, accepted):
        """Retain the existing promise field and its acceptance flag."""
        # Physical constraints always remain available.
        self.field = field
        self.accepted = accepted

    def __getitem__(self, index):
        """Withdraw promises when the original observer rejected this clue."""
        # Preserve the original Boolean or unsigned word representation.
        value = self.field[index]
        return jnp.where(self.accepted, value, jnp.zeros_like(value))


def close(frame, ledger, row, key, focus, accepted):
    """Close all original interpretations through the existing stage kernel.

    Args:
        frame: Final owner support, physical counts and current hand positions.
        ledger: Original live Play and Save readings.
        row: The current program's private owner.
        key: Physical game, observer and original chronological group ID.
        focus: Original stable card ID.
        accepted: Whether to read factual rather than independent premises.

    Returns:
        Original local domains and compatibility in register lane order.
    """
    # Reuse exactly the same adjustable positions for either evidence source.
    view = SimpleNamespace(support=_Support(frame, accepted), proof=frame.proof,
                           scope=frame)
    closure = frame.closure
    if closure is None:
        # Only a connected reading needs the two concealed hands. Use the
        # same positions and capacities as the earlier chronological pass.
        scope = frame.qualified[0]
        reader = SimpleNamespace(scope=scope, support=frame.support,
                                 observer=round_kernel._Constant(key[1]))
        closure = round_kernel._closure(reader, row, round_kernel._capacities(scope, row))

    slots = frame.slots
    group = ledger.geometry
    state = join_kernel._initial(view, closure, row)
    bit = jnp.uint32(1) << (focus & 31).astype(jnp.uint32)
    proof = (jnp.where((focus >= 0) & (focus < 32), bit, 0),
             jnp.where(focus >= 32, bit, 0))
    outside = join_kernel._outside(view, row, slots, state, group, key, proof)
    data = join_kernel._operands(view, row, closure, slots, group, key, outside)
    data.strong = _Factual(closure.strong, accepted)
    data.once = _Factual(closure.external_once, accepted)
    data.twice = _Factual(closure.external_twice, accepted)
    local, possible = join_kernel.readings(
        view, row, closure, slots, group, key, ledger.saves, state, data)

    # An already empty visible domain precludes every original interpretation.
    cards = jnp.arange(32)
    positions = jnp.minimum(cards, 19)
    external = (cards < 20) & (frame.cards[row, positions] >= 0)
    external &= ~frame.hidden[row, positions]
    invalid = external & (view.support[row, positions] == 0)
    return local, possible & (union(invalid.astype(jnp.uint32), 0) == 0)


def domains(frame, row, group, positions):
    """Read alternative domains without publishing an intermediate hand.

    Args:
        frame: Immutable owner premises and concealed inverse map.
        row: Current owner position.
        group: Original closed alternatives and their first eight domains.
        positions: Positions indexed by one or all original alternatives.

    Returns:
        Exact local identity masks for every requested alternative and position.
    """
    # Only Save alternatives keep a visible focus pin after local conditioning.
    slot = frame.slots[row, positions]
    support = jnp.where(group.accepted, frame.support[row, positions],
                        frame.ground[row, positions])
    here = (group.focus >= 0) & (frame.cards[row, positions] == group.focus)
    result = jnp.where(here & ~group.play[:, None],
                       support & group.identity[:, None], support)
    for index, words in enumerate(group.local):
        result = jnp.where(slot == index, words[:, None], result)
    return result
