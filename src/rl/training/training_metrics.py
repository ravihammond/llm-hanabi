"""Advance compiled optimisation blocks with bounded selected statistics."""

import jax


def advance_updates(iteration, metrics, state, count):
    """Advance one policy through a full or short compiled block.

    Args:
        iteration: Pure rollout and optimisation operation.
        metrics: Static selection controlling the fixed-size carry.
        state: Policy and game state with the completed update count.
        count: Dynamic block length supplied by the host.

    Returns:
        Final state and compact contributions to the current report.
    """

    # A dynamic limit lets the final short block reuse the same executable.
    def advance(index, carry):
        """Accumulate one learning iteration without storing previous outputs.

        Args:
            index: Position in this block.
            carry: Current learner state and totals.

        Returns:
            Updated state and totals for the next iteration.
        """
        # The global update counter belongs to the learner and survives restarts.
        del index
        current, totals = carry
        updated, values = iteration(current)
        return updated, metrics.combine(totals, values)

    return jax.lax.fori_loop(0, count, advance, (state, metrics.empty()))
