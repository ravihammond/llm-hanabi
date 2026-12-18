# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Exercise original candidate order before a Finesse reservation is shared."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import finesse_words, records, stage_words, window_words


@pytest.mark.jax
def test_packed_membership_keeps_all_five_positions_independent():
    """Every five-bit enable mask must address the exact original labels."""
    # Include the boundary between the two proof words and repeat the last ID.
    labels = [1, 32, 33, 50, 50]
    cards = jnp.uint32(sum(label << (6 * i) for i, label in enumerate(labels)))
    enabled = window_words.enabled_fields(jnp.arange(32, dtype=jnp.uint32))
    for label in (0, 1, 31, 32, 33, 49, 50):
        same = window_words.matches(cards, jnp.uint32(label))
        expected = [
            sum(1 << (6 * i) for i, value in enumerate(labels)
                if value == label and flags & (1 << i))
            for flags in range(32)
        ]
        np.testing.assert_array_equal(same & enabled, expected)


@pytest.mark.jax
def test_competing_finesse_stages_keep_repeated_ids_until_after_the_cursor():
    """A duplicate is ambiguous until the earlier occurrence has passed."""
    # The fifth position matches the focus. The fourth repeats it. Two
    # competing stages make the first call use the complete calculation.
    rows = records.empty_play_routes((1, 1, 2))
    index = (0, 0, slice(None), 0, 0)
    ids = jnp.asarray([0, 31, 32, 49, 49], jnp.int8)
    rows = rows.replace(
        conditional=rows.conditional.at[index].set(True),
        stage_roles=rows.stage_roles.at[index].set(3),
        candidate_ids=rows.candidate_ids.at[index].set(ids),
        candidate_enabled=rows.candidate_enabled.at[index].set(31),
        stage_identity_masks=rows.stage_identity_masks.at[index].set(1 << 24),
    )
    lookup = jnp.zeros((1, 1, 50), jnp.uint32).at[0, 0, 49].set(1 << 24)
    alive = rows.alive.at[0, 0, :, 0].set(True)
    focus = jnp.array([[49]])
    old_focus = jnp.zeros((1, 1, 2), jnp.int32)

    def pending(routes, possible=True):
        """Check whether either original group still protects the focus."""
        # A suppressed query has no effect on the selected reservation.
        packed = stage_words.pack(routes)
        return finesse_words.pending(
            packed, old_focus, alive, focus, lookup, jnp.array([[possible]]))

    assert not pending(rows).item()
    advanced = rows.replace(cursor=rows.cursor.at[0, 0, 1, 0, 0].set(4))
    assert pending(advanced).item()
    assert not pending(advanced, False).item()
    retired = advanced.replace(stage_retired=rows.stage_retired.at[0, 0, 1, 0, 0].set(True))
    assert not pending(retired).item()
