# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep retired original-source identity evidence separate from trusted answers."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records, support_lanes


def original_group(completed, retired, enabled, answered_by):
    """Declare two original Play alternatives with distinct supplier chains.

    Args:
        completed: Whether the original Red2 stage already has public completion.
        retired: Whether that stage's useful response obligation has ended.
        enabled: Original candidate-position membership, independent of current slots.
        answered_by: Actual stable card ID that completed the public Red2 stage.

    Returns:
        Current immutable Play routes and empty Save routes for one local group.
    """
    # These component premises are not claimed to come from a played history.
    # Red3 originally used Alice3; White3 still waits for originals19 then2.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(2).at[1].set(17),
        empty.alive.at[:2].set(True),
        empty.stage_identity_masks.at[0, 0].set(1 << 1)
        .at[1, 0].set(1 << 15).at[1, 1].set(1 << 16),
        empty.stage_roles.at[0, 0].set(3).at[1, :2].set(1),
        empty.candidate_ids.at[0, 0, 0].set(3)
        .at[1, 0, 0].set(19).at[1, 1, 0].set(2),
        empty.conditional,
    )

    # Progress never changes which original card supplied the identity relation.
    routes = routes.replace(
        done=routes.done.at[0, 0].set(completed),
        stage_retired=routes.stage_retired.at[0, 0].set(retired),
        candidate_enabled=routes.candidate_enabled.at[0, 0].set(enabled),
        fulfilled_by=routes.fulfilled_by.at[0, 0].set(answered_by),
    )
    return routes, records.empty_save_routes(())


def projected_group(routes, saves, original_reveal, replacement_reveal):
    """Read this original group through the actual bounded lane consumer.

    Args:
        routes: Declared original Play alternatives and their public progress.
        saves: Separate empty Save alternatives belonging to this same group.
        original_reveal: Public identity of original3, or -1 while unrevealed.
        replacement_reveal: Public identity of unrelated replacement31, or -1.

    Returns:
        Actual lane views and their supported focus-identity union.
    """
    # Only the surviving focus10 and White suppliers19/2 remain in this scope.
    # A reveal of replacement31 cannot become original candidate3's evidence.
    cards = jnp.asarray((10, 19, 2), jnp.int32)
    words = jnp.asarray(((1 << 2) | (1 << 17), 1 << 15, 1 << 16), jnp.uint32)
    revealed = jnp.full((50,), -1, jnp.int8).at[3].set(original_reveal)
    revealed = revealed.at[31].set(replacement_reveal)
    playable = sum(1 << identity for identity in (2, 5, 10, 15, 20))
    views = support_lanes.group_views(
        routes, saves, 10, cards, revealed, words,
        jnp.zeros((3, 2), jnp.uint32), jnp.zeros(3, jnp.bool_),
        jnp.ones(3, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32((1 << 0) | (1 << 1)), jnp.uint32(playable),
    )
    union = provenance.union(jnp.where(views.possible, views.domains[:, 0], 0), 0)
    return views, int(union)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("completed", "retired", "enabled", "answered_by", "original_reveal",
     "replacement_reveal", "red_possible", "focus_word"),
    (
        (True, True, 1, 18, 1, -1, True, 131076),
        (True, True, 1, 18, 6, -1, False, 131072),
        (True, True, 1, 18, -1, -1, False, 131072),
        (True, True, 1, 18, -1, 1, False, 131072),
        (False, True, 1, 18, 1, -1, False, 131072),
        (True, False, 1, 18, 1, -1, False, 131072),
        (True, True, 0, 18, 1, -1, False, 131072),
        (True, True, 1, 3, 1, -1, True, 131076),
    ),
    ids=("revealed-original", "wrong-original", "unrevealed-original",
         "replacement-only", "incomplete-stage", "unretired-stage",
         "disabled-original", "original-completion"),
)
def test_retired_external_completion_requires_the_original_identity(
        completed, retired, enabled, answered_by, original_reveal,
        replacement_reveal, red_possible, focus_word):
    """Preserve a proved original relation without selecting its focus meaning.

    Args:
        completed: Supplied public stage-completion flag.
        retired: Supplied stage-obligation retirement flag.
        enabled: Supplied original membership bit.
        answered_by: Original or external actual answering stable card ID.
        original_reveal: Independently worked public reveal for original3.
        replacement_reveal: Independently worked reveal for unrelated replacement31.
        red_possible: Required compatibility of the original Red3 interpretation.
        focus_word: Literal expected union, R3|W3 or W3, never Red3 alone.
    """
    # This is the declared-record counterpart of the genuine this fixture regression.
    # It does not manufacture a trusted answer from Alice's later failed play.
    routes, saves = original_group(completed, retired, enabled, answered_by)
    views, union = projected_group(routes, saves, original_reveal, replacement_reveal)

    assert views.possible[:2].tolist() == [red_possible, True]
    assert not views.possible[2:].any()
    assert union == focus_word
