"""Keep failed owner answers and independent source readers in their own scope."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    clue_sources, provenance, records, role_projection, scope_records,
    support_lanes,
)


def _declared_reader_scope():
    """Declare one hidden owner and one outer-hidden original source.

    Returns:
        Typed current reader inputs, independently supplied at this component seam.
    """
    # Original0 and focus1 belong to the modeled owner. Original5 is hidden
    # from the outer observer, whose independent source cannot inspect card0.
    cards = jnp.asarray((0, 1, 5), jnp.int32)
    words = jnp.asarray((33, 2, 33), jnp.uint32)
    return scope_records.ScopeInputs(
        cards, jnp.full((50,), -1, jnp.int32), words, words, words,
        jnp.zeros(3, jnp.bool_), jnp.zeros((3, 2), jnp.uint32),
        jnp.ones(3, jnp.bool_), jnp.asarray((True, True, False)),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0),
        jnp.uint32(1 | 32 | 1024 | 32768 | 1048576),
        provenance.card_bits(cards),
    )


def _current_finesse_law(scope, support):
    """Produce the original R1 response law from these current scoped domains.

    Args:
        scope: Declared immutable reader and public-copy premises.
        support: One owner's already answered domains, including any empty answer.

    Returns:
        The actual current local compatibility, semantic roles and response words.
    """
    # This one original group needs card0 as R1 before focus1 as R2. There is
    # no Save sibling or alternative supplier that could rescue an empty card0.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(1), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(jnp.uint32(1)),
        empty.stage_roles.at[0, 0].set(jnp.uint8(3)),
        empty.candidate_ids.at[0, 0, 0].set(0), empty.conditional,
    )
    saves = records.empty_save_routes(())
    views = support_lanes.group_views(
        routes, saves, 1, scope.cards, scope.revealed, support,
        scope.original_dependencies, scope.strong, scope.hidden,
        scope.capacity, scope.dead, scope.playable,
    )
    windows = jnp.broadcast_to(support, views.domains.shape)
    roles, ready = role_projection.group_laws(
        routes, saves, 1, scope.cards, support, views.domains,
        views.possible, windows, scope.playable,
    )
    return views.possible, roles, ready


@pytest.mark.jax
@pytest.mark.parametrize(
    "concealed_reader,expected_window", ((True, 33), (False, 1)),
    ids=("cannot-read-owned-original", "independent-original-reader"),
)
def test_failed_owner_cannot_borrow_a_feasible_source_or_its_readers(
    concealed_reader, expected_window,
):
    """Retain projection67's failed-scope and independent-reader controls.

    Args:
        concealed_reader: Whether the outer source relied on concealed original0.
        expected_window: Independently expected outer-hidden reader word.
    """
    # A genuine producer is not claimed here: these are the original answered
    # component premises, expressed without an omitted-target or variant bank.
    scope = _declared_reader_scope()
    reader = 0 if concealed_reader else 5
    sources = clue_sources.empty(3)._replace(
        masks=jnp.asarray((1, 0, 1), jnp.uint32),
        readers=jnp.zeros((3, 2), jnp.uint32).at[2].set(provenance.card_bits(jnp.int32(reader))),
        established=jnp.asarray((True, False, True)),
    )
    failed = jnp.asarray((0, 2, 1), jnp.uint32)
    feasible = jnp.asarray((1, 2, 1), jnp.uint32)
    proof = jnp.zeros((3, 2), jnp.uint32)
    failed_answer, failed_proof = clue_sources.apply(failed, proof, sources)
    feasible_answer, _ = clue_sources.apply(feasible, proof, sources)
    assert failed_answer.tolist() == [0, 2, 1]
    assert feasible_answer.tolist() == [1, 2, 1]
    assert failed_proof.tolist() == [[0, 0]] * 3
    windows = scope_records.window_readers(failed_answer, sources, scope)
    assert windows.tolist() == [0, 2, expected_window]

    # A separate inhabited owner can have a real response. Its R1 certificate
    # does not fill the failed owner's empty domain or manufacture any duty.
    missing, roles, ready = _current_finesse_law(scope, failed_answer)
    present, permitted, response = _current_finesse_law(scope, feasible_answer)
    assert not bool(jnp.any(missing))
    assert not bool(jnp.any(roles))
    assert not bool(jnp.any(ready))
    assert bool(present[0])
    assert int(permitted[0, 2]) == int(response[0, 2]) == 1
    assert int(permitted[1, 0]) == 2
