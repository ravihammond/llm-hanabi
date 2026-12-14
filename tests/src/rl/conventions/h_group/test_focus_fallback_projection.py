"""Keep passed suppliers only for an enabled original focus fallback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    clue_sources, lane_closure, lane_compact, lane_stages, provenance,
    record_geometry, record_program, records, scope_records, support_lanes,
)


def _original_routes(membership=19, role=3, conditional=True, include_focus=True):
    """Declare an R2 focus whose R1 window has already passed original zero.

    Args:
        membership: Enabled original positions, with bit four naming the focus.
        role: Original prerequisite role, with three denoting Finesse.
        conditional: Whether this original response window is conditional.
        include_focus: Include original focus two in the final candidate slot.

    Returns:
        Native original routes without a claim about public clue admission.
    """
    # These component premises distinguish a lower focus fallback from two
    # ordinary possible suppliers. Keeping the focus last also tests full width.
    old = records.empty_play_routes(())
    candidates = jnp.asarray((0, 1, -1, -1, 2 if include_focus else -1), jnp.int8)
    routes = records.make_play_routes(
        old.identities.at[0].set(1), old.alive.at[0].set(True),
        old.stage_identity_masks.at[0, 0].set(1),
        old.stage_roles.at[0, 0].set(role),
        old.candidate_ids.at[0, 0].set(candidates),
        old.conditional.at[0, 0].set(conditional))
    return routes.replace(
        candidate_enabled=routes.candidate_enabled.at[0, 0].set(membership),
        cursor=routes.cursor.at[0, 0].set(1))


@pytest.mark.jax
@pytest.mark.parametrize("control,expected", (
    ("enabled", 147), ("disabled", 3), ("padding-focus", 19),
    ("missing-focus", 19), ("nonconditional", 19), ("ordinary-play", 19),
    ("prompt", 19), ("inactive-stage", 19), ("absent-focus", 131),
    ("passed-window", 147), ("completed-original", 243),
    ("compact-fifth-focus", 131), ("withdrawal-bit-only", 3),
))
def test_prepared_fallback_requires_enabled_original_focus(control, expected):
    """Keep retry eligibility separate from occupancy, progress and padding.

    Args:
        control: Original membership, role, focus or public progress premise.
        expected: Independently worked membership and policy byte for stage zero.
    """
    # Only enabled membership grants the exception. Neither a passed cursor nor
    # a departed focus rewrites that original structural fact.
    membership = {"disabled": 3, "padding-focus": 31,
                  "withdrawal-bit-only": 35}.get(control, 19)
    role = {"ordinary-play": 1, "prompt": 2, "inactive-stage": 0}.get(control, 3)
    routes = _original_routes(membership, role, control != "nonconditional")
    cards = jnp.asarray((0, 1, -1 if control == "absent-focus" else 2), jnp.int32)
    focus = {"padding-focus": -1, "missing-focus": 3}.get(control, 2)
    if control == "passed-window":
        routes = routes.replace(cursor=routes.cursor.at[0, 0].set(5))
    if control == "completed-original":
        routes = routes.replace(done=routes.done.at[0, 0].set(True),
                                fulfilled_by=routes.fulfilled_by.at[0, 0].set(0))
    width = 4 if control == "compact-fifth-focus" else 5
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(focus), cards, jnp.full(50, -1, jnp.int8),
        record_geometry.current_positions(cards), candidate_limit=width)

    # Lower bits still represent membership and completion, while bit seven
    # fits in the existing byte even when execution omits the fifth original.
    assert int(geometry.routes.flags[0, 0]) == expected
    assert geometry.routes.flags.dtype == jnp.uint8
    assert geometry.routes.flags.shape == (5, 4)
    assert geometry.routes.positions.shape == (5, 4, width)
    assert geometry.routes.positions.dtype == jnp.int8
    assert not bool(geometry.routes.flags[1:].any())
    assert not bool(geometry.routes.flags[0, 1:].any())
    assert sum(value.nbytes for value in jax.tree.leaves(routes)) == 345


def _original_scope(next_word):
    """Place R1 before a remaining supplier and an independently known R2 focus.

    Args:
        next_word: R1 or Y1 on original one, the next response candidate.

    Returns:
        Local identity words and independent physical-copy premises.
    """
    # Focus two cannot literally be R1. Its original enabled membership still
    # qualifies the retry, while the actual supplier must remain compatible.
    cards = jnp.arange(3, dtype=jnp.int32)
    words = jnp.asarray((1, next_word, 2), jnp.uint32)
    hidden = jnp.ones(3, jnp.bool_)
    bits = provenance.card_bits(cards)
    return scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int8), words, words,
        jnp.zeros(3, jnp.uint32), jnp.zeros(3, jnp.bool_), bits, hidden, hidden,
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0),
        jnp.uint32(1082401), bits)


@jax.jit
def _project(routes, scope, geometry):
    """Read support and certificates through existing full and compact paths.

    Args:
        routes: Native original supplier windows and their enabled membership.
        scope: Independent physical and identity premises for the local reader.
        geometry: Prepared positions and flags, or None for generic execution.

    Returns:
        Full support, compact support and complete supplier certificates.
    """
    # Prepared execution must use packed operands, whose missing original IDs
    # require the cached policy bit. Generic execution reads the original bank.
    operands = routes if geometry is None else record_program.prepare(routes)
    saves = records.empty_save_routes(())
    lookup = record_geometry.current_positions(scope.cards)
    full = support_lanes.group_views(
        operands, saves, 2, scope.cards, scope.revealed, scope.raw,
        scope.original_dependencies, scope.strong, scope.hidden, scope.capacity,
        scope.dead, scope.playable, lookup=lookup, geometry=geometry)
    indices = jnp.arange(3, dtype=jnp.int32)
    stages = lane_stages.prepare(indices, scope.cards)
    closure = lane_closure.prepare(indices, scope.cards, scope.raw, scope.strong,
                                   scope.hidden, scope.capacity, scope.dead)
    compact = lane_compact.views(
        operands, saves, 2, scope.cards, scope.revealed, scope.raw,
        scope.playable, lookup, geometry, stages, closure)
    sources = clue_sources.group_proofs(
        operands, saves, jnp.int32(2), scope.cards, scope.revealed, scope.raw, scope.raw,
        scope.ground, scope.original_dependencies, scope.hidden, scope.owned,
        scope.original_dependencies, scope.playable, geometry=geometry)
    return full, compact, sources


@pytest.mark.jax
@pytest.mark.parametrize("membership,include_focus,next_word,role,conditional,possible,sources", (
    (19, True, 32, 3, True, True, (1, 0, 0)),
    (3, True, 32, 3, True, False, (0, 0, 0)),
    (3, False, 1, 3, True, True, (0, 1, 0)),
    (3, False, 32, 3, True, False, (0, 0, 0)),
    (19, True, 32, 3, False, False, (0, 0, 0)),
    (19, True, 32, 2, True, False, (0, 0, 0)),
    (19, True, 32, 1, True, False, (0, 0, 0)),
), ids=("literal-exclusion-keeps-fallback", "disabled-focus",
         "remaining-supplier", "exhausted-suppliers", "nonconditional",
         "prompt", "ordinary-play"))
@pytest.mark.parametrize("width", (4, 5), ids=("compact-width", "full-width"))
def test_fallback_support_and_certificates_agree_across_paths(
        membership, include_focus, next_word, role, conditional, possible,
        sources, width):
    """Keep valid remaining suppliers while rejecting exhausted ordinary windows.

    Args:
        membership: Original enabled candidate positions.
        include_focus: Whether the original window contains the clue focus.
        next_word: R1 or Y1 on the next original candidate.
        role: Original prerequisite role.
        conditional: Original response-window policy.
        possible: Hand-worked compatibility of the higher R2 identity.
        sources: Hand-worked R1 certificates on the three current cards.
        width: Prepared execution width, independent of original membership.
    """
    # A passed R1 can support the fallback, but an ordinary window must find an
    # R1 among its remaining candidates. No actual identity is guessed here.
    routes = _original_routes(membership, role, conditional, include_focus)
    scope = _original_scope(next_word)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(2), scope.cards, scope.revealed,
        record_geometry.current_positions(scope.cards), candidate_limit=width)
    generic = _project(routes, scope, None)
    prepared = _project(routes, scope, geometry)

    # The expected meanings are independent of the encoding. Compare every
    # certificate field too, so support and its downstream evidence cannot split.
    for full, compact, proof in (generic, prepared):
        np.testing.assert_array_equal(full.possible, [possible] + [False] * 9)
        np.testing.assert_array_equal(compact.possible, full.possible)
        np.testing.assert_array_equal(compact.certified, full.certified)
        np.testing.assert_array_equal(compact.domains[compact.possible],
                                      full.domains[full.possible])
        np.testing.assert_array_equal(proof.masks, sources)
        if possible:
            np.testing.assert_array_equal(full.domains[0], scope.raw)
    # Impossible lanes contribute no domains; their scratch values may differ
    # when compact execution omits an incompatible fifth candidate.
    for found, wanted in zip(prepared[:2], generic[:2]):
        np.testing.assert_array_equal(found.certified, wanted.certified)
        np.testing.assert_array_equal(found.domains[found.possible],
                                      wanted.domains[wanted.possible])
    for found, wanted in zip(jax.tree.leaves(prepared[2]), jax.tree.leaves(generic[2])):
        np.testing.assert_array_equal(found, wanted)
