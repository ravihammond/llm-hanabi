"""Keep local alternatives and evidence exact in concealed-card storage."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, record_geometry, record_program
from rl.conventions.h_group import records, scope_records, support_lanes, workers
from rl.conventions.h_group.game_topology import Topology


def _local_example():
    """Declare a useful R2 focus competing with an impossible extra R1.

    Returns:
        Original routes, scope words, and fixed physical-copy premises.
    """
    # Two original positions name the same Prompt card. Its alias must receive
    # every restriction, while retaining the original two-position certificate.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[:2].set(jnp.asarray([1, 0], jnp.int8)),
        routes.alive.at[:2].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(2),
        routes.candidate_ids.at[0, 0, :2].set(1), routes.conditional)
    cards = jnp.arange(6, dtype=jnp.int32)
    words = jnp.asarray([3, 1, 3, 64, 32, 1024], jnp.uint32)
    strong = jnp.asarray([True, True, False, False, False, False])
    hidden = jnp.arange(6) < 4
    capacity = jnp.full(25, 3, jnp.int32).at[:2].set(jnp.asarray([1, 2]))
    return routes, cards, words, strong, hidden, capacity


@pytest.mark.jax
def test_compact_alternatives_publish_one_exact_scope_update():
    """Close four concealed words and preserve every unaffected reader."""
    from rl.conventions.h_group import lane_closure, lane_compact, lane_stages

    # Six current cards contain four concealed cards and two fixed visible
    # premises. The production compact contract carries only those four words.
    routes, cards, words, strong, hidden, capacity = _local_example()
    proof = provenance.card_bits(cards)
    revealed = jnp.full(50, -1, jnp.int32)
    saves = records.empty_save_routes(())
    indices = jnp.arange(4, dtype=jnp.int32)
    lookup = record_geometry.current_positions(cards)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, revealed, lookup)
    stages = lane_stages.prepare(indices, cards)
    closure = lane_closure.prepare(
        indices, cards, words, strong, hidden, capacity, jnp.uint32(0))
    compact = lane_compact.views(
        record_program.prepare(routes), saves, 0, cards, revealed, words,
        jnp.uint32(1), lookup, geometry, stages, closure)
    generic = jax.jit(support_lanes.group_views)(
        routes, saves, 0, cards, revealed, words, proof, strong, hidden,
        capacity, jnp.uint32(0), jnp.uint32(1))

    # The R1 focus would spend the same useful copy as its supplier. Only R2
    # remains viable; ordinary exhaustion removes R1 from the third card.
    np.testing.assert_array_equal(compact.possible, [True] + [False] * 9)
    np.testing.assert_array_equal(compact.possible, generic.possible)
    np.testing.assert_array_equal(compact.certified, generic.certified)
    assert compact.domains.shape == (10, 4)
    assert not bool(compact.certified[0])
    np.testing.assert_array_equal(compact.domains[0], [2, 1, 2, 64])
    np.testing.assert_array_equal(compact.domains[compact.possible],
                                  generic.domains[generic.possible, :4])
    result, evidence = lane_compact.meet(
        compact, words, proof, jnp.asarray([3, 0], jnp.uint32), True, stages)
    np.testing.assert_array_equal(result, [2, 1, 2, 64, 32, 1024])
    np.testing.assert_array_equal(evidence[:, 0], [3, 2, 7, 8, 16, 32])
    np.testing.assert_array_equal(evidence[:, 1], 0)


@pytest.mark.jax
def test_play_schedule_retains_holes_and_discharged_prompt_evidence():
    """Keep historical evidence even when the corresponding duty has ended."""
    from rl.conventions.h_group import index_kernel

    # The first Play has a hole before a discharged but still open Prompt.
    # The next two have settled Prompts and no remaining duty. A mask alone
    # must extend the history, and the fifth lane tests the highest bits.
    codes = jnp.array([[1, 0, 2, 0], [514, 0, 0, 0], [0, 1026, 0, 0],
                       [0, 0, 0, 0], [0, 0, 1, 3]], jnp.uint16)
    codes = jnp.pad(codes.ravel(), (0, 12), constant_values=2)
    masks = jnp.zeros(32, jnp.uint32).at[15].set(8)
    flags = jnp.zeros(32, jnp.uint8).at[2:12].set(64)
    lanes = jnp.full(32, 1280, jnp.uint16)
    program = record_program.PlayProgram(lanes, masks, codes, None)
    schedule = index_kernel._stage_plan(program, flags)
    group = record_geometry.GroupGeometry(None, None, None, None, None,
                                          stage_plan=schedule[None])
    history, current, prompts = record_geometry.lane_schedule(group, 0, jnp.arange(5))
    np.testing.assert_array_equal(history, [3, 1, 2, 4, 4])
    np.testing.assert_array_equal(current, [3, 0, 0, 0, 4])
    np.testing.assert_array_equal(prompts, [True, False, False, False, False])
    assert record_geometry.has_prompt(group, 0)

    # The last Finesse always blocks deferral. Only a conditional window
    # can supply evidence of a visible card. Neither changes a prefix length.
    assert int(schedule) & record_geometry.FINESSE_BLOCKER
    assert not int(schedule) & record_geometry.VISIBLE_FINESSE
    visible = program._replace(stage_words=codes.at[19].set(259))
    updated = index_kernel._stage_plan(visible, flags)
    assert int(updated) == int(schedule) | record_geometry.VISIBLE_FINESSE

    # Resolving that final Prompt must also turn off the shared helper read.
    closed = program._replace(stage_words=codes.at[2].set(514))
    updated = index_kernel._stage_plan(closed, flags)
    assert not record_geometry.has_prompt(group._replace(stage_plan=updated[None]), 0)


@pytest.mark.jax
def test_fused_five_player_closure_matches_original_prompt_and_save(monkeypatch):
    """Compare every surviving lane and its certification on a five-seat hand.

    Args:
        monkeypatch: Run the same Pallas program through JAX's interpreter.
    """
    from rl.conventions.h_group import lane_closure, lane_compact, lane_kernel
    from rl.conventions.h_group import lane_stages, prompt_waits

    # Extend the aliased Prompt example with fixed visible cards and a Save.
    routes, _, words, strong, _, capacity = _local_example()
    cards = jnp.arange(20, dtype=jnp.int32)
    words = jnp.pad(words, (0, 14), constant_values=2048)
    strong = jnp.pad(strong, (0, 14))
    saves = records.make_save_routes(
        jnp.array([1, -1, -1, -1, -1]), jnp.array([4, 0, 0, 0, 0]),
        jnp.array([True, False, False, False, False]))
    indices = cards[:8]
    lookup = record_geometry.current_positions(cards)
    public = jnp.full(50, -1, jnp.int32)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, public, lookup, 4, prompt_waits.empty((), 20))
    stages = lane_stages.prepare(indices, cards)
    closure = lane_closure.prepare(
        indices, cards, words, strong, cards < 8, capacity, jnp.uint32(0))
    program = record_program.prepare(routes)
    playable = jnp.uint32(1)
    reference = lane_compact.views(
        program, saves, 0, cards, public, words, playable, lookup,
        geometry, stages, closure)

    # The kernel computes conditional assumptions before the evidence gate.
    # Publish through that same gate before comparing them with the reference.
    interpret = functools.partial(lane_kernel.pl.pallas_call, interpret=True)
    monkeypatch.setattr(lane_kernel.pl, "pallas_call", interpret)
    local = lane_compact._gpu_views(
        program, saves, 0, cards, public, words, playable, geometry, stages, closure)
    result = support_lanes.export_view(
        local, words[indices], indices == 0, routes.evidence_allowed)
    np.testing.assert_array_equal(result.possible, reference.possible)
    np.testing.assert_array_equal(result.certified, reference.certified)
    assert result.possible[0] and result.possible[5]
    np.testing.assert_array_equal(result.domains[result.possible],
                                  reference.domains[reference.possible])


def _retained_scope():
    """Place the local example in one accepted original clue group.

    Returns:
        A component bank, numerical scope, and owner-shared prepared geometry.
    """
    # This frame supplies six current positions to the local consumer. It does
    # not claim a complete physical deal or public admission of these premises.
    routes, cards, words, strong, hidden, capacity = _local_example()
    proof = provenance.card_bits(cards)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.zeros_like(words), strong, proof, hidden, jnp.arange(6) < 2,
        capacity, jnp.uint32(0), jnp.uint32(1), proof)
    bank = records.empty(1, Topology.standard(2))
    bank = bank.replace(
        count=bank.count.at[0].set(1),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(0),
        play_routes=jax.tree.map(
            lambda old, value: old.at[0, 0, 0].set(value),
            bank.play_routes, routes))
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, scope.revealed,
        record_geometry.current_positions(cards))
    geometry = geometry._replace(program=record_program.prepare(routes))
    geometry = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (1, 1, 64) + value.shape),
        geometry)
    return bank, scope, geometry


@pytest.mark.jax
def test_packed_role_locations_preserve_owner_order_and_padding():
    """Place real clue positions before padding, even across empty owners."""
    from rl.conventions.h_group import projection_batch

    # The first reader uses the highest bit of word two. Skip a reader with
    # no clues and retain both of the final reader's half-word boundaries.
    keep = jnp.array([[0, 1 << 31], [1, 0], [0, 0], [0x80000001, 3]], jnp.uint32)
    starts = jnp.array([0, 1, 2, 2], jnp.int32)
    locations = projection_batch._locations(keep, starts, 8)
    np.testing.assert_array_equal(locations, [63, 64, 192, 223, 224, 225, 0, 0])


@pytest.mark.jax
def test_packed_groups_visit_each_original_once_in_order(monkeypatch):
    """Keep both 32-bit word boundaries, sparse readers and empty walks.

    Args:
        monkeypatch: Select the same packing used by the GPU workers.
    """
    # One reader uses both words, another stops just before the upper word,
    # and a third has no records. Bits beyond the count must stay invisible.
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    eligible = jnp.zeros(64, bool).at[jnp.array([0, 1, 31, 32, 34, 63])].set(True)

    def read(count):
        """Collect the original group indices read by one observer."""
        # A sentinel distinguishes a missing group from original group zero.
        order = scope_records.group_order(count, eligible)
        initial = jnp.full(6, -1, jnp.int32), jnp.int32(0)

        def append(index, carry):
            """Record each group in the order the deduction sees it."""
            # Real clues can have gaps when an old response has expired.
            visits, position = carry
            return visits.at[position].set(index), position + 1

        return scope_records.visit_groups(count, order, append, initial)

    visits, sizes = jax.jit(jax.vmap(read))(jnp.asarray([64, 32, 0]))
    np.testing.assert_array_equal(sizes, [6, 3, 0])
    np.testing.assert_array_equal(visits, [[0, 1, 31, 32, 34, 63],
                                          [0, 1, 31, -1, -1, -1], [-1] * 6])


@pytest.mark.jax
def test_packed_owner_keeps_every_supported_word_and_source(monkeypatch):
    """Check the GPU shortcut against a complete chronological deduction.

    Args:
        monkeypatch: Enable GPU scheduling for this CPU correctness test.
    """
    # Keep the full, unprepared reference independent of the optimized path.
    bank, scope, geometry = _retained_scope()
    arguments = (scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    expected = scope_records.advance(*arguments)
    monkeypatch.setattr(workers, "parallel_tiles", lambda: True)
    result = scope_records.advance(
        *arguments, closure_indices=jnp.arange(4), geometry=geometry)
    for actual, wanted in zip(jax.tree.leaves(result), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(actual, wanted)


@pytest.mark.jax
def test_prepared_scope_preserves_sources_and_owner_projection():
    """Share prepared operands through counts, ordered joins, and roles."""
    # Compare the same production contract with and without its prepared view.
    # A hand-worked support result prevents the comparison becoming circular.
    bank, scope, geometry = _retained_scope()
    arguments = (scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    generic = scope_records.advance(*arguments)
    compact = scope_records.advance(
        *arguments, closure_indices=jnp.arange(4), geometry=geometry)
    np.testing.assert_array_equal(compact[0], [2, 1, 2, 64, 32, 1024])
    for found, wanted in zip(
        jax.tree.leaves(compact), jax.tree.leaves(generic),
    ):
        np.testing.assert_array_equal(found, wanted)

    # Training consumes just one owner's columns. Its projection must agree
    # with selecting those columns from the unchanged full-card output.
    words, proof, sources = compact
    project = jax.jit(scope_records.project_clues)
    full = project(words, proof, sources, bank, 0, 0, scope)
    owner = project(
        words, proof, sources, bank, 0, 0, scope,
        target_indices=jnp.asarray([0, 1]), closure_indices=jnp.arange(4),
        geometry=geometry)
    for found, wanted in zip(owner, full):
        np.testing.assert_array_equal(found, wanted[:2])


@pytest.mark.jax
def test_omitted_visible_conflict_and_padded_index_cannot_publish_a_deduction():
    """Retain failed-lane isolation when the mutable workspace has a hole."""
    from rl.conventions.h_group import lane_closure, lane_compact, lane_stages

    # A fixed visible R1 conflicts with the mandatory concealed R1. The fourth
    # concealed entry is padding, so its writes must not wrap to a real card.
    routes, cards, words, strong, hidden, capacity = _local_example()
    words = words.at[4].set(1)
    strong = strong.at[4].set(True)
    hidden = hidden.at[3].set(False)
    indices = jnp.asarray([0, 1, 2, 6], jnp.int32)
    revealed = jnp.full(50, -1, jnp.int32)
    lookup = record_geometry.current_positions(cards)
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, revealed, lookup)
    stages = lane_stages.prepare(indices, cards)
    closure = lane_closure.prepare(
        indices, cards, words, strong, hidden, capacity, jnp.uint32(0))
    local = lane_compact.views(
        record_program.prepare(routes), records.empty_save_routes(()), 0,
        cards, revealed, words, jnp.uint32(1), lookup, geometry,
        stages, closure)
    proof = provenance.card_bits(cards)
    result, evidence = lane_compact.meet(
        local, words, proof, jnp.asarray([3, 0], jnp.uint32), True, stages)

    # Neither an impossible alternative nor an out-of-range workspace slot
    # may narrow a domain or add evidence to a current original card.
    assert not bool(local.possible.any())
    np.testing.assert_array_equal(result, words)
    np.testing.assert_array_equal(evidence, proof)


def _interpretation_scope(routes, identities):
    """Place declared receiver readings in full and prepared scope contracts.

    Args:
        routes: Original alternatives with explicitly qualified evidence.
        identities: Independent identity words for four hidden and one visible card.

    Returns:
        The original bank, scope premises, and packed shared record geometry.
    """
    # These small component premises keep physical counts independent of the
    # proposed connector. The last card stays visible in both calculations.
    cards = jnp.arange(5, dtype=jnp.int32)
    words = jnp.asarray(identities, jnp.uint32)
    proof = provenance.card_bits(cards)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.zeros_like(words), jnp.zeros(5, jnp.bool_), proof,
        cards < 4, cards < 2, jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401), proof)
    bank = records.empty(1, Topology.standard(2))
    bank = bank.replace(
        count=bank.count.at[0].set(1),
        accepted=bank.accepted.at[0, 0, 0].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(0),
        play_routes=jax.tree.map(
            lambda old, value: old.at[0, 0, 0].set(value),
            bank.play_routes, routes))
    geometry = record_geometry.prepare_group(
        routes, jnp.int32(0), cards, scope.revealed,
        record_geometry.current_positions(cards))
    geometry = geometry._replace(program=record_program.prepare(routes))
    geometry = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (1, 1, 64) + value.shape), geometry)
    return bank, scope, geometry


def _check_interpretation_scopes(bank, scope, geometry, expected, guarantee):
    """Check literal support expectations before comparing the two executions.

    Args:
        bank: One accepted original clue with its receiver alternatives.
        scope: Independent physical and semantic reader premises.
        geometry: Prepared packed operands for the same original clue.
        expected: Hand-worked supported identity words after the clue join.
        guarantee: Independently expected common useful-copy identity word.

    Returns:
        Final support, proof and sources from the prepared calculation.
    """
    # Equal implementations could share a bug, so first require the explicit
    # support result and only then compare every remaining field.
    arguments = (scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    generic = jax.jit(scope_records.advance)(*arguments)
    compact = jax.jit(scope_records.advance)(
        *arguments, closure_indices=jnp.arange(4), geometry=geometry)
    np.testing.assert_array_equal(compact[0], expected)
    for found, wanted in zip(jax.tree.leaves(compact), jax.tree.leaves(generic)):
        np.testing.assert_array_equal(found, wanted)
    # Owner-only projection must consume the same permissions as the complete
    # scope, including an unqualified route's empty supplier consequences.
    project = jax.jit(scope_records.project_clues,
                      static_argnames=("include_guarantees",))
    full = project(*compact, bank, 0, 0, scope, include_guarantees=True)
    owner = project(*compact, bank, 0, 0, scope,
                    target_indices=jnp.arange(4), closure_indices=jnp.arange(4),
                    geometry=geometry, include_guarantees=True)
    for found, wanted in zip(owner[:3], full[:3]):
        np.testing.assert_array_equal(found, wanted[:4])
    # Group guarantees are shared across owner columns. Neither a compatible
    # hypothesis nor its original readers may leave behind a useful-copy claim.
    assert int(full[3]) == guarantee
    for found, wanted in zip(owner[3:], full[3:]):
        np.testing.assert_array_equal(found, wanted)
    absent = (guarantee & (1 << np.arange(25))) == 0
    np.testing.assert_array_equal(full[4][absent], 0)
    return compact


@pytest.mark.jax
@pytest.mark.parametrize(
    "direct,qualified,expected,focus_word,prompt_word,guarantee_word",
    ((True, False, (3, 5, 32, 1024, 32768), 3, 0, 0),
     (False, False, (2, 5, 32, 1024, 32768), 2, 0, 0),
     (False, True, (2, 1, 32, 1024, 32768), 2, 1, 3)),
    ids=("direct-or-higher", "sole-unqualified-reading", "established-prompt"))
def test_possible_focus_does_not_establish_its_connector(
        direct, qualified, expected, focus_word, prompt_word, guarantee_word):
    """Keep an R2 interpretation without asserting its possible R1 connector.

    Args:
        direct: Retain the competing direct R1 receiver interpretation.
        qualified: Allow the higher reading to establish its original Prompt.
        expected: Independently expected final words for every current card.
        focus_word: Expected union of the receiver's possible Play meanings.
        prompt_word: Expected established Prompt identity, or zero.
        guarantee_word: Expected common supplier and focus guarantee, or zero.
    """
    # The receiver might see R1 in the hidden connector. That possibility alone
    # does not rule out R3 there, even when only the higher focus reading remains.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[:2].set(jnp.asarray([0, 1], jnp.int8)),
        empty.alive.at[:2].set(jnp.asarray([direct, True])),
        empty.stage_identity_masks.at[1, 0].set(1),
        empty.stage_roles.at[1, 0].set(2),
        empty.candidate_ids.at[1, 0, 0].set(1), empty.conditional,
        evidence_allowed=empty.alive.at[:2].set(jnp.asarray([True, qualified])))
    bank, scope, geometry = _interpretation_scope(
        routes, (3, 5, 32, 1024, 32768))
    support, proof, sources = _check_interpretation_scopes(
        bank, scope, geometry, expected, guarantee_word)
    np.testing.assert_array_equal(sources.masks, [0, prompt_word, 0, 0, 0])
    roles, ready, conditions = jax.jit(scope_records.project_clues)(
        support, proof, sources, bank, 0, 0, scope)
    assert int(roles[0, 0]) == focus_word
    assert int(ready[0, 0]) == 0
    np.testing.assert_array_equal(roles[1:, 1:3],
                                  [[prompt_word, 0], [0, 0], [0, 0], [0, 0]])
    assert int(ready[1, 1]) == prompt_word
    assert not bool(conditions.any())


@pytest.mark.jax
def test_unqualified_higher_reading_blocks_unanimous_supplier_evidence():
    """Keep an unqualified R3 reading as a counterexample to an R1 duty."""
    # Both R2 and R3 readings can use the first R1 candidate. Only the R2
    # explanation establishes that response; the R3 explanation also has an
    # unproved conditional window and must remain in every universal reduction.
    empty = records.empty_play_routes(())
    masks = empty.stage_identity_masks.at[:2, 0].set(1).at[1, 1].set(2)
    kinds = empty.stage_roles.at[:2, 0].set(2).at[1, 1].set(1)
    originals = empty.candidate_ids.at[:2, 0, 0].set(1)
    originals = originals.at[1, 0, 1].set(3).at[1, 1, 0].set(2)
    routes = records.make_play_routes(
        empty.identities.at[:2].set(jnp.asarray([1, 2], jnp.int8)),
        empty.alive.at[:2].set(True), masks, kinds, originals,
        empty.conditional.at[1, 0].set(True),
        evidence_allowed=empty.alive.at[0].set(True))
    bank, scope, geometry = _interpretation_scope(routes, (6, 5, 2, 5, 32))
    support, proof, sources = _check_interpretation_scopes(
        bank, scope, geometry, (6, 5, 2, 5, 32), 0)
    np.testing.assert_array_equal(sources.masks, 0)
    project = jax.jit(scope_records.project_clues, static_argnames=("diagnostics",))
    roles, ready, conditions = project(support, proof, sources, bank, 0, 0, scope)
    assert int(roles[0, 0]) == 6
    np.testing.assert_array_equal(roles[1:], 0)
    np.testing.assert_array_equal(ready, 0)
    assert not bool(conditions.any())

    # Inspection's dense conditions share the same rule. A possible conditional
    # window never turns into an established deferral merely for display.
    diagnostic = project(support, proof, sources, bank, 0, 0, scope, diagnostics=True)
    np.testing.assert_array_equal(diagnostic[2], 0)
