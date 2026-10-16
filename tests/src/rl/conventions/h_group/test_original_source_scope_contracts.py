"""Retain original identity and supplier distinctions in current scoped records.

These component inputs preserve the archived supplied premises. They do not
claim that a public clue history admitted the declared convention records.
"""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import duplicates, knowledge, matching, provenance, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import record_support


def _retired_yellow_focus_scope():
    """Declare the retired Yellow2 beside its original Red2 sibling.

    Returns:
        Current original clue bank and the source's five-card SELF premises.
    """
    # The original Red2 interpretation names candidates0/1 for Red1. Literal
    # Yellow2 rules that interpretation out while its retired sibling remains.
    bank = records.empty(1, Topology.standard(3))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, :2].set(jnp.asarray((1, 6), jnp.int8)),
        old.alive.at[0, 0, 0, :2].set(True),
        old.stage_identity_masks.at[0, 0, 0, 0, 0].set(1),
        old.stage_roles.at[0, 0, 0, 0, 0].set(1),
        old.candidate_ids.at[0, 0, 0, 0, 0, :2].set(jnp.asarray((0, 1), jnp.int32)),
        old.conditional)
    routes = routes.replace(retired=routes.retired.at[0, 0, 0, 1].set(True))
    bank = bank.replace(count=bank.count.at[0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(2),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=routes)

    # A separate useful Yellow2 belongs to original1. The retired focus2 does
    # not acquire that useful promise merely by sharing the same identity.
    cards = jnp.arange(5, dtype=jnp.int32)
    words = jnp.asarray((1, 64, 64, 1024, 32768), jnp.uint32)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.asarray((0, 64, 0, 0, 0), jnp.uint32),
        jnp.asarray((False, True, False, False, False)),
        jnp.zeros((5, 2), jnp.uint32), jnp.ones(5, jnp.bool_),
        jnp.ones(5, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32(0), jnp.uint32(1082401), provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
def test_requested_original_support_retains_retired_focus_and_absent_padding():
    """Keep original requests2/0/absent at Yellow2/Red1/empty in one scope."""
    # The requested order is a read of one shared current answer. It
    # does not create a new conditional query, witness bank or omitted solve.
    bank, scope = _retired_yellow_focus_scope()
    assert scope.raw.tolist() == [1, 64, 64, 1024, 32768]
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0, :2].tolist() == [0, 1]
    assert bank.play_routes.retired[0, 0, 0, :2].tolist() == [False, True]
    support, proof, sources = scope_records.advance(
        scope.raw, scope.original_dependencies, bank, 0, 0, scope)
    ordinary = matching.support(support, scope.hidden, scope.capacity)
    assert bool(ordinary.feasible)
    assert support.tolist() == [1, 64, 64, 1024, 32768]
    routes, saves, focus, accepted = scope_records.group_at(bank, 0, 0, 0)
    local = scope_records.views(routes, saves, focus, support, proof, scope)
    assert bool(accepted) and local.possible[:2].tolist() == [False, True]

    # Resolve stable IDs after production has supplied their supported words.
    # Absent padding must remain empty instead of reading the final held card.
    words = dict(zip(scope.cards.tolist(), support.tolist(), strict=True))
    requested = (2, 0, -1)
    assert [words.get(card, 0) for card in requested] == [64, 1, 0]
    roles, ready, _ = scope_records.project_clues(
        support, proof, sources, bank, 0, 0, scope)
    assert roles[2].tolist() == [0] * 6
    assert ready[2].tolist() == [0] * 3


def _yellow_prompt_and_independent_focus_scope():
    """Keep the own Yellow3 Prompt beside an independent Yellow4.

    Returns:
        Native original Prompt/Play records and their masked two-card premises.
    """
    # The first record names original0 as Yellow3 before original5's Yellow4.
    # The second stage-free original record independently retains that Yellow4.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, :2, 0].set(8),
        old.alive.at[0, 0, :2, 0].set(True),
        old.stage_identity_masks.at[0, 0, 0, 0, 0].set(128),
        old.stage_roles.at[0, 0, 0, 0, 0].set(2),
        old.candidate_ids.at[0, 0, 0, 0, 0, 0].set(0), old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(2),
        focus_card_ids=bank.focus_card_ids.at[0, 0, :2].set(5),
        accepted=bank.accepted.at[0, 0, :2].set(True), play_routes=routes)
    cards = jnp.asarray((0, 5), jnp.int32)
    words = jnp.asarray((992, 256), jnp.uint32)
    counts = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    counts = counts.at[5].add(-1).at[8].add(-1)

    # Played Yellow1 leaves two physical copies; visible original5 consumes
    # one Yellow4. Neither public fact makes the still-possible Yellow5 dead.
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.asarray((0, 256), jnp.uint32), jnp.asarray((False, True)),
        jnp.zeros((2, 2), jnp.uint32), jnp.asarray((True, False)),
        jnp.asarray((True, False)), counts, jnp.uint32(32),
        jnp.uint32(1082433), provenance.card_bits(cards))
    return bank, scope


def _current_scope_projection(bank, scope):
    """Use the existing shared source, role and duplicate producers once.

    Args:
        bank: Declared accepted original clue records for this component.
        scope: Immutable original card, public-copy and observer premises.

    Returns:
        Support, roles, readiness, duplicates, useful cohort and source packets.
    """
    # A mixed dead/live word never becomes a mandatory-live cohort member.
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies, bank, 0, 0, scope)
    roles, ready, _, reserved, dependencies = scope_records.project_clues(
        support, proof, sources, bank, 0, 0, scope, include_guarantees=True)
    eligible = scope.hidden & scope.strong & (support != 0)
    eligible &= (support & scope.dead) == 0
    cohort = matching.required(support, eligible, scope.cards, proof)
    duplicated = duplicates.project(
        support, scope.raw, scope.ground, scope.positive, scope.strong,
        proof, scope.bits, scope.hidden, scope.owned, scope.capacity, scope.dead,
        sources.masks, sources.dependencies, cohort.mask, cohort.dependencies,
        reserved, dependencies)
    return support, roles, ready, duplicated, cohort, sources


@pytest.mark.jax
def test_own_yellow_prompt_does_not_turn_its_excluded_five_into_trash():
    """Keep the public Trash and independent duplicate beside its Prompt."""
    # These original component records supply the Prompt and separate Yellow4
    # promise. Production must preserve Yellow5's ordinary live possibility.
    bank, scope = _yellow_prompt_and_independent_focus_scope()
    ordinary = matching.support(scope.raw, scope.hidden, scope.capacity)
    assert bool(ordinary.feasible) and int(ordinary.masks[0]) == 992
    assert int(scope.raw[0]) == int(scope.ground[0]) == 992
    assert bank.play_routes.stage_roles[0, 0, :2, 0, 0].tolist() == [2, 0]
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0, 0].item() == 0
    support, roles, ready, duplicated, cohort, _ = _current_scope_projection(bank, scope)
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    assert support.tolist() == [128, 256]
    assert int(roles[0, 1]) == 128
    assert int(roles[1, 0]) == 256
    assert int(ready[0, 1]) == 0
    assert int(scope.ground[0] & scope.dead) == 32
    assert int(duplicated[0]) & 256 == 256
    assert not int(scope.ground[0] & scope.dead) & 512
    assert not int(duplicated[0]) & 512


def _mixed_dead_red_one_scope(independent):
    """Declare the two mixed touches and independent Green2 promise.

    Args:
        independent: Accept Bob5's separate useful Green2 record when true.

    Returns:
        Original touch records and their actual current unary source premises.
    """
    # The source supplies three strong touch records, rather than supplier
    # routes. Keep Bob's nonempty payload when its acceptance control is off.
    state = record_support.prepared_state(2)
    bank = state.clues
    cards = jnp.asarray((0, 1, 5), jnp.int32)
    words = jnp.asarray((2049, 2049, 2048), jnp.uint32)
    bank = bank.replace(count=bank.count.at[0].set(3),
        touched_card_ids=bank.touched_card_ids.at[0, :3, 0].set(cards),
        accepted=bank.accepted.at[0, 0, :3].set(jnp.asarray((True, True, independent))),
        touch_masks=bank.touch_masks.at[0, 0, :3, 0].set(words),
        touch_strength=bank.touch_strength.at[0, 0, :3, 0].set(2),
        touch_dependencies=bank.touch_dependencies.at[0, 0, :3, 0].set(
            provenance.card_bits(cards)))
    state = state.replace(clues=bank,
        literal_masks=state.literal_masks.at[0, cards].set(words))
    base = knowledge._base_facts(state, jnp.asarray(((0,),), jnp.int32))
    raw, positive, strong = (value[0, 0, cards] for value in
                             (base.raw, base.positive, base.strong))

    # Red1 and Green1 are public. Two remaining Red1 copies permit both mixed
    # originals to be dead; neither mixed word itself guarantees a live Green2.
    counts = jnp.zeros(25, jnp.int32).at[0].set(2).at[11].set(2)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, words, positive, strong,
        base.dependencies[0, 0, cards], jnp.ones(3, jnp.bool_),
        jnp.asarray((True, True, False)), counts, jnp.uint32(1025),
        jnp.uint32(1083426), provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("independent", (False, True), ids=("no-certificate", "retained-green-two"))
def test_mixed_dead_red_ones_need_the_independent_original_green_two(independent):
    """Keep the exact2049 support until a separate Green2 promise acts.

    Args:
        independent: Whether Bob5 retains its independently accepted useful copy.
    """
    # Both controls keep identical literal cards and physical capacities. Only
    # the accepted original Green2 promise can remove that live alternative.
    bank, scope = _mixed_dead_red_one_scope(independent)
    assert scope.raw.tolist() == scope.ground.tolist() == [2049, 2049, 2048]
    assert scope.strong.tolist() == [True, True, independent]
    assert scope.positive.tolist() == [2049, 2049, 2048 if independent else 0]
    assert scope.capacity[jnp.asarray((0, 11), jnp.int32)].tolist() == [2, 2]
    assert bank.touch_masks[0, 0, :3, 0].tolist() == [2049, 2049, 2048]
    ordinary = matching.support(scope.raw, scope.hidden, scope.capacity)
    assert bool(ordinary.feasible)
    assert ordinary.masks.tolist() == [2049, 2049, 2048]
    support, roles, ready, duplicated, cohort, _ = _current_scope_projection(bank, scope)

    # Two optional live alternatives cannot certify each other. With Bob's
    # independent promise, both original dead Red1s remain physically possible.
    expected = [1, 1, 2048] if independent else [2049, 2049, 2048]
    assert support.tolist() == expected
    assert bool(cohort.feasible) and int(cohort.mask) == (2048 if independent else 0)
    assert int(scope.ground[0] & scope.dead) == 1
    assert int(scope.ground[1] & scope.dead) == 1
    useful = support & scope.positive & ~scope.dead & ~duplicated
    assert int(useful[2]) == (2048 if independent else 0)
    assert not bool(roles[:2].any()) and not bool(ready[:2].any())


def _mixed_dead_red_two_supplier_scope(independent):
    """Keep the mixed2050 words beside one retained Green2 supplier.

    Args:
        independent: Accept the separate original supplier relationship when true.

    Returns:
        Current original supplier records and the source's declared copy premises.
    """
    # The source's three mixed cards retain two R2 and two G2 physical copies.
    # A separate G3 focus supplies a concrete original G2 Prompt certificate;
    # the rejected control retains that whole nonempty record without evidence.
    bank = records.empty(1, Topology.standard(2))
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 0, 0, 0].set(12),
        old.alive.at[0, 0, 0, 0].set(True),
        old.stage_identity_masks.at[0, 0, 0, 0, 0].set(2048),
        old.stage_roles.at[0, 0, 0, 0, 0].set(2),
        old.candidate_ids.at[0, 0, 0, 0, 0, 0].set(0), old.conditional)
    bank = bank.replace(count=bank.count.at[0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(3),
        accepted=bank.accepted.at[0, 0, 0].set(independent), play_routes=routes)
    cards = jnp.arange(4, dtype=jnp.int32)
    words = jnp.asarray((2050, 2050, 2050, 4096), jnp.uint32)
    counts = jnp.zeros(25, jnp.int32).at[1].set(2).at[11:13].set(2)

    # The mixed words retain the parent's positive strength, but neither can
    # enter all-live cohort matching while its dead Red2 alternative survives.
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), words, words,
        jnp.asarray((2050, 2050, 0, 4096 if independent else 0), jnp.uint32),
        jnp.asarray((True, True, False, independent)),
        jnp.zeros((4, 2), jnp.uint32), jnp.ones(4, jnp.bool_),
        jnp.ones(4, jnp.bool_), counts, jnp.uint32(2),
        jnp.uint32(2048), provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
@pytest.mark.parametrize("independent", (False, True), ids=("no-packet", "retained-supplier-packet"))
def test_mixed_dead_red_twos_duplicate_only_from_an_original_supplier_packet(independent):
    """Keep the outside Green2 duplication tied to original evidence.

    Args:
        independent: Whether the current accepted record certifies original0 G2.
    """
    # The injected useful minimum is retired. The original mixed2050
    # words and physical2+2 copies remain identical in both controls instead.
    bank, scope = _mixed_dead_red_two_supplier_scope(independent)
    assert scope.raw.tolist() == scope.ground.tolist() == [2050, 2050, 2050, 4096]
    assert scope.strong[:3].tolist() == [True, True, False]
    assert scope.capacity[jnp.asarray((1, 11), jnp.int32)].tolist() == [2, 2]
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0, 0].item() == 0
    ordinary = matching.support(scope.raw, scope.hidden, scope.capacity)
    assert bool(ordinary.feasible)
    assert ordinary.masks.tolist() == [2050, 2050, 2050, 4096]
    eligible = scope.strong & ((scope.raw & scope.dead) == 0)
    before = matching.required(scope.raw, eligible, scope.cards, scope.original_dependencies)
    assert bool(before.feasible) and not int(before.mask) & 2048
    support, roles, _, duplicated, cohort, sources = _current_scope_projection(bank, scope)

    # Production certifies the original supplier before outside card2 can
    # borrow it. No ambiguous dead/live marginal manufactures this packet.
    assert bool(cohort.feasible)
    assert int(sources.masks[0]) == (2048 if independent else 0)
    assert bool(sources.established[0]) is independent
    assert not bool(provenance.intersects(sources.dependencies[0], scope.bits[2]))
    assert int(support[2]) == 2050
    assert int(duplicated[2]) == (2048 if independent else 0)
    assert int(roles[0, 1]) == (2048 if independent else 0)
    if independent:
        assert not int(duplicated[0]) & 2048
