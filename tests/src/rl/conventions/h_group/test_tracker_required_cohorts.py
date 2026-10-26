"""Retain changing original suppliers within one admitted local clue group."""

from typing import NamedTuple

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    clue_sources, duplicates, knowledge, provenance, records, role_projection, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, PROJECT_DUPLICATES,
)


def _changing_prompt_cohort_scope():
    """Keep the original declared Prompt alternatives beside an outside probe.

    Returns:
        A single native accepted group and Alpha/Bob's masked reader inputs.
    """
    # This fixture supplies its original alternatives directly. The declaration
    # checks their current consumer, without claiming public clue admission.
    bank = records.empty(1, Topology.standard(3))
    original = bank.play_routes
    routes = records.make_play_routes(
        original.identities.at[0, 0, 0, :2].set(1),
        original.alive.at[0, 0, 0, :2].set(True),
        original.stage_identity_masks.at[0, 0, 0, :2, 0].set(1),
        original.stage_roles.at[0, 0, 0, :2, 0].set(2),
        original.candidate_ids.at[0, 0, 0, :2, 0, 0].set(
            jnp.asarray((0, 1), jnp.int32)), original.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(2),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=routes)
    cards = jnp.arange(15, dtype=jnp.int32)
    visible = (8, 13, 18, 23, 19)
    words = (33, 33, 2, 1024, 32768, 33, 4, 4096, 131072, 4194304)
    words += tuple(1 << identity for identity in visible)
    counts = [3, 2, 2, 2, 1] * 5
    for identity in visible:
        counts[identity] -= 1
    strong = jnp.zeros(15, jnp.bool_).at[2].set(True)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32),
        raw=jnp.asarray(words, jnp.uint32), ground=jnp.asarray(words, jnp.uint32),
        positive=jnp.zeros(15, jnp.uint32).at[2].set(2), strong=strong,
        original_dependencies=jnp.zeros((15, 2), jnp.uint32).at[2, 0].set(4),
        hidden=cards < 10, owned=(cards >= 5) & (cards < 10),
        capacity=jnp.asarray(counts, jnp.int32), dead=jnp.uint32(0),
        playable=jnp.uint32(1 | 32 | 1024 | 32768 | 1048576),
        bits=provenance.card_bits(cards))
    return bank, scope


@pytest.mark.jax
def test_original_prompt_alternatives_reserve_one_without_a_fixed_supplier():
    """Use one original Prompt cohort without inventing a fixed donor identity."""
    # This fixture declares two original Prompt alternatives sharing focus2.
    # Its actual target3 is G1; a separate outside probe supplies the this fixture
    # consumer question without pretending that G1 could be duplicated in R1.
    bank, scope = _changing_prompt_cohort_scope()
    routes = bank.play_routes
    assert bank.focus_card_ids[0, 0, 0].item() == 2
    assert routes.identities[0, 0, 0, :2].tolist() == [1, 1]
    assert routes.stage_roles[0, 0, 0, :2, 0].tolist() == [2, 2]
    assert routes.candidate_ids[0, 0, 0, :2, 0, 0].tolist() == [0, 1]
    assert scope.raw[:5].tolist() == [33, 33, 2, 1024, 32768]
    assert int(scope.raw[5]) == int(scope.ground[5]) == 33
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies,
        bank, jnp.int32(0), jnp.int32(0), scope)
    assert support[:5].tolist() == [33, 33, 2, 1024, 32768]
    assert int(support[5]) == 33
    assert sources.masks[:2].tolist() == [0, 0]
    assert scope.strong[:2].tolist() == [False, False]

    # Ordinary source marginals remain ambiguous in both original lanes. The
    # unit graph alone proves only focusR2; the admitted group supplies the OR.
    hidden = tuple(scope.hidden[:10].tolist())
    oracle = matching_oracle.support(
        tuple(scope.raw[:10].tolist()), hidden, tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks[:2] == (33, 33)
    cohort = FIND_REQUIRED(support[:10], scope.hidden[:10] & scope.strong[:10],
                           scope.cards[:10], proof[:10])
    assert bool(cohort.feasible) and int(cohort.mask) == 2
    reserved, dependency = duplicates.reserved_coverage(
        bank, jnp.int32(0), jnp.int32(0), scope)
    _, _, _, shared, evidence = scope_records.project_clues(
        support, proof, sources, bank, jnp.int32(0), jnp.int32(0), scope,
        include_guarantees=True)
    reserved, dependency = role_projection._merge_group_guarantee(
        (reserved, dependency), shared, evidence)
    actual = PROJECT_DUPLICATES(
        support=support, raw=scope.raw, ground=scope.ground,
        positive=scope.positive, strong=scope.strong, dependencies=proof,
        card_bits=scope.bits, hidden=scope.hidden, owned=scope.owned,
        capacity=scope.capacity, dead=scope.dead,
        source_masks=sources.masks, source_dependencies=sources.dependencies,
        required_mask=cohort.mask, cohort_dependencies=cohort.dependencies,
        reserved_mask=reserved, reserved_dependencies=dependency)
    assert int(actual[5]) & 1 == 1
    assert actual[:2].tolist() == [0, 0]
    assert int(actual[3]) & 1 == 0
    assert support[:2].tolist() == [33, 33]


class ProjectedCohort(NamedTuple):
    """Keep the actual shared producer answers beside its duplicate consumer."""

    support: object
    sources: object
    mask: object
    dependencies: object
    duplicate: object


def _project_original_cohort(bank, scope, declared=None):
    """Use the current stage reader and actual duplicate consumer once.

    Args:
        bank: One declared accepted original clue group.
        scope: Immutable original card words and masked reader geometry.
        declared: Optional original independent singleton source premises.

    Returns:
        Current support, source certificates, group packet and duplicate words.
    """
    # Both retained vectors and correction guards consume real current outputs.
    # Supplied independent facts remain separate from this group's own lane pin.
    support, proof, sources = scope_records.advance(
        scope.raw & scope.ground, scope.original_dependencies,
        bank, jnp.int32(0), jnp.int32(0), scope)
    if declared is not None:
        # Prior independent facts precede equal-cost pins from this new group,
        # just as the production round keeps its original source pool first.
        sources = clue_sources.choose(declared, sources, require_same=False)
        support, proof = clue_sources.apply(support, proof, sources)
    cohort = FIND_REQUIRED(support[:10], scope.hidden[:10] & scope.strong[:10],
                           scope.cards[:10], proof[:10])
    assert bool(cohort.feasible) and int(cohort.mask) == 2
    _, _, _, shared, evidence = scope_records.project_clues(
        support, proof, sources, bank, jnp.int32(0), jnp.int32(0), scope,
        include_guarantees=True)
    reserved, dependency = duplicates.reserved_coverage(
        bank, jnp.int32(0), jnp.int32(0), scope)
    reserved, dependency = role_projection._merge_group_guarantee(
        (reserved, dependency), shared, evidence)
    actual = PROJECT_DUPLICATES(
        support=support, raw=scope.raw, ground=scope.ground,
        positive=scope.positive, strong=scope.strong, dependencies=proof,
        card_bits=scope.bits, hidden=scope.hidden, owned=scope.owned,
        capacity=scope.capacity, dead=scope.dead,
        source_masks=sources.masks, source_dependencies=sources.dependencies,
        required_mask=cohort.mask, cohort_dependencies=cohort.dependencies,
        reserved_mask=reserved, reserved_dependencies=dependency)
    return ProjectedCohort(support, sources, shared, evidence, actual)


def _single_original_stage(role, copies, *, retired=False, candidates=(0, 1)):
    """Keep the one stage and every original candidate in that stage.

    Args:
        role: Current Play/Prompt/Finesse stage kind.
        copies: Original remaining hidden R1 physical copies.
        retired: Whether only the old stage's useful role has retired.
        candidates: Original stable IDs in their retained candidate order.

    Returns:
        Native one-stage bank and the unchanged original reader scope.
    """
    # One stage holds both originals; it never becomes two convenient meanings.
    bank, scope = _changing_prompt_cohort_scope()
    empty = records.empty_play_routes(bank.play_routes.identities.shape[:-1])
    routes = records.make_play_routes(
        empty.identities.at[0, 0, 0, 0].set(1),
        empty.alive.at[0, 0, 0, 0].set(True),
        empty.stage_identity_masks.at[0, 0, 0, 0, 0].set(1),
        empty.stage_roles.at[0, 0, 0, 0, 0].set(role),
        empty.candidate_ids.at[0, 0, 0, 0, 0, :len(candidates)].set(
            jnp.asarray(candidates, jnp.int32)), empty.conditional)
    routes = routes.replace(
        stage_retired=routes.stage_retired.at[0, 0, 0, 0, 0].set(retired))
    return bank.replace(play_routes=routes), scope._replace(
        capacity=scope.capacity.at[0].set(copies))


def _declared_original_sources(scope, known, *, reader=None):
    """State the parent's separate known facts with their original source proof.

    Args:
        scope: Original masked component premises.
        known: Supplied identity words for original cards zero and one.
        reader: Optional original reader shared by both supplied certificates.

    Returns:
        Typed source premises, with all other current cards left uncertified.
    """
    # Count certificates need not be established Play permissions. Their reader
    # bits, including any focus dependence, remain part of qualification.
    words = jnp.zeros_like(scope.raw).at[:2].set(jnp.asarray(known, jnp.uint32))
    proof = scope.bits if reader is None else jnp.broadcast_to(
        provenance.card_bits(jnp.int32(reader)), scope.bits.shape)
    return clue_sources.empty(scope.cards.size)._replace(
        masks=words, dependencies=jnp.where((words != 0)[:, None], proof, 0))


@pytest.mark.jax
@pytest.mark.parametrize(
    "role, known, copies, retired, guaranteed, duplicated",
    ((3, (1, 0), 3, False, False, True),
     (3, (1, 1), 3, False, True, True),
     (2, (0, 0), 3, False, True, True),
     (2, (0, 0), 1, False, True, False),
     (2, (0, 0), 3, True, False, False)),
    ids=("one-known-finesse", "both-known-finesse", "live-prompt",
         "prompt-only-physical-copy", "identity-only-retired-prompt"),
)
def test_original_supplier_cohort_requires_every_candidate_to_qualify(
    role, known, copies, retired, guaranteed, duplicated,
):
    """Preserve every original qualification and physical-copy counterexample.

    Args:
        role: Native Finesse or Prompt kind replacing the original role encoding.
        known: Parent's independent R1 singleton facts for the original pair.
        copies: Original remaining hidden R1 copies.
        retired: Original identity-only Prompt, with its useful role retired.
        guaranteed: Whether this group's live supplier packet guarantees R1.
        duplicated: Whether the actual outside target has a spare R1 supplier.
    """
    # This fixture distinguishes qualification from physical duplication. One
    # independently known donor can duplicate outside even when its GROUP's
    # other unknown Finesse candidate prevents a common group certificate.
    bank, scope = _single_original_stage(role, copies, retired=retired)
    declared = _declared_original_sources(scope, known)
    assert scope.raw[:5].tolist() == [33, 33, 2, 1024, 32768]
    assert scope.ground[:2].tolist() == [33, 33]
    assert scope.strong[:2].tolist() == [False, False]
    assert declared.masks[:2].tolist() == list(known)
    assert not bool(declared.established.any())
    assert bank.play_routes.candidate_ids[0, 0, 0, 0, 0, :2].tolist() == [0, 1]
    assert int(scope.capacity[0]) == copies
    ordinary = matching_oracle.support(
        tuple(scope.raw[:10].tolist()), (True,) * 10,
        tuple(scope.capacity.tolist()))
    assert ordinary.feasible and ordinary.masks[:2] == (33, 33)
    result = _project_original_cohort(bank, scope, declared)
    assert bool(int(result.mask) & 1) is guaranteed
    assert bool(int(result.duplicate[5]) & 1) is duplicated
    assert int(result.support[5]) == 33
    assert int(result.duplicate[3]) & 1 == 0


@pytest.mark.jax
@pytest.mark.parametrize("control", ("retired-original-stage", "target-reader"))
def test_changing_original_cohort_withdraws_unqualified_or_target_dependent_proof(control):
    """Keep the old omission negative through current retirement and reader facts.

    Args:
        control: One unqualified alternative or an original target reader.
    """
    # Sources195/275 remove one original supplier proof without removing the
    # compatible meaning. Deleting a physical card and refuting its whole lane
    # would leave the other lane as a valid guarantee, so that is not this test.
    bank, scope = _changing_prompt_cohort_scope()
    if control == "retired-original-stage":
        routes = bank.play_routes
        bank = bank.replace(play_routes=routes.replace(
            stage_retired=routes.stage_retired.at[0, 0, 0, 0, 0].set(True)))
    else:
        scope = scope._replace(original_dependencies=scope.original_dependencies.at[
            0].set(provenance.card_bits(jnp.int32(5))))
    result = _project_original_cohort(bank, scope)
    routes, saves, focus, accepted = scope_records.group_at(
        bank, jnp.int32(0), jnp.int32(0), jnp.int32(0))
    local = scope_records.views(routes, saves, focus, result.support,
                                scope.original_dependencies, scope)
    assert bool(accepted) and local.possible[:2].tolist() == [True, True]
    assert result.support[:2].tolist() == [33, 33]
    assert result.sources.masks[:2].tolist() == [0, 0]
    assert int(result.support[5]) == 33
    assert int(result.duplicate[5]) & 1 == 0
    assert int(result.support[5] & ~result.duplicate[5]) == 33
    if control == "retired-original-stage":
        assert int(result.mask) & 1 == 0
    else:
        assert int(result.mask) & 1 == 1
        assert bool(provenance.intersects(result.dependencies[0], scope.bits[5]))


@pytest.mark.jax
@pytest.mark.parametrize(
    "certificate, reader, expected", ((None, None, False), (1, 0, True),
                                       (1, 2, False), (64, 0, False)),
    ids=("own-lane-pin", "independent-count-certificate",
         "focus-dependent-certificate", "stale-disjoint-certificate"),
)
def test_unknown_finesse_cannot_qualify_from_its_own_or_a_stale_source(
    certificate, reader, expected,
):
    """Qualify a current singleton only through its independent original readers.

    Args:
        certificate: Optional separate retained source word on original zero.
        reader: Original reader of that separate source certificate.
        expected: Whether the group has an independently qualified R1 stage.
    """
    # One unknown Fin is pinned to R1 by its own possible R2 lane. That real
    # identity consequence has established=False and must not qualify itself.
    bank, scope = _single_original_stage(3, 3, candidates=(0,))
    declared = None if certificate is None else _declared_original_sources(
        scope, (certificate, 0), reader=reader)
    result = _project_original_cohort(bank, scope, declared)
    assert scope.raw[:2].tolist() == scope.ground[:2].tolist() == [33, 33]
    assert int(result.support[0]) == 1
    assert not bool(result.sources.established[0])
    if certificate is None:
        assert int(result.sources.masks[0]) == 1
        assert bool(provenance.intersects(
            result.sources.dependencies[0] | result.sources.readers[0], scope.bits[2]))
    else:
        assert int(result.sources.masks[0]) == certificate
    assert bool(int(result.mask) & 1) is expected
    if expected:
        assert bool(provenance.intersects(result.dependencies[0], scope.bits[0]))


@pytest.mark.jax
@pytest.mark.parametrize(
    "control, duplicated", (("qualified-cohort", 1), ("original-stage-retired", 0),
                             ("target-dependent-reader", 0)),
)
def test_original_changing_donor_question_keeps_its_target_and_absent_positions(
    control, duplicated,
):
    """Keep the exact original question distinct from the G1.

    Args:
        control: Both original qualified/omitted-stage laws and a reader guard.
        duplicated: Independently specified useful R1 exclusion on original3.
    """
    # This fixture names possibleR1 target3, unlike the actual G1 target3.
    # Its original ten-slot question has five absent positions; the current
    # three-player scope also leaves its final five neutral slots absent.
    bank, scope = _changing_prompt_cohort_scope()
    raw = (33, 33, 2, 33, 32768) + (0,) * 10
    cards = jnp.asarray(tuple(range(5)) + (-1,) * 10, jnp.int32)
    proof = jnp.zeros((15, 2), jnp.uint32).at[2, 0].set(4)
    if control == "original-stage-retired":
        routes = bank.play_routes
        bank = bank.replace(play_routes=routes.replace(
            stage_retired=routes.stage_retired.at[0, 0, 0, 0, 0].set(True)))
    if control == "target-dependent-reader":
        proof = proof.at[0].set(provenance.card_bits(jnp.int32(3)))
    scope = scope._replace(
        cards=cards, raw=jnp.asarray(raw, jnp.uint32), ground=jnp.asarray(raw, jnp.uint32),
        original_dependencies=proof, hidden=cards >= 0, owned=cards >= 0,
        capacity=jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        bits=provenance.card_bits(cards))
    oracle = matching_oracle.support(raw[:10], (True,) * 5 + (False,) * 5,
                                     tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks == raw[:10]
    assert scope.raw[:10].tolist() == [33, 33, 2, 33, 32768, 0, 0, 0, 0, 0]
    result = _project_original_cohort(bank, scope)
    assert result.support[:10].tolist() == list(raw[:10])
    assert result.sources.masks[:2].tolist() == [0, 0]
    assert int(result.duplicate[3]) == duplicated
    assert int(result.support[3] & ~result.duplicate[3]) == (32 if duplicated else 33)
    assert result.support[5:].tolist() == result.duplicate[5:].tolist() == [0] * 10
    if control == "target-dependent-reader":
        assert bool(provenance.intersects(result.dependencies[0], scope.bits[3]))


def _declared_changing_red_one_records():
    """Declare an independent all-Ones source and one two-alternative group.

    Returns:
        Native records carrying the original source5 and same-group focus10.
    """
    # The first touch-only record supplies the parent's independent Good Touch
    # premise. The second record preserves both original explanations together.
    bank = records.empty(1, Topology.standard(3))
    original = bank.play_routes
    routes = records.make_play_routes(
        original.identities.at[0, :, 1, :2].set(jnp.asarray((0, 1), jnp.int8)),
        original.alive.at[0, :, 1, :2].set(True),
        original.stage_identity_masks.at[0, :, 1, 1, 0].set(1),
        original.stage_roles.at[0, :, 1, 1, 0].set(1),
        original.candidate_ids.at[0, :, 1, 1, 0, 0].set(5),
        original.conditional)
    return bank.replace(
        count=bank.count.at[0].set(2),
        giver=bank.giver.at[0, :2].set(0),
        target=bank.target.at[0, :2].set(jnp.asarray((1, 2), jnp.int32)),
        accepted=bank.accepted.at[0, :, :2].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, 1].set(10),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(5),
        touch_masks=bank.touch_masks.at[0, :, 0, 0].set(32769),
        touch_strength=bank.touch_strength.at[0, :, 0, 0].set(2),
        touch_dependencies=bank.touch_dependencies.at[0, :, 0, 0, 0].set(1 << 5),
        play_routes=routes)


def _declared_changing_red_one_cohort():
    """Keep the exact physical deal and explicitly supplied literals.

    Returns:
        A current component boundary with Bob selected for requested inspection.
    """
    from tests.src.rl.conventions.h_group import scenario_support

    # These are the parent's component premises, not a clue-admission history.
    # Exact singleton words on the other cards also belong to that old setup.
    hands = {0: (2, 7, 12, 17, 22), 1: (0, 8, 13, 18, 23),
             2: (1, 9, 14, 19, 15)}
    scenario = scenario_support.Scenario(3, hands)
    words = jnp.asarray(tuple(1 << identity for hand in hands.values()
                              for identity in hand), jnp.uint32)
    words = words.at[5].set(32769).at[10].set(3).at[14].set(32769)
    state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, :15].set(words),
        literal_positive=scenario.state.literal_positive.at[0, 5].set(True),
        clues=_declared_changing_red_one_records())
    scenario.authority = scenario.authority.replace(
        cur_player_idx=jnp.asarray(((0, 1, 0),), scenario.authority.cur_player_idx.dtype))
    result = knowledge.prepare_ready(state, scenario.authority, Topology.standard(3))
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario


@pytest.mark.jax
def test_declared_focus_or_original_play_reserves_red_one_without_a_fixed_donor():
    """Publish the exact same-group reserve from declared current records."""
    # A truthful Red clue would negate R1 on the separate actual W1 target.
    # The approved component seam preserves the original supplied combination;
    # genuine clue admission and ordinary group lifecycle have separate tests.
    scenario = _declared_changing_red_one_cohort()
    state, bank = scenario.state, scenario.state.clues
    assert state.hand_card_ids[0].tolist() == [list(range(start, start + 5))
                                              for start in (0, 5, 10)]
    assert [int(state.literal_masks[0, card]) for card in (5, 10, 14)] == [32769, 3, 32769]
    assert bank.focus_card_ids[0, :, 1].tolist() == [10] * 3
    assert bank.touch_masks[0, :, 0, 0].tolist() == [32769] * 3
    assert bank.touch_strength[0, :, 0, 0].tolist() == [2] * 3
    routes = bank.play_routes
    assert routes.alive[0, 1, 1].tolist() == [True, True, False, False, False]
    assert routes.identities[0, 1, 1, :2].tolist() == [0, 1]
    assert routes.stage_roles[0, 1, 1, :2].tolist() == [[0] * 4, [1, 0, 0, 0]]
    assert int(routes.candidate_ids[0, 1, 1, 1, 0, 0]) == 5
    assert not bool(bank.save_routes.alive.any())

    # Either original focus10 is R1 or Bob5 supplies R1 before focusR2. The
    # actual producer must preserve the target's ordinary R1/W1 possibility.
    # Bob's SELF can legitimately learn R1 by seeing focus10's actual R2 and
    # carry that knowledge into his Cathy model. Original697 requires the
    # declared focus raw3, not an unchanged final semantic focus word.
    ready = state.ready
    assert int(ready.grounded_masks[0, 1, 2, 4]) == 32769
    assert int(ready.support_masks[0, 1, 2, 4]) == 32769
    assert int(ready.duplicated_masks[0, 1, 2, 4]) == 1
    assert int(ready.good_touch_masks[0, 1, 2, 4]) == 0
    assert ready.role_masks[0, 1, 2, 4].tolist() == [0] * 6
    assert state.capacity_overflow.tolist() == state.unresolved.tolist() == [False]
    notes = scenario.inspect_cards()
    assert int(notes.card_note_masks[0, 2, 4, 0]) == 32769
    assert int(notes.card_note_masks[0, 2, 4, 9]) == 1
    assert bool(notes.complete.card_notes[0, 2, 4].all())
