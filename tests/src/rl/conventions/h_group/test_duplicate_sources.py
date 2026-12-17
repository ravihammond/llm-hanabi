"""Check published duplicates against independent original supplier evidence."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import copy_kernel, duplicates, provenance
from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, FIND_REQUIRED_BATCH, FIND_SUPPORT, FIND_SUPPORT_BATCH,
    PROJECT_DUPLICATES, PROJECT_DUPLICATE_BATCH, _hidden_supplier_scope,
    _original_copy_control_rows, _original_redundancy_control_rows,
    _public_exhausted_r1_scope,
)


@pytest.mark.jax
def test_shared_copy_limits_preserve_each_targets_independent_room(monkeypatch):
    """Compare the compressed count with the full two-hand occupancy rule.

    Args:
        monkeypatch: Use the ordinary JAX bitwise union outside a GPU warp.
    """
    # Three hidden cards share just two identities. Each target needs its own
    # answer because the same supplier may already have been charged to it.
    monkeypatch.setattr(copy_kernel, "union", provenance.union)
    words = jnp.array([3, 12, 3, 16, 12, 3, 96, 0], jnp.uint32)
    bits = jnp.uint32(1) << jnp.arange(32, dtype=jnp.uint32)
    physical = jnp.array([127, 127, 117, 0], jnp.uint32)[:, None]
    claimed = jnp.array([0, 1, 4, 0], jnp.uint32)[:, None]
    demand = jnp.zeros((4, 32), jnp.int32)
    cost = jnp.array([1, 1, 0, 0], jnp.int32)[:, None]

    # The first limit is tight, the second has one spare copy, and the last
    # gives every group enough room to skip the occupancy check completely.
    for copies in (1, 2, 3):
        capacity = jnp.full(32, copies, jnp.int32).at[1].set(2)
        inputs = words, capacity, physical, claimed, demand, cost, bits
        expected = duplicates._room(*inputs)
        actual = duplicates._room(*inputs, crowded=copy_kernel._crowded)
        assert jnp.array_equal(expected, actual)
        if copies == 1:
            assert not actual[0, 0] and actual[1, 0]


def _original_absence_gate_scope(ordinal):
    """Keep every retained field of one original three-card source-gate row.

    Args:
        ordinal: Independent supplier arrangement, from zero through nine.

    Returns:
        Plain original metadata, current inputs, occupancy and ordinary oracle.
    """
    # Preserve the ten original vectors, including their retired floors and
    # ceilings as audit metadata. They never become physical solver inputs.
    changes = (
        {},
        dict(domains=(1, 3, 3), strong=(False,) * 3, weak=(1, 0, 0)),
        dict(domains=(3, 1, 2), strong=(False,) * 3, weak=(3, 0, 0),
             physical=(1, 2, 0), target=0),
        dict(strong=(True, False, False), lower=(1, 0, 0)),
        dict(strong=(True, False, False), weak=(0, 2, 0), target=1),
        dict(live=2, upper=(0, 1, 0)),
        dict(visible=1, coverage=(0, 0, 2)),
        dict(physical=(1, 1, 0)),
        dict(domains=(3, 3, 0), occupied=(True, True, False), target=-1),
        dict(domains=(7,) * 3, strong=(False,) * 3, physical=(1,) * 3,
             upper=(1,) * 3, live=7, weak=(7,) * 3, eligible=(7,) * 3, target=3),
    )
    values = dict(domains=(3,) * 3, occupied=(True,) * 3,
                  strong=(True, True, False), physical=(2, 2, 0),
                  upper=(1, 1, 0), lower=(0,) * 3, live=3,
                  weak=(0,) * 3, eligible=(3,) * 3, visible=0,
                  coverage=(0,) * 3, target=2)
    values.update(changes[ordinal])
    raw, occupied = values["domains"] + (values["visible"],), values["occupied"] + (False,)
    counts = values["physical"] + (0,) * 22
    ordinary = matching_oracle.support(raw, occupied, counts)
    inputs = _hidden_supplier_scope(raw, values["strong"] + (False,), counts,
                                    dead=((1 << 25) - 1) & ~values["live"])
    available = sum(1 << identity for identity, copies in enumerate(counts) if copies)
    members = sum(1 << slot for slot, present in enumerate(occupied) if present)
    proof = [(members if present and supported != (word & available) else 0, 0)
             for word, present, supported in zip(raw, occupied, ordinary.masks)]

    # A visible independent R1 occupies its own original outside the hidden
    # palette. Ambiguous weak eligibility words do not become singleton proofs.
    supported = ordinary.masks[:3] + (values["visible"],)
    positive = tuple(word if strong else weak for word, strong, weak in zip(
        values["domains"], values["strong"], values["weak"])) + (values["visible"],)
    valid = jnp.asarray(occupied, jnp.bool_)
    inputs.update(support=jnp.asarray(supported, jnp.uint32),
                  ground=jnp.asarray(supported, jnp.uint32),
                  positive=jnp.asarray(positive, jnp.uint32), hidden=valid, owned=valid,
                  dependencies=jnp.asarray(proof, jnp.uint32))
    return values, inputs, valid, ordinary


@pytest.mark.jax
@pytest.mark.parametrize(
    "ordinal, needed, useful_feasible, duplicated",
    ((0, 3, True, (0, 0, 3)), (1, 0, True, (0, 1, 1)),
     (2, 0, True, (2, 0, 0)), (3, 0, True, (0, 0, 0)),
     (4, 0, True, (0, 0, 0)), (5, 0, True, (2, 2, 0)),
     (6, 3, True, (1, 1, 3)), (7, 0, True, (0, 0, 0)),
     (8, 3, True, (0, 0, 0)), (9, 0, True, (0, 0, 0))),
    ids=("original-cohort", "known-weak-copy", "count-known-owned-source",
         "retired-floor", "weak-possible-source", "mixed-dead-live-sources",
         "visible-and-covered", "physical-impossibility", "absent-target",
         "out-of-range-target"),
)
def test_original_source_gate_vectors_keep_qualification_and_physical_room(
    ordinal, needed, useful_feasible, duplicated,
):
    """Retain all ten original qualification controls through current projection.

    Args:
        ordinal: Original fixture ordinal, including both invalid-target controls.
        needed: Independently worked current mandatory useful identity word.
        useful_feasible: Whether the current useful unit network has room.
        duplicated: Hand-worked current duplicate words for the original cards.
    """
    # The this fixture vectors retain their physical palette and independent raw
    # evidence. Old arbitrary floors, ceilings and absence worlds are retired.
    values, inputs, valid, expected = _original_absence_gate_scope(ordinal)
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    assert bool(ordinary.feasible) == expected.feasible == (ordinal != 7)
    assert tuple(ordinary.masks.tolist()) == expected.masks
    assert inputs["raw"][:3].tolist() == list(values["domains"])
    assert inputs["strong"][:3].tolist() == list(values["strong"])
    active = valid & inputs["strong"] & (inputs["support"] != 0)
    active &= (inputs["support"] & inputs["dead"]) == 0
    oracle = matching_oracle.required(tuple(inputs["support"].tolist()),
                                     tuple(active.tolist()))
    assert (oracle.mask, oracle.feasible) == (needed, useful_feasible)
    cohort = FIND_REQUIRED(inputs["support"], active, jnp.arange(4, dtype=jnp.int32),
                           inputs["dependencies"])
    assert int(cohort.mask) == needed and bool(cohort.feasible) == useful_feasible

    # The original covered R2 comes from the same independently proven cohort;
    # no arbitrary coverage mask is allowed to manufacture a fresh supplier.
    if values["coverage"][2]:
        assert int(cohort.mask) & 2
        inputs.update(reserved_mask=jnp.uint32(2),
                      reserved_dependencies=cohort.dependencies)
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert tuple(actual[:3].tolist()) == duplicated
    if not values["visible"]:
        assert int(actual[3]) == 0
    target = values["target"]
    if not 0 <= target < 3:
        assert target in (-1, 3) and int(actual[3]) == 0


@pytest.mark.jax
def test_original_requested_source_order_reaches_the_discard_diagnostic_consumer():
    """Keep outside-target, original-member and invalid requests in their order."""
    from rl.conventions.h_group import action_diagnostics, discard_rules
    from rl.conventions.h_group.game_topology import Topology
    from tests.src.rl.conventions.h_group import record_support, scenario_support

    # This fixture supplied four originals and requested [2,0,-1]. Keep the
    # unrequested second supplier inside the actual shared unit-copy producer.
    raw, counts = (3, 3, 3, 4), (2, 2, 1) + (0,) * 22
    inputs = _hidden_supplier_scope(raw, (True, True, False, False), counts)
    valid = jnp.ones(4, jnp.bool_)
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    expected = matching_oracle.support(raw, (True,) * 4, counts)
    assert expected.feasible and expected.masks == raw
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == list(raw)
    cohort = FIND_REQUIRED(inputs["support"], inputs["strong"],
                           jnp.arange(4, dtype=jnp.int32), inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 3
    duplicate = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert duplicate.tolist() == [0, 0, 3, 0]

    # A standard four-player authority supplies the exact four-slot geometry.
    # Its visible R1/R3 leave the retained counts2/2/1 for Alpha's hidden hand.
    raw_authority = scenario_support.arranged_authority(
        4, {0: (0, 1, 0, 2), 1: (5, 6, 7, 8),
            2: (0, 2, 12, 17), 3: (10, 11, 16, 21)})
    authority = jax.tree.map(lambda value: value[None], raw_authority)
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[:, :7].set(1))
    state = record_support.prepared_state(4)
    state = state.replace(ready=state.ready.replace(
        grounded_masks=state.ready.grounded_masks.at[0, 0, 0].set(ordinary.masks),
        support_masks=state.ready.support_masks.at[0, 0, 0].set(ordinary.masks),
        duplicated_masks=state.ready.duplicated_masks.at[0, 0, 0].set(duplicate)))
    requested = jnp.asarray([[2, 0, -1]], jnp.int32)
    legal, unavailable = jnp.asarray([[True, True, False]]), jnp.asarray([False])
    facts = discard_rules.prepare_discards(
        state, authority, requested, legal, Topology.standard(4))
    verdict = discard_rules.classify_prepared_discards(
        state, facts, unavailable, unavailable)
    actual = action_diagnostics.discard(facts, verdict, unavailable, 4)
    column = action_diagnostics.ACTION_FACT_NAMES.index("known_trash")
    assert facts.active.tolist() == [[True, True, False]]
    assert actual.facts[..., column].tolist() == [[True, False, False]]
    assert actual.complete.tolist() == [[True, True, True]]
    assert actual.facts[0, 2].tolist() == [False] * len(action_diagnostics.ACTION_FACT_NAMES)
    assert state.ready.duplicated_masks[0, 0, 0].tolist() == [0, 0, 3, 0]


def _requested_discard_diagnostics(support, duplicate, requests, occupied):
    """Consume shared source answers in the current requested discard path.

    Args:
        support: Actual ordinary support for the modeled five-slot hand.
        duplicate: Actual independently produced duplicate words for that hand.
        requests: Caller-ordered slot requests, including invalid positions.
        occupied: Original card presence, including the empty-hand control.

    Returns:
        Prepared discard facts and actual narrow diagnostic output.
    """
    from rl.conventions.h_group import action_diagnostics, discard_rules
    from rl.conventions.h_group.game_topology import Topology
    from tests.src.rl.conventions.h_group import record_support, scenario_support

    # The real authority supplies standard five-slot action geometry. These
    # declared card facts do not claim its public history supplied the counts.
    raw_authority = scenario_support.arranged_authority(
        2, {0: (0, 1, 2, 3, 4), 1: (5, 6, 7, 8, 9)})
    authority = jax.tree.map(lambda value: value[None], raw_authority)
    authority = authority.replace(
        info_tokens=jnp.zeros_like(authority.info_tokens).at[:, :7].set(1))
    state = record_support.prepared_state(2)
    state = state.replace(
        hand_card_ids=state.hand_card_ids.at[0, 0].set(jnp.where(
            occupied, state.hand_card_ids[0, 0], -1)),
        ready=state.ready.replace(
            grounded_masks=state.ready.grounded_masks.at[0, 0, 0].set(support),
            support_masks=state.ready.support_masks.at[0, 0, 0].set(support),
            duplicated_masks=state.ready.duplicated_masks.at[0, 0, 0].set(duplicate)))
    requested = jnp.asarray([requests], jnp.int32)
    legal = (requested >= 0) & (requested < 5)
    unavailable = jnp.asarray([False])
    facts = discard_rules.prepare_discards(state, authority, requested, legal,
                                           Topology.standard(2))
    verdict = discard_rules.classify_prepared_discards(state, facts, unavailable, unavailable)
    actual = action_diagnostics.discard(facts, verdict, unavailable, 5)
    return facts, actual


def _original_requested_source_diagnostics():
    """Keep the shared physical answers through real requested gathering.

    Returns:
        Declared inputs, actual support/duplicates and current discard diagnostics.
    """
    # The parent declares this physical palette and no convention supplier.
    # One shared support calculation precedes every requested card consumer.
    raw = (7, 7, 7, 8, 16)
    counts = (2, 2, 2, 1, 1) + (1,) * 5 + (0,) * 15
    inputs = _hidden_supplier_scope(raw, (False,) * 5, counts)
    ordinary = FIND_SUPPORT(inputs["raw"], jnp.ones(5, jnp.bool_), inputs["capacity"])
    inputs.update(support=ordinary.masks, ground=ordinary.masks)
    cohort = FIND_REQUIRED(ordinary.masks, inputs["strong"],
                           jnp.arange(5, dtype=jnp.int32), inputs["dependencies"])
    duplicate = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    facts, actual = _requested_discard_diagnostics(
        ordinary.masks, duplicate, (2, 4, 0, 2, -1, 9, 50), jnp.ones(5, jnp.bool_))
    return inputs, ordinary, duplicate, facts, actual


@pytest.mark.jax
def test_original_requested_source_positions_keep_duplicates_and_invalid_ids():
    """Preserve all seven original requests through the current diagnostic path."""
    from rl.conventions.h_group import action_diagnostics

    # Source requested_absence29 has no convention suppliers. Its complete old
    # target-answer object retires; requested order and neutral invalid rows do
    # not. Duplicate request2 must keep exactly the same independently read fact.
    inputs, ordinary, duplicate, facts, actual = _original_requested_source_diagnostics()
    raw = (7, 7, 7, 8, 16)
    counts = (2, 2, 2, 1, 1) + (1,) * 5 + (0,) * 15
    oracle = matching_oracle.support(raw, (True,) * 5, counts)
    assert inputs["raw"].tolist() == list(raw)
    assert inputs["capacity"].tolist() == list(counts)
    assert inputs["strong"].tolist() == [False] * 5
    assert oracle.feasible and oracle.masks == raw
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == list(raw)
    assert duplicate.tolist() == [0] * 5

    # The actual discard producer and canonical diagnostics consume requests
    # [2,4,0,2,-1,9,50]; clipped invalid positions cannot publish card evidence.
    assert facts.active.tolist() == [[True, True, True, True, False, False, False]]
    assert jnp.where(facts.active, facts.support, 0).tolist() == [[7, 16, 7, 7, 0, 0, 0]]
    column = action_diagnostics.ACTION_FACT_NAMES.index("known_trash")
    assert actual.facts[..., column].tolist() == [[False] * 7]
    assert actual.facts[0, 0].tolist() == actual.facts[0, 3].tolist()
    assert actual.facts[0, 4:].tolist() == [[False] * len(
        action_diagnostics.ACTION_FACT_NAMES)] * 3
    assert actual.complete.tolist() == [[True] * 7]


@pytest.mark.jax
@pytest.mark.parametrize("occupied", (True, False), ids=("original-cards", "empty-hand"))
def test_original_owner_requests_keep_count_known_sources_and_empty_feasibility(occupied):
    """Keep the requested support and useful words in caller order.

    Args:
        occupied: Original occupied-hand or all-absent physical component frame.
    """
    # Reuse the already verified ten-slot count-known donor. Absence
    # changes occupancy and words, without creating a new proof per request.
    inputs, valid, cards = _public_exhausted_r1_scope("padded_frame")
    if not occupied:
        empty = jnp.zeros(10, jnp.uint32)
        valid, cards = jnp.zeros(10, jnp.bool_), jnp.full(10, -1, jnp.int32)
        inputs.update(raw=empty, ground=empty, support=empty,
                      hidden=valid, owned=valid, card_bits=jnp.zeros((10, 2), jnp.uint32))
    oracle = matching_oracle.support(tuple(inputs["raw"].tolist()),
                                     tuple(valid.tolist()), tuple(inputs["capacity"].tolist()))
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    assert oracle.feasible and bool(ordinary.feasible)
    assert tuple(ordinary.masks.tolist()) == oracle.masks
    assert ordinary.masks.tolist() == inputs["support"].tolist()
    cohort = FIND_REQUIRED(ordinary.masks, valid & inputs["strong"],
                           cards, inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    duplicate = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert duplicate.tolist() == ([0, 2] + [0] * 8 if occupied else [0] * 10)
    facts, diagnostic = _requested_discard_diagnostics(
        ordinary.masks[:5], duplicate[:5], (1, 0, -1), valid[:5])

    # Current requested gathering must keep the original neighbor before its
    # donor, while an absent request and an empty hand publish neutral values.
    support = jnp.where(facts.active, facts.support, 0)
    useful = support & ~duplicate[jnp.asarray((1, 0, 0))]
    assert support.tolist() == [[34, 2, 0] if occupied else [0, 0, 0]]
    assert useful.tolist() == [[32, 2, 0] if occupied else [0, 0, 0]]
    assert facts.active.tolist() == [[True, True, False] if occupied else [False] * 3]
    assert diagnostic.complete.tolist() == [[True] * 3]
    assert diagnostic.facts[0, 2].tolist() == [False] * diagnostic.facts.shape[-1]


@pytest.mark.jax
def test_original_strong_copy_keeps_weak_duplicates_separate_from_dead_cards():
    """Retain the strong A, weak live duplicate and dead C distinction."""
    # Original A=R1, B=B1, C=G1. The neighboring original four rank-fives remain
    # in the physical network; the retired occurrence counter does not return.
    raw = (1, 1048577, 1049600, 1024) + tuple(1 << card for card in (4, 9, 14, 19))
    counts, live = (3, 2, 2, 2, 1) * 5, 1 | (1 << 20)
    inputs = _hidden_supplier_scope(raw, (True,) + (False,) * 7, counts,
                                    dead=((1 << 25) - 1) & ~live)
    inputs["owned"] = jnp.asarray((False,) * 4 + (True,) * 4)
    valid = jnp.ones(8, jnp.bool_)
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    oracle = matching_oracle.support(raw, (True,) * 8, counts)
    assert oracle.feasible and oracle.masks == raw
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == list(raw)
    assert inputs["positive"].tolist() == [1] + [0] * 7
    assert inputs["strong"].tolist() == [True] + [False] * 7
    assert inputs["dependencies"].tolist() == [[0, 0]] * 8
    cohort = FIND_REQUIRED(ordinary.masks, inputs["strong"],
                           jnp.arange(8, dtype=jnp.int32), inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 1
    duplicate = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert duplicate.tolist() == [0, 1] + [0] * 6
    assert (ordinary.masks[:4] & inputs["dead"]).tolist() == [0, 0, 1024, 1024]
    assert int(duplicate[0]) == int(duplicate[3]) == 0


@pytest.mark.jax
@pytest.mark.parametrize(
    "raw, supported, strong, positive, physical, needed, feasible, duplicated, circular",
    [
        pytest.param((1, 1, 4), (1, 1, 4), (False,) * 3, (1, 1, 0),
                     (2, 2, 2), 0, True, (1, 1, 0), False, id="projection410-weak-copies"),
        pytest.param((3, 3, 4), (3, 3, 4), (False,) * 3, (3, 3, 0),
                     (2, 2, 2), 0, True, (0, 0, 0), False, id="projection472-weak-ambiguity"),
        pytest.param((1, 2, 4), (1, 2, 4), (False,) * 3, (1, 0, 0),
                     (2, 2, 2), 0, True, (0, 0, 0), False, id="projection472-sole-weak-copy"),
        pytest.param((1, 1, 4), (1, 1, 4), (True, False, False), (1, 1, 0),
                     (2, 2, 2), 1, True, (1, 1, 0), False, id="projection472-mixed-strength"),
        pytest.param((3, 3, 3), (3, 3, 3), (True, True, False), (3, 3, 0),
                     (2, 2, 2), 3, True, (0, 0, 3), False, id="projection472-strong-cohort"),
        pytest.param((3, 3, 3), (1, 2, 3), (False,) * 3, (3, 3, 0),
                     (2, 2, 2), 0, True, (2, 1, 0), True, id="projection472-dependent-guards"),
        pytest.param((3, 3, 3, 4), (3, 3, 3, 4), (True, True, False, False), (3, 3, 0, 0),
                     (2, 2, 1), 3, True, (0, 0, 3, 0), False, id="absence213-unrequested-source"),
        pytest.param((3, 3, 3), (3, 3, 3), (False,) * 3, (3,) * 3,
                     (3, 3, 0), 0, True, (0, 0, 0), False, id="absence191-weak-copies"),
        pytest.param((3, 3, 3), (3, 3, 3), (True,) * 3, (3,) * 3,
                     (3, 3, 0), 0, False, (0, 0, 0), False, id="absence191-no-useful-room"),
    ],
)
def test_original_source_controls_keep_weak_and_mandatory_evidence_separate(
    raw, supported, strong, positive, physical, needed, feasible, duplicated, circular,
):
    """Keep original local source vectors without complete target-absence worlds.

    Args:
        raw: Original ordinary words before contextual source deductions.
        supported: Current declared semantic words, including retained pins.
        strong: Independently mandatory useful-copy evidence per original.
        positive: Original weak or strong positive identity words.
        physical: Original physical capacities for the three used identities.
        needed: Hand-worked mandatory useful identity word.
        feasible: Whether the current useful unit network has enough room.
        duplicated: Independently worked current published duplicate words.
        circular: Retained pin proofs explicitly depend on original target2.
    """
    # All source physical vectors remain unchanged. The old guard case retains
    # its pins only as target-dependent evidence; its exact absence worlds retire.
    counts, size = physical + (0,) * 22, len(raw)
    inputs = _hidden_supplier_scope(supported, strong, counts)
    inputs.update(raw=jnp.asarray(raw, jnp.uint32), ground=jnp.asarray(raw, jnp.uint32),
                  positive=jnp.asarray(positive, jnp.uint32))
    if circular:
        inputs["dependencies"] = inputs["dependencies"].at[:2, 0].set(1 << 2)
    valid, original_ids = jnp.ones(size, jnp.bool_), jnp.arange(size, dtype=jnp.int32)
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    expected = matching_oracle.support(raw, (True,) * size, counts)
    assert expected.feasible and expected.masks == raw
    assert bool(ordinary.feasible) and tuple(ordinary.masks.tolist()) == raw
    assert tuple(inputs["positive"].tolist()) == positive
    assert tuple(inputs["strong"].tolist()) == strong
    assert tuple(inputs["support"].tolist()) == supported
    oracle = matching_oracle.required(supported, strong)
    assert (oracle.mask, oracle.feasible) == (needed, feasible)
    cohort = FIND_REQUIRED(inputs["support"], valid & inputs["strong"],
                           original_ids, inputs["dependencies"])
    assert bool(cohort.feasible) == feasible and int(cohort.mask) == needed

    # Shared original membership prevents self-donation; failed useful networks
    # supply no guarantee. An unrequested original still remains in the cohort.
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert tuple(actual.tolist()) == duplicated
    assert tuple(inputs["raw"].tolist()) == raw


def _original_ambiguous_supplier_scope(qualified, circular):
    """Build the original tiny physical scope and its independent source evidence.

    Args:
        qualified: Which of the three originals have mandatory-live evidence.
        circular: Whether original card zero's premise also names target two.

    Returns:
        Current duplicate-projection inputs and their three original stable IDs.
    """
    # All three originals physically allow R2 or Y2. Only accepted source roles
    # enter useful matching; the outside original never acquires that premise.
    counts = (0, 2) + (0,) * 4 + (2,) + (0,) * 18
    inputs = _hidden_supplier_scope((66,) * 3, qualified, counts)
    proof = inputs["dependencies"]
    if circular:
        proof = proof.at[0, 0].set(1 << 2)

    # Original membership stays separate from evidence. Empty retained source
    # and reservation channels cannot donate a certificate to these controls.
    inputs.update(dependencies=proof, source_dependencies=proof)
    return inputs, jnp.arange(3, dtype=jnp.int32)


def _original_redundancy_consumer_scope(source_case):
    """Arrange one unchanged original Random83 controlled consumer record.

    Args:
        source_case: Original controlled-record ordinal with independent raw words.

    Returns:
        Duplicate inputs, original occupancy, stable IDs and original target.
    """
    # Reuse the audited original generator. Every raw word is its declared
    # independent premise; the test separately proves no physical pruning occurs.
    words, occupied, counts, strong, target = (
        _original_redundancy_control_rows()[source_case])
    inputs = _hidden_supplier_scope(words, strong, counts)
    valid = jnp.asarray(occupied, jnp.bool_)

    # The fourth source position is genuine invalid padding, not an extra donor.
    # Original memberships remain fixed even while that absent slot is ignored.
    inputs.update(hidden=valid, owned=valid)
    return inputs, valid, jnp.arange(len(words), dtype=jnp.int32), target


def _original_literal_consumer_scope():
    """Read original ordinal8 without adding a useful role to either R1 copy.

    Returns:
        Original current-record inputs, occupancy, stable IDs and selected target.
    """
    # The same source generator supplies the independently literal R1 control.
    # Only its separate R2 original carries a mandatory useful-copy premise.
    return _original_redundancy_consumer_scope(8)


def _original_zero_capacity_consumer_scope():
    """Keep ordinal10's independent zero-copy premise separate from raw words.

    Returns:
        Original consumer inputs, valid positions, stable IDs and selected target.
    """
    # The same original record supplies all domains and role flags. Only an
    # independently zero physical capacity removes an option from this scope.
    inputs, valid, original_ids, target = _original_redundancy_consumer_scope(10)
    available = sum(1 << identity for identity, copies
                    in enumerate(inputs["capacity"].tolist()) if copies > 0)
    supported = jnp.where(valid, inputs["raw"] & jnp.uint32(available), 0)

    # This direct count proof never reads the target or another hidden card.
    # Invalid nonempty raw rows stay intact but cannot become visible suppliers.
    inputs.update(support=supported, ground=supported)
    return inputs, valid, original_ids, target


def _original_consumer_vectors(family):
    """Prepare original vectors without assigning target-derived proofs to zero.

    Args:
        family: Original Random83 or Random23 generator family.

    Returns:
        Batched inputs, occupancy, stable IDs, original targets and ordinary oracle.
    """
    # Preserve the one audited generator for each family. Random23 originally
    # asks for every occupied card, while Random83 retains its chosen target.
    if family == "random83":
        rows = _original_redundancy_control_rows()
    else:
        assert family == "random23"
        rows = [(words, valid, counts, strong,
                 tuple(slot for slot, present in enumerate(valid) if present))
                for words, valid, counts, strong in _original_copy_control_rows()]
    cases, ordinary = [], []
    for words, valid, counts, strong, _ in rows:
        expected = matching_oracle.support(words, valid, counts)
        inputs = _hidden_supplier_scope(words, strong, counts)
        available = sum(1 << identity for identity, copies
                        in enumerate(counts) if copies > 0)
        independent = tuple(word & available if present else 0
                            for word, present in zip(words, valid))

        # Direct zero-copy removal has a public count proof. Other matching
        # narrowing conservatively names every original concealed participant.
        participants = sum(1 << slot for slot, present in enumerate(valid) if present)
        proof = [(participants if present and supported != initial else 0, 0)
                 for present, supported, initial in zip(valid, expected.masks, independent)]
        supported = jnp.asarray(expected.masks, jnp.uint32)
        occupied = jnp.asarray(valid, jnp.bool_)
        inputs.update(support=supported, ground=supported, hidden=occupied,
                      owned=occupied, dependencies=jnp.asarray(proof, jnp.uint32))
        cases.append(inputs)
        ordinary.append(expected)
    batch = {name: jnp.stack([case[name] for case in cases]) for name in cases[0]}
    occupied = jnp.asarray([row[1] for row in rows], jnp.bool_)
    original_ids = jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), occupied.shape)
    return batch, occupied, original_ids, tuple(row[4] for row in rows), ordinary


def _original_mixed_last_copy_scope(identity, discarded):
    """Declare original mixed-source premises beside a fully uncertain target.

    Args:
        identity: Original live Red identity, beginning with R3.
        discarded: Original public discard count for that live identity.

    Returns:
        Current duplicate inputs with literal Grounded and retained unary words.
    """
    # Preserve standard copies minus the original public R1 Play and the exact
    # visible Bob/Cathy hands. The source and target remain concealed originals.
    counts = [(3, 2, 2, 2, 1)[current % 5] for current in range(25)]
    for visible_or_played in (0, 5, 7, 12, 17, 22, 0, 8, 13, 18, 23):
        counts[visible_or_played] -= 1
    counts[identity] -= discarded
    full = (1 << 25) - 1
    words = (1 | (1 << identity), full)
    inputs = _hidden_supplier_scope(words, (True, False), counts, dead=1)

    # Only the declared accepted unary source allows dead R1 or the live copy.
    # Ordinary literal knowledge stays broad; no learned HSM record is injected.
    inputs.update(ground=jnp.full(2, full, jnp.uint32))
    return inputs


@pytest.mark.jax
@pytest.mark.parametrize("qualified, circular, expected", [
    ((True, True, False), False, [0, 0, 66]),
    ((True, False, False), False, [0, 0, 0]),
    ((True, True, False), True, [0, 0, 0]),
], ids=("independent-original-cohort", "one-qualified-original",
        "outside-card-is-a-premise"))
def test_original_ambiguous_cohort_publishes_only_independent_duplicates(
    qualified, circular, expected,
):
    """Keep the original R2/Y2 duplicate without naming one universal supplier.

    Args:
        qualified: Original cards independently promised as mandatory-live sources.
        circular: Whether source evidence depends on the outside target itself.
        expected: Worked duplicate words for all three original cards.
    """
    # Two qualified originals reserve both useful identities while retaining
    # their ambiguity. The outside target may use only independent evidence.
    inputs, original_ids = _original_ambiguous_supplier_scope(qualified, circular)
    cohort = FIND_REQUIRED(inputs["support"], inputs["strong"], original_ids,
                           inputs["dependencies"])
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)

    # The cohort can vary its supplier without giving either member permission
    # to call itself duplicated. A dependency on the target defeats its proof.
    assert inputs["support"].tolist() == [66, 66, 66]
    assert bool(cohort.feasible) is True
    assert int(cohort.mask) == (66 if qualified[1] else 0)
    assert result.tolist() == expected


@pytest.mark.jax
@pytest.mark.parametrize("target_dependency, missing_slot, strong_source, duplicated", [
    (False, None, True, 0), (True, None, True, 0),
    (False, 3, True, 4), (False, None, False, 0), (False, 4, True, 0),
], ids=("independent-source", "target-dependent-source", "one-cohort-card",
        "no-qualified-source", "irrelevant-Y2-removed"))
def test_original_joint_physical_cohort_cannot_supply_a_false_duplicate(
    target_dependency, missing_slot, strong_source, duplicated,
):
    """Keep the target useful when two other originals need one remaining R3.

    Args:
        target_dependency: Whether source zero's premise also names target one.
        missing_slot: Original physical slot removed only in a contrast control.
        strong_source: Whether source zero retains its independent useful role.
        duplicated: Worked target-one R3 duplicate word for this control.
    """

    # Preserve the original SELF words and public/visible copy counts. The
    # two {R3,R5} originals need one R3 because only one physical R5 exists.
    words = (5, 36, 20, 20, 64)
    counts = [(3, 2, 2, 2, 1)[identity % 5] for identity in range(25)]
    for identity in (0, 0, 5, 7, 12, 17, 22, 8, 13, 18, 23):
        counts[identity] -= 1
    domains = jnp.asarray(words, jnp.uint32)
    capacity = jnp.asarray(counts, jnp.int32)
    present = tuple(slot != missing_slot for slot in range(5))
    valid = jnp.asarray(present, jnp.bool_)
    physical = FIND_SUPPORT(domains, valid, capacity)
    expected = matching_oracle.support(words, present, tuple(counts))
    assert bool(physical.feasible) is expected.feasible is True
    assert physical.masks.tolist() == list(expected.masks)
    assert physical.masks.tolist() == [word if keep else 0
                                      for word, keep in zip(words, present)]

    # The accepted source may be dead R1 or useful R3. Original membership and
    # target-dependent evidence stay explicit rather than borrowing a witness.
    bits = jnp.asarray(((1, 0), (2, 0), (4, 0), (8, 0), (16, 0)), jnp.uint32)
    proof = bits.at[0, 0].set(3 if target_dependency else 1)
    zeros = jnp.zeros((25, 2), jnp.uint32)
    result = PROJECT_DUPLICATES(
        support=physical.masks, raw=domains, ground=physical.masks,
        positive=jnp.asarray((5, 0, 0, 0, 0), jnp.uint32),
        strong=jnp.asarray((strong_source, False, False, False, False)),
        dependencies=proof, card_bits=bits, hidden=valid, owned=valid,
        capacity=capacity, dead=jnp.uint32(1),
        source_masks=jnp.zeros(5, jnp.uint32), source_dependencies=proof,
        required_mask=jnp.uint32(0), cohort_dependencies=zeros,
        reserved_mask=jnp.uint32(0), reserved_dependencies=zeros)

    # With both cohort originals, target R3 forces source zero to dead R1.
    # Removing one cohort card permits coexistence; removing an irrelevant Y2
    # cannot change that contradiction. Losing source trust also removes proof.
    assert int(physical.masks[1]) == 36
    assert int(result[1]) & 4 == duplicated


@pytest.mark.jax
def test_original_dead_alternative_keeps_physical_support_without_duplication():
    """Keep both mixed R2/G2 sources possible beside an independent literal G2."""

    # Original mixed strong cards may both be dead R2. Their useful role does
    # not force either one to take G2 while a third literal G2 consumes a copy.
    words, strong = (2050, 2050, 2048), (True, True, False)
    counts = (0, 2) + (0,) * 9 + (2,) + (0,) * 13
    inputs = _hidden_supplier_scope(words, strong, counts, dead=2)
    valid = jnp.ones(3, jnp.bool_)
    physical = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    expected = matching_oracle.support(words, (True,) * 3, counts)
    assert bool(physical.feasible) is expected.feasible is True
    assert physical.masks.tolist() == list(expected.masks) == list(words)

    # Mandatory useful matching cannot silently discard the dead alternative.
    # Only wholly live original promises enter that separate certificate.
    live_sources = jnp.asarray(strong) & ((inputs["support"] & inputs["dead"]) == 0)
    cohort = FIND_REQUIRED(inputs["support"], live_sources,
                           jnp.arange(3, dtype=jnp.int32), inputs["dependencies"])
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert bool(cohort.feasible) is True
    assert int(cohort.mask) == 0
    assert inputs["support"].tolist() == list(words)
    assert result.tolist() == [0, 0, 0]


@pytest.mark.jax
@pytest.mark.parametrize("source_case, target, expected", [
    (0, 2, [0, 0, 3, 0]), (1, 2, [0, 0, 0, 0]), (2, 0, [0, 0, 3, 0]),
], ids=("original-outside-target", "original-single-ambiguous-source",
        "original-target-is-promised"))
def test_original_redundancy_targets_require_independent_supplier_membership(
    source_case, target, expected,
):
    """Publish original R1/R2 coverage without letting a target donate to itself.

    Args:
        source_case: Original fixed Random83-family control ordinal, zero to two.
        target: That original control's selected occupied target position.
        expected: Independently worked duplicate words for all four fixed slots.
    """

    # Two qualified R1/R2 originals protect an outside copy. One ambiguous
    # original guarantees neither identity, and a cohort member cannot donate.
    inputs, valid, original_ids, original_target = (
        _original_redundancy_consumer_scope(source_case))
    assert original_target == target
    physical = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    reference = matching_oracle.support(
        tuple(inputs["raw"].tolist()), tuple(valid.tolist()),
        tuple(inputs["capacity"].tolist()))
    assert bool(physical.feasible) is reference.feasible is True
    assert physical.masks.tolist() == list(reference.masks) == [3, 3, 3, 0]
    cohort = FIND_REQUIRED(inputs["support"], inputs["strong"] & valid,
                           original_ids, inputs["dependencies"])
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)

    # Original unary premises are already physically supported. No narrowed
    # source borrows target information without declaring that dependency.
    assert inputs["support"].tolist() == [3, 3, 3, 0]
    assert bool(cohort.feasible) is True
    assert int(cohort.mask) == (0 if source_case == 1 else 3)
    assert result.tolist() == expected
    assert int(result[target]) == (3 if source_case == 0 else 0)


@pytest.mark.jax
@pytest.mark.parametrize("identity, discarded", [(2, 1), (4, 0)],
                         ids=("last-r3", "only-r5"))
def test_original_mixed_last_copy_support_keeps_target_live_identity(
    identity, discarded,
):
    """Retain the target's live possibility when the source may be dead R1.

    Args:
        identity: Original remaining live Red identity, starting with R3.
        discarded: Original publicly removed-copy count for that identity.
    """
    # , last-remaining-copy function.
    # The independently declared source still permits dead R1. Its established
    # live role cannot turn the sole possible target copy into a duplicate.
    inputs = _original_mixed_last_copy_scope(identity, discarded)
    full = (1 << 25) - 1
    source_word = 1 | (1 << identity)
    valid = jnp.ones(2, jnp.bool_)
    literal = FIND_SUPPORT(inputs["ground"], valid, inputs["capacity"])
    retained = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    literal_oracle = matching_oracle.support(
        (full, full), (True, True), tuple(inputs["capacity"].tolist()))
    retained_oracle = matching_oracle.support(
        (source_word, full), (True, True), tuple(inputs["capacity"].tolist()))
    assert bool(literal.feasible) is literal_oracle.feasible is True
    assert bool(retained.feasible) is retained_oracle.feasible is True
    assert literal.masks.tolist() == list(literal_oracle.masks) == [full, full]
    assert retained.masks.tolist() == list(retained_oracle.masks) == [source_word, full]
    assert inputs["support"].tolist() == [source_word, full]
    assert [int(inputs["capacity"][index]) for index in (0, identity)] == [1, 1]
    witness = matching_oracle.support(
        (1, 1 << identity), (True, True), tuple(inputs["capacity"].tolist()))
    assert witness.feasible is True
    assert witness.masks == (1, 1 << identity)

    # Assigning source R1 and target the live identity is a concrete possible
    # counterexample. Mixed source words never acquire a mandatory-live cohort.
    qualified = inputs["strong"] & ((inputs["support"] & inputs["dead"]) == 0)
    cohort = FIND_REQUIRED(inputs["support"], qualified,
                           jnp.arange(2, dtype=jnp.int32), inputs["dependencies"])
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert inputs["positive"].tolist() == [source_word, 0]
    assert inputs["strong"].tolist() == [True, False]
    assert bool(cohort.feasible) is True
    assert int(cohort.mask) == 0
    assert result.tolist() == [0, 0]
    assert int(retained.masks[1]) & (1 << identity)


@pytest.mark.jax
def test_original_literal_donors_do_not_require_a_strong_useful_role():
    """Publish original R1 duplication from literal copies beside a strong R2."""
    # , original controlled ordinal8 and target2.
    # Its old R1 floor and R2 target eligibility are retired. Current literal
    # knowledge qualifies the two R1 copies without manufacturing strong roles.
    inputs, valid, original_ids, target = _original_literal_consumer_scope()
    assert target == 2
    assert inputs["raw"].tolist() == inputs["support"].tolist() == [1, 2, 1, 0]
    assert valid.tolist() == [True, True, True, False]
    assert inputs["strong"].tolist() == [False, True, False, False]
    assert inputs["positive"].tolist() == [0, 2, 0, 0]
    assert inputs["capacity"].tolist() == [2, 2] + [0] * 23
    physical = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    expected = matching_oracle.support(
        (1, 2, 1, 0), (True, True, True, False), (2, 2) + (0,) * 23)
    assert bool(physical.feasible) is expected.feasible is True
    assert physical.masks.tolist() == list(expected.masks) == [1, 2, 1, 0]
    qualified = valid & inputs["strong"]
    cohort = FIND_REQUIRED(inputs["support"], qualified,
                           original_ids, inputs["dependencies"])
    required = matching_oracle.required((1, 2, 1, 0), (False, True, False, False))
    assert bool(cohort.feasible) is required.feasible is True
    assert int(cohort.mask) == required.mask == 2

    # R2 cannot certify either R1, and an original cannot donate to itself.
    # Each R1 target instead has the other independently known physical copy.
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert result.tolist() == [1, 0, 1, 0]
    assert int(result[target]) == 1
    assert inputs["dependencies"].tolist() == [[0, 0]] * 4


@pytest.mark.jax
def test_original_random_consumer_retains_independent_zero_capacity_evidence():
    """Keep original ordinal10's R1 supplier after public R3 capacity is zero."""
    # , first Random83 ordinal10 and original target3.
    # Its source loses R3 from independent copy counts, without reading or
    # promoting the target. Nonempty absent words remain original raw evidence.
    inputs, valid, original_ids, target = _original_zero_capacity_consumer_scope()
    assert target == 3
    assert inputs["raw"].tolist() == [5, 4, 3, 7]
    assert valid.tolist() == [True, False, False, True]
    assert inputs["strong"].tolist() == [True, False, False, False]
    assert inputs["positive"].tolist() == [5, 0, 0, 0]
    assert inputs["capacity"].tolist() == [2, 2] + [0] * 23
    physical = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    expected = matching_oracle.support(
        (5, 4, 3, 7), (True, False, False, True), (2, 2) + (0,) * 23)
    assert bool(physical.feasible) is expected.feasible is True
    assert physical.masks.tolist() == list(expected.masks) == [1, 0, 0, 3]
    assert inputs["ground"].tolist() == inputs["support"].tolist() == [1, 0, 0, 3]
    assert inputs["dependencies"].tolist() == [[0, 0]] * 4
    cohort = FIND_REQUIRED(inputs["support"], valid & inputs["strong"],
                           original_ids, inputs["dependencies"])
    required = matching_oracle.required((1, 0, 0, 3), (True, False, False, False))
    assert bool(cohort.feasible) is required.feasible is True
    assert int(cohort.mask) == required.mask == 1

    # Both possible target identities coexist with the original R1 donor.
    # Only R1 is duplicated; the target keeps its distinct R2 possibility.
    witness = matching_oracle.support(
        (1, 0, 0, 1), (True, False, False, True), (2, 2) + (0,) * 23)
    assert witness.feasible is True
    result = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert result.tolist() == [0, 0, 0, 1]
    assert int(result[target]) == 1


@pytest.mark.jax
@pytest.mark.parametrize("family", ("random83", "random23"))
def test_original_consumer_families_keep_independent_sources_and_copy_bounds(family):
    """Retain every original vector under the current shared certificate contract.

    Args:
        family: Original Random83 or Random23 generator family.
    """
    # Both ordinary and useful channels retain their original vectors. The
    # consumer uses prepared domains with explicit proof behind any narrowing.
    inputs, valid, original_ids, targets, ordinary = _original_consumer_vectors(family)
    count = len(ordinary)
    assert count == (128 if family == "random83" else 512)
    physical = FIND_SUPPORT_BATCH(inputs["raw"], valid, inputs["capacity"])
    assert physical.feasible.tolist() == [item.feasible for item in ordinary]
    assert physical.masks.tolist() == [list(item.masks) for item in ordinary]
    assert inputs["support"].tolist() == physical.masks.tolist()
    qualified = valid & inputs["strong"] & (inputs["support"] != 0)
    cohort = FIND_REQUIRED_BATCH(inputs["support"], qualified,
                                 original_ids, inputs["dependencies"])
    required = [matching_oracle.required(tuple(words), tuple(promised))
                for words, promised in zip(inputs["support"].tolist(), qualified.tolist())]
    assert cohort.feasible.tolist() == [item.feasible for item in required]
    assert cohort.mask.tolist() == [item.mask for item in required]
    actual = PROJECT_DUPLICATE_BATCH(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)

    # Independently validate each shared original certificate, then count tiny
    # equal-domain groups under the documented local physical-copy bound.
    # This does not demand exact per-target absence or a chosen certificate.
    for row in range(count):
        plain = {name: values[row].tolist() for name, values in inputs.items()}
        expected = matching_oracle.current_duplicates(
            plain, int(cohort.mask[row]), cohort.members[row].tolist(),
            cohort.dependencies[row].tolist())
        assert actual[row].tolist() == list(expected), (family, row, targets[row])
        assert all(word == 0 for word, present
                   in zip(actual[row].tolist(), valid[row].tolist()) if not present)
        if family == "random83":
            assert bool(valid[row, targets[row]]), row
    if family == "random83":
        assert targets[:10] == (2, 2, 0, 0, 2, 2, 2, 2, 2, 2)
        assert targets[10] == 3
