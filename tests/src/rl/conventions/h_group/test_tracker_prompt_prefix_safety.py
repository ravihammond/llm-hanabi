# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Keep original prefix, ordered-candidate and observer-window safeguards."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    clue_sources,
    knowledge,
    provenance,
    records,
    role_projection,
    scope_records,
    support_lanes,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support, record_support
from tests.src.rl.conventions.h_group.scenario_support import Scenario


RED, YELLOW, GREEN, WHITE, BLUE = (1 << identity for identity in (1, 6, 11, 16, 21))
OTHERS = RED | YELLOW | GREEN | WHITE
TWOS = OTHERS | BLUE

PREFIX_CASES = (
    ("two-colours", (GREEN | BLUE, GREEN | BLUE, RED, OTHERS, OTHERS),
     (0, 1, 2), RED | GREEN | BLUE, 1, (11, 21, 1, 6, 16)),
    ("heterogeneous", (RED | YELLOW, OTHERS, YELLOW | GREEN, BLUE, OTHERS),
     (0, 2, 3), TWOS, 21, (1, 6, 11, 21, 16)),
    ("empty", (BLUE, OTHERS, OTHERS, OTHERS, OTHERS),
     (0, 1, 2, 3, 4), TWOS, 21, (21, 1, 6, 11, 16)),
    ("impossible", (RED, RED, BLUE, OTHERS, OTHERS),
     (0, 1, 2), RED | BLUE, 21, ()),
    ("partial", (OTHERS, OTHERS, OTHERS, BLUE, OTHERS),
     (0, 1, 2, 3), TWOS, 21, (1, 6, 11, 21, 16)),
)


def original_prefix(domains, attempted, required):
    """Declare one original local lane in the retained five-candidate grammar.

    Args:
        domains: Five independently specified original first-hand words.
        attempted: Original positions eligible in their chronological order.
        required: Zero-based rank-two identity required by this supplier stage.

    Returns:
        Original Play routes and ten supplied concealed-card possibility words.
    """
    # These are immutable component premises, not a generated game history.
    # The removed public focus supplies its own rank-three identity separately.
    empty = records.empty_play_routes(())
    candidates = jnp.full((5,), -1, jnp.int32)
    for position in attempted:
        candidates = candidates.at[position].set(position)
    routes = records.make_play_routes(
        empty.identities.at[0].set(required + 1),
        empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(1 << required),
        empty.stage_roles.at[0, 0].set(2),
        empty.candidate_ids.at[0, 0].set(candidates), empty.conditional,
    )
    return routes, jnp.asarray((*domains, *([TWOS] * 5)), jnp.uint32)


def project_prefix(routes, domains, required, playable):
    """Apply the current bounded consumer to this same original local window.

    Args:
        routes: Original local Prompt lane and unused sibling alternatives.
        domains: Ten supplied concealed-card words.
        required: Independently specified rank-two supplier identity.
        playable: Historical playable word before the ordered original attempts.

    Returns:
        Actual compatibility, necessary domains and local certification fields.
    """
    # Exactly two copies of every two can fill the ten supplied hidden cards.
    # No generated answers or enumeration determine this independent capacity.
    capacity = jnp.zeros(25, jnp.int32).at[jnp.asarray((1, 6, 11, 16, 21))].set(2)
    revealed = jnp.full((50,), -1, jnp.int8).at[20].set(required + 1)
    return support_lanes.group_views(
        routes, records.empty_save_routes(()), 20, jnp.arange(10), revealed,
        domains, jnp.zeros((10, 2), jnp.uint32), jnp.zeros(10, jnp.bool_),
        jnp.ones(10, jnp.bool_), capacity,
        jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20))),
        jnp.uint32(playable),
    )


@pytest.mark.jax
@pytest.mark.parametrize(
    "case, domains, attempted, playable, required, witness", PREFIX_CASES,
    ids=[case[0] for case in PREFIX_CASES],
)
def test_original_prompt_prefix_preserves_safe_witnesses_and_rejects_repeated_rank(
    case, domains, attempted, playable, required, witness,
) -> None:
    """Keep all five original controls without demanding exact joint marginals.

    Args:
        case: Original worked prefix case for readable failure coordinates.
        domains: Original first-hand words, independent of the actual consumer.
        attempted: Original chronological candidate positions.
        playable: Historical safe-response identities.
        required: Original selected rank-two identity.
        witness: Independently worked safe first-hand assignment, or none.
    """
    # The complete oracle is retired. Four concrete safe assignments
    # must survive; the repeated singleton Red2 prefix must instead be empty.
    routes, words = original_prefix(domains, attempted, required)
    result = project_prefix(routes, words, required, playable)
    repeated = project_prefix(routes, words, required, playable)
    assert bool(result.possible[0]) == bool(witness), case
    assert not bool(result.possible[1:].any())
    if witness:
        complete = (*witness, 1, 6, 11, 16, 21)
        assert all(int(word) & (1 << identity)
                   for word, identity in zip(result.domains[0], complete, strict=True))
    assert result.possible.tolist() == repeated.possible.tolist()
    assert result.certified.tolist() == repeated.certified.tolist()
    assert result.domains.tolist() == repeated.domains.tolist()


@pytest.mark.jax
@pytest.mark.parametrize(
    "original_word, possible", ((GREEN | BLUE, True), (GREEN, False)),
    ids=("weak-two-colour-readers", "only-green-readers"),
)
def test_original_prefix_needs_its_readers_without_erasing_weak_green_possibilities(
    original_word, possible,
):
    """Keep both weak G2 possibilities while rejecting a forced repeated G2.

    Args:
        original_word: Original G2/B2 possibilities, or only G2 on both attempts.
        possible: Independently specified compatibility of this original route.
    """
    # Sources prefix_proofs8/26 retain one bounded original Prompt window.
    # A physical assignment with two G2s exists in both controls; physical
    # copies alone cannot make two successive G2 attempts safe before R2.
    routes, words = original_prefix(
        (original_word, original_word, RED, OTHERS, OTHERS), (0, 1, 2), 1)
    physical = (11, 11, 1, 6, 16, 1, 6, 16, 21, 21)
    assert all(int(word) & (1 << identity)
               for word, identity in zip(words, physical, strict=True))
    assert all(physical.count(identity) == 2 for identity in (1, 6, 11, 16, 21))
    result = project_prefix(routes, words, 1, RED | GREEN | BLUE)
    assert bool(result.possible[0]) is possible
    assert not bool(result.possible[1:].any())

    # Before a response, each broad original may still be G2. This preserves
    # their necessary possibilities, not a chosen simultaneous safe assignment.
    if possible:
        assert all(int(word) & GREEN for word in result.domains[0, :2])
    assert words[:2].tolist() == [original_word, original_word]
    assert routes.candidate_ids[0, 0].tolist() == [0, 1, 2, -1, -1]


def two_original_prompt_candidates():
    """Declare one original R2 focus with its ordered R1 supplier disjunction.

    Returns:
        Original route records and the three independently specified card words.
    """
    # This fixture itself supplied this local relationship. The current record
    # grammar keeps original0/1 in order without inventing a played clue history.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(1), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, 0].set(1),
        empty.stage_roles.at[0, 0].set(2),
        empty.candidate_ids.at[0, 0, :2].set(jnp.asarray((0, 1))),
        empty.conditional,
    )
    support = jnp.asarray(((1 << 0) | (1 << 20),
                           (1 << 0) | (1 << 10), 1 << 1), jnp.uint32)
    return routes, support



def project_original_candidates(routes, support):
    """Read one original disjunction through actual support and role producers.

    Args:
        routes: The declared original Prompt lane and unused sibling alternatives.
        support: Supplied literal-domain premises for originals0/1 and focus5.

    Returns:
        Actual local domains and the semantic role/reply words they establish.
    """
    # Current ordinary copy limits leave both distinct original domains possible.
    # Shared role reduction must preserve both possible R1 suppliers independently.
    cards = jnp.asarray((0, 1, 5), jnp.int32)
    saves = records.empty_save_routes(())
    playable = jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20)))
    views = support_lanes.group_views(
        routes, saves, 5, cards, jnp.full((50,), -1, jnp.int32), support,
        jnp.zeros((3, 2), jnp.uint32), jnp.zeros(3, jnp.bool_),
        jnp.asarray((True, True, False)),
        jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32), jnp.uint32(0), playable,
    )
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    roles, ready = role_projection.group_laws(
        routes, saves, 5, cards, shared, views.domains, views.possible,
        jnp.broadcast_to(support, views.domains.shape), playable,
    )
    return views, roles, ready



@pytest.mark.jax
def test_original_prompt_keeps_both_ordered_candidates_and_their_other_identities() -> None:
    """Retain both original R1 suppliers without erasing their B1/G1 uncertainty."""
    # The independent literal words are the complete expected result;
    # a new calculation cannot supply its own expected possibilities or roles.
    routes, support = two_original_prompt_candidates()
    views, roles, ready = project_original_candidates(routes, support)
    assert views.possible.tolist() == [True] + [False] * 9
    assert views.domains[0, :2].tolist() == [1048577, 1025]
    assert roles[:2, 1].tolist() == [1, 1]
    assert routes.candidate_ids[0, 0, :2].tolist() == [0, 1]
    assert ready[:2, 1].tolist() == [0, 0]
    assert int(roles[2, 0]) == 2
    assert int(ready[2, 0]) == 0


@pytest.mark.jax
def test_independent_blue_promise_redirects_only_the_original_red_prompt():
    """Keep the exact B1 promise and remaining original R1 supplier."""
    # The historical source supplies its independent B1 promise directly. This
    # current local input does likewise without pretending to generate that clue.
    routes, support = two_original_prompt_candidates()
    support = support.at[0].set(jnp.uint32(1 << 20))
    views, roles, _ = project_original_candidates(routes, support)
    assert views.possible.tolist() == [True] + [False] * 9
    assert views.domains[0, :2].tolist() == [1 << 20, 1]
    assert roles[:2, 1].tolist() == [0, 1]
    assert routes.candidate_ids[0, 0, :2].tolist() == [0, 1]
    assert int(roles[2, 0]) == 2


def declared_prompt_before_blue_clue():
    """Pair the original supplied Prompt with a genuine next Blue-clue boundary.

    Returns:
        Actual scenario carrying the declared old component and its group index.
    """
    # Yellow advances the real authority to Bob without establishing this old
    # Prompt. The historical test supplies that earlier relation and its two
    # asymmetric unary premises; only the later Blue promise is generated.
    scenario = Scenario(2, {0: (20, 0, 7, 12, 17), 1: (1, 6, 11, 16, 21)})
    setup = scenario.advance(11)
    assert setup.follows.tolist() == [False]
    assert setup.violations.tolist() == [True]
    assert setup.capacity_overflow.tolist() == [False]
    assert setup.unresolved.tolist() == [False]
    routes, support = two_original_prompt_candidates()
    bank = scenario.state.clues
    old_group = int(bank.count[0])

    def retain_original(table, original):
        """Put the same declared original route into each observer's local row.

        Args:
            table: Current batched route field retaining all original groups.
            original: One supplied local route field shared by the observers.

        Returns:
            The field with only the new declared component group populated.
        """
        # The earlier real public event remains intact in its own group.
        return table.at[0, :, old_group].set(original)

    bank = bank.replace(
        count=bank.count.at[0].set(old_group + 1),
        giver=bank.giver.at[0, old_group].set(0),
        target=bank.target.at[0, old_group].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, old_group, 0].set(5),
        focus_card_ids=bank.focus_card_ids.at[0, :, old_group].set(5),
        accepted=bank.accepted.at[0, :, old_group].set(True),
        play_routes=jax.tree.map(retain_original, bank.play_routes, routes))

    # Both authority and tracker read the same declared unary premises. The
    # actual B1/R1 cards satisfy them; neither supplied word selects B1 or R1.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    allowed = ((support[:2, None] & bits) != 0).astype(scenario.authority.card_knowledge.dtype)
    scenario.authority = scenario.authority.replace(
        card_knowledge=scenario.authority.card_knowledge.at[0, 0, :2].set(allowed))
    scenario.state = scenario.state.replace(
        literal_masks=scenario.state.literal_masks.at[0, :2].set(support[:2]), clues=bank)
    prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))
    prepared = prepare(scenario.state, scenario.authority)
    assert prepared.unresolved.tolist() == [False]
    scenario.state = scenario.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return scenario, old_group


@pytest.mark.jax
def test_accepted_blue_clue_redirects_the_same_original_prompt():
    """Generate the later B1 Play promise through an actual accepted Blue clue."""
    # This fixture supplies its old Prompt directly. Keep that premise explicit;
    # only the later independent B1 Play must come from public clue admission.
    scenario, old_group = declared_prompt_before_blue_clue()
    assert scenario.state.ready.support_masks[0, 0, 0, :2].tolist() == [1048577, 1025]
    assert scenario.state.ready.role_masks[0, 0, 0, :2, 1].tolist() == [1, 1]
    original_ids = scenario.state.hand_card_ids.tolist()
    new_group = int(scenario.state.clues.count[0])
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 14)
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert diagnostic.focus_card_ids.tolist() == [[0]]
    assert diagnostic.meaning_identities.tolist() == [[1 << 20, 0, 0, 0, 0]]
    selected = scenario.advance(14)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]

    # This is a new stage-free B1 Play record for the first original, matching
    # the archived independent promise. The old relation must then select its
    # other original R1 without changing either card's identity or membership.
    bank = scenario.state.clues
    routes = bank.play_routes
    blue = routes.alive[0, 0, new_group] & (routes.identities[0, 0, new_group] == 20)
    assert int(blue.sum()) == 1
    assert bank.focus_card_ids[0, 0, new_group].item() == 0
    assert routes.stage_roles[0, 0, new_group, int(blue.argmax())].tolist() == [0] * 4
    assert scenario.state.hand_card_ids.tolist() == original_ids
    assert scenario.state.ready.support_masks[0, 0, 0, :2].tolist() == [1 << 20, 1]
    assert scenario.state.ready.role_masks[0, 0, 0, :2, 1].tolist() == [0, 1]
    assert scenario.state.ready.role_masks[0, 0, 0, 0, 0].item() == 1 << 20
    assert routes.candidate_ids[0, 0, old_group, 0, 0, :2].tolist() == [0, 1]



def original_waiting_bank():
    """Declare the original R1 Prompt then waiting R2 Finesse before R3.

    Returns:
        Immutable current clue bank with only Cathy's original acceptance enabled.
    """
    # This fixture supplied this original relationship directly. These component
    # records test observer membership, not generation through a played history.
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(2), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, :2].set(jnp.asarray((1, 2), jnp.uint32)),
        empty.stage_roles.at[0, :2].set(jnp.asarray((2, 3), jnp.uint8)),
        empty.candidate_ids.at[0, :2, 0].set(jnp.asarray((5, 6))),
        empty.conditional,
    )
    bank = records.empty(1, Topology.standard(3))

    def store(table, value):
        """Keep an identical nonempty route input beside all three observers.

        Args:
            table: Batched observer/group array from the current clue bank.
            value: Original local route field shared by this component premise.

        Returns:
            Array with that supplied field in each observer's first group.
        """
        # Nonaccepting observers deliberately receive poison nonempty inputs.
        # Only the actual accepted-group gate may suppress their resulting duty.
        return table.at[0, :, 0].set(jnp.broadcast_to(value, (3,) + value.shape))

    return bank.replace(
        count=bank.count.at[0].set(1), target=bank.target.at[0, 0].set(2),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(10),
        accepted=bank.accepted.at[0, 2, 0].set(True),
        play_routes=jax.tree.map(store, bank.play_routes, routes),
    )



def waiting_scope():
    """Declare independent local domains while the first original reply waits.

    Returns:
        Current typed scope inputs for Bob's original suppliers and Cathy's focus.
    """
    # These are isolated rule premises. No hidden authority cards are read to
    # make the Finesse succeed, and no supplied readiness Boolean enters the rule.
    cards = jnp.asarray((5, 6, 10), jnp.int32)
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    threes = sum(1 << identity for identity in (2, 7, 12, 17, 22))
    words = jnp.asarray((ones, (1 << 25) - 1, threes), jnp.uint32)
    empty = jnp.zeros((3, 2), jnp.uint32)
    return scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full((50,), -1, jnp.int32),
        raw=words, ground=words,
        positive=jnp.asarray((ones, 0, threes), jnp.uint32),
        strong=jnp.zeros(3, jnp.bool_), original_dependencies=empty,
        hidden=jnp.ones(3, jnp.bool_), owned=jnp.asarray((False, False, True)),
        capacity=jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        dead=jnp.uint32(0),
        playable=jnp.uint32(ones),
        bits=provenance.card_bits(cards),
    )



@pytest.mark.jax
@pytest.mark.parametrize("observer, expected", ((0, 0), (1, 0), (2, 2)))
def test_waiting_finesse_protects_only_its_original_accepting_observer(
    observer: int, expected: int,
) -> None:
    """Keep the original waiting R2 role separate from immediate reply permission.

    Args:
        observer: Original physical reader of the supplied accepted-group bank.
        expected: Independent expected Finesse word, absent or Red2.
    """
    # The old gotten/membership arrays become this actual current reader's
    # scoped live role. The first original R1 stage remains unfinished everywhere.
    bank = original_waiting_bank()
    scope = waiting_scope()
    assert int(scope.raw[1]) == (1 << 25) - 1
    assert int(scope.positive[1]) == 0
    support, proof = scope_records.join_clues(
        scope.raw, scope.original_dependencies, bank, 0, observer, scope,
    )
    roles, ready, _ = scope_records.project_clues(
        support, proof, clue_sources.empty(3), bank, 0, observer, scope,
    )
    assert bank.accepted[0, :, 0].tolist() == [False, False, True]
    assert int(support[1]) == (2 if observer == 2 else (1 << 25) - 1)
    assert int(roles[1, 2]) == expected
    assert int(ready[1, 2]) == 0
    assert bool((roles[1] != 0).any()) is (observer == 2)
    assert int(ready[2, 0]) == 0



def original_two_stage_red_lane():
    """Declare one original R4 alternative with ordered R2 then R3 attempts.

    Returns:
        The current original-record grammar with its unused sibling lanes empty.
    """
    # Original8 precedes7 at the first stage; original6 precedes5 at the next.
    # Those immutable IDs encode the same B2/R2 then B3/R3 this fixture sequence.
    empty = records.empty_play_routes(())
    return records.make_play_routes(
        empty.identities.at[0].set(3), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, :2].set(jnp.asarray((2, 4), jnp.uint32)),
        empty.stage_roles.at[0, :2].set(2),
        empty.candidate_ids.at[0, 0, :2].set(jnp.asarray((8, 7)))
        .at[0, 1, :2].set(jnp.asarray((6, 5))),
        empty.conditional,
    )



@pytest.mark.jax
@pytest.mark.parametrize("crossed_colours", (False, True), ids=("blue-prefix", "crossed-green"))
def test_original_blue_prefix_enables_only_its_later_blue_three(
    crossed_colours: bool,
) -> None:
    """Keep safe B2/B3 progression while rejecting an unadvanced Green3 prefix.

    Args:
        crossed_colours: Replace the later original B3 with an unsupported G3.
    """
    # The giver sees these original singleton identities. This component
    # tests their bounded original-route consumer, not admission of a new clue.
    identities = (2, 12 if crossed_colours else 22, 1, 21, 8, 3)
    words = jnp.left_shift(jnp.uint32(1), jnp.asarray(identities, jnp.uint32))
    result = support_lanes.group_views(
        original_two_stage_red_lane(), records.empty_save_routes(()), 20,
        jnp.asarray((5, 6, 7, 8, 9, 20), jnp.int32),
        jnp.full((50,), -1, jnp.int8), words,
        jnp.zeros((6, 2), jnp.uint32), jnp.zeros(6, jnp.bool_),
        jnp.zeros(6, jnp.bool_), jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32),
        jnp.uint32((1 << 0) | (1 << 10) | (1 << 20)),
        jnp.uint32((1 << 1) | (1 << 11) | (1 << 21) | (1 << 5) | (1 << 15)),
    )

    # B2 safely precedes R2, so only Blue3 can then precede the required R3.
    # No choice products or cross-group inference establish these exact outcomes.
    assert bool(result.possible[0]) is (not crossed_colours)
    assert not bool(result.possible[1:].any())
    if not crossed_colours:
        assert result.domains[0].tolist() == [1 << identity for identity in identities]


@lru_cache
def prepare_original_prefix_facts():
    """Share the actual ready producer for the declared three-player premises.

    Returns:
        Compiled current knowledge preparation with only topology specialized.
    """
    # Original records are runtime inputs, just as they are after a public turn.
    return jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def original_broad_touch_records(bank, groups):
    """Keep public clue geometry beside the source's broad positive promises.

    Args:
        bank: Actual clue records produced by the genuine physical history.
        groups: Actual ordinals of Bob's rank-two and rank-three clues.

    Returns:
        Typed original records containing only those independently supplied notes.
    """
    # The old source directly supplied broad Good Touch; this declared component
    # premise does the same without importing its removed solver representation.
    empty = records.empty(1, Topology.standard(3))
    geometry = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    result = empty.replace(**{name: getattr(bank, name) for name in geometry})
    for group in groups:
        touched = bank.touched_card_ids[0, group]
        masks = jnp.where(touched >= 0, jnp.uint32((1 << 25) - 1), jnp.uint32(0))
        strength = jnp.where(touched >= 0, jnp.uint8(1), jnp.uint8(0))
        result = result.replace(
            accepted=result.accepted.at[0, :, group].set(True),
            touch_masks=result.touch_masks.at[0, :, group].set(masks),
            touch_strength=result.touch_strength.at[0, :, group].set(strength),
            touch_dependencies=result.touch_dependencies.at[0, :, group].set(
                provenance.card_bits(touched)),
        )
    return result


def multistage_prompt_boundary(green_height, extra_prefix, crossed_colours=False):
    """Arrange genuine board and literals before supplying original touch facts.

    Args:
        green_height: Original Green stack height, zero or one.
        extra_prefix: Include the original additional Green2 prefix card.
        crossed_colours: Replace the later original Blue3 with Green3.

    Returns:
        Real authority boundary with current facts derived from declared records.
    """
    # Actual legal moves own every public stack, reveal, draw and rank exclusion.
    # Only the earlier broad positive records are supplied, as in sources328/391.
    draws = (5, 0, 8, 20, 18, 24, 19) if green_height else (5, 0, 8, 24, 19)
    game = Scenario(3, {
        0: (0, 10, 15, 20, 11),
        1: (2, 12 if crossed_colours else 22, 1, 21, 11 if extra_prefix else 8),
        2: (6, 12, 16, 23, 3),
    }, draws=draws)
    history = (5, 14, 20, 7, 14, 0)
    history += (5, 14, 0) if green_height else ()
    history += (21, 14, 0, 22, 14, 0)
    groups = []
    for action in history:
        if action in (21, 22):
            groups.append(int(game.state.clues.count[0]))
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1)[0].tolist() == [1, 0, green_height, 0, 1]
    assert game.state.hand_card_ids[0, 1].tolist() == [5, 6, 7, 8, 9]
    assert not bool(game.state.literal_positive[0, 14])

    # The native producer derives all readiness and observer scopes from these
    # original promises. No expected Play, Prompt or ready result is inserted.
    game.state = game.state.replace(
        clues=original_broad_touch_records(game.state.clues, groups))
    prepared = prepare_original_prefix_facts()(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("crossed_colours", (False, True), ids=("blue-prefix", "crossed-green"))
def test_native_red_clue_requires_its_original_prefix_to_advance_the_later_colour(
    crossed_colours: bool,
) -> None:
    """Judge the original Red4 clue after the real current connection producer.

    Args:
        crossed_colours: Substitute the unsupported later Green3 for Blue3.
    """
    # This fixture requires actual admission, beyond a supplied lane's support.
    game = multistage_prompt_boundary(1, False, crossed_colours)
    verdict = game.evaluate((15,))
    assert verdict.follows.tolist() == [[not crossed_colours]]
    assert verdict.violations.tolist() == [[crossed_colours]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    "green_height, extra_prefix", ((0, False), (1, False), (1, True)),
    ids=("green-unadvanced", "green-playable", "additional-green-prefix"),
)
def test_native_supplier_preserves_blue_in_each_original_multistage_prefix(
    green_height: int, extra_prefix: bool,
) -> None:
    """Keep Bob's safe Blue2 and Blue3 identities after the genuine Red clue.

    Args:
        green_height: Original Green public stack height controlling ambiguity.
        extra_prefix: Add the source's second incidental rank-two prefix card.
    """
    # The three independently specified premises share the native route
    # builder; none requires combinations between separate clue explanations.
    game = multistage_prompt_boundary(green_height, extra_prefix)
    preview = game.evaluate((15,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    result = game.advance(15)
    assert result.follows.tolist() == [True]
    assert result.violations.tolist() == [False]
    assert result.capacity_overflow.tolist() == [False]
    assert result.unresolved.tolist() == [False]
    assert game.authority.cur_player_idx[0].tolist() == [0, 1, 0]

    # Literal ranks alone cannot guarantee these identities survive the new
    # Prompt restrictions: the actual owner's published useful notes must do so.
    own_notes = game.state.ready.good_touch_masks[0, 1, 1]
    assert int(own_notes[3]) & (1 << 21)
    assert int(own_notes[1]) & (1 << 22)


@pytest.mark.jax
def test_giver_cannot_skip_original_yellow_five_to_reach_yellow_three() -> None:
    """Keep the first literal-Yellow candidate in the actual supplier window."""
    # This fixture needs only literal Yellow on Bob, not a supplied accepted route.
    # Incidental clues supply public ranks even when Bob's literal Yellow
    # possibilities make their touches unsafe under his original knowledge.
    game = Scenario(3, {
        0: (11, 0, 10, 15, 20),
        1: (7, 9, 1, 12, 16),
        2: (8, 13, 17, 6, 5),
    }, draws=(0, 0))
    history = ((11, False), (20, False), (9, True),
               (11, False), (21, None), (8, None))
    for action, follows in history:
        update = game.advance(action)
        if follows is not None:
            assert update.follows.tolist() == [follows], action
            assert update.violations.tolist() == [not follows], action
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 2, 0, 0, 0]]
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert int(game.state.hand_card_ids[0, 2, 0]) == 10
    yellow = sum(1 << identity for identity in range(5, 10))
    assert game.state.literal_masks[0, 5:7].tolist() == [yellow, yellow]
    assert game.state.literal_positive[0, 5:7].tolist() == [True, True]
    assert not bool(game.state.ready.role_masks[0, :, 1].any())
    assert not bool(game.state.ready.good_touch_masks[0, :, 1].any())

    # Alice sees Y5 before Y3 in the original reversed response order. Y5 is
    # unsafe at Yellow2; selecting only the later Y3 would manufacture permission.
    verdict = game.evaluate((16,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


def _original_promised_supplier_boundary(kind, force_first):
    """Add the source's positive premises to the shared original candidate case.

    Args:
        kind: Original existing Play1 or Prompt2 supplier instruction.
        force_first: Add the independently supplied first-original B1 Play.

    Returns:
        Copy-consistent scenario and the original route and positive group IDs.
    """
    # Reuse the existing actual board and immutable R1/B1, R1/G1 literals.
    # Only observer0 receives the source's declared component interpretation.
    scenario, original_group = declared_prompt_before_blue_clue()
    bank, old = scenario.state.clues, scenario.state.clues.play_routes
    routes = records.make_play_routes(
        old.identities, old.alive, old.stage_identity_masks,
        old.stage_roles.at[0, :, original_group, 0, 0].set(jnp.uint8(kind)),
        old.candidate_ids, old.conditional)
    bank = bank.replace(play_routes=routes,
        accepted=bank.accepted.at[0, 1, original_group].set(False))
    state = scenario.state.replace(clues=bank)
    positive_group = int(bank.count[0])

    # The original parent supplies positive identity notes without upgrading
    # both to independent mandatory useful copies. Keep that weak strength.
    plan = record_support.touch_only_plan(
        state, (1048577, 1025, 0, 0, 0), (1, 1, 0, 0, 0))
    plan = plan.replace(kind=jnp.ones(1, jnp.int8),
                        accepted=plan.accepted.at[0, 1].set(False))
    state = records.insert(state, plan, jnp.ones(1, jnp.bool_))
    if force_first:
        # A separate original B1 focus chooses the first card's identity. The
        # existing R1 relation must then select its other original candidate.
        blue = record_support.touch_only_plan(
            state, (1 << 20, 0, 0, 0, 0), (1, 0, 0, 0, 0))
        empty = blue.play_routes
        direct = records.make_play_routes(
            empty.identities.at[..., 0].set(jnp.int8(20)),
            empty.alive.at[..., 0].set(True), empty.stage_identity_masks,
            empty.stage_roles, empty.candidate_ids, empty.conditional)
        blue = blue.replace(value=jnp.full(1, 4, jnp.int8),
            focus_card_ids=jnp.zeros((1, 2), jnp.int32), play_routes=direct,
            accepted=blue.accepted.at[0, 1].set(False))
        state = records.insert(state, blue, jnp.ones(1, jnp.bool_))
    scenario.state = state
    return scenario, original_group, positive_group


@pytest.mark.jax
@pytest.mark.parametrize("kind", (1, 2), ids=("existing-play", "original-prompt"))
@pytest.mark.parametrize("force_first", (False, True), ids=("both-originals", "independent-blue"))
def test_original_useful_suppliers_keep_grounded_alternatives_after_an_independent_play(
    kind, force_first,
):
    """Publish the source's four exact supplier-support and Good Touch controls.

    Args:
        kind: Original existing Play1 or Prompt2 supplier instruction.
        force_first: Supply an independent B1 Play for the first original.
    """
    # Source established_connections184 supplies these earlier positive words
    # and route kinds explicitly. Actual knowledge preparation must generate
    # the returned facts; this component does not claim their clue admission.
    scenario, original_group, positive_group = _original_promised_supplier_boundary(
        kind, force_first)
    bank = scenario.state.clues
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [0, 1]
    assert scenario.state.literal_masks[0, :2].tolist() == [1048577, 1025]
    assert bank.touch_masks[0, 0, positive_group, :2].tolist() == [1048577, 1025]
    assert bank.touch_strength[0, 0, positive_group, :2].tolist() == [1, 1]
    assert bank.play_routes.stage_roles[0, 0, original_group, 0, 0].item() == kind
    assert bank.play_routes.candidate_ids[0, 0, original_group, 0, 0].tolist() == [
        0, 1, -1, -1, -1]

    # An independent B1 meaning selects the other original R1. It cannot
    # rewrite either literal reader or borrow a conditional identity as input.
    topology = Topology.standard(2)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    result = knowledge.project_ready(context, bank, topology)
    expected = [1048576, 1] if force_first else [1048577, 1025]
    assert context.feasible[0, 0].tolist() == [True, True]
    assert result.ready.support_masks[0, 0, 0, :2].tolist() == expected
    assert result.ready.good_touch_masks[0, 0, 0, :2].tolist() == expected
    assert result.ready.grounded_masks[0, 0, 0, :2].tolist() == [1048577, 1025]
    prompts = ([0, 1] if force_first else [1, 1]) if kind == 2 else [0, 0]
    assert result.ready.role_masks[0, 0, 0, :2, 1].tolist() == prompts
    assert scenario.state.literal_masks[0, :2].tolist() == [1048577, 1025]
    assert result.unresolved.tolist() == [False]


def _original_identity_only_prefix_overlap(case):
    """Append only declared retired identities on original Prompt candidates.

    Args:
        case: Neutral first/second/both overlap, or two disjoint retained aliases.

    Returns:
        Original and changed records, matching authority and original Prompt ID.
    """
    # The existing component has no positive supplier words. A retired focus
    # may preserve its identity, but must not manufacture positive information.
    scenario, original_group = declared_prompt_before_blue_clue()
    before, boundary = scenario.state, scenario.authority
    if case == "conflict":
        # Ordinary knowledge starts unconstrained. Only the two independently
        # supplied semantic identities make this deliberate upstream input fail.
        before = before.replace(literal_masks=before.literal_masks.at[0, 0].set(
            jnp.uint32((1 << 25) - 1)))
        boundary = boundary.replace(card_knowledge=boundary.card_knowledge.at[0, 0, 0].set(
            jnp.ones(25, boundary.card_knowledge.dtype)))
        aliases = ((0, (0, 20)), (0, (10,)))
    else:
        aliases = {"first": ((0, (0, 20)),), "second": ((1, (0, 10)),),
                   "both": ((0, (0, 20)), (1, (0, 10)))}[case]
    after = before
    for original, identities in aliases:
        # Retain the same nonempty payload beside the rejecting observer too.
        # These explicit component premises make no public-admission claim.
        empty = records.empty_play_routes((1, 2))
        routes = records.make_play_routes(
            empty.identities.at[0, :, :len(identities)].set(jnp.asarray(identities, jnp.int8)),
            empty.alive.at[0, :, :len(identities)].set(True),
            empty.stage_identity_masks, empty.stage_roles, empty.candidate_ids,
            empty.conditional)
        routes = routes.replace(retired=routes.alive)
        plan = record_support.touch_only_plan(after, (0,) * 5, (0,) * 5)
        plan = plan.replace(
            kind=jnp.ones(1, jnp.int8),
            touched_card_ids=plan.touched_card_ids.at[0, 0].set(original),
            focus_card_ids=jnp.full((1, 2), original, jnp.int32),
            accepted=jnp.asarray(((True, False),)), play_routes=routes)
        after = records.insert(after, plan, jnp.ones(1, jnp.bool_))
    return before, after, boundary, original_group


@pytest.mark.jax
@pytest.mark.parametrize("case", ("first", "second", "both", "conflict"))
def test_identity_only_prefix_overlaps_preserve_readers_or_simplify_conflicts(case):
    """Keep neutral original identities separate from duties and contradictions.

    Args:
        case: Retired identity focus on either candidate, both, or disjoint aliases.
    """
    # Source prefix_reader_overlap50 keeps identity-only focuses on existing
    # prefix originals. Disjoint retained identities require simplification
    # without deriving joint worlds or changing the original clue records.
    before, after, boundary, original_group = _original_identity_only_prefix_overlap(case)
    topology = Topology.standard(2)
    contexts = [knowledge.prepare_context(state, boundary, topology)
                for state in (before, after)]
    results = [knowledge.project_ready(context, state.clues, topology)
               for context, state in zip(contexts, (before, after), strict=True)]
    assert contexts[0].feasible[0, 0].tolist() == [True, True]
    assert contexts[0].base.positive[0, 0, :2].tolist() == [0, 0]
    for group in range(int(before.clues.count[0]), int(after.clues.count[0])):
        routes = after.clues.play_routes
        assert after.clues.accepted[0, :, group].tolist() == [True, False]
        assert bool(jnp.all(~routes.alive[0, 0, group] | routes.retired[0, 0, group]))
        assert not bool(routes.stage_roles[0, 0, group].any())

    # Added semantic records cannot rewrite physical/literal card knowledge.
    np.testing.assert_array_equal(results[0].ready.grounded_masks,
                                  results[1].ready.grounded_masks)
    np.testing.assert_array_equal(before.literal_masks, after.literal_masks)
    np.testing.assert_array_equal(
        before.clues.play_routes.candidate_ids[0, 0, original_group],
        after.clues.play_routes.candidate_ids[0, 0, original_group])
    if case != "conflict":
        assert contexts[1].base.positive[0, 0, :2].tolist() == [0, 0]
        assert contexts[1].base.strong[0, 0, :2].tolist() == [False, False]
        for old, new in zip(jax.tree.leaves(results[0].ready),
                            jax.tree.leaves(results[1].ready), strict=True):
            np.testing.assert_array_equal(old, new)
        scope = knowledge.select_inputs(contexts[1].inputs, (0, 0, 1))
        sources = knowledge.select_inputs(contexts[1].sources, (0, 0, 1))
        readers = scope_records.window_readers(contexts[1].support[0, 0, 1], sources, scope)
        assert readers[:2].tolist() == [1048577, 1025]
        assert results[1].unresolved.tolist() == [False]
    else:
        # This deliberately inconsistent upstream component supplies two
        # disjoint retained identities. It claims no possible public admission.
        assert int(before.literal_masks[0, 0]) == (1 << 25) - 1
        assert int(contexts[1].base.raw[0, 0, 0]) == 0
        assert contexts[1].feasible[0, 0].tolist() == [True, True]
        assert results[1].ready.simplified.tolist() == [[[True, True], [False, False]]]
        np.testing.assert_array_equal(results[1].ready.support_masks[0, 0],
                                      results[1].ready.grounded_masks[0, 0])
        for field in ("good_touch_masks", "duplicated_masks", "role_masks",
                      "ready_masks", "condition_flags", "useful_copy_guaranteed",
                      "required_masks"):
            assert not bool(getattr(results[1].ready, field)[0, 0].any())
        assert results[1].unresolved.tolist() == [False]
