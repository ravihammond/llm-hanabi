# Copyright (c) 2026 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Reuse original recipient permission before inventing a hidden self-Prompt."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, authority, card_rules, connection_rules, knowledge, provenance,
    records, support_lanes,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import clue_rule_test_support
from tests.src.rl.conventions.h_group.scenario_support import Scenario


GREEN_ONE = 1 << 10
GREEN_TWO = 1 << 11
WHITE_BLUE_TWOS = (1 << 16) | (1 << 21)
prepare_supplier_notes = jax.jit(partial(
    knowledge.prepare_ready, topology=Topology.standard(3)))


def conditioned_recipient_inputs(prior_play: int):
    """Declare unresolved supplier knowledge beside its original permissions.

    Args:
        prior_play: Existing named Play identity word on the original supplier.

    Returns:
        Current typed connection inputs with one game and one requested observer.
    """
    # No actual clue distinguishes the supplier's G1/G2 possibilities. A focus
    # hypothesis cannot become independent knowledge that the supplier is G1.
    cards = jnp.full((15,), -1, jnp.int32).at[5].set(5).at[6].set(9)
    support = jnp.zeros(15, jnp.uint32).at[5].set(GREEN_ONE | GREEN_TWO)
    support = support.at[6].set(GREEN_TWO)
    conditioned = support
    protected = jnp.zeros(15, jnp.bool_).at[5:7].set(True)
    roles = jnp.zeros((15, 6), jnp.uint32).at[5, 0].set(prior_play)
    values = connection_rules.Inputs(
        cards=cards, owners=jnp.repeat(jnp.arange(3, dtype=jnp.int32), 5),
        observer=jnp.int32(1), giver=jnp.int32(0), target=jnp.int32(1),
        kind=jnp.int32(0), focus=jnp.int32(6), domain=jnp.uint32(GREEN_TWO),
        support=support, conditioned=conditioned, sources=support,
        conditioned_sources=conditioned, visible=jnp.zeros(15, jnp.uint32),
        gotten=protected, good=support, roles=roles,
        ready=jnp.zeros((15, 3), jnp.uint32), conditions=jnp.zeros(15, jnp.bool_),
        useful_copy_guaranteed=jnp.zeros(15, jnp.bool_),
        restriction=jnp.full((15,), (1 << 25) - 1, jnp.uint32),
        touched=protected, known_side=jnp.zeros(15, jnp.bool_),
        duplicate=jnp.zeros(15, jnp.uint32), required=jnp.zeros(3, jnp.uint32),
        playable=jnp.uint32(sum(1 << identity for identity in (0, 5, 10, 15, 20))),
        dead=jnp.uint32(0), heights=jnp.zeros(5, jnp.int32),
        counts=jnp.zeros(25, jnp.int32),
    )

    def add_job_axes(value):
        """Keep the actual builder's game and requested-observer input axes.

        Args:
            value: One immutable local input array or scalar.

        Returns:
            The same input with singleton game and observer axes.
        """
        # Values stay runtime inputs; no expected route word enters this adapter.
        return value[None, None]

    return jax.tree.map(add_job_axes, values)


@pytest.mark.jax
@pytest.mark.parametrize(
    "prior_play, expected_role", ((GREEN_ONE, 1), (0, 2), (GREEN_TWO, 2)),
    ids=("retained-conditioned-play", "weak-positive-prompt", "different-prior-play"),
)
def test_conditioned_recipient_reuses_only_compatible_original_play_permission(
    prior_play: int, expected_role: int,
) -> None:
    """Keep a valid old Play while retaining Prompt when no fitting Play exists.

    Args:
        prior_play: Independent old named Play word, absent or on G1/G2.
        expected_role: Required retained Play or new Prompt stage kind.
    """
    # These are component premises, not evidence for producing the conditional
    # singleton. The genuine this fixture history separately tests that producer.
    result = connection_rules.build(conditioned_recipient_inputs(prior_play))
    routes = result.routes
    assert routes.alive[0, 0].tolist() == [True, False, False, False, False]
    assert int(result.play_masks[0, 0]) == GREEN_TWO
    assert int(routes.identities[0, 0, 0]) == 11
    assert routes.stage_roles[0, 0, 0].tolist() == [expected_role, 0, 0, 0]
    assert int(routes.stage_identity_masks[0, 0, 0, 0]) == GREEN_ONE
    assert routes.candidate_ids[0, 0, 0, 0].tolist() == [5, -1, -1, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("prior_play", (GREEN_ONE, 0, GREEN_TWO))
def test_negative_rank_clue_establishes_ordinary_supplier(prior_play: int) -> None:
    """Retain an ordinary connection when a Save clue independently reveals G1.

    Args:
        prior_play: Original named permission, which the literal deduction replaces.
    """
    # A Two Save touches the focus and misses the older G1/G2. Its owner now
    # knows G1 without assuming any connecting response to the focus.
    inputs = conditioned_recipient_inputs(prior_play)
    twos = jnp.uint32(sum(1 << identity for identity in (1, 6, 11, 16, 21)))
    restriction = inputs.restriction.at[0, 0, 5:10].set(~twos)
    restriction = restriction.at[0, 0, 6].set(twos)
    conditioned = inputs.support.at[0, 0, 5].set(GREEN_ONE)
    inputs = inputs._replace(
        kind=jnp.ones_like(inputs.kind), restriction=restriction,
        touched=jnp.zeros_like(inputs.touched).at[0, 0, 6].set(True),
        conditioned=conditioned, conditioned_sources=conditioned)

    result = connection_rules.build(inputs, jnp.full_like(inputs.domain, GREEN_TWO))
    assert int(result.play_masks[0, 0]) == GREEN_TWO
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 0, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [5, -1, -1, -1, -1]


def future_supplier_inputs(other_identity: int):
    """Describe a saved G4 with two original prerequisite candidates.

    Args:
        other_identity: Blue alternative beside the supplier's G3 possibility.

    Returns:
        Public builder inputs with G2 and an independently ambiguous Three.
    """
    # A Four clue reaches owner1's G4 and resolves their G2/G4 as G2. Owner2's
    # ambiguous card is outside that hand, so both Blue possibilities survive
    # the actual clue instead of borrowing an impossible post-clue domain.
    inputs = conditioned_recipient_inputs(0)
    domain = jnp.zeros_like(inputs.support).at[0, 0, 10].set(
        (1 << 12) | (1 << other_identity))
    domain = domain.at[0, 0, 6].set(1 << 13).at[0, 0, 7].set(GREEN_TWO | (1 << 13))
    conditioned = domain.at[0, 0, 7].set(GREEN_TWO)
    fours = jnp.uint32(sum(1 << identity for identity in (3, 8, 13, 18, 23)))
    restriction = inputs.restriction.at[0, 0, 5:10].set(~fours)
    restriction = restriction.at[0, 0, 6].set(fours)
    return inputs._replace(
        observer=jnp.full_like(inputs.observer, 2), kind=jnp.ones_like(inputs.kind),
        cards=inputs.cards.at[0, 0, 5].set(-1).at[0, 0, 7].set(7).at[0, 0, 10].set(10),
        support=domain, conditioned=conditioned, sources=conditioned,
        conditioned_sources=conditioned, good=domain,
        visible=jnp.where(inputs.owners != 2, conditioned, jnp.uint32(0)),
        gotten=inputs.gotten.at[0, 0, 5].set(False).at[0, 0, 7].set(True).at[0, 0, 10].set(True),
        restriction=restriction,
        touched=jnp.zeros_like(inputs.touched).at[0, 0, 6].set(True),
        domain=jnp.full_like(inputs.domain, 1 << 13),
        heights=jnp.asarray([[[0, 0, 1, 0, 2]]], jnp.int32),
        dead=jnp.full_like(inputs.dead, GREEN_ONE | (1 << 20) | (1 << 21)),
        playable=jnp.full_like(inputs.playable, 1 | (1 << 5) | GREEN_TWO | (1 << 15) | (1 << 22)))


@pytest.mark.jax
@pytest.mark.parametrize("other_identity, expected", ((22, 1 << 13), (23, 0)),
                         ids=("both-playable", "unplayable-blue-four"))
def test_saved_focus_uses_only_wholly_playable_future_supplier(
    other_identity: int, expected: int,
) -> None:
    """Distinguish a delayed ordinary Play from a newly required Prompt.

    Args:
        other_identity: Blue alternative beside the supplier's G3 possibility.
        expected: Admitted G4 Play word, absent when a Prompt would be needed.
    """
    # The actual Four clue identifies G2. After it plays, G3/B3 is wholly playable;
    # G3/B4 still needs a new instruction and cannot explain a saved G4.
    inputs = future_supplier_inputs(other_identity)
    result = connection_rules.build(inputs, jnp.full_like(inputs.domain, 1 << 13))
    assert int(result.play_masks[0, 0]) == expected
    if expected:
        assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 1, 0, 0]
        assert result.routes.candidate_ids[0, 0, 0, :2, 0].tolist() == [7, 10]
    else:
        assert int(result.unresolved_masks[0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("case", ("missing", "focus", "repeated", "prompt_then_ordinary"))
def test_future_permission_requires_distinct_nonfocus_prerequisites(case: str) -> None:
    """Reject an incomplete chain without borrowing its focus or spent original.

    Args:
        case: Remove G2, offer the focus, or reuse an ordinary or prompted card.
    """
    # Start from two independently playable prerequisites, then remove G2.
    # The later stage's future permission cannot complete this missing stage.
    inputs = future_supplier_inputs(22)
    domain = inputs.support.at[0, 0, 7].set(0)
    roles = inputs.roles
    restriction, touched, kind = inputs.restriction, inputs.touched, inputs.kind
    if case == "focus":
        # A Green clue can leave G2/G4 on the focus. Its own older Play meaning
        # must not let that single card supply the prerequisite of its G4 reading.
        domain = domain.at[0, 0, 10].set(1 << 12)
        domain = domain.at[0, 0, 6].set(GREEN_TWO | (1 << 13))
        roles = roles.at[0, 0, 6, 0].set(GREEN_TWO | (1 << 13))
        green = jnp.uint32(31 << 10)
        restriction = restriction.at[0, 0, 5:10].set(~green)
        restriction = restriction.at[0, 0, 6].set(green)
        kind = jnp.zeros_like(kind)
    elif case in ("repeated", "prompt_then_ordinary"):
        # Using original10 as G2 spends the card even when that first stage
        # needs a Prompt. Its newly ordinary G3 reading cannot supply it again.
        domain = domain.at[0, 0, 10].set(GREEN_TWO | (1 << 12))
        if case == "repeated":
            roles = roles.at[0, 0, 10, 0].set(GREEN_TWO | (1 << 12))
    inputs = inputs._replace(
        cards=inputs.cards.at[0, 0, 7].set(-1),
        gotten=inputs.gotten.at[0, 0, 7].set(False),
        support=domain, conditioned=domain, sources=domain,
        conditioned_sources=domain, good=domain, roles=roles,
        restriction=restriction, touched=touched, kind=kind)

    # Let the Prompt reach physical safety without a Save rejecting it first.
    saved = None if case == "prompt_then_ordinary" else jnp.full_like(inputs.domain, 1 << 13)
    result = connection_rules.build(inputs, saved)
    assert int(result.play_masks[0, 0]) == 0
    assert int(result.recognized_masks[0, 0]) == 0
    assert not bool(result.routes.alive.any())
    if case in ("repeated", "prompt_then_ordinary"):
        assert int(result.unsafe_masks[0, 0]) == 1 << 13


@pytest.mark.jax
@pytest.mark.parametrize("known", (False, True), ids=("ambiguous", "known-three"))
def test_future_play_permission_does_not_certify_the_givers_identity(known: bool) -> None:
    """Keep future usefulness separate from a hidden giver's identity guarantee.

    Args:
        known: Whether the giver independently knows G3 rather than G2/G3.
    """
    # G2 is supplied by the recipient. The giver's other card becomes useful
    # as G3 after that play, but completing G2 is not evidence of its identity.
    inputs = future_supplier_inputs(22)
    own = (1 << 12) if known else GREEN_TWO | (1 << 12)
    domain = inputs.support.at[0, 0, 10].set(0).at[0, 0, 0].set(own)
    conditioned = inputs.conditioned.at[0, 0, 10].set(0).at[0, 0, 0].set(own)
    visible = jnp.where(inputs.owners != 0, conditioned, jnp.uint32(0))
    inputs = inputs._replace(
        observer=jnp.zeros_like(inputs.observer),
        cards=inputs.cards.at[0, 0, 10].set(-1).at[0, 0, 0].set(0),
        gotten=inputs.gotten.at[0, 0, 10].set(False).at[0, 0, 0].set(True),
        support=domain, conditioned=conditioned, sources=conditioned,
        conditioned_sources=conditioned, good=domain, visible=visible,
        useful_copy_guaranteed=inputs.useful_copy_guaranteed.at[0, 0, 0].set(True))

    result = connection_rules.build(inputs, jnp.full_like(inputs.domain, 1 << 13))
    expected = (1 << 13) if known else 0
    assert int(result.play_masks[0, 0]) == expected
    assert int(result.recognized_masks[0, 0]) == expected
    assert int(result.unresolved_masks[0, 0]) == 0
    if known:
        assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 1, 0, 0]
        assert result.routes.candidate_ids[0, 0, 0, :2, 0].tolist() == [7, 0]


@pytest.mark.jax
def test_already_playable_supplier_keeps_its_original_recognition_certificate():
    """Preserve the existing established-reading certificate before any fallback."""
    # The protected seed-one history exposed a lost giver certificate. A
    # compatible fallback has a different certificate from an already playable
    # source; reusing its route kind alone must not discard the original proof.
    inputs = conditioned_recipient_inputs(GREEN_ONE)
    inputs = inputs._replace(good=inputs.good.at[0, 0, 5].set(GREEN_ONE))
    result = connection_rules.build(inputs)
    assert int(result.routes.stage_roles[0, 0, 0, 0]) == 1
    assert int(result.play_masks[0, 0]) == GREEN_TWO
    assert int(result.recognized_masks[0, 0]) == GREEN_TWO
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [5, -1, -1, -1, -1]


def original_clue_geometry(bank):
    """Retain actual public clues while declaring their component meaning inputs.

    Args:
        bank: Original public geometry produced by the real arranged history.

    Returns:
        Current empty meaning banks with every original public clue field intact.
    """
    # Historical component fixtures supplied their positive records explicitly.
    # Shared public ordinals, touched originals and literal evidence stay real.
    empty = records.empty(1, Topology.standard(3))
    names = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    return empty.replace(**{name: getattr(bank, name) for name in names})


def positive_white_two_boundary(source):
    """Supply the original Save or weak-touch promise after real public events.

    Args:
        source: Original positive record family, Save or weak Good Touch.

    Returns:
        Genuine three-player authority beside the declared current source records.
    """
    # Save Cathy's Fives before her Two so both setup clues have an ordinary
    # Chop explanation. Playing W1 then leaves original11 in its same slot.
    game = Scenario(3, {
        0: (0, 5, 10, 15, 20),
        1: (17, 3, 8, 13, 23),
        2: (4, 16, 9, 14, 15),
    }, draws=(24,))
    for action in (29, 21, 9):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 1, 0]]
    assert int(game.state.hand_card_ids[0, 2, 1]) == 11
    assert bool(game.state.literal_positive[0, 11])
    bank = original_clue_geometry(game.state.clues)
    bank = bank.replace(accepted=bank.accepted.at[0, :, 1].set(True))

    # Both W2/B2 alternatives stay within the same original clue. Only the
    # source family differs; expected Prompt, Play or readiness is never supplied.
    if source == "save":
        saves = bank.save_routes.replace(
            identities=bank.save_routes.identities.at[0, :, 1, :2].set(
                jnp.asarray((16, 21), jnp.int8)),
            kinds=bank.save_routes.kinds.at[0, :, 1, :2].set(jnp.uint8(4)),
            alive=bank.save_routes.alive.at[0, :, 1, :2].set(True))
        bank = bank.replace(save_routes=saves,
                            focus_card_ids=bank.focus_card_ids.at[0, :, 1].set(11))
    else:
        bank = bank.replace(
            touch_masks=bank.touch_masks.at[0, :, 1, 1].set(WHITE_BLUE_TWOS),
            touch_strength=bank.touch_strength.at[0, :, 1, 1].set(jnp.uint8(1)),
            touch_dependencies=bank.touch_dependencies.at[0, :, 1, 1].set(
                provenance.card_bits(jnp.int32(11))))
    game.state = game.state.replace(clues=bank)
    prepared = prepare_supplier_notes(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("source", ("save", "weak_good_touch"))
def test_each_original_positive_source_uses_clued_white_two_before_finesse(
    source: str,
) -> None:
    """Keep both original source families without selecting their B2 alternative.

    Args:
        source: Original Save or weak-touch origin of the same W2/B2 promise.
    """
    # Both source families retain the same W2/B2 uncertainty. Neither makes
    # the card playable until a later clue supplies the connecting instruction.
    game = positive_white_two_boundary(source)
    for action in (29, 24):
        incidental = game.advance(action)
        assert incidental.capacity_overflow.tolist() == [False]
        assert incidental.unresolved.tolist() == [False]
    assert game.authority.cur_player_idx[0].tolist() == [0, 0, 1]
    bank, facts = game.state.clues, game.state.ready
    assert int(facts.support_masks[0, 2, 2, 1]) == WHITE_BLUE_TWOS
    assert int(facts.role_masks[0, 2, 2, 1, 0]) == 0
    assert int(facts.good_touch_masks[0, 2, 2, 1]) == WHITE_BLUE_TWOS
    assert int(facts.role_masks[0, 2, 2, 1, 4]) == (WHITE_BLUE_TWOS if source == "save" else 0)
    assert int(bank.save_routes.masks[0, 2, 1]) == (WHITE_BLUE_TWOS if source == "save" else 0)
    assert int(bank.touch_masks[0, 2, 1, 1]) == (0 if source == "save" else WHITE_BLUE_TWOS)
    preclue_play = game.evaluate((6,))
    assert preclue_play.follows.tolist() == [[False]]
    assert preclue_play.violations.tolist() == [[True]]
    assert preclue_play.capacity_overflow.tolist() == [[False]]
    assert preclue_play.unresolved.tolist() == [[False]]
    incidental = game.advance(20)
    assert incidental.capacity_overflow.tolist() == [False]
    assert incidental.unresolved.tolist() == [False]

    # Actual candidate construction, native clue judgment and selected learning
    # must choose this clued original, with no invented blind White2 fallback.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 13)
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[:, names.index("prompt_route")].tolist() == [True]
    assert diagnostic.facts[:, names.index("finesse_route")].tolist() == [False]
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    assert preview.capacity_overflow.tolist() == [False]
    assert preview.unresolved.tolist() == [False]
    result = game.advance(13)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(result, name).tolist() == getattr(preview, name).tolist()
    assert int(game.state.ready.role_masks[0, 2, 1, 0, 0]) & (1 << 17)
    assert int(game.state.ready.role_masks[0, 2, 2, 1, 1]) & (1 << 16)
    assert not bool((game.state.ready.role_masks[0, 2, 2, :, 2] & (1 << 16)).any())
    assert not bool((game.state.ready.ready_masks[0, 2, 2, :, 2] & (1 << 16)).any())


def conditioned_clued_supplier_boundary(color, giver, compatible):
    """Keep real old rank information without supplying an established Play.

    Args:
        color: Original color rotation, Red or White.
        giver: Original acting physical seat, Alice or Bob.
        compatible: Keep the old Two in the incoming color, or exclude it.

    Returns:
        Genuine boundary beside the source's literal-only declared clue records.
    """
    # One actual public play builds the chosen color; the recipient's real
    # Rank2 clue supplies the old positive literal without moving its original.
    originals = (
        (0, 10, 15, 20, 8), (7, 11, 16, 21, 1),
        (1 if compatible else 11, 8, 17, 23, 2),
    )
    hands = {(giver + role) % 3: tuple(
        ((identity // 5 + color) % 5) * 5 + identity % 5
        for identity in cards) for role, cards in enumerate(originals)}
    draw = ((1 + color) % 5) * 5
    game = Scenario(3, hands, draws=(draw,))
    history = (5, 21, 20) if giver == 0 else (10 + color, 5, 21, 20)
    for action in history:
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == giver
    assert game.authority.fireworks.sum(axis=-1)[0].tolist() == [
        int(index == color) for index in range(5)]

    # The old source initialized after these literal facts, so it deliberately
    # had no earlier accepted meanings. Keep that explicit current-record input.
    game.state = game.state.replace(clues=original_clue_geometry(game.state.clues))
    prepared = prepare_supplier_notes(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready)
    recipient = (giver + 2) % 3
    assert bool(game.state.literal_positive[0, recipient * 5])
    assert not bool(game.state.ready.role_masks[0, recipient, recipient].any())
    return game


@pytest.mark.jax
@pytest.mark.parametrize("color, giver", ((0, 0), (3, 1)), ids=("red-alice", "white-bob"))
@pytest.mark.parametrize("compatible", (False, True), ids=("negative-two", "touched-two"))
def test_new_color_clue_conditions_the_old_two_before_prompt_precedence(
    color: int, giver: int, compatible: bool,
) -> None:
    """Keep all four conditioning and actual supplier controls.

    Args:
        color: Original Red/White rotation of the incoming Three.
        giver: Original Alice/Bob physical giver of that clue.
        compatible: Include the old Two in the clue, or give it negative evidence.
    """
    # Every route comes from the current native producer, not a supplied Prompt
    # or Finesse. Only the old literal-only entry premise is declared separately.
    game = conditioned_clued_supplier_boundary(color, giver, compatible)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(game, 15 + color)
    names = action_diagnostics.ACTION_FACT_NAMES
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    assert diagnostic.facts[:, names.index("direct_route")].tolist() == [False]
    assert diagnostic.facts[:, names.index("prompt_route")].tolist() == [compatible]
    assert diagnostic.facts[:, names.index("finesse_route")].tolist() == [not compatible]
    selected = game.advance(15 + color)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(verdict, name).tolist()

    # Read the recipient's actual cached SELF facts. Changing whose turn it is
    # would manufacture an action premise, so no authority actor is rewritten.
    recipient = (giver + 2) % 3
    assert int(game.state.hand_card_ids[0, recipient, 0]) == recipient * 5
    assert int(game.state.hand_card_ids[0, recipient, 4]) == recipient * 5 + 4
    facts = game.state.ready
    assert int(facts.good_touch_masks[0, recipient, recipient, 4]) & (1 << (5 * color + 2))
    assert int(facts.role_masks[0, recipient, recipient, 4, 0]) & (1 << (5 * color + 2))
    prompted = int(facts.role_masks[0, recipient, recipient, 0, 1]) & (1 << (5 * color + 1))
    assert bool(prompted) is compatible


def independently_excluded_yellow_inputs(independent, strong):
    """Derive old source knowledge separately from an assumed Yellow5 word.

    Args:
        independent: Admit the independently supplied original Yellow5 note.
        strong: Supply a strong distinct-useful promise or a weak positive note.

    Returns:
        Current native builder inputs and the actual source record used by them.
    """
    # Real color clues give originals3/4 their Yellow literal uncertainty. Only
    # the explicitly accepted old note can turn that original word into Yellow5.
    game = Scenario(3, {0: (0, 10, 15, 7, 9),
                        1: (1, 11, 16, 21, 3), 2: (8, 1, 11, 16, 21)})
    for action in (19, 16, 28):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]
    bank = original_clue_geometry(game.state.clues)
    bank = bank.replace(
        accepted=bank.accepted.at[0, :, 1].set(independent),
        touch_masks=bank.touch_masks.at[0, :, 1, 4].set(jnp.uint32(1 << 9)),
        touch_strength=bank.touch_strength.at[0, :, 1, 4].set(jnp.uint8(2 if strong else 1)),
        touch_dependencies=bank.touch_dependencies.at[0, :, 1, 4].set(
            provenance.card_bits(jnp.int32(4))))
    game.state = game.state.replace(clues=bank)
    prepared = prepare_supplier_notes(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    facts = prepared.ready
    support = facts.support_masks[0, 0].reshape(15)
    assumed = support.at[4].set(1 << 9).at[10].set(1 << 8)
    cards = game.state.hand_card_ids[0].reshape(15)
    yellow = jnp.uint32(sum(1 << identity for identity in range(5, 10)))
    restrictions = jnp.full(15, (1 << 25) - 1, jnp.uint32).at[10:].set(~yellow)
    restrictions = restrictions.at[10].set(yellow)
    # Alice really sees the other hands, including Cathy's Y4 focus. Her own
    # supplier stays hidden; only the independent old note can exclude its Y5.
    owners = jnp.repeat(jnp.arange(3, dtype=jnp.int32), 5)
    physical = authority.pack_identities(game.authority.player_hands)[0].reshape(15)
    visible = jnp.where(owners != 0, physical, jnp.uint32(0))

    # Yellow2 and the assumed first Yellow5 are declared component premises.
    # The assumed singleton never replaces the original supported source word.
    inputs = connection_rules.Inputs(
        cards, owners, jnp.int32(0),
        jnp.int32(1), jnp.int32(2), jnp.int32(0), jnp.int32(10), jnp.uint32(1 << 8),
        support, assumed, support, assumed, visible,
        game.state.literal_positive[0, cards], facts.good_touch_masks[0, 0].reshape(15),
        facts.role_masks[0, 0].reshape(15, 6), facts.ready_masks[0, 0].reshape(15, 3),
        facts.condition_flags[0, 0].reshape(15),
        facts.useful_copy_guaranteed[0, 0].reshape(15), restrictions,
        jnp.zeros(15, bool).at[10].set(True), jnp.zeros(15, bool),
        facts.duplicated_masks[0, 0].reshape(15), jnp.zeros(3, jnp.uint32),
        jnp.uint32(sum(1 << identity for identity in (0, 7, 10, 15, 20))),
        jnp.uint32((1 << 5) | (1 << 6)), jnp.asarray((0, 2, 0, 0, 0), jnp.int32),
        jnp.zeros(25, jnp.int32))
    return jax.tree.map(lambda value: value[None, None], inputs), bank


@pytest.mark.jax
@pytest.mark.parametrize("independent", (False, True), ids=("assumed-only", "old-source"))
@pytest.mark.parametrize("strong", (False, True), ids=("weak", "strong"))
def test_prompt_skips_only_the_independently_excluded_original_yellow_five(
    independent: bool, strong: bool,
) -> None:
    """Skip an older Yellow Five only when its identity is independently known.

    Args:
        independent: Retain accepted Yellow5 evidence rather than an assumption.
        strong: Original weak-positive versus strong distinct-useful source kind.
    """
    # The native route must not skip original4 merely because a hypothetical
    # candidate calculation happened to assign it Yellow5.
    inputs, bank = independently_excluded_yellow_inputs(independent, strong)
    assert bank.accepted[0, :, 1].tolist() == [independent] * 3
    assert int(bank.touch_strength[0, 0, 1, 4]) == (2 if strong else 1)
    assert int(inputs.conditioned[0, 0, 4]) == 1 << 9
    assert int(inputs.support[0, 0, 4]) == (1 << 9 if independent else sum(
        1 << identity for identity in range(5, 10)))
    result = connection_rules.build(inputs)
    assert bool(int(result.play_masks[0, 0]) & (1 << 8)) is independent
    assert result.routes.alive[0, 0].tolist() == [independent] + [False] * 4
    if independent:
        assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [3, -1, -1, -1, -1]
        assert int(result.routes.stage_roles[0, 0, 0, 0]) == 2
        assert int(result.routes.stage_identity_masks[0, 0, 0, 0]) == 1 << 7
        assert bool(result.routes.evidence_allowed[0, 0, 0])
        route = jax.tree.map(lambda value: value[0, 0], result.routes)
        views = support_lanes.group_views(
            route, records.empty_save_routes(()), 10, jnp.asarray((4, 3, 10)),
            jnp.full(50, -1, jnp.int32), jnp.asarray((1 << 9, 31 << 5, 1 << 8), jnp.uint32),
            jnp.zeros((3, 2), jnp.uint32), jnp.asarray((strong, False, False)),
            jnp.asarray((True, True, False)), jnp.asarray((3, 2, 2, 2, 1) * 5),
            inputs.dead[0, 0], inputs.playable[0, 0])
        assert bool(views.possible[0])
        assert int(views.domains[0, 1]) == 1 << 7
    else:
        assert int(result.unsafe_masks[0, 0]) == 1 << 8


def duplicated_white_two_boundary():
    """Declare two independent original positive suppliers after real literals.

    Returns:
        Genuine authority with current records for the original mixed and exact
        White2 promises; all published duplication facts remain produced.
    """
    # Save Cathy's Fives before her Two, then advance White with a real W1.
    # Alice's original3 and Cathy's original11 remain in their original slots.
    game = Scenario(3, {0: (0, 5, 10, 16, 20),
                        1: (17, 3, 8, 13, 23), 2: (4, 16, 9, 14, 15)},
                    draws=(24,))
    for action in (29, 21, 9, 29, 26, 20):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 0, 1, 0]]
    assert game.state.hand_card_ids[0, :, :].tolist()[0][3] == 3
    assert int(game.state.hand_card_ids[0, 2, 1]) == 11
    assert bool(game.state.literal_positive[0, 3])
    assert bool(game.state.literal_positive[0, 11])
    bank = original_clue_geometry(game.state.clues)

    # Only the old declared evidence is supplied. The two different originals
    # retain separate dependencies, so Cathy cannot establish her own duplicate.
    for group, slot, identity_word, original in ((1, 1, WHITE_BLUE_TWOS, 11),
                                                 (3, 3, 1 << 16, 3)):
        bank = bank.replace(
            accepted=bank.accepted.at[0, :, group].set(True),
            touch_masks=bank.touch_masks.at[0, :, group, slot].set(jnp.uint32(identity_word)),
            touch_strength=bank.touch_strength.at[0, :, group, slot].set(jnp.uint8(1)),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, slot].set(
                provenance.card_bits(jnp.int32(original))))
    game.state = game.state.replace(clues=bank)
    prepared = prepare_supplier_notes(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready)
    return game


@pytest.mark.jax
def test_duplicated_original_positive_connector_never_invents_blind_white_two():
    """Keep the useful B2 and duplicated W2 before and after the clue."""
    # These exact category words are independent old worked expectations. An
    # ambiguous giver proof may reject the clue; rejection must not invent Fin.
    game = duplicated_white_two_boundary()
    facts = game.state.ready
    assert int(facts.good_touch_masks[0, 2, 2, 1]) == 1 << 21
    assert int(facts.duplicated_masks[0, 2, 2, 1]) == 1 << 16
    assert int(facts.grounded_masks[0, 2, 2, 1] & card_rules.dead_mask(game.authority)[0]) == 0
    assert int(game.state.clues.touch_masks[0, 2, 1, 1]) == WHITE_BLUE_TWOS
    assert int(game.state.clues.touch_masks[0, 2, 3, 3]) == 1 << 16
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 13)
    finesse = action_diagnostics.ACTION_FACT_NAMES.index("finesse_route")
    assert diagnostic.facts[:, finesse].tolist() == [False]
    assert preview.capacity_overflow.tolist() == [False]
    assert preview.unresolved.tolist() == [False]
    selected = game.advance(13)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()

    # A public clue can refine other notes, but neither original positive source
    # loses its provenance or becomes an unsupported blind White2 obligation.
    facts = game.state.ready
    assert int(game.state.hand_card_ids[0, 2, 1]) == 11
    assert int(facts.good_touch_masks[0, 2, 2, 1]) == 1 << 21
    assert int(facts.duplicated_masks[0, 2, 2, 1]) == 1 << 16
    assert int(facts.grounded_masks[0, 2, 2, 1] & card_rules.dead_mask(game.authority)[0]) == 0
    assert not bool((facts.role_masks[0, 2, :, :, 2] & (1 << 16)).any())
    assert not bool((facts.ready_masks[0, 2, :, :, 2] & (1 << 16)).any())


def supplier_owner_priority_inputs(established, second_protected):
    """Declare two visible owners without choosing their supplier priority.

    Args:
        established: Whether Bob and Cathy already have matching Play roles.
        second_protected: Whether Cathy's original10 is an eligible old source.

    Returns:
        Public builder inputs with one actual giver and one Green2 question.
    """
    # Both visible originals really are G1, but each owner's supported word
    # remains G1/G2. Only the supplied old Play roles establish play permission.
    identities = jnp.asarray(
        (0, 1, 2, 3, 4, 10, 5, 6, 7, 8, 10, 11, 12, 13, 14),
        jnp.uint32)
    sources = jnp.uint32(1) << identities
    suppliers = jnp.asarray((5, 10), jnp.int32)
    pair = jnp.uint32(GREEN_ONE | GREEN_TWO)
    support = sources.at[suppliers].set(pair)
    roles = jnp.zeros((15, 6), jnp.uint32).at[suppliers, 0].set(
        jnp.where(jnp.asarray(established), pair, jnp.uint32(0)))
    protected = jnp.zeros(15, jnp.bool_).at[5].set(True)
    protected = protected.at[10].set(second_protected).at[12:15].set(True)
    owners = jnp.repeat(jnp.arange(3, dtype=jnp.int32), 5)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    counts = jnp.sum(protected[:, None] & ((sources[:, None] & bits) != 0), 0)
    values = connection_rules.Inputs(
        cards=jnp.arange(15, dtype=jnp.int32), owners=owners,
        observer=jnp.int32(0), giver=jnp.int32(0), target=jnp.int32(2),
        kind=jnp.int32(0), focus=jnp.int32(11), domain=jnp.uint32(GREEN_TWO),
        support=support, conditioned=support, sources=sources,
        conditioned_sources=sources, visible=jnp.where(owners != 0, sources, 0),
        gotten=protected, good=jnp.zeros(15, jnp.uint32), roles=roles,
        ready=jnp.zeros((15, 3), jnp.uint32),
        conditions=jnp.zeros(15, jnp.bool_),
        useful_copy_guaranteed=jnp.zeros(15, jnp.bool_),
        restriction=jnp.full(15, (1 << 25) - 1, jnp.uint32),
        touched=owners == 2, known_side=jnp.zeros(15, jnp.bool_),
        duplicate=jnp.zeros(15, jnp.uint32),
        required=jnp.zeros(3, jnp.uint32),
        playable=jnp.uint32(sum(
            1 << identity for identity in (0, 5, 10, 15, 20))),
        dead=jnp.uint32(0), heights=jnp.zeros(5, jnp.int32), counts=counts)
    # These are explicit component premises, not an invented replay history.
    # The public builder must derive route kind, recognition and original IDs.
    return connection_rules.Inputs(*(value[None, None] for value in values))


@pytest.mark.jax
@pytest.mark.parametrize(
    "established, second_protected, expected_role",
    (((True, False), True, 1), ((True, True), True, 1),
     ((False, False), True, 0), ((False, False), False, 2)),
    ids=("play-before-prompt", "two-established-copies",
         "two-prompts-ambiguous", "sole-prompt"))
def test_supplier_priority_reuses_established_copies_without_ambiguous_prompts(
        established, second_protected, expected_role):
    """Reuse established copies while preserving ambiguity about new Prompts.

    Args:
        established: Original matching Play permissions on the two owners.
        second_protected: Keep or remove Cathy's old eligible source.
        expected_role: Existing Play1, Prompt2, or no recognized connection0.
    """
    # The same G2 question separates priority from arbitrary owner selection.
    inputs = supplier_owner_priority_inputs(established, second_protected)
    result = connection_rules.build(inputs)
    expected_word = GREEN_TWO if expected_role else 0
    assert int(result.recognized_masks[0, 0]) == expected_word
    assert int(result.play_masks[0, 0]) == expected_word
    assert result.routes.alive[0, 0].tolist() == [
        bool(expected_role), False, False, False, False]
    if expected_role:
        assert result.routes.stage_roles[0, 0, 0].tolist() == [
            expected_role, 0, 0, 0]
        assert int(result.routes.stage_identity_masks[0, 0, 0, 0]) == GREEN_ONE
        originals = [10, 5] if all(established) else [5]
        assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == (
            originals + [-1] * (5 - len(originals)))
