"""Require one strict response window across ranks and receiver knowledge."""

import numpy as np
import pytest

from tests.src.rl.conventions.h_group.test_connection_chain_policy import (
    _assert_route,
    _assert_rejected,
    _build,
    _card,
    _empty_facts,
    _rank_word,
    _remove_card,
    _seated_finesse_facts,
)


def _rank_wait(rank):
    """Declare a same-owner prerequisite and blind reply below a fresh rank clue.

    Args:
        rank: Focus rank, from Three through Five.

    Returns:
        Component premises with two pending Red stages and no ordinary focus.
    """
    # The board stops immediately before Bob's protected prerequisite. His
    # blind next rank needs a second turn, after Emily's first intervening turn.
    values = _empty_facts(rank)
    values["heights"][0] = rank - 3
    values["dead"] = np.uint32((1 << (rank - 3)) - 1)
    values["playable"] = np.uint32((1 << (rank - 3)) | sum(
        1 << (5 * color) for color in range(1, 5)))
    _card(values, 4, rank - 3, 1 << (rank - 3), protected=True, prior_role=0)
    _card(values, 7, rank - 2, (1 << 25) - 1)
    values["domain"] = np.uint32(_rank_word(rank))
    values["support"][16] = (1 << 25) - 1
    values["conditioned"][16] = _rank_word(rank)
    values["restriction"][16] = _rank_word(rank)
    return values


def _rotate_table(values, rotation):
    """Rotate the declared table without changing original cards or evidence.

    Args:
        values: Mutable component premises in their original seat order.
        rotation: Number of clockwise seats by which every player moves.
    """
    # Original IDs stay attached to their cards. Only physical positions and
    # player coordinates move, so wraparound cannot alter the expected meaning.
    for name, value in values.items():
        if name != "owners" and isinstance(value, np.ndarray) and value.shape[0] == 20:
            values[name] = np.roll(value, rotation * 4, axis=0)
    for name in ("observer", "giver", "target"):
        values[name] = np.int32((int(values[name]) + rotation) % 5)
    values["focus"] = np.int32((int(values["focus"]) + rotation * 4) % 20)
    values["required"] = np.roll(values["required"], rotation)


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("rotation", range(5))
@pytest.mark.parametrize("known", (False, True), ids=("new-rank", "known-focus"))
@pytest.mark.parametrize("anchors, blind, accepted", (
    ((4,), 11, True), ((12,), 7, False), ((4,), 7, False),
    ((17,), 7, True), ((4, 8), 15, True), ((4, 12), 11, False),
), ids=("forward", "reverse", "same-owner", "receiver-owned",
        "every-owner-before", "one-owner-after"))
def test_delayed_order_is_independent_of_rank_knowledge_and_table_rotation(
    rank, rotation, known, anchors, blind, accepted,
):
    """Use the same recorded prerequisite window throughout the seating matrix.

    Args:
        rank: Focus rank from Three through Five.
        rotation: Clockwise rotation of the complete table.
        known: Whether the receiver already knows the exact higher focus.
        anchors: Independently chosen original prerequisite positions.
        blind: Original blind response position.
        accepted: Expected forward-finesse result for these stated seats.
    """
    # Start with literal rank information, then place the exact prerequisites.
    # The same-owner and reverse controls remain invalid even for a known focus.
    values = _rank_wait(rank)
    _remove_card(values, 4)
    _remove_card(values, 7)
    for anchor in anchors:
        _card(values, anchor, rank - 3, 1 << (rank - 3), protected=True, prior_role=0)
    _card(values, blind, rank - 2, (1 << 25) - 1)
    if known:
        values["kind"] = np.int32(0)
        values["domain"] = np.uint32(1 << (rank - 1))
        values["support"][16] = values["conditioned"][16] = values["domain"]
        values["restriction"][16] = 31
    _rotate_table(values, rotation)
    result = _build(values)

    if not accepted:
        _assert_rejected(result)
        return
    assert int(result.play_masks[0, 0]) == int(result.recognized_masks[0, 0]) == 1 << (rank - 1)
    assert result.routes.alive[0, 0].tolist() == [True, False, False, False, False]
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 3, 0, 0]
    prefix = result.routes.candidate_ids[0, 0, 0, 0].tolist()
    assert {card for card in prefix if card >= 0} == set(anchors)
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [blind, -1, -1, -1, -1]
    assert not bool(result.routes.conditional[0, 0, 0].any())


@pytest.mark.jax
def test_a_five_clue_can_retain_all_four_original_prerequisite_stages():
    """Use the same rank rule with a complete four-stage delayed connection."""
    # Three protected originals supply R1, R2 and R3 from the empty Red stack.
    # Donald's R4 remains the only new blind response, after Bob's original R3.
    values = _rank_wait(5)
    values["heights"][0] = 0
    values["dead"] = np.uint32(0)
    values["playable"] = np.uint32(_rank_word(1))
    _card(values, 8, 0, 1, protected=True)
    _card(values, 12, 1, 2, protected=True)
    _remove_card(values, 7)
    _card(values, 15, 3, (1 << 25) - 1)
    result = _build(values)
    _assert_route(result, 5, (1, 1, 1, 3), (8, 12, 4, 15), first_rank=1)


def _with_ordinary_white(values, rank, reading):
    """Add an independent ordinary alternative to the same rank clue.

    Args:
        values: Existing Red connection premises, updated in place.
        rank: Focus rank of the actual incoming clue.
        reading: Immediate Play, established dependency, or safe/unsafe Prompt.
    """
    # White needs either no supplier or one earlier response from Cathy. That
    # ordinary route does not borrow Bob's proposed delayed Red response.
    height = rank - (1 if reading == "immediate" else 2)
    values["heights"][3] = height
    values["dead"] |= np.uint32(((1 << height) - 1) << 15)
    values["playable"] &= np.uint32(~(1 << 15) & ((1 << 25) - 1))
    values["playable"] |= np.uint32(1 << (15 + height))
    if reading == "immediate":
        return
    support = 1 << (15 + rank - 2) if reading == "established" else _rank_word(rank - 1)
    _card(values, 8, 15 + rank - 2, support, protected=True,
          prior_role=0 if reading == "established" else None)
    if reading == "unsafe-prompt":
        # Cathy's newer Yellow of that rank cannot play on the empty Yellow
        # stack. Its original place in the Prompt window makes White unsafe.
        _card(values, 11, 5 + rank - 2, _rank_word(rank - 1), protected=True)


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("reading", ("immediate", "established", "prompt"))
def test_reverse_finesse_rejection_preserves_each_ordinary_reading(rank, reading):
    """Keep ordinary interpretations while rejecting a late blind response.

    Args:
        rank: Focus rank from Three through Five.
        reading: Existing ordinary White interpretation competing with Red.
    """
    # White can legally progress before Bob's second turn. Literal higher-rank
    # knowledge must not keep the otherwise excluded Red connection alive.
    values = _rank_wait(rank)
    _with_ordinary_white(values, rank, reading)
    result = _build(values)
    assert not bool(result.routes.alive[0, 0, 0])
    assert not bool(result.routes.evidence_allowed[0, 0, 0])
    assert bool(result.routes.alive[0, 0, 3])
    assert not bool((result.routes.alive[..., None] & (result.routes.stage_roles == 3)).any())
    assert int(result.recognized_masks[0, 0]) & (1 << (rank - 1)) == 0
    # A rank-only protected Prompt already carried a hidden Red possibility.
    # Preserve that original uncertainty without keeping the new blind route.
    original_unknown = 1 << (rank - 1) if reading == "prompt" else 0
    assert int(result.unresolved_masks[0, 0]) & (1 << (rank - 1)) == original_unknown
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 0, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [4, -1, -1, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
def test_unsafe_ordinary_prompt_does_not_block_a_forward_delayed_finesse(rank):
    """Preserve a valid delayed response beside an independently unsafe Prompt.

    Args:
        rank: Focus rank from Three through Five.
    """
    # The apparent White alternative fails its existing Prompt safety check.
    # Its rejected interpretation cannot veto Donald's valid Red response after
    # Bob's prerequisite and before Emily's focus opportunity.
    values = _rank_wait(rank)
    _remove_card(values, 7)
    _card(values, 15, rank - 2, (1 << 25) - 1)
    _with_ordinary_white(values, rank, "unsafe-prompt")
    result = _build(values)
    assert bool(result.routes.alive[0, 0, 0])
    assert not bool(result.routes.alive[0, 0, 3])
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 3, 0, 0]
    assert int(result.recognized_masks[0, 0]) & (1 << (rank - 1)) != 0


@pytest.mark.jax
def test_rank_two_does_not_expand_an_immediate_reverse_finesse():
    """Keep the giver anchor when the proposed blind One is already playable."""
    # Donald's One cannot answer Alice's Two clue before Bob's first turn.
    # Knowing the focus's literal rank supplies no delayed prerequisite here.
    values = _seated_finesse_facts(1, (3,))
    focus = values["focus"]
    values["kind"] = np.int32(1)
    values["domain"] = np.uint32(2)
    values["conditioned"][focus] = values["restriction"][focus] = _rank_word(2)
    _assert_rejected(_build(values))


@pytest.mark.jax
def test_an_immediate_response_precedes_the_receiver_despite_an_ordinary_reading():
    """Keep a valid immediate finesse beside another colour's ordinary Play."""
    # R1 is already played, so Bob can answer R2 before Emily. The ordinary
    # White Three does not change this existing forward finesse opportunity.
    values = _rank_wait(3)
    values["heights"][0] = 1
    values["dead"] = np.uint32(1)
    values["playable"] = np.uint32((int(values["playable"]) & ~1) | 2)
    _with_ordinary_white(values, 3, "immediate")
    result = _build(values)
    assert result.routes.alive[0, 0].tolist() == [True, False, False, True, False]
    assert result.routes.stage_roles[0, 0, 0].tolist() == [3, 0, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [7, -1, -1, -1, -1]


@pytest.mark.jax
def test_actual_colour_and_earlier_rank_cannot_extend_the_response_window():
    """Reject a late response when a colour clue completes earlier rank knowledge."""
    # Emily already knows Four but not its colour. The new Red literal makes
    # R4 independent knowledge, but Bob's second turn still comes after Emily.
    values = _rank_wait(4)
    values["kind"] = np.int32(0)
    values["domain"] = np.uint32(8)
    values["support"][16] = _rank_word(4)
    values["conditioned"][16] = 8
    values["restriction"][16] = 31
    _assert_rejected(_build(values))


@pytest.mark.jax
def test_literal_rank_does_not_reorder_an_already_valid_response_window():
    """Retain original ambiguous-response order when ordinary timing suffices."""
    # Bob's R2 leaves both Cathy and Donald before Emily. Their old clockwise
    # order works unchanged for a rank clue and its resulting literal knowledge.
    values = _rank_wait(4)
    _remove_card(values, 7)
    _card(values, 11, 2, (1 << 25) - 1)
    _card(values, 15, 2, (1 << 25) - 1)
    result = _build(values)
    assert bool(result.routes.alive[0, 0, 0])
    assert bool(result.routes.conditional[0, 0, 0, 1])
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [11, 15, -1, -1, -1]


def _hidden_original_response(rank):
    """Keep one hidden compatible reply beside a visible delayed supplier.

    Args:
        rank: Higher focus rank from Three through Five.

    Returns:
        Alice's observer premises for Donald's clue to Bob.
    """
    # Emily owns the protected prerequisite and visible blind successor. Alice
    # cannot see her own newest card, which could also supply that successor.
    values = _rank_wait(rank)
    for position in (4, 7, 16):
        _remove_card(values, position)
    values["restriction"][:] = (1 << 25) - 1
    values.update(giver=np.int32(3), target=np.int32(1), focus=np.int32(5))
    values["touched"][:] = False
    values["touched"][5] = True
    _card(values, 5, rank - 1, (1 << 25) - 1)
    values["conditioned"][5] = values["restriction"][5] = _rank_word(rank)
    _card(values, 16, rank - 3, 1 << (rank - 3), protected=True, prior_role=0)
    _card(values, 19, rank - 2, (1 << 25) - 1)
    _card(values, 3, 5 + rank - 2, (1 << 25) - 1)
    return values


@pytest.mark.jax
@pytest.mark.parametrize("rank", (3, 4, 5))
@pytest.mark.parametrize("ordinary", (False, True))
def test_a_visible_late_supplier_cannot_expand_the_hidden_response_window(rank, ordinary):
    """Keep only the original card whose response precedes the receiver.

    Args:
        rank: Focus rank from Three through Five.
        ordinary: Whether an independent ordinary White Play also survives.
    """
    # Alice responds after Emily's prerequisite and before Bob. Emily cannot
    # take another turn inside that window, even though her card visibly matches.
    values = _hidden_original_response(rank)
    if ordinary:
        _with_ordinary_white(values, rank, "immediate")
    result = _build(values)
    assert bool(result.routes.alive[0, 0, 0])
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 3, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [3, -1, -1, -1, -1]
    assert not bool(result.routes.conditional[0, 0, 0, 1])


@pytest.mark.jax
def test_an_unsafe_hidden_window_keeps_its_original_certificate_rollback():
    """Restore original ordinary suppliers when prerequisite certification fails."""
    # R3 is known but still needs R2, so only its temporary certificate permits
    # a finesse through that ordinary Prompt. An old R4 promise rejects the
    # validly ordered response and must leave the original prefix unchanged.
    values = _hidden_original_response(5)
    values["heights"][0] = 1
    values["dead"] = np.uint32(1)
    values["playable"] = np.uint32((int(values["playable"]) & ~4) | 2)
    values["roles"][16] = 0
    _card(values, 8, 1, 2, protected=True, prior_role=0)
    values["counts"][3] = 1
    result = _build(values)
    _assert_rejected(result)
    assert int(result.unsafe_masks[0, 0]) == 0
    assert int(result.unresolved_masks[0, 0]) == 0
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 2, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0].tolist() == [
        [8, -1, -1, -1, -1], [16, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]


@pytest.mark.jax
@pytest.mark.parametrize("ordinary", (False, True))
def test_strict_timing_preserves_genuine_safety_evidence_from_the_blind_window(ordinary):
    """Keep an already unsafe blind promise despite a separate ordinary reading.

    Args:
        ordinary: Whether an independently safe ordinary alternative survives.
    """
    # This prefix already has ordinary permission, so its old R4 promise was
    # unsafe without any new prerequisite certificate. Timing cannot hide it.
    values = _hidden_original_response(5)
    values["counts"][3] = 1
    if ordinary:
        _with_ordinary_white(values, 5, "immediate")
    result = _build(values)
    assert not bool(result.routes.alive[0, 0, 0])
    assert int(result.unsafe_masks[0, 0]) == 16
    assert bool(result.routes.alive[0, 0, 3]) is ordinary
