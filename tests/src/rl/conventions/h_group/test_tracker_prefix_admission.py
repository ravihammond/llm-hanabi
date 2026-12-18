"""Admit ordered original Prompt attempts without replaying earlier cards."""

from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import (
    action_diagnostics, admission_kernel, clue_sources, connection_rules, knowledge,
    provenance, records, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, matching_oracle, record_support, scenario_support,
)


_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))
# Each prefix below has only its named hand and no outside wait sources.
_prefix_safe = jax.jit(partial(connection_rules._prefix_safe, outside=jnp.uint32(0)))


@pytest.mark.jax
def test_admission_keeps_order_and_restores_original_card_ids(monkeypatch):
    """Keep all five attempt positions distinct while hands use short addresses."""
    # Deliberately place card zero last and a high original ID in the first slot.
    # The second row also exercises missing attempts in the middle of a window.
    cards = jnp.array([[49, 31, 17, 3, 0]], jnp.int8)
    attempts = jnp.array([[1, 2, 3, 4, 5], [5, 0, 1, 0, 2], [0] * 5], jnp.uint32)
    shifts = 6 * jnp.arange(5, dtype=jnp.uint32)
    windows = jnp.sum(attempts << shifts, -1, dtype=jnp.uint32)[:, None]
    facts = SimpleNamespace(
        cards=cards, owners=jnp.zeros_like(cards), target=jnp.array([1]),
        conditioned=jnp.ones_like(cards, dtype=jnp.uint32), dead=jnp.zeros(1, jnp.uint32),
        useful_copy_guaranteed=jnp.zeros_like(cards, bool), conditions=jnp.zeros_like(cards, bool))

    # CPU JAX supplies the same union as the warp used at publication.
    monkeypatch.setattr(admission_kernel, "union", provenance.union)
    masks = jnp.ones_like(windows)
    established, restored = admission_kernel._established(facts, 0, masks, 17 * masks, windows)
    decoded = ((restored >> shifts) & 63).astype(jnp.int32) - 1
    assert decoded.tolist() == [[49, 31, 17, 3, 0], [0, -1, 49, -1, 31], [-1] * 5]
    assert established.tolist() == [True, True, False]


def _original_prefix_words(case):
    """Describe one concrete response sequence beside its original readers.

    Args:
        case: Safe/wrong later progress, or distinct/repeated third colour.

    Returns:
        Original words, concrete response identities, windows and rank premises.
    """
    # The progress pair preserves the two original windows. Original5
    # appears in both, but its first G2 response must consume it permanently.
    progress = case in ("green-progress", "wrong-later-colour")
    if progress:
        later = 12 if case == "green-progress" else 17
        pair = (1 << 11) | (1 << 21)
        words = (pair, pair, 2, 1 << later, 4)
        identities = (11, 21, 1, later, 2)
        windows, required, focus = ((5, 6, 7), (5, 8, 9)), (2, 4), 3
        dead = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    else:
        # The third G1 still has physical copies, but cannot succeed
        # after G1 already did. A third, different B1 supplies the positive.
        third = 20 if case == "three-distinct-colours" else 10
        safe_ones = sum(1 << identity for identity in (5, 10, 15, 20))
        words = (safe_ones, safe_ones, 1 << third, 1, 1 << 16)
        identities = (10, 15, third, 0, 16)
        windows, required, focus, dead = ((5, 6, 7, 8),), (1,), 1, 0
    return words, identities, windows, required, focus, dead


def _original_prefix_admission_inputs(case):
    """Keep native admission inputs separate from an observer's frozen readers.

    Args:
        case: Independently specified original response-sequence control.

    Returns:
        Current connection inputs, original Lane, reader scope and actual cards.
    """
    # These are supplied local component premises, not a claim that a new clue
    # generated this prescription. Stable IDs5..9 rename original source0..4.
    words, identities, windows, required, focus, dead = _original_prefix_words(case)
    actual = (2, 7, 12, 17, 22, *identities, focus, 8, 13, 18, 23)
    concrete = jnp.left_shift(jnp.uint32(1), jnp.asarray(actual, jnp.uint32))
    raw = concrete.at[5:10].set(jnp.asarray(words, jnp.uint32))
    cards = jnp.arange(15, dtype=jnp.int32)
    flags, zeros = jnp.zeros(15, jnp.bool_), jnp.zeros(15, jnp.uint32)
    playable = 2164802 if dead else 1082401
    facts = connection_rules.Inputs(
        cards=cards, owners=cards // 5, observer=jnp.int32(0), giver=jnp.int32(0),
        target=jnp.int32(2), kind=jnp.int32(0), focus=jnp.int32(10),
        domain=jnp.uint32(1 << focus), support=raw, conditioned=concrete,
        sources=concrete, conditioned_sources=concrete,
        visible=jnp.where(cards // 5 != 0, concrete, jnp.uint32(0)),
        gotten=(cards >= 5) & (cards < 10), good=zeros,
        roles=jnp.zeros((15, 6), jnp.uint32), ready=jnp.zeros((15, 3), jnp.uint32),
        conditions=flags, useful_copy_guaranteed=flags,
        restriction=jnp.full(15, (1 << 25) - 1, jnp.uint32),
        touched=cards == 10, known_side=flags, duplicate=zeros,
        required=jnp.zeros(3, jnp.uint32), playable=jnp.uint32(playable),
        dead=jnp.uint32(dead), heights=jnp.full(5, int(dead != 0), jnp.int32),
        counts=jnp.zeros(25, jnp.int32))
    masks, roles = jnp.zeros(4, jnp.uint32), jnp.zeros(4, jnp.uint8)
    candidates = jnp.full((4, 5), -1, jnp.int32)
    for stage, (window, word) in enumerate(zip(windows, required, strict=True)):
        candidates = candidates.at[stage, :len(window)].set(jnp.asarray(window, jnp.int32))
        masks, roles = masks.at[stage].set(word), roles.at[stage].set(2)
    lane = connection_rules.Lane(jnp.int8(focus), jnp.bool_(True), jnp.bool_(True),
                                 masks, roles, candidates, jnp.zeros(4, jnp.bool_))
    scope = _original_prefix_reader_scope(facts)
    return facts, lane, scope, identities


def _original_prefix_reader_scope(facts):
    """Model Bob's hidden readers while he considers Cathy's hidden focus.

    Args:
        facts: Native giver inputs with the separately retained original words.

    Returns:
        Actual scoped reader input, with no independent supplier certificate.
    """
    # Bob's own originals and Cathy's modeled hand are hidden in this scope.
    # Alice's five visible future cards consume only their ordinary copies.
    capacity = np.asarray((3, 2, 2, 2, 1) * 5, dtype=np.int32)
    for identity in range(25):
        capacity[identity] -= bool(int(facts.dead) & (1 << identity))
    for word in np.asarray(facts.conditioned[:5]):
        capacity[int(word).bit_length() - 1] -= 1
    return scope_records.ScopeInputs(
        cards=facts.cards, revealed=jnp.full(50, -1, jnp.int32),
        raw=facts.support, ground=facts.support, positive=jnp.zeros(15, jnp.uint32),
        strong=jnp.zeros(15, jnp.bool_), original_dependencies=jnp.zeros((15, 2), jnp.uint32),
        hidden=facts.cards >= 5, owned=facts.cards >= 10, capacity=jnp.asarray(capacity),
        dead=facts.dead, playable=facts.playable, bits=provenance.card_bits(facts.cards))


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "safe"), (("green-progress", True), ("wrong-later-colour", False),
                        ("three-distinct-colours", True), ("repeated-third-colour", False)))
def test_original_prompt_admission_consumes_each_card_and_preserves_frozen_readers(case, safe):
    """Keep physical possibilities distinct from safe original response order.

    Args:
        case: Original two-stage progress or three-attempt colour control.
        safe: Independently worked local response-sequence permission.
    """
    # Sources49/47 retain concrete local progress and cardinality safety, not
    # complete dependent-outcome solving. Sources73/176/401 retain original
    # readers and rejection of an incompatible local attempted sequence.
    facts, lane, scope, identities = _original_prefix_admission_inputs(case)
    original = [np.asarray(value).copy() for value in facts]
    physical = matching_oracle.support(
        tuple(1 << identity for identity in identities), (True,) * 5,
        tuple(int(count) for count in scope.capacity))
    assert physical.feasible
    assert bool(_prefix_safe(facts, lane)[0]) is safe

    # The actual reader consumer restores the outer-hidden original windows.
    # Learning G1/W1 does not erase the four original safe-One colours, just as
    # learning G2/B2 cannot rewrite either original two-colour reader.
    readers = scope_records.window_readers(facts.conditioned, clue_sources.empty(15), scope)
    progress = case in ("green-progress", "wrong-later-colour")
    original_word = 2099200 if progress else 1082400
    assert facts.support[5:7].tolist() == readers[5:7].tolist() == [original_word] * 2
    assert facts.conditioned[5:7].tolist() == [1 << identities[0], 1 << identities[1]]
    assert lane.candidates[0].tolist() == ([5, 6, 7, -1, -1] if progress
                                         else [5, 6, 7, 8, -1])
    if progress:
        assert lane.candidates[1].tolist() == [5, 8, 9, -1, -1]
    for before, after in zip(original, facts, strict=True):
        np.testing.assert_array_equal(before, after)


def _same_colour_rank_scope(width):
    """Declare one ordered R1/R2 Prompt beside the original two-hand palette.

    Args:
        width: Four or five cards in each of the original hidden hands.

    Returns:
        Native routes, original scope and the separate visible R3 focus ID.
    """
    # Source occurrence378 supplied a colour relation. Its retained local law
    # is now one R1-then-R2 route; no general colour-counter engine is recreated.
    count, focus = 2 * width, 2 * width
    words = (1, 34) + (1024,) * (width - 2)
    words += tuple(1 << identity for identity in (4, 9, 14, 19, 24)[:width]) + (4,)
    raw, cards = jnp.asarray(words, jnp.uint32), jnp.arange(count + 1, dtype=jnp.int32)
    empty = records.empty_play_routes(())
    routes = records.make_play_routes(
        empty.identities.at[0].set(jnp.int8(2)), empty.alive.at[0].set(True),
        empty.stage_identity_masks.at[0, :2].set(jnp.asarray((1, 2), jnp.uint32)),
        empty.stage_roles.at[0, :2].set(jnp.uint8(2)),
        empty.candidate_ids.at[0, 0, 0].set(0).at[0, 1, 0].set(1), empty.conditional)
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[2].add(-1)
    scope = scope_records.ScopeInputs(
        cards=cards, revealed=jnp.full(50, -1, jnp.int32), raw=raw, ground=raw,
        positive=jnp.zeros(count + 1, jnp.uint32), strong=jnp.zeros(count + 1, jnp.bool_),
        original_dependencies=jnp.zeros((count + 1, 2), jnp.uint32), hidden=cards < count,
        owned=(cards >= width) & (cards < count), capacity=capacity,
        dead=jnp.uint32(0), playable=jnp.uint32(1082401), bits=provenance.card_bits(cards))
    return routes, scope, focus


@pytest.mark.jax
@pytest.mark.parametrize("width", (4, 5))
@pytest.mark.parametrize("second,possible", ((34, True), (32, False)))
def test_original_ordered_prompt_keeps_the_next_red_rank_without_admitting_yellow(
    width, second, possible,
):
    """Preserve same-colour rank progress in both original hand widths.

    Args:
        width: Original four/five hidden-card geometry.
        second: R2/Y1 ambiguity, or a certainly unrelated Y1 counterexample.
        possible: Whether the original second card can meet its R2 stage.
    """
    # Only two tiny physical assignments exist. The Y1 possibility is ordinary
    # feasible, but cannot supply this route's original second Red stage.
    routes, scope, focus = _same_colour_rank_scope(width)
    physical = matching_oracle.support(
        tuple(scope.raw[:2 * width].tolist()), (True,) * (2 * width),
        tuple(scope.capacity.tolist()))
    assert physical.feasible and physical.masks[:2] == (1, 34)
    current = scope.raw.at[1].set(jnp.uint32(second))
    result = scope_records.views(routes, records.empty_save_routes(()), focus,
                                  current, scope.original_dependencies, scope)
    assert bool(result.possible[0]) is possible
    if possible:
        assert result.domains[0, :2].tolist() == [1, 2]
    assert scope.raw[:2].tolist() == [1, 34]
    assert routes.candidate_ids[0, :2, 0].tolist() == [0, 1]


@pytest.mark.jax
def test_visible_original_play_precedes_a_merely_possible_hidden_supplier():
    """Use the independent visible R1 instead of another hidden possibility."""
    # Source route_implications75 keeps visible original selection. Alice's
    # hidden R1/Y1 is protected but cannot certify which identity she has.
    facts, _, _, _ = _original_prefix_admission_inputs("three-distinct-colours")
    facts = facts._replace(
        support=facts.support.at[0].set(jnp.uint32(33)),
        conditioned=facts.conditioned.at[0].set(jnp.uint32(33)),
        sources=facts.sources.at[0].set(jnp.uint32(33)),
        conditioned_sources=facts.conditioned_sources.at[0].set(jnp.uint32(33)),
        gotten=facts.gotten.at[0].set(True))
    queued = jax.tree.map(lambda value: value[None, None], facts)
    actual = connection_rules.build(queued)
    assert int(facts.visible[0]) == 0 and int(facts.visible[8]) == 1
    assert int(facts.support[0]) == 33
    assert int(actual.play_masks[0, 0]) == int(actual.recognized_masks[0, 0]) == 2
    assert actual.routes.stage_roles[0, 0, 0].tolist() == [1, 0, 0, 0]
    assert actual.routes.candidate_ids[0, 0, 0, 0].tolist() == [8, -1, -1, -1, -1]


def _original_actor_prefixes(require_red):
    """Keep the original four/three actor cards beside one B1/B2 route shape.

    Args:
        require_red: Visible R2 needs prior R1, whereas visible R1 forbids it.

    Returns:
        Native current facts, actual card identities and original actor positions.
    """
    # These original sources explicitly supplied component records. They never
    # claimed a native admission history for their old seven/twelve-row products.
    facts, _, _, _ = _original_prefix_admission_inputs("three-distinct-colours")
    actor = (0, 0, 0, 5, 20) if require_red else (5, 5, 10, 10, 20)
    identities = (3, 8, 13, 18, 4, *actor, int(require_red), 21, 22, 17, 12)
    concrete = jnp.left_shift(jnp.uint32(1), jnp.asarray(identities, jnp.uint32))
    attempts = tuple(range(5, 8 if require_red else 9))
    raw = concrete.at[jnp.asarray(attempts)].set(jnp.uint32(1082401))
    return facts._replace(
        focus=jnp.int32(12), domain=jnp.uint32(1 << 22), support=raw, conditioned=raw,
        sources=concrete, conditioned_sources=concrete,
        visible=jnp.where(facts.owners != facts.observer, concrete, jnp.uint32(0)),
        touched=facts.cards == 12, gotten=jnp.zeros(15, jnp.bool_)), identities, attempts


def _original_actor_prefix_lane(original):
    """Keep one original's B1 attempt before the same visible B2 prefix.

    Args:
        original: Original actor ID, five through eight.

    Returns:
        Current Lane with the original immutable order in both Prompt stages.
    """
    # The same visible readers are reused across original groups. No products
    # of Play/Prompt/Finesse alternatives are needed to check this local order.
    candidates = jnp.full((4, 5), -1, jnp.int32)
    candidates = candidates.at[0, :2].set(jnp.asarray((original, 9), jnp.int32))
    candidates = candidates.at[1, :2].set(jnp.asarray((10, 11), jnp.int32))
    return connection_rules.Lane(
        jnp.int8(22), jnp.bool_(True), jnp.bool_(True),
        jnp.asarray((1 << 20, 1 << 21, 0, 0), jnp.uint32),
        jnp.asarray((2, 2, 0, 0), jnp.uint8), candidates, jnp.zeros(4, jnp.bool_))


@pytest.mark.jax
@pytest.mark.parametrize("require_red", (False, True), ids=("red-forbidden", "red-required"))
def test_each_original_actor_prefix_keeps_its_local_red_constraint_and_physical_copies(require_red):
    """Check every original local colour control without complete group products.

    Args:
        require_red: Original unary exclusion or zero-room required-Red source.
    """
    # Sources unary_actor119/zero_budget88 retain these local clauses and the
    # complete physical witnesses. Exact joint support, witnesses and row counts
    # from their removed generated products are intentionally not restored.
    facts, identities, attempts = _original_actor_prefixes(require_red)
    capacity = list((3, 2, 2, 2, 1) * 5)
    for identity in identities[10:]:
        capacity[identity] -= 1
    physical = matching_oracle.support(
        tuple(1 << identity for identity in identities[:10]), (True,) * 10, tuple(capacity))
    assert physical.feasible
    for original in attempts:
        lane = _original_actor_prefix_lane(original)
        assert bool(_prefix_safe(facts, lane)[0])
        wrong = 5 if require_red else 0
        word = jnp.uint32(1 << wrong)
        changed = facts._replace(sources=facts.sources.at[original].set(word),
            conditioned_sources=facts.conditioned_sources.at[original].set(word),
            visible=facts.visible.at[original].set(word))
        counterexample = matching_oracle.support(
            tuple(changed.conditioned_sources[:10].tolist()), (True,) * 10, tuple(capacity))
        assert counterexample.feasible
        assert not bool(_prefix_safe(changed, lane)[0])
        assert lane.candidates[0].tolist() == [original, 9, -1, -1, -1]
        assert int(facts.support[original]) == 1082401


def _original_rank_clue_boundary(family, control):
    """Build real public progress before supplying the source's original facts.

    Args:
        family: Missing Yellow rank, or ordered Green2 Prompt.
        control: Played Y1, or Green2 occupying the first newest-first attempt.

    Returns:
        Genuine returned board with declared original source evidence prepared.
    """
    # Actual selected events own the board and literal clues. The archive
    # separately supplies its prior singleton or weak rank-two touch records.
    if family == "yellow":
        hands = {0: (0, 10, 15, 20, 5 if control else 3),
                 1: (7, 2, 12, 17, 22), 2: (6, 4, 9, 14, 19)}
        draws, history = ((3,), (9, 24, 23)) if control else ((), ())
    else:
        pair = (6, 11) if control else (11, 6)
        hands = {0: (0, 10, 15, 20, 3), 1: (12, 2, 7, 17, 22),
                 2: (*pair, 4, 9, 19)}
        draws, history = (13,), (6, 21, 23)
    game = scenario_support.Scenario(3, hands, draws=draws)
    for action in history:
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    expected = [0, int(control), 0, 0, 0] if family == "yellow" else [0, 0, 1, 0, 0]
    assert game.authority.fireworks.sum(-1)[0].tolist() == expected
    state = game.state.replace(clues=records.empty(1, Topology.standard(3)))
    if family == "yellow":
        state = state.replace(literal_masks=state.literal_masks.at[0, 10].set(jnp.uint32(64)),
                              literal_positive=state.literal_positive.at[0, 10].set(True))
        # Match the original supplied public singleton and positive rank mark
        # in both native records and the authority's observation metadata.
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, 2, 0].set(
                jax.nn.one_hot(6, 25, dtype=game.authority.card_knowledge.dtype)),
            ranks_revealed=game.authority.ranks_revealed.at[0, 2, 0, 1].set(
                jnp.asarray(1, game.authority.ranks_revealed.dtype)))
    else:
        # Retain only the original source's supplied weak positive Two facts.
        # Actual Rank2 admission is not claimed to produce exactly this payload.
        plan = record_support.touch_only_plan(state, (2164802, 2164802, 0, 0, 0), (1, 1, 0, 0, 0))
        touched = state.hand_card_ids[:, 2]
        plan = plan.replace(target=jnp.full(1, 2, jnp.int32), kind=jnp.ones(1, jnp.int8),
            value=jnp.ones(1, jnp.int8), touched_card_ids=jnp.where(jnp.arange(5) < 2, touched, -1),
            touch_dependencies=jnp.broadcast_to(provenance.card_bits(touched)[:, None], (1, 3, 5, 2)))
        state = records.insert(state, plan, jnp.ones(1, jnp.bool_))
    prepared = _prepare_three(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("family,control", (("yellow", False), ("yellow", True),
                                            ("green", False), ("green", True)))
def test_actual_higher_rank_clue_keeps_missing_ranks_and_original_prompt_order(family, control):
    """Evaluate the genuine clue against the original Yellow/Green controls.

    Args:
        family: Original missing-one or reversed-rank-two Prompt example.
        control: Original played-one or safe Green-first response control.
    """
    # Sources seed_three90/118 require actual clue admission. No supplied ready
    # mask stands in for either the giver's verdict or the original route kind.
    game = _original_rank_clue_boundary(family, control)
    action = 11 if family == "yellow" else 12
    verdict, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    assert verdict.follows.tolist() == [control]
    assert verdict.violations.tolist() == [not control]
    assert verdict.capacity_overflow.tolist() == verdict.unresolved.tolist() == [False]
    expected = 1 << (7 if family == "yellow" else 12)
    assert int(diagnostic.meaning_identities[0, 1]) == (expected if control else 0)
    if family == "green":
        prompt = action_diagnostics.ACTION_FACT_NAMES.index("prompt_route")
        assert diagnostic.facts[..., prompt].tolist() == [control]
        assert game.state.clues.touch_strength[0, :, 0, :2].tolist() == [[1, 1]] * 3
        assert not bool(game.state.ready.role_masks[0, :, 2, :2].any())
    if control:
        selected = game.advance(action)
        assert selected.follows.tolist() == [True]
        assert selected.violations.tolist() == [False]
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
