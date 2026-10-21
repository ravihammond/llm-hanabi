"""Preserve useful-card play permissions without the old proof fixtures."""

import copy

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    HSM, action_diagnostics, card_rules, provenance, records, role_projection,
    support_lanes)
from rl.conventions.h_group.game_topology import Topology
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, record_support, scenario_support)
from tests.src.rl.hsm_profiler import profiler_test_support as profiler_cases


_evaluate_actions = jax.jit(HSM(Topology.standard(2)).evaluate_actions)


@pytest.fixture(scope="module")
def unknown_hand():
    """Arrange real cards while supplying broad local knowledge as premises.

    Returns:
        Declared card-rule state and the consistent batched physical authority.
    """
    # The physical deal is genuine; useful evidence is supplied separately only
    # when a component test names it as an explicit premise.
    authority = scenario_support.arranged_authority(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    return record_support.prepared_state(2), jax.tree.map(
        lambda value: value[None], authority)


def _inspect_play(state, authority, actions=(5,), legal=True):
    """Read the local play verdict and its existing production explanations.

    Args:
        state: Declared current facts for a component rule input.
        authority: Matching real physical authority with original public stacks.
        actions: Original play action IDs in the desired request order.
        legal: Authority legality applied independently to every request.

    Returns:
        Current classification and diagnostics from the same prepared reasons.
    """
    # Neither result constructs evidence; both consume the same original facts.
    topology = Topology.standard(2)
    ids = jnp.asarray([actions], jnp.int32)
    legal_mask = jnp.full(ids.shape, legal, jnp.bool_)
    facts = card_rules.prepare_plays(
        state, authority, ids, legal_mask, topology)
    prepared = card_rules.classify_prepared_plays(state, facts)
    verdict = _evaluate_actions(state, authority, ids, legal_mask)
    for actual, expected in zip(jax.tree.leaves(verdict),
                                jax.tree.leaves(prepared), strict=True):
        assert jnp.array_equal(actual, expected)
    return verdict, action_diagnostics.play(facts, verdict, topology.hand_size)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("mask", "playable"),
    ((0, False), (1, True), (1 | (1 << 20), True), (3, False), (2, False)),
    ids=("empty", "one-playable", "several-playable", "mixed", "future"))
def test_good_touch_play_requires_every_identity_playable(unknown_hand, mask, playable):
    """Require each useful identity to be immediately playable.

    Args:
        unknown_hand: Shared declared facts and real authority with empty stacks.
        mask: Reviewed useful possibilities supplied to the local card rule.
        playable: Independently specified expected permission for that case.
    """

    # This component receives a declared useful fact; a public-history case
    # separately verifies that real clue admission can produce that fact.
    state, authority = unknown_hand
    state = state.replace(ready=state.ready.replace(
        good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(mask)))

    # The real rule producer feeds both its narrow verdict and its explanation.
    verdict, diagnostic = _inspect_play(state, authority)
    reason = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")

    assert verdict.follows.tolist() == [[playable]]
    assert verdict.violations.tolist() == [[not playable]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert diagnostic.facts[..., reason].tolist() == [[playable]]
    assert int(state.ready.role_masks[0, 0, 0, 0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize(
    ("legal", "overflow", "follows", "reported_overflow"),
    ((True, False, True, False), (False, False, False, False),
     (True, True, False, True), (False, True, False, False)),
    ids=("accepted", "illegal", "overflow", "illegal-overflow"))
def test_unclassified_actions_cannot_claim_good_touch_playability(
        unknown_hand, legal, overflow, follows, reported_overflow):
    """Expose useful play evidence only for an active successful calculation.

    Args:
        unknown_hand: Shared broad ordinary support and real physical authority.
        legal: Whether the authority permits this requested play.
        overflow: Original operational capacity status supplied to the rule.
        follows: Reviewed expected permission after applying both gates.
        reported_overflow: Expected action-level capacity flag.
    """

    # Every card has the same useful R1 premise; only the independent gates vary.
    state, authority = unknown_hand
    state = state.replace(
        ready=state.ready.replace(
            good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(1)),
        capacity_overflow=jnp.asarray([overflow]))

    verdict, diagnostic = _inspect_play(state, authority, legal=legal)
    reason = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    assert verdict.follows.tolist() == [[follows]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[reported_overflow]]
    assert verdict.unresolved.tolist() == [[False]]
    assert diagnostic.facts[..., reason].tolist() == [[follows]]


@pytest.mark.jax
def test_literal_certainty_follows_without_claiming_good_touch(unknown_hand):
    """Allow an independently known red one without a useful-touch promise.

    Args:
        unknown_hand: Shared declared component facts and physical authority.
    """

    # The declared ordinary support is exact; no convention role or useful
    # evidence is supplied to justify this play instead.
    state, authority = unknown_hand
    state = state.replace(ready=state.ready.replace(
        support_masks=state.ready.support_masks.at[0, 0, 0, 0].set(1)))

    verdict, diagnostic = _inspect_play(state, authority)
    useful = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    known = action_diagnostics.ACTION_FACT_NAMES.index("known_playable")
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert diagnostic.facts[..., known].tolist() == [[True]]
    assert diagnostic.facts[..., useful].tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize("control", ("clean", "unproved-live", "public-dead"))
def test_original_touch_rows_keep_clean_unproved_and_public_dead_evidence_separate(control):
    """Preserve the source's independent live, unfinished and public-dead rows.

    Args:
        control: Each original independently expected evidence and status case.
    """
    # Source bounded_clue_rules124 has three separate rows, rather than a dead
    # focus in a globally failed game. Current failure reports still suppress
    # positive reasons; the old lower/may useful-mask arrays are retired.
    dead, incomplete = control == "public-dead", control == "unproved-live"
    scenario = clue_rule_test_support.recipient_boundary(
        "trash-only" if dead else "play", (0, 6, 12, 18, 24))
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[int(dead), 0, 0, 0, 0]]
    assert scenario.state.hand_card_ids[0, 1, 0].item() == 5
    assert not bool(scenario.state.literal_positive[0, 5])
    assert int(scenario.state.ready.good_touch_masks[0, 0, 1, 0]) == 0
    scenario.state = scenario.state.replace(unresolved=jnp.asarray([incomplete]))

    # A live direct clue follows only when completed. The separate exact dead
    # clue rejects and names original5 without requiring any useful certificate.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    assert verdict.follows.tolist() == [control == "clean"]
    assert verdict.violations.tolist() == [dead]
    assert verdict.unresolved.tolist() == [incomplete]
    assert verdict.capacity_overflow.tolist() == [False]
    for name, expected in (("focus_bad_touch", dead), ("good_touch", control == "clean")):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [dead]
    assert diagnostic.focus_bad_touch_card_ids.tolist() == [[5 if dead else -1]]
    assert diagnostic.complete.tolist() == [not incomplete]


@pytest.mark.jax
def test_rank_one_side_touch_produces_playable_useful_facts():
    """Produce an ordinary useful side-card play through real selected clues."""
    # [several-playable].
    # The first clue protects future twos. The returned public state then feeds
    # the rank-one clue, whose nonfocus cards need no named Play obligation.
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    for action in (16, 15):
        update = scenario.advance(action)
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # Rank-one literal possibilities cover five currently playable colors.
    # The yellow physical side card is concealed from its owner throughout.
    rank_ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    group = int(scenario.state.clues.count[0]) - 1
    assert (scenario.state.clues.touch_masks[0, :, group, 1].tolist()
            == [rank_ones] * 2)
    assert int(scenario.state.ready.support_masks[0, 0, 0, 1]) == rank_ones
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 1]) == rank_ones
    assert scenario.state.ready.role_masks[0, 0, 0, 1].tolist() == [0] * 6

    verdict = scenario.evaluate((6,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_good_touch_uses_the_current_firework_height(unknown_hand):
    """Wait for red one before a useful red two supplies permission to play.

    Args:
        unknown_hand: Shared broad component facts and original authority.
    """

    # These are declared board inputs to the local rule, rather than an engine
    # transition. Genuine selected advancement has its own public-history case.
    state, authority = unknown_hand
    state = state.replace(ready=state.ready.replace(
        good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(2)))
    advanced = authority.replace(
        fireworks=authority.fireworks.at[0, 0, 0].set(1),
        score=jnp.asarray([1], jnp.int32))

    waiting, waiting_reason = _inspect_play(state, authority)
    ready, ready_reason = _inspect_play(state, advanced)
    useful = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    assert waiting.follows.tolist() == [[False]]
    assert waiting.violations.tolist() == [[True]]
    assert waiting_reason.facts[..., useful].tolist() == [[False]]
    assert ready.follows.tolist() == [[True]]
    assert ready.violations.tolist() == [[False]]
    assert ready_reason.facts[..., useful].tolist() == [[True]]
    for verdict in (waiting, ready):
        assert verdict.capacity_overflow.tolist() == [[False]]
        assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
@pytest.mark.parametrize(
    ("response", "other_allowed"), (("prompt", True), ("finesse", False)))
def test_only_finesse_blocks_an_unrelated_good_touch_play(
        unknown_hand, response, other_allowed):
    """Keep optional Prompt and mandatory Finesse priorities distinct.

    Args:
        unknown_hand: Shared declared broad facts and real physical authority.
        response: Original ready response supplied on the last occupied slot.
        other_allowed: Reviewed permission for the unrelated useful red one.
    """

    # These component premises declare the original duty, not its clue producer.
    state, authority = unknown_hand
    role = {"prompt": 1, "finesse": 2}[response]
    blue_one = 1 << 20
    state = state.replace(ready=state.ready.replace(
        support_masks=state.ready.support_masks.at[0, 0, 0, 4].set(blue_one),
        good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(1),
        role_masks=state.ready.role_masks.at[0, 0, 0, 4, role].set(blue_one),
        ready_masks=state.ready.ready_masks.at[0, 0, 0, 4, role].set(blue_one)))

    # Both cards are playable. Only the required response vetoes the other play.
    verdict, diagnostic = _inspect_play(state, authority, actions=(5, 9))
    useful = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    assert verdict.follows.tolist() == [[other_allowed, True]]
    assert verdict.violations.tolist() == [[not other_allowed, False]]
    assert verdict.capacity_overflow.tolist() == [[False, False]]
    assert verdict.unresolved.tolist() == [[False, False]]
    assert diagnostic.facts[..., useful].tolist() == [[other_allowed, False]]
    assert int(state.ready.good_touch_masks[0, 0, 0, 0]) == 1


@pytest.mark.jax
def test_good_touch_play_blocks_early_game_chop_until_original_supplier_leaves():
    """Compute actual availability before and after the useful original departs."""

    # A rank-one side touch promises W1 without naming a Play. Repeat clues
    # spend every token, then the original named B1 focus leaves this hand.
    scenario = scenario_support.Scenario(
        2, {0: (3, 8, 13, 15, 20), 1: (4, 0, 1, 11, 21)})
    for action in (19, 15) * 4:
        update = scenario.advance(action)
        if action == 15:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    focused = scenario.advance(9)
    assert focused.follows.tolist() == [True]
    scenario.advance(6)
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.info_tokens.sum()) == 0
    original = int(scenario.state.hand_card_ids[0, 0, 3])
    chop = int(scenario.state.hand_card_ids[0, 0, 0])
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 3]) == (
        (1 << 5) | (1 << 10) | (1 << 15))
    assert scenario.state.ready.role_masks[0, 0, 0, 3].tolist() == [0] * 6
    assert scenario.state.ready.ready_masks[0, 0, 0, 3].tolist() == [0] * 3
    playable = int(card_rules.playable_mask(scenario.authority)[0])
    assert int(scenario.state.ready.support_masks[0, 0, 0, 3]) & ~playable

    # The unplayable support alternatives cannot supply ordinary permission.
    # The public rule must discover the side card's useful play by itself.
    before = scenario.evaluate((0, 8))
    assert before.follows.tolist() == [[False, True]]
    assert before.violations.tolist() == [[True, False]]
    assert before.capacity_overflow.tolist() == [[False, False]]
    assert before.unresolved.tolist() == [[False, False]]

    useful = scenario.advance(8)
    assert useful.follows.tolist() == [True]
    assert useful.violations.tolist() == [False]
    scenario.advance(6)
    assert int(scenario.authority.fireworks[0, 0].sum()) == 2
    replacement = int(scenario.state.hand_card_ids[0, 0, 3])
    assert replacement != original
    assert int(scenario.state.revealed_identities[0, original]) == 15
    assert not bool(scenario.state.literal_positive[0, replacement])
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 3]) == 0
    assert scenario.state.ready.role_masks[0, 0, 0, 3].tolist() == [0] * 6
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == chop

    # Neither replacement draw inherits that play; the original Chop can now
    # follow without a supplied availability Boolean or edited cached masks.
    after = scenario.evaluate((0, 8))
    assert after.follows.tolist() == [[True, False]]
    assert after.violations.tolist() == [[False, True]]
    assert after.capacity_overflow.tolist() == [[False, False]]
    assert after.unresolved.tolist() == [[False, False]]


@pytest.mark.jax
def test_retracting_good_touch_removes_the_only_play_justification(unknown_hand):
    """Reject the same unknown card once its only useful permission is absent.

    Args:
        unknown_hand: Shared broad component premises and physical authority.
    """

    # This isolates the permission reducer. The genuine source-departure history
    # separately checks how production removes facts without inheritance.
    state, authority = unknown_hand
    promised = state.replace(ready=state.ready.replace(
        good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(1)))
    retracted = promised.replace(ready=promised.ready.replace(
        good_touch_masks=jnp.zeros_like(promised.ready.good_touch_masks)))

    accepted, accepted_reason = _inspect_play(promised, authority)
    unsupported, unsupported_reason = _inspect_play(retracted, authority)
    useful = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    assert int(promised.ready.good_touch_masks[0, 0, 0, 0]) == 1
    assert int(promised.ready.grounded_masks[0, 0, 0, 0]) != 1
    assert promised.ready.role_masks[0, 0, 0, 0, :3].tolist() == [0, 0, 0]
    assert jnp.array_equal(promised.ready.support_masks, retracted.ready.support_masks)
    assert accepted.follows.tolist() == [[True]]
    assert accepted.violations.tolist() == [[False]]
    assert accepted_reason.facts[..., useful].tolist() == [[True]]
    assert unsupported.follows.tolist() == [[False]]
    assert unsupported.violations.tolist() == [[True]]
    assert unsupported_reason.facts[..., useful].tolist() == [[False]]
    for verdict in (accepted, unsupported):
        assert verdict.capacity_overflow.tolist() == [[False]]
        assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_yellow_side_card_has_no_good_touch_play_reason():
    """Keep the actual yellow side card useful while rejecting its early play."""

    # The maintained profiler helper replays the real protected three-action
    # prefix through canonical initialization and selected advancement.
    report = profiler_cases.inspect_prefix((28, 7, 9))
    actions = {row["action_id"]: row for row in report.actions}
    facts = {action: {
        fact["label"]: fact["established"]
        for fact in actions[action]["explanations"][0]["facts"]}
        for action in range(4, 8)}
    side = next(card for card in report.beliefs
                if card["seat"] == 3 and card["hand_slot"] == 2)
    notes = {note["label"]: note["possibilities"] for note in side["notes"]}

    # This is produced knowledge, not a supplied future-yellow identity mask.
    assert [facts[action]["Good Touch"] for action in range(4, 8)] == [
        True, False, False, False]
    assert actions[4]["follows"] is True
    assert actions[6]["violations"] is True
    assert notes["Good Touch"] == "Y2,Y3,Y4,Y5"
    assert report.hsm_call_count == 1


def _same_clue_alternatives(case):
    """Read declared local meanings through the current physical-count rules.

    Args:
        case: Reviewed local counterpart of one original variant control.

    Returns:
        Shared domains, semantic roles, responses and independently closed lanes.
    """
    # These are component premises, not a claim that a public clue admitted them.
    # The focus is original card two; original card zero supplies the red one.
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(1), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(2),
        routes.candidate_ids.at[0, 0, 0].set(0), routes.conditional)
    saves = records.empty_save_routes(())
    if case == "both-playable":
        routes = records.make_play_routes(
            routes.identities.at[1].set(2), routes.alive.at[1].set(True),
            routes.stage_identity_masks.at[1, 0].set(1).at[1, 1].set(2),
            routes.stage_roles.at[1, 0].set(2).at[1, 1].set(1),
            routes.candidate_ids.at[1, 0, 0].set(0).at[1, 1, 0].set(1),
            routes.conditional)
    else:
        saves = records.make_save_routes(
            saves.identities.at[0].set(2), saves.kinds.at[0].set(5),
            saves.alive.at[0].set(True))

    # One discarded R3 makes a Critical Save coherent. The future control has
    # one remaining physical R1: under Save, the other card consumes that copy.
    domains = {"missing": (3, 5, 6), "future": (7, 5, 6),
               "both-playable": (1, 2, 6), "independently-known": (1, 8, 6)}
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32).at[2].set(1)
    capacity = capacity.at[0].set(2 if case == "missing" else 1)
    cards = jnp.arange(3, dtype=jnp.int32)
    views = support_lanes.group_views(
        routes, saves, 2, cards, jnp.full((50,), -1, jnp.int8),
        jnp.asarray(domains[case], jnp.uint32), jnp.zeros((3, 2), jnp.uint32),
        jnp.zeros((3,), jnp.bool_), jnp.ones((3,), jnp.bool_),
        capacity, jnp.uint32(0), jnp.uint32(sum(1 << i for i in (0, 5, 10, 15, 20))))
    shared = provenance.union(jnp.where(views.possible[:, None], views.domains, 0), 0)
    roles, ready = role_projection.group_laws(
        routes, saves, 2, cards, shared, views.domains, views.possible,
        jnp.broadcast_to(jnp.asarray(domains[case], jnp.uint32), views.domains.shape),
        jnp.uint32(sum(1 << i for i in (0, 5, 10, 15, 20))))
    return shared, roles, ready, views


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "follows", "useful", "prompt"),
    (("missing", False, False, 0), ("future", False, False, 0),
     ("both-playable", True, True, 1), ("independently-known", True, False, 0)),
    ids=("missing", "future", "both-playable", "independently-known"))
def test_same_clue_alternatives_require_a_safe_shared_play(
        unknown_hand, case, follows, useful, prompt):
    """Retain the four original safety controls within one declared clue group.

    Args:
        unknown_hand: Real authority and explicitly supplied local-rule state.
        case: Original control label with a specified current local counterpart.
        follows: Independently required permission for the supplier's play.
        useful: Whether a common useful R1 premise also explains that permission.
        prompt: Shared response permitted by every compatible original meaning.
    """

    # Global actor variants are retired. These controls test one clue's local
    # Play/Save laws, preserving each negative and its independent positive.
    shared, roles, ready, views = _same_clue_alternatives(case)
    assert bool(views.possible[0])
    assert bool(views.possible[1 if case == "both-playable" else 5])
    assert int(views.domains[0, 0]) == 1
    if case == "future":
        assert int(views.domains[5, 0]) == 2
        assert int(views.domains[5, 1]) == 1
    if case == "missing":
        assert int(views.domains[5, 0]) == 3
    assert int(ready[0, 1]) == prompt

    # The public play producer consumes the reduced words, not an old variant
    # bank. A literal R1 and a common useful R1 remain different explanations.
    state, authority = unknown_hand
    state = state.replace(ready=state.ready.replace(
        support_masks=state.ready.support_masks.at[0, 0, 0, 0].set(shared[0]),
        role_masks=state.ready.role_masks.at[0, 0, 0, 0].set(roles[0]),
        ready_masks=state.ready.ready_masks.at[0, 0, 0, 0].set(ready[0]),
        good_touch_masks=state.ready.good_touch_masks.at[0, 0, 0, 0].set(int(useful))))
    verdict, diagnostic = _inspect_play(state, authority)
    reason = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    assert verdict.follows.tolist() == [[follows]]
    assert verdict.violations.tolist() == [[not follows]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert diagnostic.facts[..., reason].tolist() == [[useful]]


@pytest.fixture(scope="module")
def public_play_save_boundary():
    """Produce the same real ambiguous boundary for independent action tests.

    Returns:
        The genuine scenario after an accepted red Play/Critical Save clue.
    """
    # Older R3 receives negative rank-two information before the last R1 draws.
    # Literal setup protects both red cards without accepting a supplier duty.
    scenario = scenario_support.Scenario(
        2, {0: (2, 6, 3, 4, 18), 1: (0, 0, 2, 11, 21)})
    setup = (16, 16, 1, 10, 12, 18, 14, 19, 14, 13, 1, 0, 14, 0, 14, 0, 14)
    for action in setup:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # All setup actions are physically legal; violating setup clues contribute
    # only their literal information. The final source-learning clue must Follow.
    supplier = int(scenario.state.hand_card_ids[0, 0, 3])
    focus = int(scenario.state.hand_card_ids[0, 0, 4])
    assert int(scenario.state.literal_masks[0, supplier]) == 7
    assert scenario.state.ready.role_masks[0, 0, 0, 3].tolist() == [0] * 6
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 3]) == 0
    discarded = scenario.authority.discard_pile.sum(axis=1).reshape((1, 25))
    assert discarded[0, :3].tolist() == [2, 0, 1]
    group = int(scenario.state.clues.count[0])
    admitted = scenario.advance(10)
    assert admitted.follows.tolist() == [True]
    assert admitted.violations.tolist() == [False]
    assert admitted.capacity_overflow.tolist() == [False]
    assert admitted.unresolved.tolist() == [False]

    # This producer retains both meanings on the same original Chop focus. The
    # Prompt's original newest candidate is the supplier, never a replacement.
    bank = scenario.state.clues
    assert bool(bank.accepted[0, 0, group])
    assert int(bank.focus_card_ids[0, 0, group]) == focus
    routes = jax.tree.map(lambda value: value[0, 0, group], bank.play_routes)
    saves = jax.tree.map(lambda value: value[0, 0, group], bank.save_routes)
    play = int(jnp.argmax(routes.alive & (routes.identities == 1)))
    assert bool(routes.alive[play])
    assert int(routes.identities[play]) == 1
    assert int(routes.stage_roles[play, 0]) == 2
    assert int(routes.candidate_ids[play, 0, 0]) == supplier
    assert bool(jnp.any(saves.alive & (saves.identities == 2) & (saves.kinds == 5)))
    assert int(scenario.state.ready.support_masks[0, 0, 0, 3]) == 3
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, 3]) == 0
    return scenario


@pytest.fixture
def ambiguous_play_save(public_play_save_boundary):
    """Keep each test's advancement separate without replaying the same history.

    Args:
        public_play_save_boundary: Genuine returned immutable tracker boundary.

    Returns:
        A scenario carrying those same arrays with separate mutable attributes.
    """
    # Authority and Flax state are immutable. Advancing this shallow copy assigns
    # new returned records and a new random key without changing the fixture.
    return copy.copy(public_play_save_boundary)


@pytest.mark.jax
def test_public_play_save_group_does_not_force_its_conditional_supplier(
        ambiguous_play_save):
    """Keep a real Critical Save alternative from permitting an unsafe Prompt.

    Args:
        ambiguous_play_save: Independently advanced accepted ambiguous boundary.
    """
    # [future].
    scenario = ambiguous_play_save

    # Under Save, the old card uses the last R1 and the supplier is future R2.
    # Neither a possible Prompt nor displayed R1 can authorize that branch.
    verdict, diagnostic = _inspect_play(
        scenario.state, scenario.authority, actions=(8,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert int(scenario.state.ready.ready_masks[0, 0, 0, 3, 1]) == 0

    # A rejected card play still has a completed explanation. It never gains
    # a clue meaning or a focus merely because its original group is ambiguous.
    assert diagnostic.complete.tolist() == [[True]]
    assert diagnostic.meaning_identities.tolist() == [[[0] * 5]]
    assert diagnostic.focus_card_ids.tolist() == [[[-1]]]


@pytest.mark.jax
def test_conditional_supplier_reveal_cannot_rewrite_the_original_violation(
        ambiguous_play_save):
    """Freeze the unsupported play before its successful actual identity reveals.

    Args:
        ambiguous_play_save: Genuine uncertain supplier and accepted clue group.
    """
    # [future].
    # The card happens to be R1. That concealed answer did not justify the move
    # while the receiver still allowed an R2 supplier under the Save meaning.
    scenario = ambiguous_play_save
    original = int(scenario.state.hand_card_ids[0, 0, 3])
    assert original == 10
    assert int(scenario.state.ready.support_masks[0, 0, 0, 3]) == 3
    update = scenario.advance(8)

    assert update.follows.tolist() == [False]
    assert update.violations.tolist() == [True]
    assert update.capacity_overflow.tolist() == [False]
    assert update.unresolved.tolist() == [False]
    assert int(scenario.state.revealed_identities[0, original]) == 0
    assert not bool(jnp.any(scenario.state.hand_card_ids == original))
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.score[0]) == 1


@pytest.mark.jax
def test_rank_two_clue_resolves_the_original_supplier_permission(
        ambiguous_play_save):
    """Permit the original supplier after real information removes the Save branch.

    Args:
        ambiguous_play_save: Accepted Play/Save group with the original supplier.
    """
    # [independently-known].
    # An unrelated protected R5 discard funds the clue while preserving the
    # original Save branch. Rank two then identifies the protected focus.
    scenario = ambiguous_play_save
    original = int(scenario.state.hand_card_ids[0, 0, 3])
    assert original == 10
    group = int(scenario.state.clues.count[0]) - 1
    scenario.advance(1)
    saves = scenario.state.clues.save_routes
    assert bool(jnp.any(saves.alive[0, 0, group]
                        & (saves.identities[0, 0, group] == 2)))
    resolved = scenario.advance(16)
    assert resolved.follows.tolist() == [True]
    assert resolved.violations.tolist() == [False]
    assert resolved.capacity_overflow.tolist() == [False]
    assert resolved.unresolved.tolist() == [False]
    owner, slot = assertion_support.card_location(scenario.state, original)
    assert owner == 0
    assert slot == 2
    assert int(scenario.state.hand_card_ids[0, 0, slot]) == original
    assert int(scenario.state.ready.support_masks[0, 0, 0, slot]) == 1
    assert int(scenario.state.ready.good_touch_masks[0, 0, 0, slot]) == 0
    assert int(scenario.state.ready.ready_masks[0, 0, 0, slot, 1]) == 1

    # Ordinary certainty explains this play, without borrowing a useful note.
    verdict, diagnostic = _inspect_play(
        scenario.state, scenario.authority, actions=(5 + slot,))
    useful = action_diagnostics.ACTION_FACT_NAMES.index("good_touch_playable")
    known = action_diagnostics.ACTION_FACT_NAMES.index("known_playable")
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert diagnostic.facts[..., known].tolist() == [[True]]
    assert diagnostic.facts[..., useful].tolist() == [[False]]

    # Independent certainty changes permission, not the operation's meaning:
    # this remains a card play with no clue interpretation or focus reference.
    assert diagnostic.complete.tolist() == [[True]]
    assert diagnostic.meaning_identities.tolist() == [[[0] * 5]]
    assert diagnostic.focus_card_ids.tolist() == [[[-1]]]
