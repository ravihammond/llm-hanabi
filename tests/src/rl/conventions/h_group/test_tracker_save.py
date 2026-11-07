"""Retain named Save alternatives without replacing the ordinary Play rules."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import action_diagnostics, hsm_types
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import clue_rule_test_support, scenario_support
from tests.src.rl.hsm_profiler import profiler_generation_test_support as profiler_cases


@pytest.mark.jax
@pytest.mark.parametrize(
    ("action", "two_save"),
    ((26, True), (19, False)), ids=("rank-two-save", "blue-finesse"))
def test_unclued_finesse_candidate_preserves_two_save(action, two_save):
    """Keep an unclued B1 from erasing rank-clue Two Save protection.

    Args:
        action: Original rank-two or blue clue from Alice to Cathy.
        two_save: Independently expected named Save meaning for this clue.
    """

    # All cards are genuinely dealt and unclued. Bob's original blind B1 is
    # visible to Alice, but Bob has no established permission to play it yet.
    scenario = scenario_support.Scenario(
        3, {0: (3, 8, 13, 18, 23), 1: (2, 7, 12, 17, 20),
            2: (21, 1, 6, 11, 16)})
    assert int(scenario.state.hand_card_ids[0, 1, 4]) == 9
    assert not bool(scenario.state.literal_positive[0, 9])
    assert scenario.state.ready.ready_masks[0, 1, 1, 4].tolist() == [0] * 3
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    save = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    blind = action_diagnostics.ACTION_FACT_NAMES.index("finesse_route")
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert diagnostic.facts[..., save].tolist() == [two_save]
    assert diagnostic.facts[..., blind].tolist() == [not two_save]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]

    # The selected clue retains that same meaning on original focus ID10.
    # A rank Save excludes the new blind response; the color clue still earns
    # its original finesse because it supplies no named Save interpretation.
    selected = scenario.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 2, 0]) == 10
    saved = int(scenario.state.ready.role_masks[0, 0, 2, 0, 4])
    assert bool(saved & (1 << 21)) is two_save
    if two_save:
        routes = scenario.state.clues.play_routes
        assert not bool((routes.alive[..., None] & (routes.stage_roles == 3)).any())
    if not two_save:
        routes = scenario.state.clues.play_routes
        blue_two = routes.alive[0, 0, 0] & (routes.identities[0, 0, 0] == 21)
        blind_stage = routes.stage_roles[0, 0, 0] == 3
        original = jnp.any(routes.candidate_ids[0, 0, 0] == 9, axis=-1)
        assert bool(jnp.any(blue_two[:, None] & blind_stage & original))


def _double_chop_boundary():
    """Produce the original double-Chop example without installing private knowledge.

    Returns:
        Genuine Alice boundary with Bob's original R2 known and both Y2s unclued.
    """
    # Save and strength histories share one genuine producer. Its complete
    # source premises stay inside the ordinary fixture module.
    return clue_rule_test_support.double_chop_boundary()


@pytest.mark.jax
@pytest.mark.parametrize(
    ("action", "focus", "clean"), ((21, 5, True), (26, 10, False)),
    ids=("clean-bob-save", "bad-side-cathy-save"))
def test_double_chop_twos_allow_clean_and_side_bad_saves(action, focus, clean):
    """Keep necessary Two Save protection beside the independent bad-side reason.

    Args:
        action: Original rank-two clue to Bob or Cathy.
        focus: Independently expected original Y2 focus stable ID.
        clean: Whether the original R2 side touch is already gotten.
    """

    # Bob's R2 is already known; Cathy's newly touched R2 duplicates that source.
    # Both Y2s remain on Chop, so their necessary Save is independently allowed.
    scenario = _double_chop_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    for name in ("two_save_meaning", "save_principle"):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [True]
    good = action_diagnostics.ACTION_FACT_NAMES.index("good_touch")
    override = action_diagnostics.ACTION_FACT_NAMES.index("necessary_save_exception")
    assert diagnostic.facts[..., good].tolist() == [clean]
    assert diagnostic.facts[..., override].tolist() == [not clean]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [not clean]
    assert diagnostic.focus_card_ids.tolist() == [[focus]]
    # Source semantic_evidence110 keeps the adverse side attached to original
    # Cathy ID11. A necessary exception never relabels that side as a bad focus.
    for name, expected in (("focus_good_touch", True), ("focus_bad_touch", False)):
        column = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., column].tolist() == [expected]
    assert diagnostic.focus_bad_touch_card_ids.tolist() == [[-1]]
    sides = [-1] * 5 if clean else [-1, 11, -1, -1, -1]
    assert diagnostic.side_bad_touch_card_ids.tolist() == [sides]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]

    # Freeze that protective verdict, then retain weak possibilities on both
    # original touches when the raw Good Touch check was not clean.
    ordinal = int(scenario.state.clues.count[0])
    selected = scenario.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    if not clean:
        rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
        for slot, identity in ((0, 6), (1, 1)):
            masks = scenario.state.clues.touch_masks[0, :, ordinal, slot]
            assert bool(jnp.all((masks & (1 << identity)) != 0))
            assert bool(jnp.all((masks != 0) & ((masks & ~rank_twos) == 0)))
            assert scenario.state.clues.touch_strength[0, :, ordinal, slot].tolist() == [1] * 3


@pytest.mark.jax
@pytest.mark.parametrize(
    ("case", "recipient", "action", "kind", "identity"),
    (("five-save", (4, 6, 12, 18, 23), 19, 3, 4),
     ("two-save", (1, 7, 12, 18, 23), 16, 4, 1)), ids=("five", "two"))
def test_named_save_provenance_remains_distinct_from_play(
        case, recipient, action, kind, identity):
    """Retain genuine named Save kinds without manufacturing a playable role.

    Args:
        case: Reviewed Five Save or Two Save recipient history.
        recipient: Original physically valid hand for this named Save control.
        action: Actual rank-five or rank-two focus clue.
        kind: Independently expected current named Save role index.
        identity: Physical focus identity that must remain in its named Save.
    """

    # Reuse the verified public recipient histories. Two and Five provenance
    # now have genuinely eligible identities, rather than combined old bytes.
    scenario = clue_rule_test_support.recipient_boundary(case, recipient)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    save_name = "five_save_meaning" if kind == 3 else "two_save_meaning"
    saved = action_diagnostics.ACTION_FACT_NAMES.index(save_name)
    played = action_diagnostics.ACTION_FACT_NAMES.index("play_meaning")
    assert diagnostic.facts[..., saved].tolist() == [True]
    assert diagnostic.facts[..., played].tolist() == [False]
    assert diagnostic.rule_follows[..., RuleKind.SAVE_PRINCIPLE].tolist() == [True]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    ordinal = int(scenario.state.clues.count[0])
    selected = scenario.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]

    # The original recipient keeps this Save kind while holding its future
    # card. A preserved identity and protection do not grant permission to play.
    roles = scenario.state.ready.role_masks[0, 1, 1, 0]
    assert int(roles[kind]) & (1 << identity)
    assert roles[:3].tolist() == [0] * 3
    for other in {3, 4, 5} - {kind}:
        assert int(roles[other]) == 0
    saves = scenario.state.clues.save_routes
    alive = saves.alive[0, 1, ordinal] & ~saves.retired[0, 1, ordinal]
    assert bool(jnp.any(alive))
    assert bool(jnp.all(~alive | (saves.kinds[0, 1, ordinal] == kind)))
    held = scenario.evaluate((5,))
    assert held.follows.tolist() == [[False]]
    assert held.violations.tolist() == [[True]]


@pytest.fixture(scope="module")
def established_blue_clue():
    """Replay the original B1-backed clue and keep its produced report and states.

    Returns:
        Actual pre-clue report, original state and selected returned next state.
    """
    # Reuse the maintained profiler runtime and executables across real resets.
    # Every original prefix move must follow before this established dependency.
    runtime = profiler_cases.runtime_for(5)
    runtime.reset(0)
    profiler_cases.advance_following(runtime, (28, 7, 9, 4, 14))
    report, before = runtime.inspect(), runtime.state
    profiler_cases.advance_following(runtime, (39,))
    return report, before, runtime.state


@pytest.mark.jax
def test_established_blue_one_preserves_other_recipient_two_saves(established_blue_clue):
    """Keep every original action field for the actual established blue connection.

    Args:
        established_blue_clue: Actual produced report and states around clue 39.
    """

    # The saved prefix has established Bob's B1. Its direct dependency remains
    # distinct from the recipient's compatible protective rank-two meanings.
    report, _, _ = established_blue_clue
    action = next(row for row in report.actions if row["action_id"] == 39)
    expected = {
        "focus_slot": 0, "follows": True, "violations": False,
        "capacity_overflow": False, "play_meaning": True, "prompt_route": False,
        "direct_route": True, "finesse_route": False, "five_save_meaning": False,
        "two_save_meaning": True, "critical_save_meaning": False,
        "good_touch": True, "save_principle": True,
    }
    assert {name: action[name] for name in expected} == expected
    assert report.hsm_call_count == 1
    assert not report.existing_capacity_overflow


@pytest.mark.jax
def test_selected_two_clue_preserves_established_play_without_alice_save(established_blue_clue):
    """Retain original Bob B1 as Play while excluding Alice's B2 Save alternative.

    Args:
        established_blue_clue: Actual report and returned states around clue 39.
    """

    # Original stable IDs come from the genuine pre-clue hand map. The selected
    # group may preserve other colors' Saves without turning this B2 into Save.
    _, before, after = established_blue_clue
    ordinal = int(before.clues.count[0])
    focus = int(before.hand_card_ids[0, 3, 0])
    supplier = int(before.hand_card_ids[0, 1, 2])
    assert int(after.hand_card_ids[0, 3, 0]) == focus
    assert int(after.clues.focus_card_ids[0, 0, ordinal]) == focus
    routes = after.clues.play_routes
    blue = routes.alive[0, 0, ordinal] & (routes.identities[0, 0, ordinal] == 21)
    established = routes.stage_roles[0, 0, ordinal] == 1
    required = routes.stage_identity_masks[0, 0, ordinal] == 1 << 20
    original = jnp.any(routes.candidate_ids[0, 0, ordinal] == supplier, axis=-1)
    assert bool(jnp.any(blue[:, None] & established & required & original))
    saves = after.clues.save_routes
    assert not bool(jnp.any(saves.alive[0, 0, ordinal]
                            & (saves.identities[0, 0, ordinal] == 21)))
    assert int(after.ready.role_masks[0, 0, 3, 0, 0]) & (1 << 21)
    assert not int(after.ready.role_masks[0, 0, 3, 0, 4]) & (1 << 21)
    assert after.capacity_overflow.tolist() == [False]
    assert after.unresolved.tolist() == [False]


@pytest.mark.jax
def test_delayed_play_preserves_other_recipient_save_identities():
    """Keep delayed R2 Play beside the four other rank-two Save identities."""

    # Preserve the original deal. Two literal filler clues leave Bob's R2
    # Chop untouched before Cathy genuinely establishes Alice's original R1.
    scenario = scenario_support.Scenario(
        3, {0: (0, 2, 3, 14, 19), 1: (1, 24, 23, 22, 20),
            2: (7, 8, 12, 13, 17)})
    for action in (24, 11):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    source = scenario.advance(10)
    assert source.follows.tolist() == [True]
    assert source.violations.tolist() == [False]
    assert source.capacity_overflow.tolist() == [False]
    assert source.unresolved.tolist() == [False]
    assert int(scenario.state.hand_card_ids[0, 0, 0]) == 0
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 1
    assert int(scenario.state.ready.ready_masks[0, 0, 0, 0, 0]) == 1
    assert not bool(scenario.state.literal_positive[0, 5])
    # Identify the red sides too. A positive but uncertain R3 or R4 would
    # otherwise still allow R2 in the giver's original useful-source knowledge.
    for action in (23, 27, 23):
        identified = scenario.advance(action)
        assert identified.capacity_overflow.tolist() == [False]
        assert identified.unresolved.tolist() == [False]
        assert identified.follows.tolist() == [False]
        assert identified.violations.tolist() == [True]
    assert scenario.state.ready.support_masks[0, 0, 0, 1:3].tolist() == [4, 8]
    assert int(scenario.state.ready.ready_masks[0, 0, 0, 0, 0]) == 1
    assert not bool(scenario.state.literal_positive[0, 5])

    # The original R1 is playable, but still unplayed. Thus only R2 has an
    # established delayed route; another color's independent Two Save remains.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    direct = action_diagnostics.ACTION_FACT_NAMES.index("direct_route")
    saved = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert diagnostic.facts[..., direct].tolist() == [True]
    assert diagnostic.facts[..., saved].tolist() == [True]
    selected = scenario.advance(21)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    assert int(scenario.state.ready.support_masks[0, 1, 1, 0]) == rank_twos
    assert int(scenario.state.ready.role_masks[0, 1, 1, 0, 0]) == 2
    assert int(scenario.state.ready.role_masks[0, 1, 1, 0, 4]) == rank_twos ^ 2


def _playable_chop_boundary(trash_focus=False):
    """Reach the original played-stack Save boundary through actual responses.

    Args:
        trash_focus: Swap Bob's original R2 Chop and R1 side for the dead-focus control.

    Returns:
        Genuine Alice boundary with played R1/Y1 and known Bob Y1 Trash.
    """
    # Initial Alice ones are played and replaced by the original final cards.
    # First establish Bob's Y1; its literal identity survives Alice's Y1 play.
    red = (0, 1) if trash_focus else (1, 0)
    scenario = scenario_support.Scenario(
        2, {0: (0, 5, 8, 12, 17), 1: (*red, 5, 12, 18)}, draws=(22, 9))
    for action in (11, 10):
        update = scenario.advance(action)
        assert update.follows.tolist() == [True]
        assert update.violations.tolist() == [False]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    # Bob's later yellow clue duplicates his established Y1 and must violate.
    # These legal setup moves still publicly play Alice's two physical ones.
    for action in (5, 11, 5):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
        if action == 11:
            assert update.follows.tolist() == [False]
            assert update.violations.tolist() == [True]
    filler = scenario.advance(12)
    assert filler.capacity_overflow.tolist() == [False]
    assert filler.unresolved.tolist() == [False]
    physical = scenario.authority.player_hands[0].reshape((2, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [8, 12, 17, 22, 9], [*red, 5, 12, 18]]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 1, 0, 0, 0]]
    assert int(scenario.state.literal_masks[0, 7]) == 31 << 5
    assert int(scenario.state.ready.support_masks[0, 1, 1, 2]) == 1 << 5
    assert not bool(scenario.state.literal_positive[0, 5])
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(("action", "clean"), ((10, False), (16, True)),
                         ids=("red-bad-side", "rank-two-clean"))
def test_chop_play_protection_survives_known_trash_and_clean_alternative(action, clean):
    """Keep playable Chop protection independent of Trash and another clean clue.

    Args:
        action: Original red or rank-two request against the same R2 Chop.
        clean: Independently expected raw Good Touch result for this request.
    """

    # Alice has genuinely played both ones; Bob's known Y1 is now public Trash.
    # The new red clue also catches an unknown R1 side, unlike rank two.
    scenario = _playable_chop_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, action)
    for name, expected in (("direct_route", True), ("good_touch", clean),
                           ("save_principle", True), ("two_save_meaning", action == 16)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]

    # R2 stays a Play. Rank Two also permits future W2/B2 Saves despite the Y1.
    saves = (1 << 16) | (1 << 21) if action == 16 else 0
    assert diagnostic.meaning_identities[0].tolist() == [1 << 1, 0, 0, saves, 0]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


def _direct_protection_boundary(duplicate):
    """Produce the original completed-color boundary without editing public stacks.

    Args:
        duplicate: Reviewed position of a second R3, or none for the unique control.

    Returns:
        Genuine Alice boundary with the original final hands and public stacks.
    """
    # Fourteen real successful plays build the original stacks. Each departing
    # initial card draws a final original-hand card without inheriting its role.
    hands = [[7, 10, 15, 20, 6], [2, 8, 12, 17, 22], [3, 11, 16, 21, 1]]
    positions = {"recipient": (1, 1), "other": (2, 1),
                 "other_chop": (2, 0), "hidden": (0, 0)}
    if duplicate in positions:
        owner, slot = positions[duplicate]
        hands[owner][slot] = 2
    draws = tuple(hands[owner][slot] for slot in range(5) for owner in (1, 2, 0))
    scenario = scenario_support.Scenario(
        3, {0: (0, 15, 6, 21, 17), 1: (5, 20, 11, 7, 22),
            2: (10, 1, 16, 12, 0)}, draws=draws)
    first = scenario.advance(20)
    assert first.follows.tolist() == [True]
    for action in (5,) * 13 + (0, 5, 14, 14):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[2, 3, 3, 3, 3]]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == hands
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 15
    assert not bool(scenario.state.literal_positive[0, 15])
    assert scenario.state.ready.role_masks[0, 0, 1, 0].tolist() == [0] * 6
    assert int(scenario.state.ready.good_touch_masks[0, 0, 1, 0]) == 0
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize(
    "duplicate", ("none", "recipient", "other", "other_chop", "hidden"),
    ids=("unique", "recipient-copy", "foreign-side-copy", "foreign-chop-copy", "hidden-copy"))
def test_direct_chop_play_protection_uses_only_known_duplicates(duplicate):
    """Protect a unique immediate R3 without consulting the giver's concealed card.

    Args:
        duplicate: Independently specified source location of another physical R3.
    """

    # Only red three remains useful in the rank-three clue. The test observes
    # actual projected meanings, not a privately supplied hypothetical board.
    scenario = _direct_protection_boundary(duplicate)
    protected = duplicate in ("none", "hidden")
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 22)
    for name, expected in (("save_principle", protected),
                           ("focus_bad_touch", False), ("direct_route", True)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    assert int(diagnostic.meaning_identities[0, 0]) & 4
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]
    if protected:
        grounded = int(scenario.state.ready.grounded_masks[0, 0, 0, 0])
        assert grounded & 4 and grounded != 4
        source = int(scenario.state.ready.support_masks[0, 0, 0, 0])
        assert source & 4 and source != 4


@pytest.mark.jax
def test_save_exception_agrees_across_public_paths_without_promising_side_trash():
    """Keep canonical raw Bad Touch while learning only the protective useful focus."""

    # All paths read the same actual boundary. The canonical report must keep
    # the bad side reason even though independent Chop protection permits red.
    scenario = _playable_chop_boundary()
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    recorded = profiler_cases.inspect_boundary(
        scenario.state, scenario.authority, profiler_cases.catalogue_for(2), 6)
    row = next(action for action in recorded["actions"] if action["action_id"] == 10)
    expected = {"follows": True, "violations": False, "good_touch": False,
                "save_principle": True, "necessary_save_exception": True}
    assert {name: row[name] for name in expected} == expected
    assert row["rules"]["good_touch"] == {"follows": False, "violations": True}
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [False]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [True]

    # Freeze that permissive verdict, then inspect the actual returned state.
    # Original R2 remains useful Play; the public dead R1 side receives no role.
    selected = scenario.advance(10)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    boundary = scenario.inspect_cards()
    assert bool(jnp.all(boundary.complete.card_notes))
    notes = boundary.card_note_masks[0, 1]
    assert int(notes[0, hsm_types.CardNoteKind.PLAY]) & 2
    assert int(notes[1, hsm_types.CardNoteKind.GOOD_TOUCH]) == 0
    assert int(notes[1, hsm_types.CardNoteKind.PLAY]) == 0


@pytest.mark.jax
def test_trash_focus_has_no_protection_from_recipient_play_alternatives():
    """Reject a physical dead Chop even when its recipient can imagine R2 Play."""

    # The real two-player history keeps the source's swapped R1/R2 ordering.
    # Publicly played R1 is still on original Chop; R2 is only a side touch.
    scenario = _playable_chop_boundary(trash_focus=True)
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 10)
    for name, expected in (("focus_bad_touch", True), ("save_principle", False)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


@pytest.mark.jax
def test_promised_duplicate_focus_cannot_borrow_an_alternative_play_for_protection():
    """Reject another R2 after a genuinely accepted original R2 Play promise."""

    # An actual R1 play and reserved Y2 draw create the original public board
    # and final hands. Cathy's following red clue genuinely establishes Bob R2.
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 10, 15, 20), 1: (1, 7, 11, 16, 21),
            2: (1, 8, 12, 17, 22)}, draws=(6,))
    for action in (5, 14):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    promised = scenario.advance(15)
    assert promised.follows.tolist() == [True]
    assert promised.violations.tolist() == [False]
    assert promised.capacity_overflow.tolist() == [False]
    assert promised.unresolved.tolist() == [False]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(scenario.state.hand_card_ids[0, 1, 0]) == 5
    assert int(scenario.state.ready.role_masks[0, 1, 1, 0, 0]) == 2
    assert int(scenario.state.ready.ready_masks[0, 1, 1, 0, 0]) == 2
    assert not bool(scenario.state.literal_positive[0, 10])

    # Cathy's possible R3 can depend on that R2, but her physical R2 focus
    # cannot borrow the R3 alternative's independent protective qualification.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 15)
    for name, expected in (("focus_bad_touch", True), ("save_principle", False)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert verdict.follows.tolist() == [False]
    assert verdict.violations.tolist() == [True]
    assert verdict.capacity_overflow.tolist() == [False]
    assert verdict.unresolved.tolist() == [False]


def _visible_connector_boundary(owner_knows_one):
    """Keep a visible original R1 uncertain or establish its owner's permission.

    Args:
        owner_knows_one: Add a genuine exact rank-one clue to the original connector.

    Returns:
        Actual Alice boundary with the original hands and an untouched two recipient.
    """
    # Alice's temporary R1 first makes Bob's red touch a genuine duplication.
    # Discarding that original donor removes its promise without playing R1.
    scenario = scenario_support.Scenario(
        3, {0: (2, 8, 13, 18, 0), 1: (0, 7, 12, 17, 22),
            2: (1, 6, 11, 16, 21)}, draws=(23,))
    initial = scenario.advance(14)
    assert initial.capacity_overflow.tolist() == [False]
    assert initial.unresolved.tolist() == [False]
    promised = scenario.advance(25)
    assert promised.follows.tolist() == [True]
    assert promised.violations.tolist() == [False]
    donor_ready = int(scenario.state.ready.ready_masks[0, 0, 0, 4, 0])
    ones = sum(1 << identity for identity in (0, 5, 10, 15, 20))
    assert donor_ready & 1 and donor_ready & ~ones == 0
    rejected = scenario.advance(15)
    assert rejected.follows.tolist() == [False]
    assert rejected.violations.tolist() == [True]
    for action in (4, 28):
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]

    # The uncertain control keeps only literal Red. The exact control adds
    # real rank-one information after the old independent supplier has left.
    final = scenario.advance(25 if owner_knows_one else 23)
    assert final.capacity_overflow.tolist() == [False]
    assert final.unresolved.tolist() == [False]
    if owner_knows_one:
        assert final.follows.tolist() == [True]
        assert final.violations.tolist() == [False]
    red = 1 if owner_knows_one else 31
    assert int(scenario.state.literal_masks[0, 5]) == red
    assert int(scenario.state.ready.support_masks[0, 1, 1, 0]) == red
    assert scenario.state.ready.ready_masks[0, 1, 1, 0].tolist() == [int(owner_knows_one), 0, 0]
    assert scenario.authority.fireworks.sum(axis=-1).tolist() == [[0] * 5]
    physical = scenario.authority.player_hands[0].reshape((3, 5, 25))
    assert jnp.argmax(physical, axis=-1).tolist() == [
        [2, 8, 13, 18, 23], [0, 7, 12, 17, 22], [1, 6, 11, 16, 21]]
    assert not bool(jnp.any(scenario.state.literal_positive[0, 10:15]))
    return scenario


@pytest.mark.jax
@pytest.mark.parametrize("owner_knows_one", (False, True),
                         ids=("visible-but-uncertain", "owner-ready"))
def test_visible_connector_requires_owner_play_readiness(owner_knows_one):
    """Exclude a Two Save predecessor only when its original owner was ready.

    Args:
        owner_knows_one: Independently generated uncertainty or exact ready R1 control.
    """

    # The giver sees Bob's R1 in both cases. Bob's own actual knowledge is what
    # changes; no physical one is inserted into his concealed support reader.
    scenario = _visible_connector_boundary(owner_knows_one)
    blocked = clue_rule_test_support.two_save_blocked(scenario, 26, 1)
    assert blocked.tolist() == [[owner_knows_one]]
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 26)
    saved = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    assert diagnostic.facts[..., saved].tolist() == [True]
    assert diagnostic.focus_card_ids.tolist() == [[10]]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    selected = scenario.advance(26)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    rank_twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    expected = rank_twos ^ (2 if owner_knows_one else 0)
    assert int(scenario.state.ready.role_masks[0, 0, 2, 0, 4]) == expected


@pytest.mark.jax
def test_collectively_known_ones_establish_delayed_play():
    """Keep two uncertain playable ones while their shared counts establish a route."""

    # Negative Green, White and Blue touches narrow Alice's two original ones.
    # A real B3 discard refunds the extra side-identity clues and draws the
    # other B3; Bob's visible ones still require one R1 and one Y1 in Alice.
    scenario = scenario_support.Scenario(
        3, {0: (0, 5, 12, 17, 22), 1: (1, 0, 0, 5, 5),
            2: (11, 12, 16, 17, 21)}, draws=(22,))
    for action in (18, 17, 13, 4, 19):
        setup = scenario.advance(action)
        assert setup.capacity_overflow.tolist() == [False]
        assert setup.unresolved.tolist() == [False]
    learned = scenario.advance(20)
    assert learned.follows.tolist() == [True]
    assert learned.violations.tolist() == [False]
    assert learned.capacity_overflow.tolist() == [False]
    assert learned.unresolved.tolist() == [False]
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [0, 1]
    assert scenario.state.literal_masks[0, :2].tolist() == [33, 33]
    assert scenario.state.ready.support_masks[0, 0, 0, :2].tolist() == [33, 33]
    assert scenario.state.ready.good_touch_masks[0, 0, 0, :2].tolist() == [33, 33]
    assert int(scenario.state.ready.required_masks[0, 0, 0]) & 33 == 33
    assert not bool(scenario.state.literal_positive[0, 5])
    assert not bool(scenario.state.literal_positive[0, 10])
    # Finish the future side identities without touching either relevant Chop.
    # This removes uncertain G2/W2/B2 source charges from Alice's own knowledge.
    for action in (19, 27, 22):
        identified = scenario.advance(action)
        assert identified.capacity_overflow.tolist() == [False]
        assert identified.unresolved.tolist() == [False]
    assert scenario.state.ready.support_masks[0, 0, 0, 2:].tolist() == [
        1 << 12, 1 << 17, 1 << 22]
    assert scenario.state.ready.support_masks[0, 0, 0, :2].tolist() == [33, 33]
    assert int(scenario.state.ready.required_masks[0, 0, 0]) & 33 == 33

    # The candidate cards stay ambiguous. The collective certificate, rather
    # than a fabricated individual identity, supplies the established Play.
    verdict, diagnostic = clue_rule_test_support.inspect_clue(scenario, 21)
    for name, expected in (("play_meaning", True), ("prompt_route", False),
                           ("direct_route", True), ("two_save_meaning", True)):
        index = action_diagnostics.ACTION_FACT_NAMES.index(name)
        assert diagnostic.facts[..., index].tolist() == [expected]
    assert verdict.follows.tolist() == [True]
    assert verdict.violations.tolist() == [False]
    selected = scenario.advance(21)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]
    assert int(scenario.state.ready.role_masks[0, 0, 1, 0, 4]) == 1 << 11


def _duplicate_hands(color, giver, duplicate):
    """Keep the original duplicate-location deals in their rotated physical seats.

    Args:
        color: Original tested rank-two color, from zero through four.
        giver: Actual eventual acting seat, from zero through two.
        duplicate: Reviewed hidden, third, third-Chop or giver-Chop control.

    Returns:
        Physically valid arranged hands and their original recipient seat.
    """
    # The original source places the two copies in the giver and recipient.
    # Its swaps move only the duplicate while retaining the recipient's focus.
    identity = 5 * color + 1
    roles = [[3, identity, 12, 22, 4], [identity, 7, 13, 23, 9],
             [2, 8, 14, 24, 18]]
    if duplicate.startswith("third"):
        slot = 0 if duplicate == "third_chop" else 1
        roles[0][1], roles[2][slot] = roles[2][slot], roles[0][1]
    if duplicate == "giver_chop":
        roles[0][0], roles[0][1] = roles[0][1], roles[0][0]
    return {(giver + role) % 3: tuple(hand)
            for role, hand in enumerate(roles)}, (giver + 1) % 3


def _reach_original_giver(scenario, hands, giver, target, color):
    """Reach the original actor without touching any tested rank-two copy or Chop.

    Args:
        scenario: Genuine arranged game that starts with physical actor zero.
        hands: Original arranged hand tuples used only to choose legal setup clues.
        giver: Desired original acting seat after zero, one or two actual turns.
        target: Original future recipient whose first card must remain unclued.
        color: Tested copy color excluded from every incidental setup touch.
    """
    # A side-color clue changes the actual turn without protecting either copy.
    # The constructor may inspect its own specified deal; convention code still
    # receives only the ordinary authority and returned masked tracker records.
    for actor in range(giver):
        recipient = target if actor != target else (giver + 2) % 3
        forbidden = {color, hands[recipient][0] // 5}
        available = {identity // 5 for identity in hands[recipient]} - forbidden
        clue_color = min(available)
        relative = (recipient - actor) % 3 - 1
        update = scenario.advance(10 + 5 * relative + clue_color)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    assert int(jnp.argmax(scenario.authority.cur_player_idx[0])) == giver


def _rank_only_duplicate_boundary(color, giver):
    """Derive uncertain off-Chop rank-two knowledge using only negative touches.

    Args:
        color: Original tested rank-two color.
        giver: Actual eventual giver seat.

    Returns:
        Genuine scenario and target after all four other ranks are excluded.
    """
    # An earlier different-color two stays unclued on Chop. Four other-rank
    # clues can therefore exclude ranks without protecting the tested copy.
    hands, target = _duplicate_hands(color, giver, "hidden")
    identity, other_two = 5 * color + 1, 5 * ((color + 1) % 5) + 1
    hands[giver] = (other_two, identity, 0, 2, 3)
    scenario = scenario_support.Scenario(3, hands, draws=(18, 4))
    _reach_original_giver(scenario, hands, giver, target, color)
    side = min({card // 5 for card in hands[target]} - {color})
    history = (10 + side, 25, 22, 10 + side, 28, 4, 3, 29, 15 + side)
    for action in history:
        update = scenario.advance(action)
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    copy = int(scenario.state.hand_card_ids[0, giver, 1])
    chop = int(scenario.state.hand_card_ids[0, giver, 0])
    rank_twos = sum(1 << item for item in (1, 6, 11, 16, 21))
    assert int(scenario.state.literal_masks[0, copy]) == rank_twos
    assert int(scenario.state.ready.support_masks[0, giver, giver, 1]) == rank_twos
    assert not bool(scenario.state.literal_positive[0, copy])
    assert not bool(scenario.state.literal_positive[0, chop])
    assert scenario.state.ready.role_masks[0, giver, giver, 1].tolist() == [0] * 6
    return scenario, target


def _known_duplicate_boundary(color, giver):
    """Generate exact off-Chop identity without granting a useful convention role.

    Args:
        color: Original tested rank-two color.
        giver: Actual eventual giver seat.

    Returns:
        Genuine scenario and target after rejected color/rank clues give identity.
    """
    # The original hands lack a known one, so the off-Chop future clues violate.
    # They still intersect literal evidence without learning any useful promise.
    hands, target = _duplicate_hands(color, giver, "hidden")
    scenario = scenario_support.Scenario(3, hands)
    _reach_original_giver(scenario, hands, giver, target, color)
    side = min({card // 5 for card in hands[target]} - {color})
    scenario.advance(10 + side)
    for action in (15 + color, 21):
        update = scenario.advance(action)
        assert update.follows.tolist() == [False]
        assert update.violations.tolist() == [True]
        assert update.capacity_overflow.tolist() == [False]
        assert update.unresolved.tolist() == [False]
    copy = int(scenario.state.hand_card_ids[0, giver, 1])
    word = 1 << (5 * color + 1)
    assert int(scenario.state.literal_masks[0, copy]) == word
    assert int(scenario.state.ready.support_masks[0, giver, giver, 1]) == word
    assert bool(scenario.state.literal_positive[0, copy])
    assert scenario.state.ready.role_masks[0, giver, giver, 1].tolist() == [0] * 6
    assert scenario.state.ready.ready_masks[0, giver, giver, 1].tolist() == [0] * 3
    assert int(scenario.state.ready.good_touch_masks[0, giver, giver, 1]) == 0
    return scenario, target


@pytest.mark.jax
@pytest.mark.parametrize("color", range(5))
@pytest.mark.parametrize("giver", range(3))
@pytest.mark.parametrize(
    "duplicate", ("hidden", "rank_only", "known", "third", "third_chop", "giver_chop"))
def test_two_save_respects_original_duplicate_location(color, giver, duplicate):
    """Keep hidden and double-Chop copies from becoming off-Chop blockers.

    Args:
        color: Each original rank-two color independently covered by the source.
        giver: Each original acting seat reached through real physical moves.
        duplicate: Original copy location and giver-knowledge control.
    """

    # All six source controls have independently generated premises. Private
    # knowledge comes from real literal events, never supplied singleton masks.
    if duplicate == "rank_only":
        scenario, target = _rank_only_duplicate_boundary(color, giver)
    elif duplicate == "known":
        scenario, target = _known_duplicate_boundary(color, giver)
    else:
        hands, target = _duplicate_hands(color, giver, duplicate)
        scenario = scenario_support.Scenario(3, hands)
        _reach_original_giver(scenario, hands, giver, target, color)
    focus = int(scenario.state.hand_card_ids[0, target, 0])
    assert not bool(scenario.state.literal_positive[0, focus])
    if duplicate == "third_chop":
        third = (giver + 2) % 3
        assert not bool(scenario.state.literal_positive[0, int(scenario.state.hand_card_ids[0, third, 0])])
    if duplicate in ("hidden", "giver_chop"):
        slot = 0 if duplicate == "giver_chop" else 1
        original = int(scenario.state.hand_card_ids[0, giver, slot])
        assert not bool(scenario.state.literal_positive[0, original])
        support = int(scenario.state.ready.support_masks[0, giver, giver, slot])
        assert support & (1 << (5 * color + 1))
        assert support & (support - 1)
    allowed = duplicate not in ("known", "third")
    blocked = clue_rule_test_support.two_save_blocked(scenario, 21, 5 * color + 1)
    assert blocked.tolist() == [[not allowed]]
    selected = scenario.advance(21)
    assert selected.follows.tolist() == [allowed]
    assert selected.violations.tolist() == [not allowed]
    assert selected.capacity_overflow.tolist() == [False]
    assert selected.unresolved.tolist() == [False]

    # Each observer retains the tested identity only when the giver could admit
    # its Save. Hidden physical copies never enter the giver's masked witness.
    assert int(scenario.state.hand_card_ids[0, target, 0]) == focus
    saves = scenario.state.ready.role_masks[0, :, target, 0, 4]
    assert ((saves & (1 << (5 * color + 1))) != 0).tolist() == [allowed] * 3
