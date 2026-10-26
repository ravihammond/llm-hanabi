"""Earn original deferred Blue suppliers through real clues and card draws."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import action_diagnostics, authority, knowledge
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, scenario_support)


def _literal_blue_prerequisites(*, unrelated_identity=6, competing_supplier=False,
                                extra_draws=(), prerequisite_owner=1, supplier_owner=1,
                                cathy_identity=17, emily_replacement=3):
    """Reach Emily's known B1 without giving the fresh original B3 any old clues.

    Args:
        unrelated_identity: Bob's independently specified unrelated Y1 or Y2.
        competing_supplier: Whether Donald's untouched original15 is also B3.
        extra_draws: Optional reserved later replacements after this setup's draws.
        prerequisite_owner: Bob or Cathy, the source's owner of known original B2.
        supplier_owner: Bob or Cathy, the original owner drawing the fresh B3.
        cathy_identity: Cathy's untouched hidden W3 or its B3 counterfactual.
        emily_replacement: Emily's first replacement, R4 by default or unrelated R3.

    Returns:
        Actual Emily turn with literal B1/B2/B4 and a fresh original B3.
    """
    # The default Bob B3 arrives after his old R5card7 departs. The Cathy branch
    # instead removes old W3card11. Neither new card inherits its old marks.
    hands = {
        0: (0, 5, 10, 15), 1: (21, unrelated_identity, 11, 4),
        2: (2, 7, 12, cathy_identity), 3: (3, 8, 13, 22 if competing_supplier else 18),
        4: (20, 9, 14, 23),
    }
    if prerequisite_owner == 2:
        hands[1] = (2, *hands[1][1:])
        hands[2] = (21, *hands[2][1:])
    actions = (12, 24, 44, 28, 1, 27, 3, 36, 33)
    tokens, draws = (7, 6, 5, 4, 5, 4, 5, 4, 3), (emily_replacement, 22, 0, 0)
    if prerequisite_owner == 2:
        actions = (17, 29, 44, *actions[3:])
    if supplier_owner == 2:
        # Cathy draws B3 after her own Blue/Rank2 clues. Bob later draws an
        # untouched W3, preserving his earlier hidden B3 possibility honestly.
        assert prerequisite_owner == 2
        actions = (*actions[:2], 3, *actions[3:])
        tokens, draws = (7, 6, 7, 6, 7, 6, 7, 6, 5), (22, emily_replacement, 17, 0, 0)
    game = scenario_support.Scenario(5, hands, draws=(*draws, *extra_draws))
    for action, remaining in zip(actions, tokens, strict=True):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
        assert int(game.authority.info_tokens.sum()) == remaining
    assert int(game.authority.cur_player_idx[0].argmax()) == 4
    known = prerequisite_owner * 4
    assert assertion_support.card_location(game.state, known) == (prerequisite_owner, 0)
    assert int(game.state.literal_masks[0, known]) == 1 << 21
    assert assertion_support.card_location(game.state, 16) == (4, 0)
    assert int(game.state.literal_masks[0, 16]) == 1 << 20
    assert assertion_support.card_location(game.state, 19) == (4, 2)
    assert int(game.state.literal_masks[0, 19]) == 1 << 23
    assert int(game.state.revealed_identities[0, 7]) == 4
    original = 21 if supplier_owner == 1 else 20
    assert assertion_support.card_location(game.state, original) == (supplier_owner, 3)
    assert int(game.authority.player_hands[0, supplier_owner, 3].argmax()) == 22
    assert int(game.state.literal_masks[0, original]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, original])
    return game


def _play_known_original(game, action, original, identity):
    """Advance one independently known original through the genuine public seam.

    Args:
        game: Actual scenario carrying its returned tracker state.
        action: Physically legal play of the specified original card.
        original: Stable card ID before its actual reveal and replacement draw.
        identity: Independently specified zero-based physical identity revealed.
    """
    # Both known Blue plays must really follow. Incidental earlier clue verdicts
    # never stand in for this independent owner permission or frozen feedback.
    actor = int(game.authority.cur_player_idx[0].argmax())
    slot = action - game.state.hand_card_ids.shape[-1]
    assert int(game.state.hand_card_ids[0, actor, slot]) == original
    assert int(game.authority.player_hands[0, actor, slot].argmax()) == identity
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, original]) == identity


def before_blue_two_response(*, unrelated_identity=6, competing_supplier=False,
                             extra_draws=(), prerequisite_owner=1, supplier_owner=1,
                             cathy_identity=17, focus_action=27, emily_replacement=3,
                             expected_minimum_value=True):
    """Earn the B4 connection with Bob's original B2 before his fresh blind B3.

    Args:
        unrelated_identity: Original Y1 or Y2 beside Bob's known B2.
        competing_supplier: Whether another original visible B3 stays possible.
        extra_draws: Optional replacements reserved after this setup's draws.
        prerequisite_owner: Original owner of the literally known B2.
        supplier_owner: Original owner of the fresh, unmarked B3.
        cathy_identity: Cathy's untouched hidden W3 or its B3 counterfactual.
        focus_action: Actual Blue clue27 or Rank4 clue46 to Emily's same B4.
        emily_replacement: Optional non-Four draw keeps Rank4 focused on original19.
        expected_minimum_value: Independently expected original giver value flag.

    Returns:
        Actual Bob turn immediately after the accepted clue to Emily's B4.
    """
    # Actual Emily16 supplies B1 first. The new clue then sees her same B4 at
    # slot1 and earns value by discovering the genuinely fresh original supplier.
    game = _literal_blue_prerequisites(
        unrelated_identity=unrelated_identity, competing_supplier=competing_supplier,
        extra_draws=extra_draws, prerequisite_owner=prerequisite_owner,
        supplier_owner=supplier_owner, cathy_identity=cathy_identity,
        emily_replacement=emily_replacement)
    _play_known_original(game, 4, 16, 20)
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    assert assertion_support.card_location(game.state, 19) == (4, 1)
    # Decode relative recipients before selecting either retained clue. A
    # non-Four replacement leaves original19 as the Rank4 clue's only touch.
    players, actions, legal = clue_rule_test_support._clue_request(game, focus_action)
    clue = authority.decode_clue(game.state, game.authority, actions, legal,
                                Topology.standard(players))
    assert clue.active.tolist() == [True]
    assert clue.giver.tolist() == [0] and clue.target.tolist() == [4]
    assert (int(clue.kind[0]), int(clue.value[0])) == {27: (0, 4), 46: (1, 3)}[focus_action]
    touched = [original for original in clue.touched_card_ids[0].tolist() if original >= 0]
    expected = [19, 20] if focus_action == 46 and emily_replacement % 5 == 3 else [19]
    assert touched == expected
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, focus_action)
    assert diagnostic.focus_card_ids.tolist() == [[19]]
    assert preview.follows.tolist() == [True], {
        "action": focus_action,
        "focus": diagnostic.focus_card_ids.tolist(),
        "facts": dict(zip(action_diagnostics.ACTION_FACT_NAMES, diagnostic.facts[0].tolist())),
        "focus_bad": diagnostic.focus_bad_touch_card_ids.tolist(),
        "side_bad": diagnostic.side_bad_touch_card_ids.tolist()}
    assert preview.violations.tolist() == [False]
    if not competing_supplier:
        # A separate old visible B3 can make the same accepted repeat reuse an
        # existing connection. Only the fresh-source case must add a Finesse.
        for name in ("finesse_route", "minimum_value"):
            column = action_diagnostics.ACTION_FACT_NAMES.index(name)
            expected = expected_minimum_value if name == "minimum_value" else True
            assert diagnostic.facts[..., column].tolist() == [expected], {
                "cathy_identity": cathy_identity, "rule": name,
                "facts": dict(zip(action_diagnostics.ACTION_FACT_NAMES,
                                  diagnostic.facts[0].tolist()))}
    selected = game.advance(focus_action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    original = 21 if supplier_owner == 1 else 20
    assert assertion_support.card_location(game.state, original) == (supplier_owner, 3)
    return game


def established_blue_three(*, competing_supplier=False, extra_draws=(),
                           cathy_identity=17, focus_action=27, emily_replacement=3,
                           expected_minimum_value=True):
    """Let Bob's actual original B2 establish his same original deferred B3.

    Args:
        competing_supplier: Keep Donald15 as the source's independent B3 rival.
        extra_draws: Optional physically reserved replacements for later events.
        cathy_identity: Cathy's untouched hidden W3 or its B3 counterfactual.
        focus_action: Actual Blue clue27 or Rank4 clue46 establishing B4.
        emily_replacement: Optional R3 draw avoids adding a second Rank4 touch.
        expected_minimum_value: Expected giver value before Bob's original B2 play.

    Returns:
        Actual Cathy turn with Blue2 and the unchanged original Bob21 at slot2.
    """
    # The real B2 response moves the held B3 by hand compaction. The next R1
    # draw has a different stable ID and cannot become that old prerequisite.
    game = before_blue_two_response(competing_supplier=competing_supplier,
                                    extra_draws=extra_draws,
                                    cathy_identity=cathy_identity, focus_action=focus_action,
                                    emily_replacement=emily_replacement,
                                    expected_minimum_value=expected_minimum_value)
    _play_known_original(game, 4, 4, 21)
    assert int(game.authority.fireworks[0, 4].sum()) == 2
    assert assertion_support.card_location(game.state, 21) == (1, 2)
    assert assertion_support.card_location(game.state, 19) == (4, 1)
    assert int(game.state.hand_card_ids[0, 1, 3]) == 23
    assert int(game.authority.player_hands[0, 1, 3].argmax()) == 0
    assert not bool(game.state.literal_positive[0, 23])
    return game


@jax.jit
def _observer_condition_words(state, authority, observers):
    """Project actual original pair words for explicitly requested observers.

    Args:
        state: Returned immutable tracker with its genuine original clue bank.
        authority: Matching real physical boundary, without an actor override.
        observers: Requested physical observer IDs, one per game.

    Returns:
        Current production conditional words by observer, owner, target and blocker.
    """
    # Inspection already uses these exact original context and projection APIs.
    # Only its requested observer changes; no expected roles enter the producer.
    context = knowledge.prepare_context(state, authority, Topology.standard(5),
                                         observers[:, None])
    return knowledge.project_diagnostics(context, state.clues)[2]


def observer_condition_words(game, observer):
    """Inspect original paired evidence without changing the authority's actor.

    Args:
        game: Actual five-player scenario carrying its returned tracker state.
        observer: Physical observer whose legitimately hidden hand stays concealed.

    Returns:
        Production target/blocker words for that observer's current owner frames.
    """
    # The runtime observer index is passed to the existing bounded calculation,
    # rather than constructing another game or reading its hidden physical card.
    return _observer_condition_words(game.state, game.authority,
                                      jnp.asarray([observer], jnp.int32))
