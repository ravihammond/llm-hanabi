"""Declare legacy Blue records for consumer contracts, without claiming admission."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, retained_clue_test_support, scenario_support)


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


def _original_blue_record(game, prerequisite_owner, supplier_owner, competing_supplier,
                          cathy_identity):
    """Supply original Blue geometry independently of today's admission policy.

    Args:
        game: Physical Bob boundary with the original cards still present.
        prerequisite_owner: Original owner of the already known B2.
        supplier_owner: Original owner of the fresh, unclued B3.
        competing_supplier: Donald also holds a matching original B3.
        cathy_identity: Cathy's separately specified hidden W3 or B3.
    """
    # Legacy consumer contracts exercise the response to an existing record.
    # They do not assert that strict forward timing admits this record today.
    empty = records.empty_play_routes((1, 5))
    positions = (21, 11, 15) if supplier_owner == 1 else (22, 20, 15)
    physical = (True, cathy_identity == 22, competing_supplier)
    if supplier_owner == 2:
        physical = (False, True, competing_supplier)
    candidates, conditional = [], []
    for observer in range(5):
        matching = [present or observer == owner
                    for owner, present in zip((1, 2, 3), physical, strict=True)]
        ambiguous = sum(matching) > 1
        selected = [card for card, match in zip(positions, matching, strict=True)
                    if ambiguous or match]
        candidates.append(selected + [-1] * (5 - len(selected)))
        conditional.append(ambiguous)
    routes = records.make_play_routes(
        empty.identities.at[..., 0].set(23), empty.alive.at[..., 0].set(True),
        empty.stage_identity_masks.at[..., 0, :2].set(jnp.asarray((1 << 21, 1 << 22), jnp.uint32)),
        empty.stage_roles.at[..., 0, :2].set(jnp.asarray((1, 3), jnp.uint8)),
        empty.candidate_ids.at[..., 0, 0, 0].set(prerequisite_owner * 4)
        .at[0, :, 0, 1].set(jnp.asarray(candidates, jnp.int8)),
        empty.conditional.at[0, :, 0, 1].set(jnp.asarray(conditional)))
    # This consumer premise supplies one surviving B4 relationship. Retire
    # earlier same-focus roles in this fixture while preserving literal history
    # and independent other-focus clues.
    bank = game.state.clues
    previous = bank.focus_card_ids == 19
    bank = bank.replace(belief_retired=bank.belief_retired | previous,
        play_routes=bank.play_routes.replace(retired=bank.play_routes.retired | previous[..., None]),
        save_routes=bank.save_routes.replace(retired=bank.save_routes.retired | previous[..., None]))
    game.state = game.state.replace(clues=bank)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 5)), 19, 0, 4)
    retained_clue_test_support.refresh(game)


def before_blue_two_response(*, unrelated_identity=6, competing_supplier=False,
                             extra_draws=(), prerequisite_owner=1, supplier_owner=1,
                             cathy_identity=17, focus_action=27, emily_replacement=3):
    """Declare the old B4 relationship before a real original B2 response.

    Args:
        unrelated_identity: Original Y1 or Y2 beside Bob's known B2.
        competing_supplier: Whether another original visible B3 stays possible.
        extra_draws: Optional replacements reserved after this setup's draws.
        prerequisite_owner: Original owner of the literally known B2.
        supplier_owner: Original owner of the fresh, unmarked B3.
        cathy_identity: Cathy's untouched hidden W3 or its B3 counterfactual.
        focus_action: Actual Blue clue27 or Rank4 clue46 to Emily's same B4.
        emily_replacement: Optional non-Four draw keeps Rank4 focused on original19.

    Returns:
        Actual Bob boundary with an explicitly supplied original Blue record.
    """
    # Real plays and clues establish only the board and literal premises. The
    # old response relationship is a declared input, never a new clue verdict.
    game = _literal_blue_prerequisites(
        unrelated_identity=unrelated_identity, competing_supplier=competing_supplier,
        extra_draws=extra_draws, prerequisite_owner=prerequisite_owner,
        supplier_owner=supplier_owner, cathy_identity=cathy_identity,
        emily_replacement=emily_replacement)
    _play_known_original(game, 4, 16, 20)
    assert int(game.authority.fireworks[0, 4].sum()) == 1
    assert assertion_support.card_location(game.state, 19) == (4, 1)
    preview = game.evaluate((focus_action,))
    selected = game.advance(focus_action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    original = 21 if supplier_owner == 1 else 20
    assert assertion_support.card_location(game.state, original) == (supplier_owner, 3)
    _original_blue_record(game, prerequisite_owner, supplier_owner,
                          competing_supplier, cathy_identity)
    return game


def established_blue_three(*, competing_supplier=False, extra_draws=(),
                           cathy_identity=17, focus_action=27, emily_replacement=3):
    """Consume the declared original relationship through Bob's real B2 play.

    Args:
        competing_supplier: Keep Donald15 as the source's independent B3 rival.
        extra_draws: Optional physically reserved replacements for later events.
        cathy_identity: Cathy's untouched hidden W3 or its B3 counterfactual.
        focus_action: Actual Blue clue27 or Rank4 clue46 establishing B4.
        emily_replacement: Optional R3 draw avoids adding a second Rank4 touch.

    Returns:
        Actual Cathy turn with Blue2 and the unchanged original Bob21 at slot2.
    """
    # The real B2 response moves the held B3 by hand compaction. The next R1
    # draw has a different stable ID and cannot become that old prerequisite.
    game = before_blue_two_response(competing_supplier=competing_supplier,
                                    extra_draws=extra_draws,
                                    cathy_identity=cathy_identity, focus_action=focus_action,
                                    emily_replacement=emily_replacement)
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
