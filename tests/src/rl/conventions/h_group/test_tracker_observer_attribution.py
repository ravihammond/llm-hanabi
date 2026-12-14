"""Attribute visible Finesses only to independent original observer evidence."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import provenance, records, scope_records

from tests.src.rl.conventions.h_group import observer_attribution_test_support as cases
from tests.src.rl.conventions.h_group import waiting_connection_test_support


@pytest.mark.jax
@pytest.mark.parametrize("prerequisite_present", (True, False))
@pytest.mark.parametrize("earlier_finesse", (False, True))
def test_waiting_annotation_requires_its_original_prerequisite(
        prerequisite_present, earlier_finesse):
    """Retain visible R2 only while the original R1 connection remains possible.

    Args:
        prerequisite_present: Whether the original R1 candidate is still enabled.
        earlier_finesse: Whether R1 has an ordinary Play or earlier Finesse role.
    """
    # The declared original R3 reading connects visible R1 and then visible R2.
    # Disabling R1 leaves the R2 face and its own window completely unchanged.
    case = cases.observation_case()
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(2), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, :2].set(jnp.asarray((1, 2), jnp.uint32)),
        routes.stage_roles.at[0, :2].set(
            jnp.asarray((3 if earlier_finesse else 1, 3), jnp.uint8)),
        routes.candidate_ids.at[0, :2, 0].set(jnp.asarray((6, 5), jnp.int8)),
        routes.conditional.at[0, 1].set(True))
    if not prerequisite_present:
        routes = routes.replace(
            candidate_enabled=routes.candidate_enabled.at[0, 0].set(0))
    case = cases.retain_group(case, routes, focus=2)
    result = cases.collect_observation(case, diagnostics=True)
    expected = [0] * 10
    if prerequisite_present:
        expected[5] = 2
        expected[6] = 1 if earlier_finesse else 0
    assert result.masks.tolist() == expected


@pytest.mark.jax
@pytest.mark.parametrize("change", (
    "departed", "replacement", "disabled", "passed", "done", "retired",
    "inactive", "unqualified", "rejected", "focus-departed"))
def test_inspection_requires_current_qualified_original_candidates(change):
    """Remove annotations when their original membership or permission ends.

    Args:
        change: The independent loss of original membership or qualification.
    """
    # First establish the visible R1 without assuming the annotation under test.
    case = cases.observation_case()
    assert int(cases.collect_observation(case, diagnostics=True).masks[6]) == 1
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    if change in ("departed", "replacement", "focus-departed"):
        position = 5 if change == "focus-departed" else 6
        replacement = 10 if change == "replacement" else -1
        cards = case.scope.cards.at[position].set(replacement)
        case = case._replace(scope=case.scope._replace(
            cards=cards, bits=provenance.card_bits(cards)))
    elif change == "rejected":
        case = case._replace(bank=case.bank.replace(
            accepted=case.bank.accepted.at[0, 0, 0].set(False)))
    else:
        fields = {"disabled": ("candidate_enabled", (0, 0), 1),
                  "passed": ("cursor", (0, 0), 2),
                  "done": ("done", (0, 0), True),
                  "retired": ("stage_retired", (0, 0), True),
                  "inactive": ("alive", (0,), False),
                  "unqualified": ("evidence_allowed", (0,), False)}
        field, index, value = fields[change]
        routes = routes.replace(**{field: getattr(routes, field).at[index].set(value)})
        case = cases.retain_group(case, routes)

    # An equally colored replacement has a different ID and inherits nothing.
    observed = cases.collect_observation(case, diagnostics=True)
    assert observed.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_visible_lower_focus_counts_against_finesse_uniqueness():
    """Keep a visible lower focus and its visible duplicate out of blind notes."""
    # Two visible R1s occupy the original window, including its lower focus.
    # Removing the focus before counting would incorrectly mark the other R1.
    case = cases.observation_case()
    words = case.support.at[5].set(1)
    case = case._replace(support=words, scope=case.scope._replace(
        raw=case.scope.raw.at[5].set(1), ground=words))
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(0), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(3),
        routes.candidate_ids.at[0, 0, :2].set(jnp.asarray((5, 6), jnp.int8)),
        routes.conditional.at[0, 0].set(True))
    observed = cases.collect_observation(
        cases.retain_group(case, routes, focus=6), diagnostics=True)
    assert observed.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_visible_red_one_needs_its_original_retained_connection():
    """Keep the same visible card unobserved after its original group disappears."""
    # Source test_finesse_observation_proof47 removes only original membership.
    # First guard the positive: a hidden earlier original may defer to visible6.
    case = cases.observation_case()
    original = cases.collect_observation(case)
    assert original.masks.tolist() == [0] * 6 + [1, 0, 0, 0]
    assert original.dependencies[6].tolist() == [(1 << 2) | (1 << 5), 0]
    assert original.readers[6].tolist() == [(1 << 5) | (1 << 6), 0]

    # The physical Red1 and all literal possibilities stay present. Removing
    # the accepted original explanation cannot invent a new blind instruction.
    bank = case.bank.replace(accepted=case.bank.accepted.at[0, 0, 0].set(False))
    absent = cases.collect_observation(case._replace(bank=bank))
    assert absent.masks.tolist() == [0] * 10
    assert absent.dependencies.tolist() == [[0, 0]] * 10


@pytest.mark.jax
@pytest.mark.parametrize("sibling_identity,expected", ((1, 0), (2, 1)),
                         ids=("compatible-direct-play", "incompatible-red-three"))
def test_visible_supplier_needs_every_compatible_original_play(sibling_identity, expected):
    """Require the visible supplier only after its no-Finesse sibling fails.

    Args:
        sibling_identity: Direct R2, or R3 incompatible with visible focus5 R2.
        expected: Independently specified visible Red1 observation word.
    """
    # Source finesse_observation_choices14 keeps both original meanings in one
    # group. A complete direct Play is a real counterexample to blind response.
    case = cases.observation_case()
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    routes = records.make_play_routes(
        routes.identities.at[1].set(sibling_identity),
        routes.alive.at[1].set(True), routes.stage_identity_masks,
        routes.stage_roles, routes.candidate_ids, routes.conditional)
    result = cases.collect_observation(cases.retain_group(case, routes))
    assert int(result.masks[6]) == expected
    assert int(jnp.sum(result.masks)) == expected


@pytest.mark.jax
def test_later_hidden_original_prevents_visible_supplier_attribution():
    """Keep visible Red1 unresolved while a later hidden original can answer."""
    # Source finesse_observation_proof16 reverses the same original window.
    # Later hidden2 cannot be presumed to pass merely because visible6 matches.
    case = cases.observation_case()
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    routes = routes.replace(candidate_ids=routes.candidate_ids.at[0, 0, :2].set(
        jnp.asarray((6, 2), jnp.int32)))
    result = cases.collect_observation(cases.retain_group(case, routes))
    assert result.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_recipient_lower_fallback_is_not_an_observed_blind_finesse():
    """Exclude the clue's own visible lower focus from blind attribution."""
    # Source finesse_observation_proof32 makes original6 the focus as well as
    # the matching fallback. That is the recipient's own lower Play meaning.
    case = cases.observation_case()
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    routes = records.make_play_routes(
        routes.identities.at[0].set(0), routes.alive,
        routes.stage_identity_masks, routes.stage_roles,
        routes.candidate_ids, routes.conditional)
    assert int(routes.identity_masks[0]) == 1
    result = cases.collect_observation(cases.retain_group(case, routes, focus=6))
    assert result.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_incompatible_visible_focus_cannot_certify_an_observed_supplier():
    """Withhold a visible Red1 certificate when its only focus cannot be Red3."""
    # Source finesse_observation_proof60 contradicts the sole original focus.
    # Removing its semantic explanation does not erase ordinary literal cards.
    case = cases.observation_case()
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    routes = records.make_play_routes(
        routes.identities.at[0].set(2), routes.alive,
        routes.stage_identity_masks, routes.stage_roles,
        routes.candidate_ids, routes.conditional)
    assert int(routes.identity_masks[0]) == 4
    result = cases.collect_observation(cases.retain_group(case, routes))
    assert result.masks.tolist() == [0] * 10
    assert case.support.tolist() == [7, 7, 7, 8, 16, 2, 1, 128, 256, 512]


@pytest.mark.jax
def test_observation_follows_original_supplier_through_shift_and_replacement():
    """Follow original6 to its new slot while excluding matching fresh original10."""
    # Source finesse_observation_proof90 moves both original identity and
    # knowledge together; the original candidate bank keeps stable ID6.
    case = cases.observation_case()
    moved = cases.reorder_originals(case, (0, 1, 2, 3, 4, 5, 7, 6, 8, 9))
    original, shifted = cases.collect_observation(case), cases.collect_observation(moved)
    assert int(original.masks[6]) == 1
    assert shifted.masks.tolist() == [0] * 7 + [1, 0, 0]
    assert int(moved.scope.cards[7]) == 6

    # A replacement with the same permitted visible face is a different card.
    # Neither its new original bit nor its physical slot joins the old window.
    cards = moved.scope.cards.at[7].set(10)
    replaced = moved._replace(scope=moved.scope._replace(
        cards=cards, bits=provenance.card_bits(cards)))
    result = cases.collect_observation(replaced)
    assert result.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_independent_hidden_duty_prevents_deferral_to_the_visible_original():
    """Require the earlier original's independent response before attributing Red1."""
    # Source finesse_observations15 compares the very same conditional window.
    # An independent original group now obliges hidden2 before focus7 Y3.
    case = cases.observation_case()
    ordinary = cases.collect_observation(case)
    assert int(ordinary.masks[6]) == 1
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(7), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(3),
        routes.candidate_ids.at[0, 0, 0].set(2),
        routes.conditional.at[0, 0].set(True))
    obligated = cases.collect_observation(cases.retain_group(
        case, routes, focus=7, group=1))
    assert obligated.masks.tolist() == [0] * 10


@pytest.mark.jax
def test_hidden_physical_exchange_preserves_the_observers_original_attribution():
    """Keep the same visible Red1 attribution after exchanging concealed R2/R3."""
    # Source finesse_observation_proof74 exchanges Alice's actual hidden cards,
    # while every public domain, physical count and visible supplier stays fixed.
    first, second = cases.component_game(), cases.component_game(hidden_swap=True)
    assert not np.array_equal(first.authority.player_hands[:, 0],
                              second.authority.player_hands[:, 0])
    np.testing.assert_array_equal(first.authority.player_hands[:, 1],
                                  second.authority.player_hands[:, 1])
    np.testing.assert_array_equal(first.state.literal_masks, second.state.literal_masks)
    for original, exchanged in zip(jax.tree.leaves(first.state.clues),
                                    jax.tree.leaves(second.state.clues), strict=True):
        np.testing.assert_array_equal(original, exchanged)
    original_bank = [np.asarray(value).copy() for value in jax.tree.leaves(first.state.clues)]
    assert first.state.ready.grounded_masks[0, 0, 0, :3].tolist() == [7] * 3
    assert second.state.ready.grounded_masks[0, 0, 0, :3].tolist() == [7] * 3
    for name in ("grounded_masks", "support_masks", "good_touch_masks",
                 "duplicated_masks", "role_masks", "ready_masks"):
        np.testing.assert_array_equal(getattr(first.state.ready, name)[:, 0],
                                      getattr(second.state.ready, name)[:, 0])
    before, after = first.inspect_cards(), second.inspect_cards()
    assert bool(before.complete.observations.all())
    assert bool(after.complete.observations.all())
    assert int(before.observed_finesse_masks[0, 1, 1]) == 1
    np.testing.assert_array_equal(before.observed_finesse_masks,
                                  after.observed_finesse_masks)
    for original, current in zip(original_bank, jax.tree.leaves(first.state.clues), strict=True):
        np.testing.assert_array_equal(original, current)


@pytest.mark.jax
def test_another_observers_no_finesse_cannot_veto_the_selected_observation():
    """Keep Alice's certified visible Red1 separate from Bob's direct Play view."""
    # Source finesse_observation_variants73 gives the other observer an empty
    # observation. Here Bob retains an actual native direct-Play explanation.
    case = cases.observation_case()
    direct = records.empty_play_routes(())
    direct = records.make_play_routes(
        direct.identities.at[0].set(1), direct.alive.at[0].set(True),
        direct.stage_identity_masks, direct.stage_roles,
        direct.candidate_ids, direct.conditional)
    case = cases.retain_group(case, direct, observer=1)
    game = cases.component_game(case)
    scopes = cases.observations_for_all(game.state, game.authority)
    assert int(scopes.masks[0, 0, 6]) == 1
    assert scopes.masks[0, 1].tolist() == [0] * 10
    report = game.inspect_cards()
    assert bool(report.complete.observations.all())
    assert int(report.observed_finesse_masks[0, 1, 1]) == 1
    assert int(jnp.sum(report.observed_finesse_masks)) == 1


def _agreement_control(control):
    """Arrange one current original-group version of the six archived controls.

    Args:
        control: Original active, agreement, completeness or absent-evidence label.

    Returns:
        Actual production-prepared game with the named independent input control.
    """
    # Original variants are gone. A compatible Two Save is the live no-Finesse
    # counterexample; rejected original groups represent inactive membership.
    case = cases.observation_case()
    routes, _, _, _ = scope_records.group_at(case.bank, 0, 0, 0)
    if control == "live-empty-sibling":
        saves = records.empty_save_routes(())
        saves = records.make_save_routes(
            saves.identities.at[0].set(1), saves.kinds.at[0].set(4),
            saves.alive.at[0].set(True))
        case = cases.retain_group(case, routes, saves=saves)
    elif control == "no-active-meaning":
        case = case._replace(bank=case.bank.replace(
            accepted=case.bank.accepted.at[0, 0, 0].set(False)))
    elif control == "no-observation-evidence":
        routes = records.make_play_routes(
            routes.identities, routes.alive, jnp.zeros_like(routes.stage_identity_masks),
            jnp.zeros_like(routes.stage_roles), jnp.full_like(routes.candidate_ids, -1),
            jnp.zeros_like(routes.conditional))
        case = cases.retain_group(case, routes)
    elif control == "inactive-incomplete":
        # An inactive second original cannot donate any evidence. Its old
        # overflow is represented by the current operation's explicit failure.
        case = cases.retain_group(case, routes, group=1)
        case = case._replace(bank=case.bank.replace(
            accepted=case.bank.accepted.at[0, 0, 1].set(False)))
    game = cases.component_game(case)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("control,expected,complete", (
    ("live-empty-sibling", 0, True), ("agreeing-only", 1, True),
    ("no-active-meaning", 0, True), ("active-incomplete", 0, False),
    ("inactive-incomplete", 0, False), ("no-observation-evidence", 0, True)),
    ids=("active-counterexample", "inactive-neutral", "no-active",
         "active-overflow", "inactive-overflow", "no-evidence"))
def test_only_complete_original_agreement_certifies_an_observer_finesse(
        control, expected, complete):
    """Keep all six original agreement and completeness distinctions.

    Args:
        control: Current input preserving the original parameter's distinction.
        expected: Hand-specified certified observed Red1 word.
        complete: Whether the canonical field may be treated as a proved answer.
    """
    # Source finesse_observation_variants51 has six original tuples, recorded
    # in the port receipt. Current diagnostic completeness replaces old bounds.
    game = _agreement_control(control)
    unresolved, overflow = control == "active-incomplete", control == "inactive-incomplete"
    game.state = game.state.replace(unresolved=jnp.asarray([unresolved]),
                                    capacity_overflow=jnp.asarray([overflow]))
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]
    report = game.inspect_cards()
    assert bool(report.complete.observations.all()) is complete
    raw = int(report.observed_finesse_masks[0, 1, 1])
    if complete:
        # Inspection can show a visible connection beside a Save reading; that
        # reading still vetoes the strict supplier proof used by inference.
        strict = cases.observations_for_all(game.state, game.authority)
        assert int(strict.masks[0, 0, 6]) == expected
        assert raw == int(control in ("live-empty-sibling", "agreeing-only"))
    else:
        # A raw display witness is permitted to survive an incomplete query;
        # the public semantic classifier must still withhold trusted permission.
        assert raw == 1
    answer = game.evaluate((7,))
    assert answer.follows.tolist() == [[False]]
    assert answer.violations.tolist() == [[complete]]
    assert answer.unresolved.tolist() == [[unresolved]]
    assert answer.capacity_overflow.tolist() == [[overflow]]
    for before, after in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.jax
def test_optional_observation_reporting_preserves_semantic_facts_and_verdicts():
    """Show the visible Red1 without changing cached knowledge or action answers."""
    # Source finesse_observations31 requests diagnostics only after the actual
    # semantic producer has prepared support, roles and ready permissions.
    game = cases.component_game()
    original = [np.asarray(leaf).copy() for leaf in jax.tree.leaves(game.state)]
    actions = tuple(range(5, 10))
    before = game.evaluate(actions)
    original_proofs = cases.observations_for_all(game.state, game.authority)
    report = game.inspect_cards()
    assert bool(report.complete.observations.all())
    assert int(report.observed_finesse_masks[0, 1, 1]) == 1
    after = game.evaluate(actions)
    current_proofs = cases.observations_for_all(game.state, game.authority)
    for first, second in zip(jax.tree.leaves(original_proofs),
                             jax.tree.leaves(current_proofs), strict=True):
        np.testing.assert_array_equal(first, second)
    for first, second in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True):
        np.testing.assert_array_equal(first, second)
    for first, second in zip(original, jax.tree.leaves(game.state), strict=True):
        np.testing.assert_array_equal(first, second)


@pytest.mark.jax
def test_future_green_annotation_does_not_establish_a_response():
    """Show Cathy's original G3 without making its waiting response ready."""
    # Source finesse_observation_proof119 admits an actual Green4 clue25.
    # Reuse the current real setup that earns Green1 and Alice's original G2.
    game, originals = waiting_connection_test_support._waiting_game(keep_bob_candidate=True)
    assert originals == (1, 7, 11)
    assert int(game.authority.fireworks[0, 2].sum()) == 1
    assert int(game.state.literal_masks[0, 1]) == 1 << 11
    waiting_connection_test_support.advance_following(game, 25)
    report = game.inspect_cards()
    assert bool(report.complete.observations.all())
    conditions = report.conditional_finesses
    assert bool(((conditions.card_ids == 11) & (conditions.blocker_card_ids == 7)
                 & (conditions.identity_masks == 1 << 12)).any())
    assert int(report.observed_finesse_masks[0, 2, 3]) == 1 << 12
    assert not bool((report.ready_masks[0, 1:3, :, 2] != 0).any())
    assert not bool((report.required_finesse_card_ids >= 0).any())
