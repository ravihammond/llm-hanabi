"""Retain original conditional identities after their response role expires."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    clue_sources, hsm_types, knowledge, provenance, records, scope_records)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


def _public_red_and_green_before_original_relation(explanation):
    """Play actual Red1 and Green1 without fabricating a public stack.

    Args:
        explanation: Select the source's ordinary or competing physical deal.

    Returns:
        Genuine Bob boundary with original Alice candidates2/3 still held.
    """
    # The two predecessor plays change the source's card labels naturally.
    # In the competing control Alice's own third original holds the R3/Y3 focus;
    # Bob's visible Y3 is only the original physical-copy control.
    competing = explanation == "competing"
    game = scenario_support.Scenario(
        2, {0: (0, 10, 11, 1, 2 if competing else 12),
            1: (1, 7 if competing else 2, 6, 16, 21)}, draws=(17, 22))
    for action in (5, 15, 5):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 1, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert game.state.hand_card_ids[0, 0, :3].tolist() == [2, 3, 4]
    return game


def _declare_original_unaries(game, explanation):
    """Supply the archive's exact current unary premises in both registries.

    Args:
        game: Genuine physical boundary before its external Red2 response.
        explanation: Keep an ambiguous own R3/Y3 only in the competing case.
    """
    # These are explicitly supplied component inputs, not facts earned by the
    # three board-producing moves. Every ordinary other card has the source's
    # exact unary; only original candidates2/3 retain their R2/G2 uncertainty.
    physical = game.authority.player_hands.reshape((1, 2, 5, 25))[0]
    words = jnp.uint32(1) << jnp.argmax(physical, axis=-1).astype(jnp.uint32)
    words = words.at[0, :2].set(jnp.uint32(2050))
    if explanation == "competing":
        words = words.at[0, 2].set(jnp.uint32(132))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    allowed = ((words[..., None] & bits) != 0).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(card_knowledge=allowed[None])
    cards = game.state.hand_card_ids[0].reshape(-1)
    game.state = game.state.replace(literal_masks=
        game.state.literal_masks.at[0, cards].set(words.reshape(-1)))
    assert game.state.literal_positive[0, (2, 3)].tolist() == [False, False]


def _declare_original_relation(game, explanation):
    """Retain the supplied one-group Prompt or conditional hypothesis.

    Args:
        game: Genuine boundary whose current unary premises are separately given.
        explanation: Established Prompt, tentative hypothesis or direct sibling.

    Returns:
        The actual ordinal of this separately declared original component group.
    """
    # Both competing meanings focus Alice4. Its R3 lane requires an original
    # R2 supplier; its Y3 sibling does not. Neither lane is moved onto visibleBob.
    competing = explanation == "competing"
    old = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(2).at[..., 1].set(7 if competing else -1),
        old.alive.at[..., 0].set(True).at[..., 1].set(competing),
        old.stage_identity_masks.at[..., 0, 0].set(2),
        old.stage_roles.at[..., 0, 0].set(3 if explanation == "hypothesis" else 2),
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray((2, 3), jnp.int32)),
        old.conditional.at[..., 0, 0].set(explanation == "hypothesis"))
    bank = game.state.clues
    group = int(bank.count[0])
    focus, owner = (4, 0) if competing else (6, 1)
    stored = jax.tree.map(lambda table, value: table.at[:, :, group].set(value),
                          bank.play_routes, routes)
    bank = bank.replace(
        count=bank.count.at[0].set(group + 1),
        giver=bank.giver.at[0, group].set(1 - owner),
        target=bank.target.at[0, group].set(owner),
        kind=bank.kind.at[0, group].set(1), value=bank.value.at[0, group].set(2),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(focus),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(focus),
        accepted=bank.accepted.at[0, :, group].set(True), play_routes=stored)
    game.state = game.state.replace(clues=bank)
    return group


@jax.jit
def _project_original_relation(state, authority, group):
    """Read current compatible lanes and facts from one shared native context.

    Args:
        state: Original component records and consistent current literal ledger.
        authority: Matching genuine physical boundary and component unaries.
        group: Original component group's retained public ordinal.

    Returns:
        Compact ready facts and actual lane compatibility in Alice's own scope.
    """
    # Guard the actual current supported lanes, rather than a fresh raw-only
    # calculation that could hide the loss of one competing interpretation.
    topology = Topology.standard(2)
    context = knowledge.prepare_context(state, authority, topology)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    routes, saves, focus, _ = scope_records.group_at(state.clues, 0, 0, group)
    local = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
                                context.dependencies[0, 0, 0], scope)
    return knowledge.project_ready(context, state.clues, topology), local.possible


def _prepare_and_guard_original_relation(game, group, explanation):
    """Keep every required meaning genuinely possible at this component boundary.

    Args:
        game: Genuine boundary carrying the separately declared original records.
        group: Original relation's retained ordinal.
        explanation: Original three-way case controlling the allowed local lanes.
    """
    # A competing control must not pass because visible BobY3 refuted the R3
    # lane. Both same-group meanings stay possible through the local refinement.
    prepared, possible = _project_original_relation(game.state, game.authority, group)
    assert prepared.unresolved.tolist() == [False]
    assert bool(possible[0])
    if explanation == "competing":
        assert possible[:2].tolist() == [True, True]
        assert int(prepared.ready.support_masks[0, 0, 0, 2]) == 132
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


def _refine_first_original_to_green(game):
    """Apply only the source's explicitly supplied first-original G2 input.

    Args:
        game: Actual physical boundary with original Alice2 still in slot zero.
    """
    # This is one component unary, consistently represented in both registries.
    # A whole-hand Green clue would additionally exclude G2 from its sibling.
    assert int(game.state.hand_card_ids[0, 0, 0]) == 2
    green = jax.nn.one_hot(11, 25, dtype=game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, 0].set(green))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 2].set(jnp.uint32(2048)))


def _retired_original_supplier_relation(explanation):
    """Advance a different public R2, then refine only the first original input.

    Args:
        explanation: Every original established, hypothetical or competing case.

    Returns:
        Natural Alice boundary with the retired original relation still retained.
    """
    # The physical board and external response come from real moves. The old
    # relationship and independently supplied unary facts remain components.
    game = _public_red_and_green_before_original_relation(explanation)
    _declare_original_unaries(game, explanation)
    group = _declare_original_relation(game, explanation)
    _prepare_and_guard_original_relation(game, group, explanation)
    preview = game.evaluate((5,))
    selected = game.advance(5)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    routes = game.state.clues.play_routes
    assert routes.done[0, :, group, 0, 0].tolist() == [True, True]
    assert routes.stage_retired[0, :, group, 0, 0].tolist() == [True, True]
    assert routes.fulfilled_by[0, :, group, 0, 0].tolist() == [5, 5]
    _prepare_and_guard_original_relation(game, group, explanation)

    # Refine the original first candidate alone, retaining both negative cases.
    _refine_first_original_to_green(game)
    _prepare_and_guard_original_relation(game, group, explanation)
    return game


def _revealed_original_supplier_relation():
    """Play the actual original R2 after reaching Alice through a real discard.

    Returns:
        Genuine next Bob boundary, original relation ordinal and fresh draw ID.
    """
    # Reuse exactly103's public board, declared unaries and established relation.
    # Bob's unrelated B2 discard leaves both Alice candidates and his R3 focus
    # unchanged, refunding a token rather than overriding the actual actor.
    game = _public_red_and_green_before_original_relation("established")
    _declare_original_unaries(game, "established")
    group = _declare_original_relation(game, "established")
    _prepare_and_guard_original_relation(game, group, "established")
    filler = game.advance(4)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [2, 3, 4, 10, 11]
    assert not bool(game.state.clues.play_routes.done[0, :, group, 0, 0].any())
    drawn = int(game.authority.num_cards_dealt[0])
    preview = game.evaluate((6,))

    # Original3 physically supplies R2. Public success, original removal and
    # the unknown fresh replacement all come from the real selected operation.
    selected = game.advance(6)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.hand_card_ids[0, 0, 4]) == drawn
    _refine_first_original_to_green(game)
    _prepare_and_guard_original_relation(game, group, "established")
    return game, group, drawn


@jax.jit
def _conditional_original_window_certificate(retired, enabled, cursor):
    """Read one declared conditional window through the actual certificate rule.

    Args:
        retired: Whether a different public R2 has ended this response role.
        enabled: Original candidate membership frozen before that retirement.
        cursor: Original passed prefix, independent of later literal refinement.

    Returns:
        Actual supplier certificate and the domains after its native application.
    """
    # Only original3 currently permits R2, but that fact can arrive too late to
    # establish a retired two-original hypothesis. A previously narrowed window
    # retains the identity it already knew while the response was still active.
    old = records.empty_play_routes(())
    routes = records.make_play_routes(
        old.identities.at[0].set(2), old.alive.at[0].set(True),
        old.stage_identity_masks.at[0, 0].set(2),
        old.stage_roles.at[0, 0].set(3),
        old.candidate_ids.at[0, 0, :2].set(jnp.asarray((2, 3), jnp.int32)),
        old.conditional.at[0, 0].set(True))
    routes = routes.replace(
        candidate_enabled=routes.candidate_enabled.at[0, 0].set(enabled),
        cursor=routes.cursor.at[0, 0].set(cursor),
        done=routes.done.at[0, 0].set(retired),
        stage_retired=routes.stage_retired.at[0, 0].set(retired),
        fulfilled_by=routes.fulfilled_by.at[0, 0].set(jnp.where(retired, 5, -1)))
    cards = jnp.asarray((2, 3, 6), jnp.int32)
    words = jnp.asarray((2048, 2050, 4), jnp.uint32)
    evidence = provenance.card_bits(cards)
    hidden = jnp.asarray((True, True, False))
    revealed = jnp.full(50, -1, jnp.int32).at[5].set(jnp.where(retired, 1, -1))
    playable = jnp.uint32(2048 | 32 | 32768 | 1048576)
    playable |= jnp.where(retired, jnp.uint32(4), jnp.uint32(2))
    proofs = clue_sources.group_proofs(
        routes, records.empty_save_routes(()), jnp.int32(6), cards,
        revealed, words, words, words,
        evidence, hidden, hidden, evidence, playable)
    return proofs, clue_sources.apply(words, evidence, proofs)[0]


@pytest.mark.jax
@pytest.mark.parametrize(
    "retired,enabled,cursor,certificate,second_word",
    ((False, 3, 0, 2, 2), (True, 3, 0, 0, 2050),
     (True, 2, 0, 2, 2), (True, 3, 1, 2, 2)),
    ids=("active-unique", "retired-unresolved-multi", "retired-already-single",
         "retired-passed-prefix"))
def test_retired_conditional_certificate_requires_a_previously_resolved_window(
        retired, enabled, cursor, certificate, second_word):
    """Preserve old single-original identity without inventing a new retired one.

    Args:
        retired: Current supplied role-expiry flag.
        enabled: Original membership word existing before the role expired.
        cursor: Passed original prefix already recorded before expiry.
        certificate: Independently expected R2 identity certificate or no claim.
        second_word: Expected current original3 domain after native application.
    """
    # These are explicit component records, not a fabricated clue history.
    # Active uniqueness can learn identity. After expiry, only a window that
    # already singled out this original may retain that same deduction.
    proofs, domains = _conditional_original_window_certificate(retired, enabled, cursor)
    assert proofs.masks.tolist() == [0, certificate, 0]
    assert proofs.established.tolist() == [False, False, False]
    assert domains.tolist() == [2048, second_word, 4]


@pytest.mark.jax
@pytest.mark.parametrize("explanation", ("established", "hypothesis", "competing"))
def test_expired_original_prompt_keeps_only_its_established_identity_relation(
        explanation):
    """Use the retained original relation after one explicit local refinement.

    Args:
        explanation: Every original established, hypothetical or competing control.
    """
    # Source retained_route_identity103 supplies the original local relationship
    # and a later first-card-only literal restriction. A whole-hand Green clue
    # would also exclude G2 from the second card, defeating that control. These
    # two premises stay explicit components; the board and Red2 play are genuine.
    scenario = _retired_original_supplier_relation(explanation)
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 0
    assert scenario.authority.fireworks.sum(-1).tolist() == [[2, 0, 1, 0, 0]]
    assert scenario.state.hand_card_ids[0, 0, :2].tolist() == [2, 3]
    assert int(scenario.state.literal_masks[0, 2]) == 2048
    assert int(scenario.state.literal_masks[0, 3]) == 2050
    assert scenario.state.capacity_overflow.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]

    # Two ordinary G2 copies remain possible. Only the established retained
    # supplier disjunction proves second-original R2; a hypothesis or a direct
    # Y3 sibling keeps its G2 alternative. Current independent-donor rules still
    # make that G2 alternative expendable through the first known G2 card.
    expected = 2 if explanation == "established" else 2050
    assert int(scenario.state.ready.grounded_masks[0, 0, 0, 1]) == 2050
    assert int(scenario.state.ready.support_masks[0, 0, 0, 1]) == expected
    boundary = scenario.inspect_cards()
    notes = boundary.card_note_masks[0, 0]
    assert int(notes[1, hsm_types.CardNoteKind.GROUNDED]) == 2050
    assert bool(boundary.known_trash_by_card[0, 0, 1])
    assert int(notes[1, hsm_types.CardNoteKind.TRASH]) == 2
    if explanation != "established":
        assert int(notes[1, hsm_types.CardNoteKind.DUPLICATED]) == 2048
    assert notes[:2, hsm_types.CardNoteKind.PROMPT].tolist() == [0, 0]
    assert boundary.ready_masks[0, 0, :2, 1].tolist() == [0, 0]


@pytest.mark.jax
def test_revealed_original_supplier_preserves_its_original_relation_without_draw_roles():
    """Keep surviving Green2 and the Red3 focus after the actual original R2 plays."""
    # Source retained_route_identity147 supplies the same original relationship
    # as103. This time actual Alice original3 answers it; the authority owns the
    # reveal, compaction and fresh draw. Only the later first-card G2 unary is
    # still an explicit component, not a whole-hand Green clue.
    scenario, group, drawn = _revealed_original_supplier_relation()
    assert scenario.authority.fireworks.sum(-1).tolist() == [[2, 0, 1, 0, 0]]
    assert int(scenario.authority.cur_player_idx[0].argmax()) == 1
    assert scenario.state.hand_card_ids[0, 0].tolist() == [2, 4, 10, 11, drawn]
    assert int(scenario.state.revealed_identities[0, 3]) == 1
    assert 3 not in scenario.state.hand_card_ids[0, 0].tolist()
    assert drawn != 3
    routes = scenario.state.clues.play_routes
    assert routes.candidate_ids[0, 0, group, 0, 0, :2].tolist() == [2, 3]
    assert drawn not in routes.candidate_ids[0, 0, group].reshape(-1).tolist()
    assert routes.done[0, :, group, 0, 0].tolist() == [True, True]
    assert routes.fulfilled_by[0, :, group, 0, 0].tolist() == [3, 3]
    assert int(scenario.state.literal_masks[0, 2]) == 2048
    assert int(scenario.state.ready.support_masks[0, 0, 0, 0]) == 2048

    # Completing that original stage preserves the original R3 conclusion.
    # Its old Prompt cannot move onto any surviving supplier or the new draw.
    boundary = scenario.inspect_cards()
    assert int(scenario.state.hand_card_ids[0, 1, 1]) == 6
    assert int(boundary.card_note_masks[0, 1, 1, hsm_types.CardNoteKind.PLAY]) == 4
    assert boundary.card_note_masks[0, 0, :, hsm_types.CardNoteKind.PROMPT].tolist() == [0] * 5
    assert boundary.ready_masks[0, 0, :, 1].tolist() == [0] * 5
    assert not bool(scenario.state.literal_positive[0, drawn])
    assert int(scenario.state.literal_masks[0, drawn]) == hsm_types.FULL_IDENTITY_MASK
    assert scenario.state.ready.role_masks[0, :, 0, 4].tolist() == [[0] * 6] * 2
    assert scenario.state.ready.ready_masks[0, :, 0, 4].tolist() == [[0] * 3] * 2
    assert scenario.state.capacity_overflow.tolist() == [False]
    assert scenario.state.unresolved.tolist() == [False]
