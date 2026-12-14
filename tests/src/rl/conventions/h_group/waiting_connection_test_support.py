"""Build current prior-Play premises beside genuine waiting-connection moves."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(5)))


def refresh_current_facts(game):
    """Derive current shared knowledge from original inputs without setting notes.

    Args:
        game: Actual five-player scenario with aligned authority and input records.

    Returns:
        The same holder carrying only production-derived roles and readiness.
    """
    # Prior records are declared inputs where the archived fixtures supplied
    # them. The current four-round producer must still establish every output.
    prepared = _prepare(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


def retain_established_plays(game, owner, identities):
    """Supply only the source's prior exact PlainPlay records on held originals.

    Args:
        game: Genuine scenario retaining its complete physical world and literals.
        owner: Physical supplier whose oldest slots have the explicit prior Plays.
        identities: Source-provided zero-based identities in those original slots.

    Returns:
        Scenario with aligned initial premises and production-derived knowledge.
    """
    # This is the source's injected prior-Play premise, never a claim that a
    # replay admitted it. All tested later connections are actual selected clues.
    state, bank = game.state, game.state.clues
    for slot, identity in enumerate(identities):
        card = int(state.hand_card_ids[0, owner, slot])
        assert int(game.authority.player_hands[0, owner, slot].argmax()) == identity
        word = 1 << identity
        color = identity // 5
        known = (jnp.arange(25) == identity).astype(game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, owner, slot].set(known),
            colors_revealed=game.authority.colors_revealed.at[0, owner, slot, color].set(1))
        state = state.replace(literal_masks=state.literal_masks.at[0, card].set(word),
                              literal_positive=state.literal_positive.at[0, card].set(True))
        group = int(bank.count[0])
        empty = records.empty_play_routes((1, 5))
        play = records.make_play_routes(
            empty.identities.at[..., 0].set(identity), empty.alive.at[..., 0].set(True),
            empty.stage_identity_masks, empty.stage_roles, empty.candidate_ids, empty.conditional)
        bank = bank.replace(count=bank.count.at[0].add(1),
            giver=bank.giver.at[0, group].set((owner + 1) % 5),
            target=bank.target.at[0, group].set(owner),
            value=bank.value.at[0, group].set(color),
            touched_card_ids=bank.touched_card_ids.at[0, group, slot].set(card),
            focus_card_ids=bank.focus_card_ids.at[0, :, group].set(card),
            accepted=bank.accepted.at[0, :, group].set(True),
            touch_masks=bank.touch_masks.at[0, :, group, slot].set(word),
            touch_strength=bank.touch_strength.at[0, :, group, slot].set(1),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, slot].set(
                provenance.card_bits(jnp.int32(card))),
            play_routes=jax.tree.map(lambda rows, new: rows.at[:, :, group].set(new),
                                     bank.play_routes, play))
    game.state = state.replace(clues=bank)
    return refresh_current_facts(game)


def _level_one_geometry(missing_rank, excluded):
    """Arrange the source's original rank gap and its four independent exclusions.

    Args:
        missing_rank: Only proposed new blind Green rank, from two through four.
        excluded: None, self, reverse, multiple, or new-Prompt mixed with Fin.

    Returns:
        Hands, recipient, established supplier, blind original and prior identities.
    """
    # Alice's unrelated original3 really supplies public G1 during setup. Every
    # later blind supplier and focus retains its source's initial original ID.
    hands = {0: [0, 5, 15, 10], 1: [1, 6, 16, 21],
             2: [2, 7, 17, 0], 3: [3, 8, 18, 5], 4: [3, 8, 23, 19]}
    target = 2 if excluded == "reverse" else 4
    supplier = 4 if excluded == "reverse" else 2
    responder = target if excluded == "self" else 3
    hands[target][2 if excluded == "self" else 3] = 14
    hands[responder][3] = missing_rank + 9
    established = [identity for identity in (11, 12, 13) if identity != missing_rank + 9]
    if excluded == "multiple":
        # Bob G2, Cathy G3 and Donald G4 would be clockwise before Emily.
        # Two fresh blind stages, rather than reverse seating, reject this case.
        supplier, responder = 1, 2
        established = [11]
        hands[2][3], hands[3][3] = missing_rank + 9, 13
    if excluded == "prompt":
        established = [11]
        hands[supplier][1] = 13
    hands[supplier][:len(established)] = established
    return hands, target, supplier, responder * 4 + 3, established


def level_one_gap(missing_rank=3, *, excluded=None, giver_identity=None):
    """Reach the native Level1 request with a genuinely played Green1 stack.

    Args:
        missing_rank: The only new blind rank for the positive matrix.
        excluded: Original self/reverse/multiple/Prompt exclusion, or None.
        giver_identity: Optional physical face on Alice's unrelated original0.

    Returns:
        Actual Alice scenario, original Rank5 action and stable blind-candidate ID.
    """
    # Real Green1 replaces the old pre-filled board. Rank1-to-Alice fillers
    # return her turn without marking any original blind supplier or G5 focus.
    hands, target, supplier, original, established = _level_one_geometry(missing_rank, excluded)
    if giver_identity is not None:
        hands[0][0] = giver_identity
    game = scenario_support.Scenario(5, {seat: tuple(hand) for seat, hand in hands.items()},
                                     draws=(20,))
    for action in (7, 43, 38, 33, 28):
        update = game.advance(action)
        assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, 3]) == 10
    assert game.authority.fireworks.sum(axis=-1).tolist() == [[0, 0, 1, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    game = retain_established_plays(game, supplier, established)
    if excluded == "prompt":
        # The source's extra G4 is merely clued Green, with no old useful role.
        card = int(game.state.hand_card_ids[0, supplier, 1])
        green = (jnp.arange(25) // 5 == 2).astype(game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, supplier, 1].set(green),
            colors_revealed=game.authority.colors_revealed.at[0, supplier, 1, 2].set(1))
        game.state = game.state.replace(
            literal_masks=game.state.literal_masks.at[0, card].set(31 << 10),
            literal_positive=game.state.literal_positive.at[0, card].set(True))
        refresh_current_facts(game)
    return game, 28 + (target - 1) * 5 + 4, original


def advance_following(game, action):
    """Apply one actual following move with original selected-request agreement.

    Args:
        game: Genuine physical scenario carrying its current retained records.
        action: Physically legal move whose positive verdict is independently needed.

    Returns:
        Actual selected update after retaining exactly its next state.
    """
    # Neither preparation nor a supplied old promise can stand in for the new
    # selected verdict. Judge the original request and compare every status.
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    update = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(update, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert update.capacity_overflow.tolist() == update.unresolved.tolist() == [False]
    return update


def waiting_green_two(*, draws=()):
    """Earn original Bob7's waiting G2 from the source's declared prior G1.

    Args:
        draws: Optional physically reserved replacements for later real removals.

    Returns:
        Actual Bob turn immediately after Alice's accepted Rank3-to-Cathy clue.
    """
    # The archive supplies this midgame phase, token bank and old G1 promise.
    # Those are explicit component inputs; every new supplier must be earned.
    game = scenario_support.Scenario(5, {
        0: (10, 0, 5, 15), 1: (1, 6, 16, 11),
        2: (3, 8, 18, 12), 3: (0, 5, 15, 13),
        4: (1, 6, 16, 14),
    }, draws=draws)
    game.authority = game.authority.replace(
        info_tokens=game.authority.info_tokens.at[0, 4:].set(0))
    game.state = game.state.replace(early_game=jnp.zeros_like(game.state.early_game))
    retain_established_plays(game, 0, (10,))
    assert int(game.state.hand_card_ids[0, 1, 3]) == 7
    assert int(game.authority.fireworks[0, 2].sum()) == 0
    advance_following(game, 35)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    return game


def old_green_one_without_two_more_blinds():
    """Earn Cathy's original G1 while Bob's exact literal Twos forbid new blinds.

    Returns:
        Genuine Bob turn after the accepted first Rank2-to-Donald clue.
    """
    # This fixture supplies Bob's literal Twos, not useful output roles. His four
    # marked cards cannot become new blind responders to either tested clue.
    game = scenario_support.Scenario(5, {
        0: (0, 5, 15, 20), 1: (1, 6, 16, 21),
        2: (2, 7, 12, 10), 3: (3, 8, 13, 11),
        4: (0, 5, 15, 14),
    })
    faces = jnp.asarray([1, 6, 16, 21], jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), faces)
    known = (jnp.arange(25)[None] == faces[:, None]).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1].set(known),
        ranks_revealed=game.authority.ranks_revealed.at[0, 1, :, 1].set(1))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 4:8].set(bits),
        literal_positive=game.state.literal_positive.at[0, 4:8].set(True),
        early_game=jnp.zeros_like(game.state.early_game))
    refresh_current_facts(game)
    advance_following(game, 39)
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    return game


def _assert_complete(update):
    """Keep each actual update's calculation status explicit.

    Args:
        update: Result returned by a genuine selected operation.
    """
    # A missing calculation cannot stand in for a proved absent convention fact.
    assert update.capacity_overflow.tolist() == [False]
    assert update.unresolved.tolist() == [False]


def _waiting_game(*, keep_bob_candidate=False, cathy_connector=True, extra_draws=()):
    """Reach a public Green1 stack while preserving original Green2/Green3 cards.

    Args:
        keep_bob_candidate: Leave an older unmarked Y3 Chop before Bob's G3.
        cathy_connector: Retain Cathy's second original G3, or an unrelated Y1.
        extra_draws: Reserve later replacement identities after the first two.

    Returns:
        Genuine scenario and the original Alice, Bob and Cathy supplier IDs.
    """
    # The default keeps the already verified sole-unprotected-G3 history. The
    # second source control leaves Y3 unmarked, so its actual Chop discard can
    # fund Cathy's next clue without consuming the original G3 opportunity.
    game = scenario_support.Scenario(5, {
        0: (6, 11, 16, 21),
        1: (7, 2, 17, 12) if keep_bob_candidate else (12, 7, 2, 17),
        2: (8, 3, 18, 12 if cathy_connector else 5),
        3: (9, 14, 19, 10),
        4: (1, 22, 23, 13),
    }, draws=(20, 0, *extra_draws))
    cards = game.state.hand_card_ids[0]
    originals = tuple(map(int, (
        cards[0, 1], cards[1, 3 if keep_bob_candidate else 0], cards[2, 3])))
    actions = (11, 9, 23, 7, 0, 8 if keep_bob_candidate else 9,
               25, 39, 23, 12 if keep_bob_candidate else 14)

    # Donald actually plays G1, Emily's real Chop discard ends Early Game, and
    # Bob's accepted green clue establishes Alice's still-unplayed original G2.
    for boundary, action in enumerate(actions):
        update = game.advance(action)
        _assert_complete(update)
        if boundary == 6:
            assert update.follows.tolist() == [True]
            assert update.violations.tolist() == [False]
    return game, originals


ONES = 1081345
TWOS = 2162690
_prepare_red = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def _original_literal_pair(*, draws=()):
    """Align the source's supplied One/Two literals with the genuine dealt cards.

    Args:
        draws: Optional physically reserved first replacements.

    Returns:
        Actual three-player scenario with original Bob5/6 public input premises.
    """
    # The archive supplies these initial literal restrictions explicitly. Keep
    # the same public indicators and stable IDs, rather than supplying outputs.
    game = scenario_support.Scenario(3, {
        0: (3, 8, 13, 18, 23), 1: (0, 1, 4, 9, 14),
        2: (2, 8, 13, 19, 24),
    }, draws=draws)
    masks = jnp.asarray([ONES, TWOS], jnp.uint32)
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    allowed = ((masks[:, None] & bits) != 0).astype(game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, :2].set(allowed),
        ranks_revealed=game.authority.ranks_revealed.at[0, 1, 0, 0].set(1)
            .at[0, 1, 1, 1].set(1))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 5:7].set(masks),
        literal_positive=game.state.literal_positive.at[0, 5:7].set(True))
    return game


def _original_paired_play_records(game):
    """Keep the three original same-color One-to-Two relationships as input.

    Args:
        game: Genuine original deal carrying the archive's aligned literal pair.

    Returns:
        Current clue records with three local Play meanings and weak touches.
    """
    # The source injects this retained relationship, not an admitted prior clue.
    # All alternatives use original5 before original6; none asks for a Prompt.
    bank = game.state.clues
    empty = records.empty_play_routes((1, 3))
    paired = records.make_play_routes(
        empty.identities.at[..., :3].set(jnp.asarray([1, 16, 21], jnp.int8)),
        empty.alive.at[..., :3].set(True),
        empty.stage_identity_masks.at[..., :3, 0].set(
            jnp.asarray([1, 32768, 1048576], jnp.uint32)),
        empty.stage_roles.at[..., :3, 0].set(1),
        empty.candidate_ids.at[..., :3, 0, 0].set(5), empty.conditional)
    return bank.replace(count=bank.count.at[0].set(1),
        giver=bank.giver.at[0, 0].set(2), target=bank.target.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, :2].set(jnp.asarray([5, 6])),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(6),
        accepted=bank.accepted.at[0, :, 0].set(True),
        play_routes=jax.tree.map(lambda rows, new: rows.at[:, :, 0].set(new),
                                 bank.play_routes, paired),
        touch_masks=bank.touch_masks.at[0, :, 0, :2].set(jnp.asarray([ONES, TWOS], jnp.uint32)),
        touch_strength=bank.touch_strength.at[0, :, 0, :2].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, 0, :2].set(
            provenance.card_bits(jnp.asarray([5, 6], jnp.int32))))


def two_stage_red_three(*, draws=()):
    """Prepare once, then actually clue Cathy through the original waiting pair.

    Args:
        draws: Optional physically reserved first replacements.

    Returns:
        Returned Bob-turn scenario after Alice's genuinely accepted Rank3 clue.
    """
    # The initial relation is declared exactly as in its fixture. The
    # current producer must derive Bob's original alternatives before any clue.
    game = _original_literal_pair(draws=draws)
    state = game.state.replace(clues=_original_paired_play_records(game))
    prepared = _prepare_red(state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert game.state.ready.role_masks[0, 1, 1, :2, 0].tolist() == [ONES, TWOS]
    assert game.state.clues.play_routes.stage_roles[0, 1, 0, :3, 0].tolist() == [1, 1, 1]
    assert game.state.clues.play_routes.candidate_ids[0, 1, 0, :3, 0, 0].tolist() == [5, 5, 5]

    # Alice's real Rank3 clue creates Cathy10's waiting R3. Carry the actual
    # selected state and its observer-specific deductions into both test cases.
    preview = game.evaluate((27,))
    selected = game.advance(27)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    assert game.state.ready.role_masks[0, 1, 1, :2, 0].tolist() == [1, 2]
    return game
