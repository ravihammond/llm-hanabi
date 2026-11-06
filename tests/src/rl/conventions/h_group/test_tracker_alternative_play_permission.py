"""Keep optional Prompt waits from vetoing otherwise ready focus meanings."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    hsm_types, knowledge, receiver_projection, records, scope_recovery,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.conventions.h_group import (
    prompt_alternative_test_support, retained_clue_test_support, scenario_support,
)
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_scenario_report,
    original_stage,
)


def play_or_save_boundary():
    """Reach an ambiguous Two through actual public plays and clues.

    Returns:
        Bob's turn with an immediate R2 reading beside four waiting Two Saves.
    """
    # Alice plays R1, Bob clues a Five, and Alice gives Bob a Two Save. His
    # original chop could also be R2, but that playable reading proves no colour.
    game = Scenario(
        2, {0: (0, 2, 6, 12, 18), 1: (1, 24, 23, 22, 20)}, draws=(4,))
    for action in (5, 19, 16):
        result = game.advance(action)
        assert result.capacity_overflow.tolist() == [False]
        assert result.unresolved.tolist() == [False]

    return game


@pytest.mark.jax
def test_ready_play_beside_saves_keeps_the_original_violation():
    """Keep ordinary Play/Save ambiguity outside the Prompt exception."""
    # The public history establishes the meanings. Inspection must retain all
    # five Twos; one playable reading cannot override the other saved colours.
    game = play_or_save_boundary()
    notes = game.inspect_cards().card_note_masks[0, 1, 0]
    twos = sum(1 << identity for identity in (1, 6, 11, 16, 21))
    assert int(notes[hsm_types.CardNoteKind.GROUNDED]) == twos
    assert int(notes[hsm_types.CardNoteKind.PLAY]) == 2
    assert int(notes[hsm_types.CardNoteKind.TWO_SAVE]) == twos ^ 2

    verdict = game.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]

    # The canonical action row and selected update must describe the same
    # rejected play, even when the actual card happens to succeed as R2.
    report = inspect_scenario_report(game, [5, 19, 16], catalogue_for(2)).snapshot
    action = next(row for row in report["actions"] if row["action_id"] == 5)
    assert action["violations"] and not action["follows"]
    assert not action["known_playable"] and not action["good_touch_playable"]
    selected = game.advance(5)
    assert selected.follows.tolist() == [False]
    assert selected.violations.tolist() == [True]
    assert int(game.state.revealed_identities[0, 5]) == 1
    assert int(game.authority.fireworks[0, 0].sum()) == 2


def prompt_boundary(receiver_first, *, ordinary_wait=False):
    """Reach a possible immediate Yellow Two beside an original Blue Prompt.

    Args:
        receiver_first: Put the receiver before the prompted player in turn order.
        ordinary_wait: Keep Bob's ordinary R1 dependency waiting in the first order.

    Returns:
        Genuine scenario and public history before the next relevant action.
    """
    # A real Y1 play creates the immediate alternative. Rank-one negatives on
    # the old B5 precede drawing B1, so the later blue clue leaves one supplier.
    if receiver_first:
        hands = {0: (4, 0, 8, 11, 21), 1: (24, 0, 6, 12, 18),
                 2: (5, 3, 7, 17, 23)}
        # Playing the independently known R1 makes every ordinary reading ready.
        # The separate negative case leaves that R1 waiting by discarding Y2.
        action = 2 if ordinary_wait else 6
        draws, history = (20, 1, 19), [20, 4, 5, 14, action, 21]
    else:
        hands = {0: (24, 0, 6, 12, 18), 1: (4, 0, 8, 11, 21),
                 2: (5, 3, 7, 17, 23)}
        draws, history = (1, 20), [15, 25, 5, 4, 19, 26]
    game = Scenario(3, hands, draws=draws)
    for action in history:
        result = game.advance(action)
        assert result.unresolved.tolist() == result.capacity_overflow.tolist() == [False]

    return game, history


@pytest.mark.jax
def test_waiting_ordinary_play_still_blocks_beside_a_prompt():
    """Keep the ordinary R1 dependency despite a separate optional Blue Prompt."""
    # This genuine history retains ready Y2, waiting ordinary R2, and waiting
    # Prompt B2. Excusing Blue must not turn the missing Red play into readiness.
    game, _ = prompt_boundary(True, ordinary_wait=True)
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]
    assert int(game.state.ready.support_masks[0, 0, 0, 4]) == (
        (1 << 1) | (1 << 6) | (1 << 21))


@pytest.mark.jax
@pytest.mark.parametrize("receiver_first", (True, False), ids=("before-prompt", "after-pass"))
def test_immediate_alternative_is_optional_before_or_after_the_prompt_turn(receiver_first):
    """Keep the immediate reading available without learning from a missed Prompt.

    Args:
        receiver_first: Whether the receiver acts before the supplier's first turn.
    """
    game, history = prompt_boundary(receiver_first)
    supplier = 1 if receiver_first else 0
    assert bool(game.state.ready.ready_masks[0, supplier, supplier, :, 1].any())
    if not receiver_first:
        # The supplier's independently known R1 postpones the same B1.
        postponed = game.advance(6)
        history.append(6)
        assert postponed.follows.tolist() == [True]
        assert postponed.violations.tolist() == [False]
    receiver = 0 if receiver_first else 1
    original = int(game.state.hand_card_ids[0, receiver, 4])
    report = inspect_scenario_report(game, history, catalogue_for(3)).snapshot
    hand = next(row for row in report["hands"] if row["seat"] == receiver)
    assert {"Y2", "B2"}.issubset(hand["cards"][4]["meanings"]["play"])
    requested = game.evaluate((9,))
    assert requested.follows.tolist() == [[True]]
    assert requested.violations.tolist() == [[False]]
    displayed = next(row for row in report["actions"] if row["action_id"] == 9)
    assert displayed["follows"] and not displayed["violations"]
    assert displayed["rules"]["play_response"]["follows"]

    # The actual B2 misplays. Its public departure ends this Prompt without
    # pretending the receiver knew Y2 or transferring the duty to the new draw.
    lives = int(game.authority.life_tokens.sum())
    selected = game.advance(9)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.unresolved.tolist() == selected.capacity_overflow.tolist() == [False]
    assert int(game.authority.life_tokens.sum()) == lives - 1
    assert int(game.state.revealed_identities[0, original]) == 21
    assert not bool(game.state.ready.role_masks[0, supplier, supplier, :, 1].any())


@pytest.mark.jax
def test_repeated_optional_responses_keep_the_original_prompt_and_ambiguity():
    """Keep the same Blue connection after two independently permitted delays."""
    game, _ = prompt_boundary(False)
    focus = int(game.state.hand_card_ids[0, 1, 4])
    before = original_stage(game.state, 0, focus, 21, 20)
    assert before["candidates"] == (16,)
    assert before["done"] is False

    # A known R1 and a later Five Save are two real opportunities to answer
    # B1. The receiver gives a different clue and keeps the ambiguous focus.
    for turn, action in enumerate((6, 26, 24, 24)):
        selected = game.advance(action)
        if turn % 3 == 0:
            assert selected.follows.tolist() == [True], action
            assert selected.violations.tolist() == [False], action
        assert selected.unresolved.tolist() == selected.capacity_overflow.tolist() == [False]
    after = original_stage(game.state, 0, focus, 21, 20)
    assert after["candidates"] == before["candidates"]
    assert after["done"] is False
    assert int(game.state.ready.support_masks[0, 1, 1, 4]) == (1 << 6) | (1 << 21)
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]


_prepare = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _lower_focus_records(bank, retired, *, waiting=False, accepted=True):
    """Declare a lower self response beside Bob's original Yellow Prompt.

    Args:
        bank: Empty records from a genuinely dealt two-player authority.
        retired: Whether the lower focus meaning has already been retired.
        waiting: Whether an earlier original still occupies the lower window.
        accepted: Whether the clue supplies factual evidence or receiver belief.

    Returns:
        Original clue records, without any supplied projected card facts.
    """
    # Alice's original card four may be Y1 or Y2. The lower reading responds
    # itself; the higher reading asks Bob's previously Yellow-clued card for Y1.
    old = bank.play_routes
    identities = old.identities.at[0, :, 0, :2].set(jnp.asarray((5, 6), jnp.int8))
    alive = old.alive.at[0, :, 0, :2].set(True)
    masks = old.stage_identity_masks.at[0, :, 0, :2, 0].set(jnp.uint32(1 << 5))
    roles = old.stage_roles.at[0, :, 0, :2, 0].set(jnp.asarray((3, 2), jnp.uint8))
    candidates = old.candidate_ids.at[0, :, 0, :2, 0, 0].set(
        jnp.asarray((4, 5), jnp.int8))
    if waiting:
        candidates = candidates.at[0, :, 0, 0, 0, :2].set(jnp.asarray((0, 4), jnp.int8))
    windows = old.conditional.at[0, :, 0, 0, 0].set(True)
    routes = records.make_play_routes(identities, alive, masks, roles, candidates, windows)
    routes = routes.replace(retired=routes.retired.at[0, :, 0, 0].set(retired))

    # These are explicit component premises, not a claim about clue admission.
    # Retirement changes the role lifetime while retaining identity evidence.
    return bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0), kind=bank.kind.at[0, 0].set(0),
        value=bank.value.at[0, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, :2].set(
            jnp.asarray((0, 4), jnp.int32)),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(4),
        accepted=bank.accepted.at[0, :, 0].set(accepted),
        interpreted=bank.interpreted.at[0, :, 0].set(not accepted), play_routes=routes)


def _declare_yellow_literal_premises(game):
    """Supply truthful Yellow clue inputs for Alice's focus and Bob's supplier.

    Args:
        game: Genuine deal with Alice's Yellow cards zero/four and Bob's card zero.
    """
    # The supplied old Yellow clues also exclude Yellow from every untouched
    # card. Their literal information does not supply any projected response.
    yellow = jnp.uint32(31 << 5)
    words = jnp.full((2, 5), jnp.uint32(hsm_types.FULL_IDENTITY_MASK) & ~yellow)
    words = words.at[0, 0].set(yellow).at[0, 4].set(yellow).at[1, 0].set(yellow)
    known = ((words[..., None] >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    positive = words == yellow
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0].set(
            known.astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, :, :, 1].set(
            positive.astype(game.authority.colors_revealed.dtype)))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :10].set(words.reshape(-1)),
        literal_positive=game.state.literal_positive.at[0, :10].set(positive.reshape(-1)))


def lower_focus_boundary(retired=False, *, waiting=False, accepted=True, identity=6):
    """Prepare the lower focus response and higher Prompt from original inputs.

    Args:
        retired: Whether the lower focus's role has ended.
        waiting: Whether an original responder still precedes the lower focus.
        accepted: Whether the supplied clue establishes facts or only beliefs.
        identity: Actual hidden Y1 or Y2, outside the actor's input knowledge.

    Returns:
        Real authority with component records projected by the production HSM.
    """
    # The input supplies original relationships only. Neither permission nor
    # inferred identity is installed as a test result.
    game = Scenario(2, {0: (5, 10, 15, 20, identity), 1: (5, 2, 3, 11, 17)})
    _declare_yellow_literal_premises(game)
    bank = _lower_focus_records(game.state.clues, retired, waiting=waiting, accepted=accepted)
    original = game.state.replace(clues=bank)
    prepared = _prepare(original, game.authority)
    assert prepared.unresolved.tolist() == [False]
    assert not bool(prepared.ready.simplified.any())
    game.state = original.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("retired", (False, True), ids=("live-lower", "retired-lower"))
def test_retired_lower_self_response_cannot_supply_prompt_alternative_permission(retired):
    """Keep lower identity evidence without reviving its retired play permission.

    Args:
        retired: Whether the old Y1 meaning has already lost its response role.
    """
    # The real deal supplies physical counts and a naturally acting Alice.
    # Only the original clue bank is declared; production prepares all facts.
    game = lower_focus_boundary(retired)
    assert int(game.state.ready.support_masks[0, 0, 0, 4]) == (1 << 5) | (1 << 6)

    # A live lower response follows despite the higher Prompt wait. Retirement
    # removes that permission without erasing the lower identity counterexample.
    verdict = game.evaluate((9,))
    assert verdict.unresolved.tolist() == [[False]]
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.follows.tolist() == [[not retired]]
    assert verdict.violations.tolist() == [[retired]]


@pytest.mark.jax
def test_playable_identity_still_waits_for_its_original_response_window():
    """Reject an early Y1 attempt when another original must respond first."""
    # Y1 fits the public stack, but neither retained interpretation permits this
    # focus to play yet. A Play-role-and-stack shortcut would wrongly allow it.
    game = lower_focus_boundary(waiting=True)
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_rejected_focus_permission_disappears_with_its_literal_alternative():
    """Keep the receiver's Prompt exception separate and remove it on correction."""
    # Original rejected readings can justify the action without becoming facts.
    game = lower_focus_boundary(accepted=False)
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[True]]
    assert verdict.violations.tolist() == [[False]]
    assert not bool(game.state.ready.prompt_plays.ready_masks.any())

    # Prospective clue conditioning consumes already-computed Grounded words.
    # A literal correction excluding Y1 must also remove its cached permission.
    facts = game.state.ready
    corrected = facts.grounded_masks.at[0, :, 0, 4].set(jnp.uint32(1 << 6))
    overlay = receiver_projection.condition(facts.receiver, corrected)
    game.state = game.state.replace(ready=facts.replace(receiver=overlay))
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_scope_simplification_removes_accepted_alternative_permission():
    """Withdraw the Prompt exception with its contradicted factual scope."""
    game = lower_focus_boundary()
    facts = game.state.ready
    assert int(facts.prompt_plays.ready_masks[0, 0, 0, 4]) == 1 << 5

    # The existing recovery interface replaces semantic claims with Grounded.
    # It must clear this permission along with the original named responses.
    simplified = jnp.zeros_like(facts.simplified).at[0, 0, 0].set(True)
    game.state = game.state.replace(ready=scope_recovery.ready(facts, simplified))
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_foreign_ready_reading_does_not_grant_the_actor_permission():
    """Judge Alice from her own waiting reading despite Bob's ready alternative."""
    game = lower_focus_boundary(retired=True)
    bank = game.state.clues
    # The original observer records deliberately disagree about retirement.
    # Preparation must keep each observer's consequences in their own scope.
    routes = bank.play_routes.replace(
        retired=bank.play_routes.retired.at[0, 1, 0, 0].set(False))
    game.state = game.state.replace(clues=bank.replace(play_routes=routes))
    retained_clue_test_support.refresh(game)
    assert int(game.state.ready.prompt_plays.ready_masks[0, 1, 0, 4]) == 1 << 5
    assert int(game.state.ready.prompt_plays.ready_masks[0, 0, 0, 4]) == 0
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == [[False]]


def rejected_save_boundary(retired):
    """Retain accepted Prompt facts beside one newer rejected Save interpretation.

    Args:
        retired: Whether the newer receiver interpretation has ended.

    Returns:
        Original records projected with separate factual and receiver meanings.
    """
    # The accepted original still says Y1 Play or Y2 Prompt. A newer rejected
    # Yellow clue instead says Y1 Play or Y2 Save, and supersedes receiver beliefs.
    game = lower_focus_boundary()
    bank = game.state.clues
    play = jax.tree.map(lambda value: value[:, :, 0], bank.play_routes)
    play = play.replace(alive=play.alive.at[..., 1].set(False))
    old = records.empty_save_routes((1, 2))
    saves = records.make_save_routes(
        old.identities.at[..., 0].set(6), old.kinds.at[..., 0].set(4),
        old.alive.at[..., 0].set(True))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, play, saves, 4, 1, 0)
    bank = game.state.clues
    game.state = game.state.replace(clues=bank.replace(
        kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, group, :2].set(
            jnp.asarray((0, 4), jnp.int32)),
        accepted=bank.accepted.at[0, :, group].set(False),
        interpreted=bank.interpreted.at[0, :, group].set(True),
        belief_retired=bank.belief_retired.at[0, :, 0].set(True)
            .at[0, :, group].set(retired)))
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("retired", (False, True), ids=("receiver-save", "accepted-restored"))
def test_receiver_save_precedes_accepted_prompt_facts_until_its_retirement(retired):
    """Use one receiver meaning without borrowing a different accepted reason.

    Args:
        retired: Whether receiver retirement has restored the accepted meaning.
    """
    # The live rejected Save blocks this exception. Retiring that receiver
    # belief exposes the accepted Prompt packet that was retained separately.
    game = rejected_save_boundary(retired)
    receiver = game.state.ready.receiver
    assert int(game.state.ready.prompt_plays.ready_masks[0, 0, 0, 4]) == 1 << 5
    assert int(receiver.focus_domains[0, 0, 0, 4]) == (0 if retired else (1 << 5) | (1 << 6))
    assert int(receiver.prompt_plays.blocked_masks[0, 0, 0, 4]) == (0 if retired else 1 << 6)
    verdict = game.evaluate((9,))
    assert verdict.follows.tolist() == [[retired]]
    assert verdict.violations.tolist() == [[not retired]]
    assert verdict.unresolved.tolist() == [[False]]


@pytest.mark.jax
def test_batched_permissions_follow_their_games_and_clear_on_reset():
    """Keep a ready reading separate from a waiting neighbor through batching."""
    games = (lower_focus_boundary(), lower_focus_boundary(waiting=True))
    state = jax.tree.map(lambda *values: jnp.concatenate(values),
                         *(game.state for game in games))
    authority = jax.tree.map(lambda *values: jnp.concatenate(values),
                             *(game.authority for game in games))
    actions = jnp.asarray([[9], [9]], jnp.int32)
    legal = jnp.ones((2, 1), jnp.bool_)
    evaluate = games[0].operations.evaluate
    verdict = evaluate(state, authority, actions, legal)
    assert verdict.follows.tolist() == [[True], [False]]
    assert verdict.violations.tolist() == [[False], [True]]

    # Swapping complete lanes must swap their permissions, not merge them.
    reversed_state, reversed_authority = jax.tree.map(
        lambda value: value[::-1], (state, authority))
    reversed_verdict = evaluate(reversed_state, reversed_authority, actions, legal)
    assert reversed_verdict.follows.tolist() == [[False], [True]]
    assert reversed_verdict.violations.tolist() == [[True], [False]]

    # The public selected operation receives an explicit fresh-game reset in
    # one lane. Its original permission must not follow the new dealt cards.
    after, _ = scenario_support.advance_authority(games[1].authority, 9, games[1].key)
    fresh = scenario_support.arranged_authority(2, {
        0: (0, 5, 10, 15, 20), 1: (1, 6, 11, 16, 21)})
    after = jax.tree.map(lambda reset, current: jnp.concatenate((reset[None], current)), fresh, after)
    result = games[0].operations.selected(
        state, authority, after, actions[:, 0], legal[:, 0], jnp.asarray((True, False)))
    assert result.follows.tolist() == [True, False]
    assert result.violations.tolist() == [False, True]
    assert result.unresolved.tolist() == [False, False]
    assert int(result.next_state.clues.count[0]) == 0
    for packet in (result.next_state.ready.prompt_plays, result.next_state.ready.receiver.prompt_plays):
        assert not any(bool(words[0].any()) for words in jax.tree.leaves(packet))


def independent_green_response(game, required):
    """Add an original Green response to distinguish priority from action trust.

    Args:
        game: Original Y1/Y2 component boundary with Bob's real G2 on original8.
        required: Whether only one original candidate remains for the G1 response.

    Returns:
        The independent group's original ordinal for checking response progress.
    """
    # This separate accepted group can explain an unrelated response. Two
    # original candidates leave it conditional; one makes its Finesse required.
    old = records.empty_play_routes((1, 2))
    candidates = old.candidate_ids.at[..., 0, 0, 0].set(1)
    if not required:
        candidates = candidates.at[..., 0, 0, 1].set(2)
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(11), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1 << 10),
        old.stage_roles.at[..., 0, 0].set(3), candidates,
        old.conditional.at[..., 0, 0].set(True))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 2)), 8, 0, 1)

    # Independently known B1 supplies a trusted-play control. It neither
    # completes Green nor changes the ambiguous Yellow focus's literal input.
    word = jnp.uint32(1 << 20)
    known = ((word >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, 0, 3].set(known))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 3].set(word),
        literal_positive=game.state.literal_positive.at[0, 3].set(True))
    retained_clue_test_support.refresh(game)
    return group


@pytest.mark.jax
def test_required_finesse_still_precedes_the_prompt_ambiguity_exception():
    """Require the independent Green response before the otherwise permitted focus."""
    # The ready Yellow reading remains present, but the separate required
    # Green response controls which card Alice may play on this turn.
    game = lower_focus_boundary()
    independent_green_response(game, required=True)
    verdict = game.evaluate((6, 9))
    assert verdict.follows.tolist() == [[True, False]]
    assert verdict.violations.tolist() == [[False, True]]
    assert verdict.unresolved.tolist() == [[False, False]]


@pytest.mark.jax
@pytest.mark.parametrize("identity,action", ((5, 9), (6, 9), (6, 8)),
                         ids=("successful-alternative", "failed-alternative", "ordinary-play"))
def test_following_play_advances_an_unanswered_independent_window(identity, action):
    """Use the normal frozen Follow verdict for independent response progress.

    Args:
        identity: Physical Yellow focus identity, unseen by the acting player.
        action: Prompt alternative or independently known B1 control.
    """
    game = lower_focus_boundary(identity=identity)
    group = independent_green_response(game, required=False)
    before = game.state.clues.play_routes
    assert int(before.cursor[0, 0, group, 0, 0]) == 0
    assert bool(before.alive[0, 0, group, 0])
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    lives = int(game.authority.life_tokens.sum())

    # The selected Follow is frozen before the public reveal. Both successful
    # and failed alternatives use the same normal rule for an unanswered window.
    selected = game.advance(action)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == selected.unresolved.tolist() == [False]
    original, revealed = (4, identity) if action == 9 else (3, 20)
    assert int(game.state.revealed_identities[0, original]) == revealed
    assert int(game.authority.life_tokens.sum()) == lives - int(action == 9 and identity == 6)
    if action == 9:
        assert bool(game.state.clues.play_routes.retired[0, :, 0, :2].all())
    after = game.state.clues.play_routes
    assert int(after.cursor[0, 0, group, 0, 0]) == 1
    assert bool(after.alive[0, 0, group, 0])


def _declare_original_red_supplier(game, supplier):
    """Supply Bob's stated old red knowledge in both original input ledgers.

    Args:
        game: Real Cathy turn with Bob's original red Two still in slot zero.
        supplier: Bob's physical seat in the chosen turn order.
    """
    # This component starts from the user's explicit old R2-through-R5 clue
    # premise. Production preparation must derive every later response fact.
    word = jnp.uint32(30)
    original = int(game.state.hand_card_ids[0, supplier, 0])
    members = ((word >> jnp.arange(25, dtype=jnp.uint32)) & 1) != 0
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, supplier, 0].set(
            members.astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, supplier, 0, 0].set(1))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, original].set(word),
        literal_positive=game.state.literal_positive.at[0, original].set(True))


def _declare_original_rank_three_records(game, immediate, receiver, supplier):
    """Supply the two stated original meanings beside the actual Rank3 literal.

    Args:
        game: Real boundary whose last public clue touched Cathy's original Three.
        immediate: Whether the immediately playable Y3 reading remains possible.
        receiver: Cathy's physical seat in the chosen turn order.
        supplier: Bob's physical seat with the original red Two.
    """
    # Empty semantic records prevent the setup clue's actual admission from
    # being mistaken for proof of these separately supplied component premises.
    public = game.state.clues
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = records.empty(1, Topology.standard(3)).replace(
        **{name: getattr(public, name) for name in fields})
    original = records.empty_play_routes((1, 3))
    group = int(bank.count[0]) - 1
    focus = int(game.state.hand_card_ids[0, receiver, 1])
    connector = int(game.state.hand_card_ids[0, supplier, 0])

    # Red Three waits for Bob's original red Two. Yellow Three has no missing
    # prerequisite. Both are original interpretations, never cached verdicts.
    routes = records.make_play_routes(
        original.identities.at[..., :2].set(jnp.asarray((2, 7), jnp.int8)),
        original.alive.at[..., 0].set(True).at[..., 1].set(immediate),
        original.stage_identity_masks.at[..., 0, 0].set(jnp.uint32(2)),
        original.stage_roles.at[..., 0, 0].set(2),
        original.candidate_ids.at[..., 0, 0, 0].set(connector),
        original.conditional)
    play_routes = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.play_routes, routes)
    game.state = game.state.replace(clues=bank.replace(
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(focus),
        accepted=bank.accepted.at[0, :, group].set(True),
        play_routes=play_routes))


def _rank_three_component_boundary(immediate, receiver_first):
    """Reach the real board and turn before preparing the supplied old records.

    Args:
        immediate: Retain Y3 beside the original waiting R3 interpretation.
        receiver_first: Put Cathy before Bob's first response opportunity.

    Returns:
        Cathy acting with all ready facts computed upstream from original records.
    """
    # Real successful plays build R1 and Y2, and the rank clue touches Cathy's
    # original Three. She acts immediately or after Bob's unrelated discard.
    receiver, supplier = (1, 2) if receiver_first else (2, 1)
    game = Scenario(3, {0: (0, 8, 13, 18, 23),
        supplier: (5, 1, 9, 14, 19), receiver: (6, 10, 2, 15, 20)})
    history = (5, 25, 5, 21, 5, 23, 22) if receiver_first else (5, 5, 5, 27, 3)
    for action in history:
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    assert game.authority.fireworks.sum(-1).tolist() == [[1, 2, 0, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == receiver
    assert int(game.state.hand_card_ids[0, supplier, 0]) == supplier * 5 + 1
    assert int(game.state.hand_card_ids[0, receiver, 1]) == receiver * 5 + 2
    _declare_original_red_supplier(game, supplier)
    _declare_original_rank_three_records(game, immediate, receiver, supplier)
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("immediate", (True, False), ids=("immediate-alternative", "prompt-only"))
@pytest.mark.parametrize("receiver_first", (False, True), ids=("after-prompt", "before-prompt"))
def test_supplied_red_three_yellow_three_allows_play_without_selecting_yellow(immediate, receiver_first):
    """Permit the user's mixed Three only while the immediate reading survives.

    Args:
        immediate: Whether Y3 remains a supported alternative to waiting R3.
        receiver_first: Whether Cathy acts before Bob's first response opportunity.
    """
    # The component fixes the original meanings; production derives support,
    # readiness and the actual action verdict from them in Cathy's own view.
    game = _rank_three_component_boundary(immediate, receiver_first)
    receiver, supplier = (1, 2) if receiver_first else (2, 1)
    focus = receiver * 5 + 2
    word = (1 << 2) | ((1 << 7) if immediate else 0)
    before = game.state
    assert int(before.ready.support_masks[0, receiver, receiver, 1]) == word
    assert int(before.ready.role_masks[0, receiver, receiver, 1, 0]) == word
    assert int(before.ready.ready_masks[0, receiver, receiver, 1, 0]) == 0
    assert int(before.ready.prompt_plays.ready_masks[0, receiver, receiver, 1]) == (
        (1 << 7) if immediate else 0)
    verdict = game.evaluate((6,))
    assert verdict.capacity_overflow.tolist() == [[False]]
    assert verdict.unresolved.tolist() == [[False]]
    assert verdict.follows.tolist() == [[immediate]]
    assert verdict.violations.tolist() == [[not immediate]]
    assert game.state is before

    # The actual R3 fails under either verdict. Its public reveal still ends
    # the departed focus's original Prompt duty.
    selected = game.advance(6)
    assert selected.follows.tolist() == [immediate]
    assert selected.violations.tolist() == [not immediate]
    assert int(game.state.revealed_identities[0, focus]) == 2
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 2, 0, 0, 0]]
    assert not bool(game.state.ready.ready_masks[0, :, supplier, 0, 1].any())


@pytest.mark.jax
def test_removing_an_ordinary_blocker_enables_the_prompt_exception():
    """Keep G3 blocking until literal correction leaves ready Y3 and Prompt R3."""
    # One original receiver group retains all three meanings. Factual support
    # supplies no separate permission that could hide a stale receiver blocker.
    game = prompt_alternative_test_support.three_interpretation_boundary()
    receiver = game.state.ready.receiver
    assert int(receiver.focus_domains[0, 2, 2, 1]) == sum(1 << i for i in (2, 7, 12))
    before = game.evaluate((6,))
    assert before.follows.tolist() == [[False]]
    assert before.violations.tolist() == [[True]]
    assert before.unresolved.tolist() == before.capacity_overflow.tolist() == [[False]]

    # The existing literal and receiver interfaces remove only Green; the same
    # old records now permit play without identifying Red versus Yellow.
    original = game.state.clues
    prompt_alternative_test_support.remove_green_receiver_interpretation(game)
    assert game.state.clues is original
    assert int(game.state.ready.receiver.focus_domains[0, 2, 2, 1]) == (1 << 2) | (1 << 7)
    after = game.evaluate((6,))
    assert after.follows.tolist() == [[True]]
    assert after.violations.tolist() == [[False]]
    assert after.unresolved.tolist() == after.capacity_overflow.tolist() == [[False]]


def _declare_accounted_yellow_literals(game):
    """Supply independent original Yellow identities beside the ambiguous focus.

    Args:
        game: Actual Alice hand with Y1, Y2, W1, B1, and the second Y2.
    """
    # The two original donors have separate identity knowledge. The focus keeps
    # its broad Yellow literal, so withdrawing its belief cannot identify it.
    yellow = jnp.uint32(31 << 5)
    words = jnp.full((2, 5), jnp.uint32(hsm_types.FULL_IDENTITY_MASK) & ~yellow)
    words = words.at[0, 0].set(1 << 5).at[0, 1].set(1 << 6)
    words = words.at[0, 4].set(yellow).at[1, 0].set(yellow)
    positive = (words & yellow) != 0
    known = ((words[..., None] >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0].set(
            known.astype(game.authority.card_knowledge.dtype)),
        colors_revealed=game.authority.colors_revealed.at[0, :, :, 1].set(
            positive.astype(game.authority.colors_revealed.dtype)))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :10].set(words.reshape(-1)),
        literal_positive=game.state.literal_positive.at[0, :10].set(positive.reshape(-1)))


def _append_independent_yellow_play(game, original, identity):
    """Declare one other card's accepted Play without changing the rejected focus.

    Args:
        game: Original-record component containing the rejected Yellow focus.
        original: Alice's original zero or one receiving independent meaning.
        identity: Its independently known Yellow One or Yellow Two identity.
    """
    # The accepted One is immediately playable. The accepted Two has an ordinary
    # dependency on that same original One, while retaining its useful identity.
    old = records.empty_play_routes((1, 2))
    masks, roles, candidates = old.stage_identity_masks, old.stage_roles, old.candidate_ids
    if identity == 6:
        masks = masks.at[..., 0, 0].set(1 << 5)
        roles = roles.at[..., 0, 0].set(1)
        candidates = candidates.at[..., 0, 0, 0].set(0)
    plays = records.make_play_routes(
        old.identities.at[..., 0].set(identity), old.alive.at[..., 0].set(True),
        masks, roles, candidates, old.conditional)
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, plays, records.empty_save_routes((1, 2)), original, 1, 0)

    # These separately supplied old Yellow meanings touch the actual Yellow
    # cards. No rank clue is invented that would identify the uncertain focus.
    bank = game.state.clues
    game.state = game.state.replace(clues=bank.replace(
        kind=bank.kind.at[0, group].set(0), value=bank.value.at[0, group].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, group, :3].set(
            jnp.asarray((0, 1, 4), jnp.int32))))


def accounted_receiver_boundary():
    """Prepare a rejected focus whose meanings are covered by independent copies.

    Returns:
        Alice's genuine deal with all facts produced from original input records.
    """
    # Both physical Twos fit the deck, and a third Yellow One remains possible.
    # The supplied records describe three different focuses, never conflicting
    # active interpretations of the same original card.
    game = Scenario(2, {0: (5, 6, 15, 20, 6), 1: (5, 2, 3, 11, 17)})
    _declare_accounted_yellow_literals(game)
    bank = _lower_focus_records(game.state.clues, False, accepted=False)
    bank = bank.replace(touched_card_ids=bank.touched_card_ids.at[0, 0, :3].set(
        jnp.asarray((0, 1, 4), jnp.int32)))
    game.state = game.state.replace(clues=bank)
    _append_independent_yellow_play(game, 0, 5)
    _append_independent_yellow_play(game, 1, 6)
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
def test_accounted_receiver_meanings_withdraw_their_prompt_permission():
    """Withdraw the receiver exception when independent cards cover both readings."""
    # The cached receiver packet remains intact until the ordinary decision
    # reader checks the independent Good Touch copies in this same hand.
    game = accounted_receiver_boundary()
    before = game.state
    receiver = before.ready.receiver
    assert int(receiver.focus_domains[0, 0, 0, 4]) == (1 << 5) | (1 << 6)
    assert int(receiver.prompt_plays.ready_masks[0, 0, 0, 4]) == 1 << 5
    assert int(receiver.prompt_plays.waiting_prompt_masks[0, 0, 0, 4]) == 1 << 6
    assert before.ready.good_touch_masks[0, 0, 0, :2].tolist() == [1 << 5, 1 << 6]

    # Alice can play her independently known One. Her rejected focus falls back
    # to factual Yellow uncertainty, so its stale packet grants no permission.
    verdict = game.evaluate((5, 9))
    assert verdict.follows.tolist() == [[True, False]]
    assert verdict.violations.tolist() == [[False, True]]
    assert verdict.unresolved.tolist() == verdict.capacity_overflow.tolist() == [[False, False]]
    assert game.state is before
    assert game.state.clues is before.clues


@pytest.mark.jax
@pytest.mark.parametrize("retired", (False, True), ids=("ready-alternative", "retired-alternative"))
def test_prompt_alternative_counts_as_an_early_game_play(retired):
    """Prefer the following focus play over an otherwise permitted Early Game Chop.

    Args:
        retired: Whether the only ready focus interpretation has ended.
    """
    # Zero public clue tokens leave the focus as the only possible alternative
    # to discarding. No derived availability or permission is supplied here.
    game = lower_focus_boundary(retired)
    game.authority = game.authority.replace(
        info_tokens=jnp.zeros_like(game.authority.info_tokens))
    assert bool(game.state.early_game[0, 0])
    verdict = game.evaluate((1, 9))
    assert verdict.follows.tolist() == [[retired, not retired]]
    assert verdict.violations.tolist() == [[not retired, retired]]
    assert verdict.unresolved.tolist() == [[False, False]]

    # Requested and displayed availability must use the same following play;
    # the selected discard then freezes that verdict before ending Early Game.
    report = inspect_scenario_report(game, [], catalogue_for(2)).snapshot
    discard = next(row for row in report["actions"] if row["action_id"] == 1)
    assert discard["chop"] and not discard["known_trash"]
    assert report["actions_available"] is (not retired)
    assert discard["follows"] is retired
    assert discard["violations"] is (not retired)
    selected = game.advance(1)
    assert selected.follows.tolist() == [retired]
    assert selected.violations.tolist() == [not retired]
    assert selected.unresolved.tolist() == [False]


@pytest.mark.jax
def test_save_still_blocks_beside_ready_play_and_waiting_prompt():
    """Keep the receiver's Green Two Save despite a ready Yellow alternative."""
    # One original rank clue retains three different meanings. Ignoring the
    # Blue Prompt wait must leave the independent Green Save as a counterexample.
    game = prompt_alternative_test_support.prompt_and_save_boundary()
    facts = game.state.ready.prompt_plays
    assert int(facts.ready_masks[0, 2, 2, 0]) == 1 << 6
    assert int(facts.waiting_prompt_masks[0, 2, 2, 0]) == 1 << 21
    assert int(facts.blocked_masks[0, 2, 2, 0]) == 1 << 11
    verdict = game.evaluate((5,))
    assert verdict.follows.tolist() == [[False]]
    assert verdict.violations.tolist() == [[True]]
    assert verdict.unresolved.tolist() == verdict.capacity_overflow.tolist() == [[False]]
