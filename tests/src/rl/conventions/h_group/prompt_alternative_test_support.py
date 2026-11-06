"""Supply coherent original Prompt alternatives beside independent blockers."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import literal, receiver_projection, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import retained_clue_test_support
from tests.src.rl.conventions.h_group.scenario_support import Scenario


_literal_support = jax.jit(literal.prepare)


def _public_only_records(game):
    """Keep real clue geometry before supplying separate component meanings.

    Args:
        game: Genuine authority and tracker after the fixture's public events.

    Returns:
        Empty semantic records carrying the unchanged public clue metadata.
    """
    # The public history establishes literals, cards, and stacks. It does not
    # claim to have admitted the old interpretations this component supplies.
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    return records.empty(1, Topology.standard(3)).replace(
        **{name: getattr(game.state.clues, name) for name in fields})


def _declare_original_suppliers(game):
    """Declare old literal knowledge for the original Red and Green suppliers.

    Args:
        game: Real Cathy turn with Bob's original6, original7, and original8.
    """
    # Bob's red Two still has R2-through-R5 uncertainty. His green One and Two
    # are independently identified, so their delayed route is ordinary Play.
    for slot, word, color in ((0, 30, 0), (1, 1 << 10, 2), (2, 1 << 11, 2)):
        original = int(game.state.hand_card_ids[0, 1, slot])
        members = ((jnp.uint32(word) >> jnp.arange(25, dtype=jnp.uint32)) & 1)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, 1, slot].set(
                members.astype(game.authority.card_knowledge.dtype)),
            colors_revealed=game.authority.colors_revealed.at[0, 1, slot, color].set(1))
        game.state = game.state.replace(
            literal_masks=game.state.literal_masks.at[0, original].set(jnp.uint32(word)),
            literal_positive=game.state.literal_positive.at[0, original].set(True))


def _declare_three_interpretations(game, accepted):
    """Install one original group without supplying any resulting ready facts.

    Args:
        game: Real boundary following the only public Rank3 clue to Cathy.
        accepted: Keep factual interpretations, or one rejected receiver group.
    """
    # Preserve the genuine clue's public geometry, replacing only its separately
    # declared component meanings. Exactly one group owns the focus throughout.
    bank = _public_only_records(game)
    old = records.empty_play_routes((1, 3))

    # R3 needs the old R2 Prompt; Y3 is already playable. G3 must still wait
    # for two independently known Green Plays, so it blocks the Prompt exception.
    masks = old.stage_identity_masks.at[..., 0, 0].set(1 << 1)
    masks = masks.at[..., 2, :2].set(jnp.asarray((1 << 10, 1 << 11), jnp.uint32))
    roles = old.stage_roles.at[..., 0, 0].set(2).at[..., 2, :2].set(1)
    candidates = old.candidate_ids.at[..., 0, 0, 0].set(6)
    candidates = candidates.at[..., 2, :2, 0].set(jnp.asarray((7, 8), jnp.int8))
    routes = records.make_play_routes(
        old.identities.at[..., :3].set(jnp.asarray((2, 7, 12), jnp.int8)),
        old.alive.at[..., :3].set(True), masks, roles, candidates, old.conditional)
    play_routes = jax.tree.map(
        lambda table, value: table.at[:, :, 0].set(value), bank.play_routes, routes)
    game.state = game.state.replace(clues=bank.replace(
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(12),
        accepted=bank.accepted.at[0, :, 0].set(accepted),
        interpreted=bank.interpreted.at[0, :, 0].set(not accepted),
        play_routes=play_routes))


def three_interpretation_boundary(*, accepted=False):
    """Prepare the three original meanings on a real R1/Y2 public board.

    Args:
        accepted: Project factual meanings, or one rejected receiver belief.

    Returns:
        Cathy acting with every card fact derived by production preparation.
    """
    # Actual successful plays establish the stacks. Bob's unrelated White Five
    # discard keeps both Green suppliers and the original Red Prompt in place.
    game = Scenario(3, {
        0: (0, 8, 13, 18, 23),
        1: (5, 1, 10, 11, 19),
        2: (6, 20, 2, 15, 21),
    })
    for action in (5, 5, 5, 27, 3):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    assert game.authority.fireworks.sum(-1).tolist() == [[1, 2, 0, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert game.state.hand_card_ids[0, 1, :3].tolist() == [6, 7, 8]
    assert int(game.state.hand_card_ids[0, 2, 1]) == 12
    assert int(game.state.clues.count[0]) == 1
    _declare_original_suppliers(game)
    _declare_three_interpretations(game, accepted)
    retained_clue_test_support.refresh(game)
    return game


def remove_green_receiver_interpretation(game):
    """Condition the existing receiver packet on an explicit negative Green.

    Args:
        game: Original three-interpretation boundary with unchanged old records.
    """
    # This is a prospective-literal component input. The actual card is R3, so
    # excluding Green is truthful; the old retained interpretation is not edited.
    word = game.state.literal_masks[0, 12] & ~jnp.uint32(31 << 10)
    members = ((word >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, 2, 1].set(
            members.astype(game.authority.card_knowledge.dtype)))
    game.state = game.state.replace(literal_masks=
        game.state.literal_masks.at[0, 12].set(word))

    # The existing literal producer supplies Grounded. Only the existing cached
    # receiver condition operation filters meanings; convention inference is not rerun.
    physical = _literal_support(
        game.authority, game.state.hand_card_ids, game.state.literal_masks)
    assert bool(physical.feasible.all())
    facts = game.state.ready
    conditioned = receiver_projection.condition(facts.receiver, physical.grounded_masks)
    game.state = game.state.replace(ready=facts.replace(receiver=conditioned))


def _declare_prompt_and_save(game):
    """Keep distinct ready, Prompt, and Save identities in one original clue.

    Args:
        game: Cathy acting with her original10 Rank2 focus on the original Chop.
    """
    # Alice's other B2 was off Chop when the rank clue arrived. That excludes
    # a Blue Two Save without excluding its connection through Bob's old B1.
    bank = _public_only_records(game)
    group = int(bank.count[0]) - 1
    old = records.empty_play_routes((1, 3))
    plays = records.make_play_routes(
        old.identities.at[..., :2].set(jnp.asarray((6, 21), jnp.int8)),
        old.alive.at[..., :2].set(True),
        old.stage_identity_masks.at[..., 1, 0].set(1 << 20),
        old.stage_roles.at[..., 1, 0].set(2),
        old.candidate_ids.at[..., 1, 0, 0].set(5), old.conditional)

    # No visible Green Two competes with the receiver's chop. Its independent
    # Two Save stays beside playable Y2 and the different B2 Prompt reading.
    old_save = records.empty_save_routes((1, 3))
    saves = records.make_save_routes(
        old_save.identities.at[..., 0].set(11),
        old_save.kinds.at[..., 0].set(4), old_save.alive.at[..., 0].set(True))
    play_routes = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.play_routes, plays)
    save_routes = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.save_routes, saves)
    game.state = game.state.replace(clues=bank.replace(
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(10),
        accepted=bank.accepted.at[0, :, group].set(True),
        play_routes=play_routes, save_routes=save_routes))


def prompt_and_save_boundary():
    """Prepare one ready Yellow Two, waiting Blue Prompt, and Green Two Save.

    Returns:
        Cathy's real turn with the original ambiguous Rank2 focus in slot zero.
    """
    # A genuine Y1 play enables Y2. Real clues mark Bob's B1 and Cathy's Three
    # side cards before the final Rank2 touches only her untouched chop.
    game = Scenario(3, {
        0: (5, 8, 21, 13, 18),
        1: (20, 0, 9, 14, 19),
        2: (21, 2, 7, 12, 17),
    })
    for action in (5, 22, 19, 26, 3):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == [False]
        assert selected.unresolved.tolist() == [False]

    # The original blue literal is broad; all response facts below come from
    # preparation of the separately stated original interpretations.
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 1, 0, 0, 0]]
    assert int(game.authority.cur_player_idx[0].argmax()) == 2
    assert int(game.state.hand_card_ids[0, 0, 1]) == 2
    assert not bool(game.state.literal_positive[0, 1])
    assert int(game.state.hand_card_ids[0, 1, 0]) == 5
    assert int(game.state.literal_masks[0, 5]) == 31 << 20
    assert int(game.state.hand_card_ids[0, 2, 0]) == 10
    _declare_prompt_and_save(game)
    retained_clue_test_support.refresh(game)
    return game
