"""Keep a prospective Save separate from its incompatible connecting supplier."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, knowledge, records, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    clue_rule_test_support, scenario_support,
)


def _declare_paired_literal_inputs(game):
    """Supply the archive's exact unary and positive-clue component premises.

    Args:
        game: Genuine copy-consistent initial physical deal and current registry.
    """
    # These independently supplied inputs are not an admission history. Alice's
    # One and Bob's Two remain R/W; the old focus remains R3/W3 in both ledgers.
    physical = game.authority.player_hands.reshape((1, 3, 5, 25))
    words = jnp.uint32(1) << physical.argmax(-1).astype(jnp.uint32)
    words = words.at[0, 0, :2].set(jnp.asarray((131076, 32769), jnp.uint32))
    words = words.at[0, 1, 1].set(jnp.uint32(65538))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    allowed = ((words[..., None] & bits) != 0).astype(
        game.authority.card_knowledge.dtype)
    ranks = game.authority.ranks_revealed.at[0, 0, 0, 2].set(1)
    ranks = ranks.at[0, 0, 1, 0].set(1).at[0, 1, 1, 1].set(1)
    game.authority = game.authority.replace(card_knowledge=allowed, ranks_revealed=ranks)
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, :15].set(words.reshape(-1)),
        literal_positive=game.state.literal_positive.at[0, (0, 1, 6)].set(True))


def _declare_paired_original_group(game):
    """Retain the original two-stage Red and White meanings inside one clue.

    Args:
        game: Current component with independently declared original unaries.
    """
    # Choosing R3 asks Alice1 for R1 and Bob6 for R2. Choosing W3 instead asks
    # those same originals for W1 and W2. No alternative is borrowed elsewhere.
    routes = records.empty_play_routes((1, 3))
    masks = jnp.asarray(((1, 2), (32768, 65536)), jnp.uint32)
    routes = records.make_play_routes(
        routes.identities.at[..., :2].set(jnp.asarray((2, 17), jnp.int8)),
        routes.alive.at[..., :2].set(True),
        routes.stage_identity_masks.at[..., :2, :2].set(masks),
        routes.stage_roles.at[..., :2, :2].set(jnp.asarray((1, 2), jnp.uint8)),
        routes.candidate_ids.at[..., :2, :2, 0].set(jnp.asarray((1, 6), jnp.int32)),
        routes.conditional)
    bank = game.state.clues
    stored = jax.tree.map(lambda table, value: table.at[:, :, 0].set(value),
                          bank.play_routes, routes)
    game.state = game.state.replace(clues=bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(2),
        target=bank.target.at[0, 0].set(0), kind=bank.kind.at[0, 0].set(1),
        value=bank.value.at[0, 0].set(2),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(0),
        accepted=bank.accepted.at[0, :, 0].set(True), play_routes=stored))


@jax.jit
def _project_paired_suppliers(state, authority):
    """Read actual giver-safe supplier support and native local compatibility.

    Args:
        state: Current explicitly declared original group and literal inputs.
        authority: Matching real deal, preserving the actual Alice actor.

    Returns:
        Prepared current facts and Alice's own paired-group compatibility.
    """
    # Alice may see Bob's W2, but cannot pretend her own hidden One is Red.
    # The same masked scope and local lanes back the incoming clue calculation.
    topology = Topology.standard(3)
    context = knowledge.prepare_context(state, authority, topology)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 0))
    routes, saves, focus, _ = scope_records.group_at(state.clues, 0, 0, 0)
    views = scope_records.views(routes, saves, focus, context.support[0, 0, 0],
                                context.dependencies[0, 0, 0], scope)
    return knowledge.project_ready(context, state.clues, topology), views.possible


@pytest.mark.jax
def test_new_two_save_cannot_supply_its_incompatible_red_connection():
    """Admit the original R2 protection without manufacturing a Red Play."""
    # This fixture supplies this same-clue paired component explicitly. The deal
    # remains real and copy-consistent; no public admission is claimed for it.
    game = scenario_support.Scenario(
        3, {0: (17, 15, 4, 8, 13), 1: (1, 16, 9, 14, 19),
            2: (2, 7, 12, 22, 23)})
    _declare_paired_literal_inputs(game)
    _declare_paired_original_group(game)
    prepared, possible = _project_paired_suppliers(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    assert possible[:2].tolist() == [False, True]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    assert int(game.state.ready.support_masks[0, 0, 0, 1]) == 32768
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert game.state.literal_positive[0, (5, 6)].tolist() == [False, True]

    # The separately valid Save cannot lend the impossible Red branch its One.
    # Inspect and commit through the same genuine incoming rank-two action.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 21)
    saved = action_diagnostics.ACTION_FACT_NAMES.index("two_save_meaning")
    played = action_diagnostics.ACTION_FACT_NAMES.index("play_meaning")
    assert diagnostic.facts[..., saved].tolist() == [True]
    assert diagnostic.facts[..., played].tolist() == [False]
    assert int(diagnostic.meaning_identities[0, 3]) & 2
    selected = game.advance(21)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.ready.role_masks[0, 1, 1, 0, 0]) == 0
    assert int(game.state.ready.role_masks[0, 1, 1, 0, 4]) & 2
