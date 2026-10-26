"""Check a new blind connection against the giver's existing protected card."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from rl.conventions.h_group.rule_hierarchy import RuleKind
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, record_support,
    waiting_connection_test_support,
)


def _giver_protected_four(word):
    """Keep the source's independently supplied prior protected Four explicit.

    Args:
        word: Original G4/W4 uncertainty or independently known W4.

    Returns:
        Genuine Green1 boundary, original Rank5 request and blind supplier ID.
    """
    # The original component changes Alice's protected card to physical W4.
    # Actual Green1 setup and the established G2/G3 inputs stay shared with the
    # already checked one-blind-gap family; no role or readiness result is set.
    game, action, original = waiting_connection_test_support.level_one_gap(
        4, giver_identity=18)
    assert assertion_support.card_location(game.state, 0) == (0, 0)
    allowed = ((jnp.uint32(word) >> jnp.arange(25, dtype=jnp.uint32)) & 1).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, 0].set(allowed),
        ranks_revealed=game.authority.ranks_revealed.at[0, 0, 0, 3].set(1))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 0].set(jnp.uint32(word)),
        literal_positive=game.state.literal_positive.at[0, 0].set(True))
    plan = record_support.touch_only_plan(game.state, (word, 0, 0, 0), (2, 0, 0, 0))
    game.state = records.insert(game.state, plan, jnp.asarray((True,)))
    waiting_connection_test_support.refresh_current_facts(game)
    assertion_support.assert_card_facts(game.state, 0, 0, support=word, good_touch=word)
    return game, action, original


@pytest.mark.jax
@pytest.mark.parametrize("word,follows", ((270336, False), (262144, True)),
                         ids=("protected-green-or-white", "protected-white"))
def test_later_finesse_respects_both_original_protected_giver_controls(word, follows):
    """Keep source connection_good_touch113's exact protected Four contrast.

    Args:
        word: Prior protected G4/W4 or certain W4 identity word.
        follows: Original independently expected complete clue classification.
    """
    # Existing G2/G3 suppliers cannot justify another useful G4 if Alice could
    # already be protecting G4. Knowing W4 independently removes that conflict.
    game, action, original = _giver_protected_four(word)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, action)
    assert preview.follows.tolist() == [follows]
    assert preview.violations.tolist() == [not follows]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [False]
    assert diagnostic.rule_follows[..., RuleKind.GOOD_TOUCH].tolist() == [follows]
    assert diagnostic.rule_violations[..., RuleKind.GOOD_TOUCH].tolist() == [not follows]

    # The actual selected move keeps the frozen verdict. Only the accepted
    # control learns the same original blind G4; a violating clue adds none.
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    owner, slot = assertion_support.card_location(game.state, original)
    assert int(game.state.ready.role_masks[0, owner, owner, slot, 2]) == (8192 if follows else 0)
