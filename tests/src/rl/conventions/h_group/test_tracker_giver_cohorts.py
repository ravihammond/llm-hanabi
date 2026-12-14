"""Keep independent and collective original suppliers distinct from permission."""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import (
    action_diagnostics, card_rules, knowledge, provenance, records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, clue_rule_test_support, established_supplier_test_support,
    matching_oracle, recipient_meaning_test_support, scenario_support,
)


@pytest.mark.jax
@pytest.mark.parametrize(
    ("collective", "originals", "words", "required", "delayed"),
    ((False, (4,), (2097154,), 0, 0),
     (True, (3, 4), (65538, 65538), 65538, 131076)),
    ids=("disputed-red-or-blue", "interchangeable-red-and-white"))
def test_giver_needs_an_original_identity_or_collective_source_guarantee(
        collective, originals, words, required, delayed):
    """Keep disputed colors out while allowing interchangeable useful sources.

    Args:
        collective: The two useful originals, or the one disputed Two.
        originals: Original stable source IDs preserved through actual board plays.
        words: Explicit old guard-union premises, with no selected assignment.
        required: Independent collective identity word, not a per-card singleton.
        delayed: Exactly the Red3/White3 meanings justified by that old guarantee.
    """
    # Both controls use one real board and an accepted source Rank2 clue. Only
    # the old explicitly supplied unary restrictions are component premises.
    game = established_supplier_test_support.rank_three_supplier_boundary(
        0, collective=collective)
    established_supplier_test_support.declare_original_source_words(
        game, originals, words)
    for original, word in zip(originals, words, strict=True):
        assertion_support.assert_card_facts(
            game.state, 0, original, support=word, good_touch=word)
    oracle = matching_oracle.required(words, (True,) * len(words))
    assert oracle.feasible and oracle.mask == required
    assert int(game.state.ready.required_masks[0, 0, 0]) == required

    # Native matching establishes the two colors collectively; neither card
    # becomes an identified donor. The actual clue consumes those shared facts.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    assert diagnostic.focus_card_ids.tolist() == [[7]]
    assert diagnostic.meaning_identities[0, :2].tolist() == [4224, delayed]
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[..., names.index("direct_route")].tolist() == [True]
    assert diagnostic.facts[..., names.index("prompt_route")].tolist() == [False]
    selected = game.advance(22)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.state.hand_card_ids[0, 0, :2].tolist() == [3, 4]


@pytest.mark.jax
def test_uncertain_giver_does_not_hide_the_recipients_own_supplier():
    """Count Bob's supported source after excluding Alice's disputed source."""
    # Actual Rank2 clues teach both originals before this component supplies
    # their equal R2/W2/B2 restrictions. Alice cannot guarantee any one color;
    # that does not make Bob's own conditional connector ambiguous by owner.
    game = established_supplier_test_support.rank_three_supplier_boundary(
        1, speculative=True)
    established_supplier_test_support.declare_original_source_words(
        game, (4, 8), (2162690, 2162690))
    for original, observer in ((4, 0), (8, 1)):
        assertion_support.assert_card_facts(
            game.state, observer, original, literal=2162690, positive=True)
        owner, slot = assertion_support.card_location(game.state, original)
        supported = int(game.state.ready.support_masks[0, observer, owner, slot])
        # Visible useful sources legitimately remove different colors in each
        # SELF frame. The retained premise is uncertainty, never exact equality.
        assert supported != 0 and supported & (supported - 1) != 0
    assert int(game.state.ready.required_masks[0, 0, 0]) & 2162690 == 0
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    assert diagnostic.focus_card_ids.tolist() == [[7]]
    assert diagnostic.meaning_identities[0, :2].tolist() == [4224, 4325380]
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.facts[..., names.index("direct_route")].tolist() == [True]
    assert diagnostic.facts[..., names.index("prompt_route")].tolist() == [False]
    selected = game.advance(22)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]


@pytest.fixture(scope="module", params=(0, 1, 2), ids=("giver", "recipient", "third"))
def established_source_clue(request):
    """Teach the original source owner before the same actual Rank3 clue.

    Args:
        request: Physical source owner; the observer remains unchanged.

    Returns:
        Actual returned clue boundary, source owner and its original stable ID.
    """
    # The original source fixture independently supplies the same rank-two
    # possibilities. Its public board and positive clue producer are real.
    supplier = request.param
    original = (4, 8, 12)[supplier]
    game = established_supplier_test_support.rank_three_supplier_boundary(supplier)
    established_supplier_test_support.declare_original_source_words(
        game, (original,), (2162690,))
    assertion_support.assert_card_facts(
        game.state, supplier, original, support=2162690, good_touch=2162690)
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    delayed = (0, 4325380, 4194304)[supplier]
    assert diagnostic.focus_card_ids.tolist() == [[7]]
    assert diagnostic.meaning_identities[0, :2].tolist() == [4224, delayed]
    selected = game.advance(22)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    return game, supplier, original


@pytest.mark.jax
@pytest.mark.parametrize("observer", (0, 1, 2))
def test_rank_three_source_keeps_each_observers_legitimate_delayed_colors(
        established_source_clue, observer):
    """Keep private ambiguity without granting a source a new response role.

    Args:
        established_source_clue: Genuine Rank3 boundary and original source owner.
        observer: Physical giver, recipient or third-player knowledge scope.
    """
    # Both independent ready colors survive everywhere. A foreign source is
    # visible except to its own observer; Bob's own source stays conditional.
    game, supplier, original = established_source_clue
    expected = 4224
    if supplier != 0:
        expected |= 4194304
        if supplier == 1 or observer == supplier:
            expected |= 131076
    categories, ready = recipient_meaning_test_support.recipient_categories(
        game.state, game.authority)
    assert int(categories[0, observer, 0, 0]) == expected
    assert int(ready[0, observer, 0, 0]) == 4224
    assertion_support.assert_card_facts(
        game.state, observer, original, prompt=0, finesse=0)
    assert assertion_support.card_location(game.state, 7) == (1, 0)


@pytest.mark.jax
@pytest.mark.parametrize("known", (False, True), ids=("possible-two", "known-two"))
def test_known_first_stage_does_not_certify_an_uncertain_second_giver_stage(known):
    """Keep Critical Save while only an independently known Two adds Red3 Play.

    Args:
        known: Red2 singleton instead of the same original unresolved R2/B2.
    """
    # Real Rank1 and Rank2 clues create the original waiting chain. Its first
    # Ones are known, but that knowledge never chooses the later Two's color.
    game = established_supplier_test_support.waiting_second_source_boundary(known)
    second = 2 if known else 2097154
    assertion_support.assert_card_facts(
        game.state, 0, 3, support=second, good_touch=second,
        play=second, ready_play=0, prompt=0, finesse=0)
    for original, word in ((12, 1), (13, 1048576)):
        assertion_support.assert_card_facts(
            game.state, 0, original, good_touch=word)
    assert int(game.state.ready.required_masks[0, 0, 0]) & second == (2 if known else 0)

    # The actual Red3 remains protected beside its already available connection.
    # The current native prospective calculation must prove each later stage,
    # rather than borrowing the established color of either earlier One.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 22)
    assert diagnostic.focus_card_ids.tolist() == [[6]]
    assert int(diagnostic.meaning_identities[0, 1]) == (4 if known else 0)
    assert int(diagnostic.meaning_identities[0, 4]) & 4
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [False]
    selected = game.advance(22)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()


_prepare_plays = jax.jit(partial(card_rules.prepare_plays, topology=Topology.standard(3)))


@pytest.mark.jax
@pytest.mark.parametrize(
    ("certain", "strong_role"), ((False, False), (False, True), (True, False)),
    ids=("ambiguous-duplicate", "strong-ambiguous-duplicate", "independent-blue-two"))
def test_playable_good_touch_does_not_certify_a_hidden_giver_connector(
        certain, strong_role):
    """Permit Alice's Blue2 play without treating ambiguous R2/B2 as certain.

    Args:
        certain: Independent Blue2 identity restriction on the same original.
        strong_role: Original useful-copy2 promise rather than weak positive1.
    """
    # Literal possibilities, useful permission and duplicate reasons are three
    # different outputs. Even a strong promise keeps live duplicate Red2 in
    # identity support; the independently safe Blue2 play cannot identify it.
    game = established_supplier_test_support.duplicate_giver_source_boundary(
        certain, strong_role)
    assertion_support.assert_card_facts(
        game.state, 0, 1, support=2097152 if certain else 2097154,
        good_touch=2097152, duplicated=0 if certain else 2)
    result = game.evaluate((5, 14))
    assert result.follows.tolist() == [[True, certain]]
    assert result.violations.tolist() == [[False, not certain]]
    assert result.capacity_overflow.tolist() == result.unresolved.tolist() == [[False, False]]

    # The actual play predicate supplies the first action's reason. The clue
    # instead requires a separately guaranteed original Blue2 supplier.
    actions = jnp.asarray(((5, 14),), jnp.int32)
    facts = _prepare_plays(
        game.state, game.authority, actions, jnp.ones((1, 2), jnp.bool_))
    assert (facts.good_playable & facts.active).tolist() == [[True, False]]
    _, diagnostic = clue_rule_test_support.inspect_clue(game, 14)
    assert int(diagnostic.meaning_identities[0, 1]) == (4194304 if certain else 0)


_prepare_two = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(2)))


def _three_original_rank_two_candidates():
    """Keep three genuine rank-clued originals with supplied positive premises.

    Returns:
        Actual Alice turn after Red1, beside the archive's component meanings.
    """
    # The real initial deal contains one R2, Y2 and G2. Red1 is played and Bob
    # gives Rank2 to those same originals before any component input is supplied.
    game = scenario_support.Scenario(
        2, {0: (0, 1, 6, 11, 8), 1: (2, 6, 11, 22, 21)}, draws=(13,))
    for action in (5, 16):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 0, 0, 0]]
    assert int(game.authority.discard_pile.sum()) == 0
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert game.state.hand_card_ids[0, 0, :3].tolist() == [1, 2, 3]
    assert game.state.clues.touched_card_ids[0, 0, :3].tolist() == [1, 2, 3]
    assert game.state.literal_positive[0, 1:4].tolist() == [True] * 3

    # The original source explicitly supplied rank-positive evidence without a
    # named Play. Keep its three input words in current touch-only records;
    # calculated collective guarantees and the incoming Prompt are never set.
    public = game.state.clues
    empty = records.empty(1, Topology.standard(2))
    names = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = empty.replace(**{name: getattr(public, name) for name in names})
    bank = bank.replace(
        accepted=bank.accepted.at[0, :, 0].set(True),
        touch_masks=bank.touch_masks.at[0, :, 0, :3].set(jnp.uint32(2114)),
        touch_strength=bank.touch_strength.at[0, :, 0, :3].set(jnp.uint8(2)),
        touch_dependencies=bank.touch_dependencies.at[0, :, 0, :3].set(
            provenance.card_bits(jnp.asarray((1, 2, 3), jnp.int32))))
    allowed = ((jnp.uint32(2114) >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, :3].set(
            allowed.astype(game.authority.card_knowledge.dtype)))
    game.state = game.state.replace(
        clues=bank, literal_masks=game.state.literal_masks.at[0, 1:4].set(jnp.uint32(2114)))
    prepared = _prepare_two(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@pytest.mark.jax
def test_prompt_can_use_several_original_hidden_rank_two_candidates():
    """Keep the collective Red2 guarantee without identifying its original card."""
    # Three useful originals range over three identities with one useful copy
    # each. Every color is represented, while every individual stays ambiguous.
    game = _three_original_rank_two_candidates()
    for original in (1, 2, 3):
        assertion_support.assert_card_facts(
            game.state, 0, original, support=2114, good_touch=2114, play=0)
    oracle = matching_oracle.required((2114,) * 3, (True,) * 3)
    assert oracle.feasible and oracle.mask == 2114
    assert int(game.state.ready.required_masks[0, 0, 0]) == 2114

    # Red reaches Bob's actual Red3 through that original candidate cohort.
    # Native construction must retain the Prompt rather than pick a donor.
    preview, diagnostic = clue_rule_test_support.inspect_clue(game, 10)
    names = action_diagnostics.ACTION_FACT_NAMES
    assert diagnostic.focus_card_ids.tolist() == [[5]]
    assert diagnostic.facts[..., names.index("prompt_route")].tolist() == [True]
    assert int(diagnostic.meaning_identities[0, 1]) & 4
    assert preview.follows.tolist() == [True]
    assert preview.violations.tolist() == [False]
    assert preview.capacity_overflow.tolist() == preview.unresolved.tolist() == [False]
    selected = game.advance(10)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name).tolist()
