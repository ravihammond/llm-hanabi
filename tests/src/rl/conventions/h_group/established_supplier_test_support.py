"""Share real lower-rank source histories and explicitly supplied unary inputs."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


_prepare_three = jax.jit(partial(knowledge.prepare_ready, topology=Topology.standard(3)))


def rank_three_supplier_boundary(supplier, *, collective=False, speculative=False):
    """Build the same public precursor stacks before teaching the chosen owner.

    Args:
        supplier: Alice, Bob or Cathy receives the genuine rank-two source clue.
        collective: Give Alice two actual R2/W2 originals instead of one source.
        speculative: Also teach Alice an uncertain Two beside Bob's own source.

    Returns:
        Actual Alice boundary with Bob's original7 Yellow3 still untouched.
    """
    # Seven actual plays establish R1/Y2/G2/W1/B1. The future originals are
    # already dealt, so teaching another owner changes neither the public board
    # nor the identity of Bob's later unmarked Yellow3 focus.
    alice_low = 16 if collective else 22 if supplier == 2 else 21
    if speculative:
        alice_low = 1
    if supplier == 1 and not speculative:
        alice_low = 8
    hands = {0: (0, 10, 20, 1 if collective else 3, alice_low),
             1: (5, 11, 7, 21 if supplier == 1 else 8, 9),
             2: (6, 15, 21 if supplier == 2 else 22, 3, 24)}
    game = scenario_support.Scenario(
        3, hands, draws=(13, 4, 13, 18, 8, 19, 23))
    final_clues = ((21, 23) if supplier == 2 else
                   (26, 26) if speculative else
                   (24, 26 if supplier == 1 else 21))
    source_turns = (10, 11) if speculative else (10,) if supplier == 2 else (11,)
    for turn, action in enumerate((24, 24, 29) + (5,) * 7 + final_clues):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
        if turn in source_turns:
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 2, 2, 1, 1]]
    assert int(game.authority.discard_pile.sum()) == 0
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert int(game.state.hand_card_ids[0, 1, 0]) == 7
    assert not bool(game.state.literal_positive[0, 7])
    return game


def declare_original_source_words(game, originals, words):
    """Refine only the archive's explicitly supplied original unary premises.

    Args:
        game: Genuine matching physical authority and returned current tracker.
        originals: Still-held original stable IDs whose component inputs differ.
        words: Independent source words matching those originals in order.
    """
    # Old variant guards supplied these restrictions, rather than generating
    # them through clues. Keep that component distinction explicit and align
    # both current literal registries without injecting a deduction or role.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    for original, word in zip(originals, words, strict=True):
        owner, slot = assertion_support.card_location(game.state, original)
        allowed = ((jnp.uint32(word) & bits) != 0).astype(
            game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, owner, slot].set(allowed))
        game.state = game.state.replace(
            literal_masks=game.state.literal_masks.at[0, original].set(jnp.uint32(word)))
        assert bool(game.state.literal_positive[0, original])
    prepared = _prepare_three(game.state, game.authority)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


def waiting_second_source_boundary(known):
    """Keep a waiting giver Two behind genuinely learned Red and Blue Ones.

    Args:
        known: Independently supplied Red2 singleton or unresolved R2/B2 unary.

    Returns:
        Actual Alice turn with Bob's original Red3 independently Critical.
    """
    # Four real plays build Yellow2 and Green2. Bob then teaches Cathy's held
    # Ones before her actual other Red3 discard makes his own Red3 critical.
    game = scenario_support.Scenario(
        3, {0: (5, 11, 3, 1, 23), 1: (6, 2, 8, 14, 19),
            2: (10, 2, 0, 20, 22)}, draws=(13, 18, 23, 13, 18))
    for turn, action in enumerate((5,) * 4 + (20, 0, 24, 26, 29)):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
        if turn in (4, 7):
            assert selected.follows.tolist() == [True]
            assert selected.violations.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 2, 2, 0, 0]]
    assert int(game.authority.discard_pile[0, 0, 0, 2]) == 1
    assert int(game.authority.discard_pile.sum()) == 1
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert assertion_support.card_location(game.state, 3) == (0, 1)
    assert assertion_support.card_location(game.state, 6) == (1, 0)
    assert assertion_support.card_location(game.state, 12) == (2, 0)
    assert assertion_support.card_location(game.state, 13) == (2, 1)

    # The old test explicitly supplied these unary restrictions. They are
    # separate from the genuine positive clue and waiting-chain producers;
    # no Play, source guarantee or readiness result is inserted by the fixture.
    declare_original_source_words(
        game, (3, 12, 13), (2 if known else 2097154, 1, 1048576))
    return game


def declare_original_touch_sources(game, originals, words, strengths):
    """Attach supplied component touches to their actual original public clues.

    Args:
        game: Actual returned history whose public clue geometry stays intact.
        originals: Positive original card selected from each original clue.
        words: Supplied original positive identity words, not calculated facts.
        strengths: Weak1 or useful-copy2 input for each original source.
    """
    # The historical fixture explicitly supplies positive evidence without a
    # named Play or Save. Preserve that distinction at the current record seam;
    # the physical history and public touched-original geometry remain genuine.
    public = game.state.clues
    empty = records.empty(1, Topology.standard(3))
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = empty.replace(**{name: getattr(public, name) for name in fields})
    for group, (original, word, strength) in enumerate(
            zip(originals, words, strengths, strict=True)):
        positions = public.touched_card_ids[0, group] == original
        assert int(positions.sum()) == 1
        slot = int(positions.argmax())
        bank = bank.replace(
            accepted=bank.accepted.at[0, :, group].set(True),
            touch_masks=bank.touch_masks.at[0, :, group, slot].set(jnp.uint32(word)),
            touch_strength=bank.touch_strength.at[0, :, group, slot].set(jnp.uint8(strength)),
            touch_dependencies=bank.touch_dependencies.at[0, :, group, slot].set(
                provenance.card_bits(jnp.int32(original))))
    game.state = game.state.replace(clues=bank)


def duplicate_giver_source_boundary(certain, strong_role):
    """Place one independent Red2 donor beside Alice's hidden R2/B2 original.

    Args:
        certain: Independent Blue2 singleton instead of unresolved R2/B2.
        strong_role: Useful-copy2 instead of weak1 on Alice's ambiguous original.

    Returns:
        Actual Blue1 boundary with the historical positive component inputs.
    """
    # Blue1 is publicly played before both originals receive real Rank2 clues.
    # Their component source family is supplied separately, exactly as in the
    # original fixture; no identity, duplicate or play output is manufactured.
    game = scenario_support.Scenario(
        3, {0: (20, 21, 0, 10, 15), 1: (22, 2, 7, 12, 17),
            2: (1, 4, 9, 14, 19)}, draws=(3,))
    for action in (5, 21, 21):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 0, 0, 1]]
    assert int(game.authority.discard_pile.sum()) == 0
    assert int(game.authority.cur_player_idx[0].argmax()) == 0
    assert assertion_support.card_location(game.state, 1) == (0, 0)
    assert assertion_support.card_location(game.state, 10) == (2, 0)
    pair = 2097152 if certain else 2097154
    declare_original_touch_sources(
        game, (10, 1), (2, pair), (1, 2 if strong_role else 1))
    declare_original_source_words(game, (10, 1), (2, pair))
    return game
