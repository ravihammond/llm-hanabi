"""Check shared fact readers using supplied host arrays, without running JAX."""

from types import SimpleNamespace

import numpy as np
import pytest


def _supplied_card_facts():
    """Supply distinct host facts so a reader cannot confuse observers or slots.

    Returns:
        A minimal declared array record, without any convention producer.
    """
    # These sentinels test array selection only. They do not claim that a
    # public clue history generated this component's card facts.
    shape = (1, 2, 2, 3)
    empty = np.zeros(shape, np.uint32)
    ready = SimpleNamespace(
        grounded_masks=np.full(shape, 33, np.uint32),
        support_masks=np.full(shape, 33, np.uint32),
        good_touch_masks=empty.copy(), duplicated_masks=empty.copy(),
        role_masks=np.zeros(shape + (6,), np.uint32),
        ready_masks=np.zeros(shape + (3,), np.uint32),
        condition_flags=np.zeros(shape, bool),
        required_masks=np.zeros(shape[:-1], np.uint32))
    ready.support_masks[0, 0, 0, 2] = 32
    ready.good_touch_masks[0, 0, 0, 2] = 32
    ready.duplicated_masks[0, 0, 0, 2] = 1
    ready.role_masks[0, 0, 0, 2, 0] = 32
    ready.ready_masks[0, 0, 0, 2, 0] = 32
    ready.role_masks[0, 1, 0, 2, 1] = 1
    ready.ready_masks[0, 1, 0, 2, 1] = 1
    ready.condition_flags[0, 1, 0, 2] = True
    ready.required_masks[0, 1, 0] = 1
    positive = np.zeros((1, 50), bool)
    positive[0, 10] = True
    return SimpleNamespace(
        hand_card_ids=np.asarray((((1, 2, 10), (4, 5, -1)),), np.int32),
        literal_masks=np.full((1, 50), 33, np.uint32),
        literal_positive=positive, ready=ready)


def test_card_lookup_follows_original_ids_across_slots_and_games():
    """Find the original card rather than interpreting its ID as a slot."""
    from tests.src.rl.conventions.h_group import assertion_support

    # Each game owns a separate original registry. The same ID has moved to a
    # different owner and position in each declared current input.
    state = SimpleNamespace(hand_card_ids=np.asarray(
        (((1, 2, 10), (4, 5, -1)), ((10, 2, 3), (4, 5, -1))), np.int32))
    assert assertion_support.card_location(state, 10) == (0, 2)
    assert assertion_support.card_location(state, 10, game=1) == (0, 0)


def test_named_card_assertions_keep_observers_and_fact_categories_separate():
    """Read supplied facts without deriving identity, role or play permission."""
    from tests.src.rl.conventions.h_group import assertion_support

    # The stable ID is10 while its current slot is2. Two observers have
    # deliberately different facts about that same original in this host input.
    state = _supplied_card_facts()
    assertion_support.assert_card_facts(
        state, 0, 10, literal=33, positive=True, grounded=33, support=32,
        good_touch=32, duplicated=1, play=32, ready_play=32)
    assertion_support.assert_card_facts(
        state, 1, 10, support=33, prompt=1, ready_prompt=1,
        condition=True, required=1)


def test_identity_names_decode_only_the_supplied_word_in_identity_order():
    """Explain a supplied mask without invoking any production deduction."""
    from tests.src.rl.conventions.h_group import assertion_support

    # Independent literals cover the empty word and the two ends of the
    # identity palette, with a middle Yellow rank to expose index confusion.
    assert assertion_support.identity_names(0) == ()
    assert assertion_support.identity_names(1 | 128 | (1 << 24)) == ("R1", "Y3", "B5")


@pytest.mark.parametrize("problem", ("absent", "padding", "repeated", "game"))
def test_invalid_original_locations_fail_instead_of_selecting_another_card(problem):
    """Reject missing originals and malformed registries with readable context.

    Args:
        problem: Missing original, empty-slot ID, repeated original or invalid game.
    """
    from tests.src.rl.conventions.h_group import assertion_support

    # An absent ID must never fall through argmax to slot zero. Repeated IDs
    # are invalid input rather than permission to choose a convenient witness.
    state = _supplied_card_facts()
    if problem == "repeated":
        state.hand_card_ids[0, 0, 0] = 10
    card = 49 if problem == "absent" else -1 if problem == "padding" else 10
    with pytest.raises(ValueError, match="[Gg]ame"):
        assertion_support.card_location(state, card, game=int(problem == "game"))


def test_fact_mismatch_names_the_observer_original_location_and_identities():
    """Point a failed assertion at the actual original card and named fact."""
    from tests.src.rl.conventions.h_group import assertion_support

    # This is an intentional reader failure, independent of convention truth.
    # Its explanation must distinguish the expected R1 from the supplied Y1.
    with pytest.raises(AssertionError) as failure:
        assertion_support.assert_card_facts(_supplied_card_facts(), 0, 10, support=1)
    message = str(failure.value)
    for detail in ("Game 0", "observer 0", "card 10", "owner 0", "slot 2",
                   "support", "R1", "Y1"):
        assert detail in message


@pytest.mark.parametrize("problem", ("observer", "field", "low-bit", "high-bit"))
def test_invalid_fact_requests_fail_explicitly(problem):
    """Do not silently accept a misspelled fact, observer or identity palette.

    Args:
        problem: Invalid observer, unsupported fact, negative word or high identity.
    """
    from tests.src.rl.conventions.h_group import assertion_support

    # An invalid request is a test error. It must not return empty facts that
    # could make a negative convention assertion pass by accident.
    with pytest.raises(ValueError):
        if problem in ("low-bit", "high-bit"):
            assertion_support.identity_names(-1 if problem == "low-bit" else 1 << 25)
        else:
            assertion_support.assert_card_facts(
                _supplied_card_facts(), 2 if problem == "observer" else 0, 10,
                **({"unknown_fact": 0} if problem == "field" else {"support": 33}))


def test_literal_only_assertion_does_not_read_unrequested_ready_fields():
    """Leave unrelated fact arrays unnecessary for a narrow literal assertion."""
    from tests.src.rl.conventions.h_group import assertion_support

    # Only observer geometry and the requested literal are supplied. Reading
    # any other field would fail, exposing an oversized assertion interface.
    state = SimpleNamespace(
        hand_card_ids=np.asarray((((10,),),), np.int32),
        literal_masks=np.full((1, 50), 33, np.uint32),
        ready=SimpleNamespace(support_masks=np.empty((1, 1, 1, 1), np.uint32)))
    assertion_support.assert_card_facts(state, 0, 10, literal=33)
