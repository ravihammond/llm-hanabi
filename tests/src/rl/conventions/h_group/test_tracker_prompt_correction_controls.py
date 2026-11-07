"""Preserve original Prompt identities when public plays have another reason."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import records
from tests.src.rl.conventions.h_group import retained_clue_test_support
from tests.src.rl.conventions.h_group.scenario_support import Scenario
from tests.src.rl.hsm_profiler.profiler_generation_test_support import (
    catalogue_for,
    inspect_boundary,
)


def _private_ordinary_boundary():
    """Declare an old response beside an independently playable hidden card.

    Returns:
        A genuine Alice boundary carrying explicitly supplied original premises.
    """
    # Bob physically holds both Y2 copies. Alice sees those copies, while Bob
    # must still allow Y2 when modeling Alice's otherwise untouched original3.
    game = Scenario(5, {
        0: (3, 8, 13, 0), 1: (7, 6, 6, 10), 2: (4, 9, 14, 1),
        3: (12, 17, 22, 23), 4: (2, 11, 16, 21),
    })
    word = jnp.uint32((1 << 0) | (1 << 6))
    allowed = ((word >> jnp.arange(25, dtype=jnp.uint32)) & 1).astype(
        game.authority.card_knowledge.dtype)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 0, 3].set(allowed))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 3].set(word))

    # These are historical component premises, not claimed clue admission.
    # Alice's old R2 reading names her R1; Bob instead inferred his own R1.
    old = records.empty_play_routes((1, 5))
    roles = old.stage_roles.at[..., 0, 0].set(3).at[0, 1, 0, 0].set(2)
    candidates = old.candidate_ids.at[..., 0, 0, 0].set(3)
    candidates = candidates.at[0, 1, 0, 0, 0].set(7)
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1), roles, candidates,
        old.conditional)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 5)), 11, 4, 2)
    retained_clue_test_support.refresh(game)
    return game


def _snapshot(game, observer):
    """Inspect a requested observer without altering any original card facts.

    Args:
        game: Genuine authority and production-derived tracker state.
        observer: Physical observer seat requested for the snapshot.

    Returns:
        Canonical JSON-compatible facts for the requested perspective.
    """
    # Inspection selects a perspective through the actor coordinate. Only the
    # temporary inspector input changes; the running authority stays untouched.
    authority = game.authority.replace(cur_player_idx=jax.nn.one_hot(
        jnp.asarray([observer]), 5, dtype=game.authority.cur_player_idx.dtype))
    return inspect_boundary(
        game.state, authority, catalogue_for(5), int(game.authority.turn[0]))


def _card(snapshot, seat, original):
    """Read one original card's canonical facts through hand compaction.

    Args:
        snapshot: Canonical inspection result for the current boundary.
        seat: Physical seat holding the original card.
        original: Stable card ID from the declared initial deal.

    Returns:
        The card's complete canonical snapshot record.
    """
    # Select the original record without reconstructing its semantic output.
    hand = next(hand for hand in snapshot["hands"] if hand["seat"] == seat)
    return next(card for card in hand["cards"] if card["card_id"] == original)


@pytest.mark.jax
def test_actor_private_ordinary_play_preserves_bobs_original_prompt_identity():
    """Keep Bob's old R1 when Alice can play independently of her Finesse."""
    game = _private_ordinary_boundary()
    alice = _snapshot(game, 0)
    bob = _snapshot(game, 1)

    # Actual physical counts give Alice a safe play that Bob cannot see in his
    # model of her hand. No positive touch justifies a separate Good Touch play.
    assert _card(alice, 0, 3)["grounded"] == ["R1"]
    assert _card(bob, 0, 3)["grounded"] == ["R1", "Y2"]
    assert _card(bob, 1, 7)["meanings"]["prompt"] == ["R1"]
    assert _card(bob, 1, 7)["physical_identity"] == "G1"

    # The real successful action follows for an independent reason. It cannot
    # establish that Alice answered this clue and invalidate Bob's old reading.
    selected = game.advance(7)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    after = _snapshot(game, 1)
    assert after["board"]["fireworks"]["R"] == 1
    original = _card(after, 1, 7)
    assert original["known_trash"] is True
    assert original["note_identities"] == ["R1"]
    assert original["meanings"]["prompt"] == []


def _response_routes(role=3, candidate=3, *, bob_prompt=False):
    """Declare one original R2 connection without supplying its resulting facts.

    Args:
        role: Original supplier role, ordinary Play or Finesse.
        candidate: Stable original supplier ID in the arranged deal.
        bob_prompt: Give Bob his differing original7 Prompt interpretation.

    Returns:
        Original Play records for one group and all five observers.
    """
    # The actor's interpretation and Bob's interpretation share the same clue.
    # Only the original supplier premise differs; production derives all notes.
    old = records.empty_play_routes((1, 5))
    roles = old.stage_roles.at[..., 0, 0].set(role)
    candidates = old.candidate_ids.at[..., 0, 0, 0].set(candidate)
    if bob_prompt:
        roles = roles.at[0, 1, 0, 0].set(2)
        candidates = candidates.at[0, 1, 0, 0, 0].set(7)
    return records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1), roles, candidates,
        old.conditional)


def _control_deal(case):
    """Arrange original cards and genuine departures for one response control.

    Args:
        case: Which independent explanation or original mismatch is tested.

    Returns:
        Actual Alice boundary before the selected R1 response.
    """
    # Most cases share exactly the same physical deal. The differing-focus
    # case puts both real R2 copies in Cathy, keeping the recipient unchanged.
    cathy = (4, 9, 1, 1) if case == "different-focus" else (4, 9, 14, 1)
    original = 1 if case == "replacement" else 0
    game = Scenario(5, {
        0: (3, 8, 13, original), 1: (7, 6, 6, 10), 2: cathy,
        3: (12, 17, 22, 23), 4: (2, 11, 16, 21),
    }, draws=(0,) if case == "replacement" else ())
    if case == "replacement":
        # Original3 really departs as R2. Its newly drawn R1 is original20,
        # and four legal clues return the turn without touching that new card.
        for action in (7, 32, 30, 30, 31):
            selected = game.advance(action)
            assert selected.capacity_overflow.tolist() == [False]
            assert selected.unresolved.tolist() == [False]
    return game


def _append_competing_group(game, case):
    """Keep a second original explanation separate from the disputed clue.

    Args:
        game: Genuine boundary carrying the disputed original group.
        case: Bob's other Prompt, Alice's old Play, or Alice's different clue.
    """
    # A matching requirement in Bob's hidden hand is a competing explanation
    # even though its original candidate is not the card Alice actually plays.
    bob = case == "bob-competing"
    role = 2 if bob else 1 if case == "actor-competing" else 3
    routes = _response_routes(role, 7 if bob else 3)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 5)), 11, 3, 2,
        observer=1 if bob else 0)


def _append_independent_bob_identity(game):
    """Declare Bob's earlier identity evidence without adding a pending reply.

    Args:
        game: Genuine boundary before the later disputed Prompt is retained.
    """
    # The older role has retired, but its independently retained R1 identity
    # still applies to original7. Correcting a later supplier cannot erase it.
    old = records.empty_play_routes((1, 5))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(0), old.alive.at[..., 0].set(True),
        old.stage_identity_masks, old.stage_roles, old.candidate_ids,
        old.conditional)
    routes = routes.replace(retired=routes.retired.at[..., 0].set(True))
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 5)), 7, 4, 1,
        observer=1)


def _controlled_response_boundary(case):
    """Derive all current facts from the selected original component premises.

    Args:
        case: Correction or a specific reason the response cannot correct Bob.

    Returns:
        Genuine scenario whose readiness comes only from production inference.
    """
    game = _control_deal(case)
    if case == "independent-bob":
        _append_independent_bob_identity(game)
    routes = _response_routes(bob_prompt=True)
    saves = records.empty_save_routes((1, 5))
    if case == "untrusted":
        # Alice's compatible Two Save leaves the blind response optional.
        # Her actual lucky R1 play succeeds physically but does not Follow.
        saves = records.make_save_routes(
            saves.identities.at[0, 0, 0].set(1),
            saves.kinds.at[0, 0, 0].set(4), saves.alive.at[0, 0, 0].set(True))
    game.state, group = retained_clue_test_support.append_original_group(
        game.state, routes, saves, 11, 4, 2)
    bank = game.state.clues
    if case == "different-focus":
        # Alice names Cathy's other original R2; Bob's focus remains original11.
        bank = bank.replace(
            focus_card_ids=bank.focus_card_ids.at[0, 0, group].set(10))
    elif case == "different-group":
        bank = bank.replace(accepted=bank.accepted.at[0, 0, group].set(False))
    game.state = game.state.replace(clues=bank)
    if case in ("bob-competing", "actor-competing", "different-group"):
        _append_competing_group(game, case)
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
@pytest.mark.parametrize("case, follows, retains_identity", (
    ("blind", True, False),
    ("bob-competing", True, True),
    ("actor-competing", True, True),
    ("different-focus", True, True),
    ("different-group", True, True),
    ("replacement", False, True),
    ("untrusted", False, True),
    ("independent-bob", True, True),
))
def test_prompt_correction_requires_the_original_independent_blind_response(
        case, follows, retains_identity):
    """Correct only the established response and preserve unrelated evidence.

    Args:
        case: Explicit original-component variation at the real response seam.
        follows: Independently expected verdict of Alice's successful R1 play.
        retains_identity: Whether Bob must keep an independently supported R1.
    """
    game = _controlled_response_boundary(case)
    before = _snapshot(game, 1)
    assert _card(before, 1, 7)["meanings"]["prompt"] == ["R1"]
    actor = _snapshot(game, 0)
    responding = _card(actor, 0, 20 if case == "replacement" else 3)
    assert responding["physical_identity"] == "R1"
    assert responding["hand_slot"] == 3

    # Each case crosses the same real selected-action boundary. None replaces
    # its frozen verdict, readiness, observer support or derived card notes.
    selected = game.advance(7)
    assert selected.follows.tolist() == [follows]
    assert selected.violations.tolist() == [not follows]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    after = _snapshot(game, 1)
    assert after["board"]["fireworks"]["R"] == 1
    original = _card(after, 1, 7)
    assert original["physical_identity"] == "G1"
    assert original["known_trash"] is retains_identity
    assert ("R1" in original["note_identities"]) is retains_identity
    assert original["meanings"]["prompt"] == []

    # Keeping the focus is independent of withdrawing the incorrect supplier.
    assert "R2" in _card(after, 2, 11)["meanings"]["play"]


def _ambiguous_owned_focus_boundary():
    """Give Bob two original focus readings sharing his inferred R1 Prompt.

    Returns:
        Genuine Alice boundary with explicitly declared original alternatives.
    """
    # Bob owns both the hidden focus and the mistaken supplier. Alice can see
    # his actual R2, but her response must not reveal that face to Bob.
    game = Scenario(5, {
        0: (3, 8, 13, 0), 1: (1, 6, 6, 10), 2: (4, 9, 14, 1),
        3: (12, 17, 22, 23), 4: (2, 11, 16, 21),
    })
    old = _response_routes(bob_prompt=True)
    identities = old.identities.at[0, 1, 1].set(2)
    alive = old.alive.at[0, 1, 1].set(True)
    masks = old.stage_identity_masks.at[0, 1, 1, :2].set(
        jnp.asarray((1, 2), jnp.uint32))
    roles = old.stage_roles.at[0, 1, 1, :2].set(
        jnp.asarray((2, 1), jnp.uint8))
    candidates = old.candidate_ids.at[0, 1, 1, :2, 0].set(
        jnp.asarray((7, 11), jnp.int8))

    # The higher R3 reading uses the same first R1 assumption, followed by
    # Cathy's independent original R2. No additional response is invented.
    routes = records.make_play_routes(
        identities, alive, masks, roles, candidates, old.conditional)
    game.state, _ = retained_clue_test_support.append_original_group(
        game.state, routes, records.empty_save_routes((1, 5)), 4, 4, 1)
    retained_clue_test_support.refresh(game)
    return game


@pytest.mark.jax
def test_prompt_correction_preserves_every_supported_hidden_focus_meaning():
    """Release Bob's supplier assumption without borrowing Alice's visible face."""
    game = _ambiguous_owned_focus_boundary()
    before = _snapshot(game, 1)
    assert _card(before, 1, 4)["meanings"]["play"] == ["R2", "R3"]
    assert _card(before, 1, 7)["meanings"]["prompt"] == ["R1"]

    # Alice's original blind response explains the shared prerequisite, not
    # which hidden focus identity Bob has. Both old meanings must remain.
    selected = game.advance(7)
    assert selected.follows.tolist() == [True]
    assert selected.violations.tolist() == [False]
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    after = _snapshot(game, 1)
    focus = _card(after, 1, 4)
    assert focus["physical_identity"] == "R2"
    assert focus["meanings"]["play"] == ["R2", "R3"]
    supplier = _card(after, 1, 7)
    assert supplier["physical_identity"] == "G1"
    assert supplier["known_trash"] is False
    assert supplier["meanings"]["prompt"] == []
    assert "R1" not in supplier["note_identities"]
