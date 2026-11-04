"""Specify bounded connection policy through shared builder inputs."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import connection_rules


def _rank_word(rank):
    """Describe a literal rank clue without revealing its concealed color.

    Args:
        rank: One-based card rank.

    Returns:
        Packed possibilities for that rank in all five colors.
    """
    # A rank clue leaves the connecting color for the observer to infer.
    return sum(1 << (5 * color + rank - 1) for color in range(5))


def _empty_facts(focus_rank, observer=0):
    """Declare an R1 board and one new recipient focus with unused card slots.

    Args:
        focus_rank: One-based Red focus rank being interpreted.
        observer: Original reader, whose own cards remain concealed.

    Returns:
        Mutable component premises for the real connection builder.
    """
    # These are explicit component inputs, not a fabricated played history.
    # Unused slots carry no card, identity, clue or supplier permission.
    words = np.zeros(20, np.uint32)
    flags = np.zeros(20, np.bool_)
    values = dict(
        cards=np.full(20, -1, np.int32), owners=np.repeat(np.arange(5), 4),
        observer=np.int32(observer), giver=np.int32(0), target=np.int32(4),
        kind=np.int32(1), focus=np.int32(16),
        domain=np.uint32(1 << (focus_rank - 1)),
        support=words.copy(), conditioned=words.copy(), sources=words.copy(),
        conditioned_sources=words.copy(), visible=words.copy(),
        gotten=flags.copy(),
        good=words.copy(), roles=np.zeros((20, 6), np.uint32),
        ready=np.zeros((20, 3), np.uint32), conditions=flags.copy(),
        useful_copy_guaranteed=flags.copy(),
        restriction=np.full(20, (1 << 25) - 1, np.uint32),
        touched=flags.copy(), known_side=flags.copy(), duplicate=words.copy(),
        required=np.zeros(5, np.uint32),
        playable=np.uint32(sum(
            1 << identity for identity in (1, 5, 10, 15, 20))),
        dead=np.uint32(1), heights=np.asarray((1, 0, 0, 0, 0), np.int32),
        counts=np.zeros(25, np.int32),
    )
    _card(values, 16, focus_rank - 1, 1 << (focus_rank - 1))
    values["touched"][16] = True

    return values


def _card(
    values, position, identity, support, *, protected=False, prior_role=None,
):
    """Supply an original card's permitted identity and preexisting permissions.

    Args:
        values: Mutable component input fields.
        position: Original owner-major slot, also used as its stable ID.
        identity: Visible actual zero-based identity.
        support: Owner-supported identities before the new clue.
        protected: Whether an original positive clue protects this card.
        prior_role: Existing role channel, or None for no named permission.
    """
    # Hidden cards retain their supported possibilities in source readers;
    # other cards expose only their actual identity to this observer.
    hidden = position // 4 == int(values["observer"])
    values["cards"][position] = position
    for field in ("support", "conditioned"):
        values[field][position] = support
    values["good"][position] = support if protected else 0
    for field in ("sources", "conditioned_sources"):
        values[field][position] = support if hidden else 1 << identity
    values["visible"][position] = 0 if hidden else 1 << identity
    values["gotten"][position] = protected
    if prior_role is not None:
        values["roles"][position, prior_role] = 1 << identity


def _chain(kinds, observer=0):
    """Place successive prerequisites in successive intervening owners' hands.

    Args:
        kinds: Original Prompt, blind, or established Play premises, as P/F/E.
        observer: Reader of the original suppliers.

    Returns:
        Builder inputs keeping each prerequisite's source information separate.
    """
    # Prompt colors stay unknown to their owners. Established Plays instead
    # start with independent singleton support; blind cards remain unprotected.
    values = _empty_facts(len(kinds) + 2, observer)
    for stage, kind in enumerate(kinds):
        identity = stage + 1
        position = 4 * (stage + 1) + (3 if kind == "F" else 0)
        support = _rank_word(identity + 1) if kind == "P" else 1 << identity
        if kind == "F":
            support = (1 << 25) - 1
        _card(values, position, identity, support, protected=kind != "F",
              prior_role=0 if kind == "E" else None)

    return values


def _build(values, saved=0):
    """Pass explicit premises through the same shared builder used by clues.

    Args:
        values: One original observer's component input fields.
        saved: Independently admitted named Save identities for this observer.

    Returns:
        Actual original routes and recognition from the production builder.
    """
    # Add the declared game and observer job axes; infer no expected result.
    inputs = connection_rules.Inputs(**{
        name: jnp.asarray(value)[None, None] for name, value in values.items()
    })
    return connection_rules.build(inputs, jnp.asarray([[saved]], jnp.uint32))


@pytest.mark.jax
@pytest.mark.parametrize(
    ("kinds", "saved"), (("P", 4), ("F", 4), ("PPP", 16), ("EP", 8)),
    ids=("prompt", "finesse", "prompt-chain", "play-then-prompt"),
)
def test_named_save_does_not_create_a_new_connection(kinds, saved):
    """Keep a saved focus from asking any observer for a new connection.

    Args:
        kinds: Existing Play, new Prompt or blind supplier premises.
        saved: Independently admitted future Red Save identity.
    """
    # Every observer reads the same original suppliers. A saved focus may keep
    # its old dependencies, but cannot ask these cards for a new response.
    for observer in range(5):
        result = _build(_chain(kinds, observer), saved=saved)
        assert int(result.play_masks[0, 0]) == 0
        assert int(result.recognized_masks[0, 0]) == 0
        assert int(result.unresolved_masks[0, 0]) == 0
        assert int(result.unsafe_masks[0, 0]) == 0
        assert int(result.completed_masks[0, 0]) == 0


@pytest.mark.jax
def test_named_save_does_not_leave_an_unresolved_blind_connection():
    """Reject a saved R3's unknown R2 demand without inventing a supplier."""
    # Bob has a blind window but its visible Y2 cannot supply R2. Without a
    # Save this is unresolved geometry; the Save removes the connecting demand.
    values = _chain("F")
    _card(values, 7, 6, (1 << 25) - 1)
    possible = _build(values)
    assert int(possible.unresolved_masks[0, 0]) == 4

    saved = _build(values, saved=4)
    assert int(saved.unresolved_masks[0, 0]) == 0
    assert int(saved.play_masks[0, 0]) == 0
    assert int(saved.unsafe_masks[0, 0]) == 0
    assert int(saved.completed_masks[0, 0]) == 0


@pytest.mark.jax
def test_saved_higher_focus_cannot_lend_a_finesse_to_the_immediate_focus():
    """Keep immediate R2 without the removed saved R3's conditional window."""
    # A color clue leaves the recipient's R2/R3 ambiguity intact. Only the
    # higher identity is saved, so the ordinary lower Play must remain usable.
    values = _chain("F")
    values["kind"] = np.int32(0)
    values["domain"] = np.uint32(6)
    values["support"][16] = values["conditioned"][16] = 6
    result = _build(values, saved=4)
    assert int(result.play_masks[0, 0]) == 2
    assert int(result.unresolved_masks[0, 0]) == 0
    live_roles = result.routes.alive[..., None] & (result.routes.stage_roles != 0)
    assert not bool(live_roles.any())


@pytest.mark.jax
@pytest.mark.parametrize("kinds", ("", "E", "EEE"), ids=("immediate", "play", "plays"))
def test_save_precedence_preserves_existing_play_dependencies(kinds):
    """Keep an ordinary Play despite protection on its own or another identity.

    Args:
        kinds: Established dependencies preceding the focused Red identity.
    """
    # Role-one stages and inactive padding ask for no new response. The empty
    # chain instead checks immediate R2 beside an independently saved R3.
    values = _chain(kinds)
    saved = 4 if not kinds else int(values["domain"])
    result = _build(values, saved=saved)
    assert int(result.play_masks[0, 0]) == int(values["domain"])
    assert int(result.recognized_masks[0, 0]) == int(values["domain"])
    assert int(result.unresolved_masks[0, 0]) == 0


@pytest.mark.jax
def test_saved_identity_preserves_another_identitys_finesse():
    """Retain the R3 finesse when only the receiver's Y3 possibility is saved."""
    # The same rank clue can mean R3 or Y3. Its Yellow Save must not decide
    # which color the receiver holds or erase the separate Red connection.
    values = _chain("F")
    values["domain"] = np.uint32(132)
    values["support"][16] = values["conditioned"][16] = 132
    result = _build(values, saved=128)
    assert int(result.play_masks[0, 0]) == 4
    assert bool((result.routes.alive[..., None] & (result.routes.stage_roles == 3)).any())


@pytest.mark.jax
def test_saved_focus_preserves_a_conditioned_existing_play():
    """Keep Bob's old R2 Play possibility without requiring identity certainty."""
    # Bob's rank clue leaves other Twos possible, but he already holds an R2
    # Play alternative. Reusing it for a saved R3 creates no new Prompt duty.
    values = _chain("E", observer=1)
    _card(values, 4, 1, _rank_word(2), protected=True, prior_role=0)
    result = _build(values, saved=4)
    assert int(result.play_masks[0, 0]) == 4
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 0, 0, 0]


@pytest.mark.jax
@pytest.mark.parametrize(
    "kinds, roles, candidates",
    (("PPP", (2, 2, 2, 0), (4, 8, 12)), ("F", (3, 0, 0, 0), (7,)),
     ("PF", None, ()), ("FP", None, ()), ("FF", None, ())),
    ids=("three-prompts", "single-forward-finesse", "prompt-finesse",
         "finesse-prompt", "two-finesses"),
)
def test_new_connection_shapes_match_the_convention(kinds, roles, candidates):
    """Accept the two permitted shapes and issue no duties for rejected chains.

    Args:
        kinds: Independently specified original supplier premises.
        roles: Required role sequence, or None for a rejected connection.
        candidates: Expected original suppliers for an admitted connection.
    """
    # Every observer uses the same rule, including concealed supplier owners.
    for observer in range(5):
        result = _build(_chain(kinds, observer))
        if roles is None:
            _assert_rejected(result)
        else:
            _assert_route(result, len(kinds) + 2, roles, candidates)


def _receiver_prerequisite_facts():
    """Describe Bob's established R2 below his new R3/R4 focus.

    Returns:
        Original builder premises with Emily's untouched R3 in finesse position.
    """
    # Alice's clue reaches Bob first, but Bob must spend a turn playing his
    # established R2. Emily then has a playable R3 response before Bob returns.
    values = _empty_facts(4)
    _remove_card(values, 16)
    values.update(target=np.int32(1), focus=np.int32(4), kind=np.int32(0),
                  domain=np.uint32(12))
    values["touched"][:] = False
    values["touched"][4] = True
    _card(values, 4, 3, 31)
    values["conditioned"][4] = 12
    _card(values, 5, 1, 2, protected=True, prior_role=0)
    _card(values, 19, 2, (1 << 25) - 1)
    return values


@pytest.mark.jax
def test_receiver_prerequisite_allows_a_blind_response_before_the_next_rotation():
    """Let Emily supply R3 after Bob plays R2 and before Bob tries his focus."""
    # The higher reading needs Emily's response despite Bob receiving the
    # clue immediately after Alice. His own prerequisite establishes the wait.
    result = _build(_receiver_prerequisite_facts())

    assert int(result.recognized_masks[0, 0]) & 8
    assert result.routes.stage_roles[0, 0, 1].tolist() == [1, 3, 0, 0]
    assert result.routes.candidate_ids[0, 0, 1, 0].tolist() == [5, -1, -1, -1, -1]
    assert int(result.routes.candidate_ids[0, 0, 1, 1, 0]) == 19


@pytest.mark.jax
def test_delayed_lower_reading_keeps_its_shared_prerequisite_and_response_window():
    """Keep Bob's R2 in both readings until Emily has a playable R3 response."""
    # A lower R3 focus still waits for R2. The shared response window then
    # distinguishes that ordinary reading from Emily's R3 feeding a higher R4.
    routes = _build(_receiver_prerequisite_facts()).routes
    assert routes.alive[0, 0].tolist() == [True, True, False, False, False]
    for lane in (0, 1):
        assert routes.stage_roles[0, 0, lane].tolist() == [1, 3, 0, 0]
        assert routes.stage_identity_masks[0, 0, lane].tolist() == [2, 4, 0, 0]
        assert routes.conditional[0, 0, lane].tolist() == [False, True, False, False]
        assert routes.candidate_ids[0, 0, lane].tolist() == [
            [5, -1, -1, -1, -1], [19, 4, -1, -1, -1],
            [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]


@pytest.mark.jax
def test_rejected_higher_finesse_cannot_attach_a_delayed_lower_response():
    """Keep the ordinary lower route when an existing promise rejects its higher."""
    # The original R3 useful-copy promise makes a new blind R3 unsafe. Its
    # hypothetical window must not change Bob's otherwise ordinary delayed R3.
    values = _receiver_prerequisite_facts()
    values["counts"][2] = 1
    result = _build(values)
    assert result.routes.alive[0, 0].tolist() == [True, False, False, False, False]
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 0, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0].tolist() == [
        [5, -1, -1, -1, -1], [-1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]


@pytest.mark.jax
@pytest.mark.parametrize("known", (False, True), ids=("no-literal-certificate", "already-known"))
def test_focus_knowledge_cannot_wait_for_the_prerequisite_owners_next_turn(known):
    """Reject Bob's second-turn response even when Emily already knows R4.

    Args:
        known: Whether Emily already knows her focus is R4 before Alice's clue.
    """
    # Bob needs separate turns for his R2 and blind R3. Emily acts between
    # those turns, so her knowledge cannot make the response a forward finesse.
    values = _chain("EF")
    _remove_card(values, 11)
    _card(values, 7, 2, (1 << 25) - 1)
    values["support"][16] = 8 if known else 31
    result = _build(values)
    _assert_rejected(result)


@pytest.mark.jax
@pytest.mark.parametrize("permission", ("knowledge", "good-touch", "unmarked", "new-prompt"))
def test_established_permission_uses_the_prerequisites_same_colour_frontier(permission):
    """Reuse a protected R3 after R2 without inventing a new Prompt.

    Args:
        permission: Existing knowledge, Good Touch, or an ineligible control.
    """
    # R3 need not already have a named Play. Its owner can know how to play it
    # once the recorded R2 completes, leaving only Donald's R4 as a new finesse.
    values = _chain("EEF")
    support = 5 if permission == "good-touch" else 4
    support = _rank_word(3) if permission == "new-prompt" else support
    _card(values, 8, 2, support, protected=permission != "unmarked")
    values["roles"][8] = 0
    if permission == "good-touch":
        values["good"][8] = 4

    result = _build(values)
    if permission in ("knowledge", "good-touch"):
        _assert_route(result, 5, (1, 1, 3, 0), (4, 8, 15))
    else:
        assert int(result.play_masks[0, 0]) == 0
        assert int(result.recognized_masks[0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("role", (0, 1, 2), ids=("play", "prompt", "finesse"))
def test_complete_previous_permission_can_anchor_a_new_finesse(role):
    """Reuse full prior permission only inside the proposed new finesse.

    Args:
        role: Earlier named permission covering the candidate's full domain.
    """
    # Cathy's complete old permission covers every supported Three. Her visible
    # R3 supplies the independent identity witness for Donald's new blind R4.
    values = _chain("EEF")
    _card(values, 8, 2, _rank_word(3), protected=True)
    values["roles"][8] = 0
    values["roles"][8, role] = _rank_word(3)
    _assert_route(_build(values), 5, (1, 1, 3, 0), (4, 8, 15))


@pytest.mark.jax
@pytest.mark.parametrize("case", ("partial-permission", "extra-candidate", "missing-owner"))
def test_finesse_certificate_cannot_repair_the_original_supplier_window(case):
    """Reject certification that needs stronger permission or another selection.

    Args:
        case: Incomplete permission, an unqualified candidate, or ambiguous owners.
    """
    # Keep the ordinary builder's original R3 selection. It must not become
    # established by dropping an attempt or choosing one of two possible owners.
    values = _chain("EEF")
    _card(values, 8, 2, 4, protected=True)
    values["roles"][8] = 0
    if case == "partial-permission":
        _card(values, 8, 2, _rank_word(3), protected=True, prior_role=1)
    elif case == "extra-candidate":
        _card(values, 9, 7, _rank_word(3), protected=True)
    else:
        _card(values, 5, 2, 4, protected=True)

    result = _build(values)
    assert int(result.play_masks[0, 0]) == 0
    assert int(result.recognized_masks[0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("conditional_card", (4, 5), ids=("older", "newer"))
def test_finesse_certificate_preserves_same_owner_conditional_dependencies(conditional_card):
    """Keep an existing conditional supplier window from certifying a finesse.

    Args:
        conditional_card: Which of Bob's two original R2 copies is conditional.
    """
    # Baseline ordinary selection retains both copies in newest-first order.
    # One independent copy cannot erase the other selected copy's condition.
    values = _chain("EF")
    _card(values, 5, 1, 2, protected=True, prior_role=0)
    values["conditions"][conditional_card] = True
    result = _build(values)
    assert int(result.play_masks[0, 0]) == 0
    assert int(result.recognized_masks[0, 0]) == 0


@pytest.mark.jax
@pytest.mark.parametrize("unsafe", (False, True), ids=("safe-blind", "unsafe-side-touch"))
@pytest.mark.parametrize("prior_prompt", (False, True), ids=("future-known", "old-prompt"))
def test_certificate_proposal_preserves_the_ordinary_route_when_blind_is_unsafe(
    unsafe, prior_prompt,
):
    """Require an earlier duty before replacing the ordinary supplier safely.

    Args:
        unsafe: Whether the clue also touches a fresh side copy of the blind rank.
        prior_prompt: Whether Cathy's Two already carries a complete Prompt duty.
    """
    # Donald's hidden R1 is an ordinary partial Play. Cathy's known R2 alone
    # cannot justify Bob's new blind R1; her earlier Prompt can supply that duty.
    # Three R1 copies are physically possible; an R3 focus cannot excuse a side
    # copy through the completed-stack exemption.
    values = _empty_facts(3, observer=3)
    values.update(kind=np.int32(0), dead=np.uint32(0),
                  heights=np.zeros(5, np.int32), playable=np.uint32(_rank_word(1)))
    _card(values, 8, 1, 2, protected=True, prior_role=1 if prior_prompt else None)
    _card(values, 12, 0, _rank_word(1), protected=True, prior_role=0)
    _card(values, 7, 0, (1 << 25) - 1)
    if unsafe:
        _card(values, 17, 0, 31)
        values["touched"][17] = True
    result = _build(values)

    assert int(result.play_masks[0, 0]) == 4
    expected = [3, 1, 0, 0] if prior_prompt and not unsafe else [1, 2, 0, 0]
    assert result.routes.stage_roles[0, 0, 0].tolist() == expected
    assert int(result.unsafe_masks[0, 0]) == 0


@pytest.mark.jax
def test_failed_certificate_proposal_keeps_ordinary_lower_safety_evidence():
    """Discard an unsafe new proposal without changing its ordinary lower reading."""
    # Bob's blind R1 could precede Cathy's earlier R2 Prompt, but the Red clue also
    # touches another R1. That rejected proposal must not lend unsafe evidence
    # or unresolved geometry to the independently retained immediate R1 focus.
    values = _empty_facts(3)
    values.update(kind=np.int32(0), domain=np.uint32(5), dead=np.uint32(0),
                  heights=np.zeros(5, np.int32), playable=np.uint32(_rank_word(1)))
    values["support"][16] = 31
    values["conditioned"][16] = 5
    _card(values, 8, 1, 2, protected=True, prior_role=1)
    _card(values, 7, 0, (1 << 25) - 1)
    _card(values, 17, 0, 31)
    values["touched"][17] = True
    result = _build(values)
    assert int(result.play_masks[0, 0]) == 1
    assert int(result.recognized_masks[0, 0]) == 1
    assert int(result.unsafe_masks[0, 0]) == 0
    assert int(result.unresolved_masks[0, 0]) == 0


@pytest.mark.jax
def test_unqualified_certificate_window_keeps_original_structural_possibilities():
    """Keep a possible response window from inventing a higher interpretation."""
    # Cathy's earlier R2 Prompt permits a new R1 response, but Bob's only untouched
    # candidate is visibly Y1. The timing window exists without a matching
    # supplier, so Emily keeps her ordinary R1 reading and no unresolved R3.
    values = _empty_facts(3)
    values.update(kind=np.int32(0), domain=np.uint32(5), dead=np.uint32(0),
                  heights=np.zeros(5, np.int32), playable=np.uint32(_rank_word(1)))
    values["support"][16] = 31
    values["conditioned"][16] = 5
    _card(values, 8, 1, 2, protected=True, prior_role=1)
    _card(values, 7, 5, (1 << 25) - 1)

    result = _build(values)

    assert int(result.play_masks[0, 0]) == 1
    assert int(result.recognized_masks[0, 0]) == 1
    assert int(result.unsafe_masks[0, 0]) == 0
    assert int(result.unresolved_masks[0, 0]) == 0
    assert result.routes.stage_roles[0, 0, 0].tolist() == [0, 0, 0, 0]


@pytest.mark.jax
def test_certified_delayed_readings_keep_the_same_original_prompt_prefix():
    """Share Cathy's already known R3 without reclassifying an ordinary sibling."""
    # Both R4 and R5 readings select the same original R2/R3 prefix. Only the
    # admitted R4 response window permits treating that prefix as established.
    values = _chain("EEF")
    values.update(kind=np.int32(0), domain=np.uint32(24))
    values["support"][16] = 31
    values["conditioned"][16] = 24
    values["roles"][8] = 0
    routes = _build(values).routes
    assert routes.alive[0, 0].tolist() == [True, True, False, False, False]
    for lane in (0, 1):
        assert routes.stage_roles[0, 0, lane].tolist() == [1, 1, 3, 0]
        assert routes.candidate_ids[0, 0, lane].tolist() == [
            [4, -1, -1, -1, -1], [8, -1, -1, -1, -1],
            [15, 16, -1, -1, -1], [-1, -1, -1, -1, -1]]


@pytest.mark.jax
@pytest.mark.parametrize("role", (0, 1, 2), ids=("play", "prompt", "finesse"))
def test_ordinary_connections_preserve_the_baseline_named_permission_policy(role):
    """Keep ordinary Play, Prompt and Finesse reuse classifications unchanged.

    Args:
        role: Earlier Play, Prompt or Finesse permission channel.
    """
    # Cathy still has other colours in her complete rank-three support. With
    # no new finesse, the existing Prompt interpretation must remain a Prompt.
    values = _chain("EE", observer=2)
    values["roles"][8] = 0
    _card(values, 8, 2, _rank_word(3), protected=True, prior_role=role)
    result = _build(values)
    assert int(result.play_masks[0, 0]) == 8
    expected = 2 if role == 1 else 1
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, expected, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [8, -1, -1, -1, -1]


def _seated_finesse_facts(
    receiver, blind_owners, anchor_owners=(), *, players=4, giver=0, known=False,
):
    """Place original Red suppliers around an otherwise empty public table.

    Args:
        receiver: Seat holding the higher Red focus.
        blind_owners: Seats with untouched matching finesse-position cards.
        anchor_owners: Seats with established Red Ones, or no prerequisite.
        players: Four or five physical seats in the declared table.
        giver: Seat giving the colour clue and observing these premises.
        known: Whether the receiver already knows the higher focus identity.

    Returns:
        Builder premises with no played fireworks and explicit original cards.
    """
    # Keep the established input vocabulary while reducing the four-player
    # table's card axes. Colours and identity counts retain their normal sizes.
    values = _empty_facts(3 if anchor_owners else 2, observer=giver)
    _remove_card(values, 16)
    for name, value in values.items():
        if isinstance(value, np.ndarray) and value.shape[0] == 20:
            values[name] = value[:players * 4].copy()
    identity = 2 if anchor_owners else 1
    focus = receiver * 4 + 1
    domain = 1 << identity if known else (1 << identity) | (1 << (identity - 1))
    values.update(giver=np.int32(giver), target=np.int32(receiver),
                  focus=np.int32(focus), kind=np.int32(0), domain=np.uint32(domain),
                  required=np.zeros(players, np.uint32), dead=np.uint32(0),
                  heights=np.zeros(5, np.int32), playable=np.uint32(_rank_word(1)))
    values["touched"][:] = False
    values["touched"][focus] = True
    _card(values, focus, identity, 1 << identity if known else (1 << 25) - 1,
          protected=known)
    values["conditioned"][focus] = np.uint32(domain)

    # Every anchor is an original ordinary One. Only the newest untouched
    # card of a named blind owner can supply the next Red rank.
    for owner in anchor_owners:
        _card(values, owner * 4, 0, 1, protected=True, prior_role=0)
    for owner in blind_owners:
        _card(values, owner * 4 + 3, identity - 1, (1 << 25) - 1)
    return values


@pytest.mark.jax
@pytest.mark.parametrize(
    "anchors, blind, receiver",
    (((), 1, 2), ((), 1, 3), ((1,), 2, 3), ((2,), 3, 1), ((3,), 1, 2)),
    ids=("bob-before-cathy", "bob-before-donald", "after-bob-one",
         "after-cathy-one", "after-donald-one"),
)
@pytest.mark.parametrize("reverse", (False, True), ids=("forward", "swapped"))
def test_four_player_examples_follow_the_established_play_anchor(
    anchors, blind, receiver, reverse,
):
    """Accept the five stated examples and reject their swapped reverse cases.

    Args:
        anchors: Original prerequisite owners from the stated example.
        blind: Original finesse owner in the forward example.
        receiver: Original clue receiver in the forward example.
        reverse: Exchange the receiver and finesse owner's seating roles.
    """
    # These seats are the user's five examples, with Alice always giving the
    # clue. Swapping the other two roles makes the receiver act too early.
    if reverse:
        blind, receiver = receiver, blind
    result = _build(_seated_finesse_facts(receiver, (blind,), anchors))
    higher = 4 if anchors else 2
    assert bool(int(result.recognized_masks[0, 0]) & higher) is (not reverse)
    assert bool(result.routes.alive[0, 0, 1]) is (not reverse)

    if not reverse:
        expected = [1, 3, 0, 0] if anchors else [3, 0, 0, 0]
        assert result.routes.stage_roles[0, 0, 1].tolist() == expected
        stage = 1 if anchors else 0
        assert result.routes.candidate_ids[0, 0, 1, stage].tolist() == [
            blind * 4 + 3, receiver * 4 + 1, -1, -1, -1]
    else:
        live = result.routes.alive[..., None] & (result.routes.stage_roles == 3)
        assert not bool(live.any())


@pytest.mark.jax
@pytest.mark.parametrize(
    "anchors, accepted", (((2, 3), True), ((2, 0), False)),
    ids=("every-owner-safe", "one-owner-unsafe"),
)
def test_shared_prerequisite_requires_a_safe_response_after_every_owner(anchors, accepted):
    """Retain both original Ones when checking Emily's response before Bob.

    Args:
        anchors: Cathy and Donald, or Cathy and Alice, hold the established Ones.
        accepted: Independently specified timing verdict for the higher focus.
    """
    # Emily can respond after either Cathy or Donald. If Alice instead plays
    # the One, Bob's next turn arrives before Emily's response opportunity.
    result = _build(_seated_finesse_facts(1, (4,), anchors, players=5))
    assert bool(int(result.recognized_masks[0, 0]) & 4) is accepted
    assert bool(result.routes.alive[0, 0, 1]) is accepted
    if accepted:
        assert result.routes.candidate_ids[0, 0, 1, 0].tolist() == [12, 8, -1, -1, -1]
        assert result.routes.candidate_ids[0, 0, 1, 1].tolist() == [19, 5, -1, -1, -1]


@pytest.mark.jax
def test_delayed_response_window_preserves_clockwise_order_across_the_giver():
    """Order Alice then Cathy after Emily's One, despite Bob giving the clue."""
    # Emily's play starts Alice's opportunity, followed by giver Bob, Cathy,
    # then receiver Donald. Both Red Twos remain possible original responses.
    result = _build(_seated_finesse_facts(3, (0, 2), (4,), players=5, giver=1))
    assert int(result.recognized_masks[0, 0]) & 4
    assert result.routes.alive[0, 0].tolist() == [True, True, False, False, False]
    for lane in (0, 1):
        assert result.routes.stage_roles[0, 0, lane].tolist() == [1, 3, 0, 0]
        assert result.routes.candidate_ids[0, 0, lane, 0].tolist() == [16, -1, -1, -1, -1]
        assert result.routes.candidate_ids[0, 0, lane, 1].tolist() == [3, 11, 13, -1, -1]
        assert result.routes.conditional[0, 0, lane].tolist() == [False, True, False, False]


@pytest.mark.jax
def test_known_focus_requires_every_shared_anchor_to_precede_the_blind_player():
    """Keep Donald alone before Emily after either established One is played."""
    # Cathy and Emily both hold established Ones. Bob can respond after Emily,
    # but cannot respond after Cathy before Emily returns. Only Donald fits both.
    values = _seated_finesse_facts(4, (1, 3), (2, 4), players=5, known=True)
    result = _build(values)
    assert int(result.play_masks[0, 0]) == int(result.recognized_masks[0, 0]) == 4
    assert result.routes.alive[0, 0].tolist() == [True, False, False, False, False]
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 3, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [16, 8, -1, -1, -1]
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [15, -1, -1, -1, -1]
    assert result.routes.conditional[0, 0, 0].tolist() == [False, False, False, False]


@pytest.mark.jax
def test_immediate_blind_keeps_the_giver_window_even_for_a_known_higher_focus():
    """Keep immediate reverse finesses excluded despite earlier focus knowledge."""
    # Bob knows R2, but Donald's already playable R1 remains outside the
    # ordinary Alice-to-Bob response window. There is no delayed prerequisite.
    result = _build(_seated_finesse_facts(1, (3,), known=True))
    assert int(result.recognized_masks[0, 0]) == 0
    assert not bool(result.routes.alive.any())


@pytest.mark.jax
@pytest.mark.parametrize("known", (False, True), ids=("uncertain", "known"))
def test_receiver_owned_prerequisite_keeps_a_full_rotation_regardless_of_knowledge(known):
    """Allow Emily's response after Bob's prerequisite for either focus domain.

    Args:
        known: Whether Bob independently knows his focus is the higher Red Four.
    """
    # Bob spends his own turn playing R2. Emily therefore reaches a playable
    # R3 response before Bob returns, independent of his higher-focus knowledge.
    values = _receiver_prerequisite_facts()
    if known:
        values["support"][4] = values["conditioned"][4] = 8
        values["domain"] = np.uint32(8)
    result = _build(values)
    assert int(result.recognized_masks[0, 0]) & 8
    lane = 0 if known else 1
    assert result.routes.stage_roles[0, 0, lane].tolist() == [1, 3, 0, 0]
    assert int(result.routes.candidate_ids[0, 0, lane, 1, 0]) == 19


def _competing_prompt(stage):
    """Place one hidden Prompt beside a visible blind copy of its required rank.

    Args:
        stage: Zero-based R2, R3 or R4 prerequisite occupied by the Prompt.

    Returns:
        Original inputs, the hidden Prompt ID and its visible blind rival ID.
    """
    # Other ranks already have independent Plays. Only this hidden ordinary
    # Prompt can be displaced by the old single-unresolved-stage exception.
    kinds = list("EEE")
    kinds[stage] = "P"
    observer = stage + 1
    values = _chain(kinds, observer)
    prompt = 4 * observer
    rival = 4 * (observer % 3 + 1) + 3
    _card(values, rival, stage + 1, (1 << 25) - 1)

    return values, prompt, rival


def _remove_card(values, position):
    """Remove one optional original from the supplied component boundary.

    Args:
        values: Mutable builder premises, before any connection is interpreted.
        position: Original slot which no longer contains a supplier.
    """
    # An absent original contributes neither an identity nor permission. This
    # changes the input premise; it does not simulate retained-route lifecycle.
    values["cards"][position] = -1
    for field in ("support", "conditioned", "sources", "conditioned_sources",
                  "visible", "good"):
        values[field][position] = 0
    values["gotten"][position] = False
    values["roles"][position] = 0


def _assert_route(result, focus_rank, roles, candidates, *, recognized=True,
                  first_rank=2):
    """Check a complete original route against independently supplied meanings.

    Args:
        result: Actual shared-builder result.
        focus_rank: Expected one-based Red focus rank.
        roles: Expected four-stage role sequence, including inactive zeros.
        candidates: Expected original supplier for each active stage.
        recognized: Whether the giver has sufficient original source evidence.
        first_rank: One-based first prerequisite rank above the stated board.
    """
    # Compare complete windows so an unexpected alternate supplier cannot hide
    # behind the first correct ID or an otherwise correct focus identity.
    routes = result.routes
    assert routes.alive[0, 0].tolist() == [True, False, False, False, False]
    assert routes.evidence_allowed[0, 0].tolist() == [
        True, False, False, False, False]
    assert int(routes.identities[0, 0, 0]) == focus_rank - 1
    assert routes.stage_roles[0, 0, 0].tolist() == list(roles)
    windows = [[card, -1, -1, -1, -1] for card in candidates]
    windows += [[-1] * 5 for _ in range(4 - len(candidates))]
    assert routes.candidate_ids[0, 0, 0].tolist() == windows
    masks = [1 << (first_rank - 1 + stage) for stage in range(len(candidates))]
    assert routes.stage_identity_masks[0, 0, 0].tolist() == (
        masks + [0] * (4 - len(masks)))
    assert not bool(routes.conditional[0, 0, 0].any())
    assert int(result.play_masks[0, 0]) == 1 << (focus_rank - 1)
    assert int(result.recognized_masks[0, 0]) == (
        1 << (focus_rank - 1) if recognized else 0)


def _assert_rejected(result):
    """Require a rejected connection to export no interpretation or duty.

    Args:
        result: Actual shared-builder result for an unsupported connection.
    """
    # Dead rows retain original diagnostic geometry, but cannot contribute a
    # live supplier role, receiver meaning or established connecting evidence.
    routes = result.routes
    assert not bool(routes.alive.any())
    assert not bool(routes.evidence_allowed.any())
    assert int(result.play_masks[0, 0]) == 0
    assert int(result.recognized_masks[0, 0]) == 0
    assert not bool((routes.alive[..., None] & (routes.stage_roles != 0)).any())


@pytest.mark.jax
@pytest.mark.parametrize("stage", (0, 1, 2), ids=("first", "middle", "final"))
def test_hidden_prompt_precedes_visible_finesse_at_every_prerequisite(stage):
    """Preserve an ordinary Prompt regardless of its position in the chain.

    Args:
        stage: Required rank whose protected owner cannot see their own card.
    """
    # The blind rival really matches, so only shared supplier priority can
    # preserve the hidden card's original Prompt interpretation.
    values, prompt, rival = _competing_prompt(stage)
    roles = [1, 1, 1, 0]
    roles[stage] = 2
    result = _build(values)

    _assert_route(result, 5, roles, (4, 8, 12))
    assert int(result.routes.candidate_ids[0, 0, 0, stage, 0]) == prompt
    assert not bool((result.routes.candidate_ids[0, 0, 0] == rival).any())


@pytest.mark.jax
@pytest.mark.parametrize(
    "rival_present", (False, True), ids=("alone", "visible-rival"),
)
def test_partial_hidden_play_keeps_its_original_visible_blind_exception(
    rival_present,
):
    """Keep partial named Play handling separate from ordinary Prompt priority.

    Args:
        rival_present: Whether another owner offers an independently visible R3.
    """
    # Naming R3 among several supported colors does not establish that this
    # concealed card is R3. Its old partial Play remains a weaker explanation.
    values, prompt, rival = _competing_prompt(1)
    values["roles"][prompt, 0] = 1 << 2
    if not rival_present:
        _remove_card(values, rival)
    result = _build(values)

    roles = (1, 3 if rival_present else 1, 1, 0)
    candidates = (4, rival if rival_present else prompt, 12)
    _assert_route(result, 5, roles, candidates, recognized=rival_present)


@pytest.mark.jax
def test_absent_prompt_does_not_block_a_single_visible_finesse():
    """Use the visible blind source when the protected original is absent."""
    # Eligibility still matters: priority cannot preserve a card which is not
    # present in the original boundary being interpreted.
    values, prompt, rival = _competing_prompt(1)
    _remove_card(values, prompt)

    _assert_route(_build(values), 5, (1, 3, 1, 0), (4, rival, 12))


@pytest.mark.jax
def test_visible_wrong_identity_does_not_veto_another_owners_finesse():
    """Distinguish an owner belief from an eligible connecting source."""
    # Bob's clued Two could be Red to Bob, but the giver sees Yellow2. That
    # possibility must not globally block Cathy's actual fresh Red2.
    values = _empty_facts(3)
    _card(values, 4, 6, _rank_word(2), protected=True)
    _card(values, 11, 1, (1 << 25) - 1)

    _assert_route(_build(values), 3, (3, 0, 0, 0), (11,))


@pytest.mark.jax
def test_recipient_negative_literal_removes_the_old_prompt_candidate():
    """Honor an untouched old Two when the recipient receives a new Red clue."""
    # The recipient cannot see their older Yellow2. Its negative Red clue,
    # however, excludes Red2 before the visible blind supplier is considered.
    values = _empty_facts(3, observer=4)
    values["kind"] = np.int32(0)
    _card(values, 17, 6, _rank_word(2), protected=True)
    nonred = ((1 << 25) - 1) & ~31
    values["restriction"][17] = nonred
    values["conditioned"][17] &= nonred
    values["conditioned_sources"][17] &= nonred
    _card(values, 7, 1, (1 << 25) - 1)

    _assert_route(_build(values), 3, (3, 0, 0, 0), (7,))


@pytest.mark.jax
def test_unsafe_earlier_prompt_attempt_cannot_be_replaced_by_a_finesse():
    """Reject a Prompt whose original order first attempts an unplayable Two."""
    # Both old cards fit their rank clue. The newest one is Yellow2, which
    # cannot safely precede the older Red2 while only Red1 has been played.
    values = _empty_facts(3)
    _card(values, 4, 1, _rank_word(2), protected=True)
    _card(values, 5, 6, _rank_word(2), protected=True)
    _card(values, 11, 1, (1 << 25) - 1)
    result = _build(values)

    _assert_rejected(result)
    assert int(result.unsafe_masks[0, 0]) == 1 << 2


@pytest.mark.jax
def test_two_visible_prompt_owners_do_not_create_an_arbitrary_supplier():
    """Preserve ambiguity between equally eligible protected copies."""
    # Both physical Red2 copies are already clued, without prior Play roles.
    # Neither owner may be selected arbitrarily or given a blind replacement.
    values = _empty_facts(3)
    _card(values, 4, 1, _rank_word(2), protected=True)
    _card(values, 8, 1, _rank_word(2), protected=True)

    _assert_rejected(_build(values))


@pytest.mark.jax
@pytest.mark.parametrize(
    "known", (False, True), ids=("unproved", "singleton-witness"),
)
def test_giver_hidden_supplier_still_requires_an_independent_identity_witness(
    known,
):
    """Keep Prompt precedence from revealing the giver's own card.

    Args:
        known: Whether the giver already has a complete Red2 singleton.
    """
    # Another player's trusted clue can prompt hidden inference. The giver
    # cannot manufacture the same proof merely by choosing their own clue.
    values = _empty_facts(3)
    _card(values, 0, 1, 1 << 1 if known else _rank_word(2), protected=True)
    result = _build(values)

    if known:
        _assert_route(result, 3, (1, 0, 0, 0), (0,))
    else:
        _assert_rejected(result)


@pytest.mark.jax
def test_old_waiting_finesse_can_be_reused_beside_one_new_finesse():
    """Reuse an earned delayed Red3 while adding only the fresh Red4 duty."""
    # Red2 has an established Play. Red3's older Finesse remains delayed until
    # that Play happens, but its independently known identity is reusable.
    values = _chain("EEF")
    values["roles"][8, 0] = 0
    values["roles"][8, 2] = 1 << 2
    assert not bool(values["ready"][8].any())

    _assert_route(_build(values), 5, (1, 1, 3, 0), (4, 8, 15))


@pytest.mark.jax
@pytest.mark.parametrize(
    "recipient_known, other_independent, expected",
    ((False, False, 0), (False, True, 4), (True, False, 4)),
    ids=("split-certificates", "independent-other-copy", "known-recipient-copy"),
)
def test_shared_play_keeps_both_certificates_on_the_same_original(
    recipient_known, other_independent, expected,
):
    """Retire a Save only when one original supplies both required certificates.

    Args:
        recipient_known: Whether the recipient knows their own Red Two.
        other_independent: Whether another owner's Red Two is unconditional.
        expected: Focus identities whose Save meaning may be retired.
    """
    # The Three clue resolves an older Red One/Three to One. Both candidate
    # Twos then become playable without revealing the recipient's Two colour.
    values = _empty_facts(3)
    values["heights"] = np.asarray((0, 1, 0, 0, 0), np.int32)
    values["playable"] = np.uint32(sum(1 << i for i in (0, 6, 10, 15, 20)))
    values["dead"] = np.uint32(1 << 5)
    _card(values, 18, 0, (1 << 0) | (1 << 2), protected=True)
    values["conditioned"][18] = np.uint32(1 << 0)
    _card(values, 17, 1, 2 if recipient_known else 66, protected=True)
    _card(values, 4, 1, 2, protected=True, prior_role=0)
    values["conditions"][4] = not other_independent
    values["restriction"][16:20] = np.uint32(((1 << 25) - 1) & ~_rank_word(3))
    values["restriction"][16] = np.uint32(_rank_word(3))

    # The uncertain recipient copy cannot lend its independence to the other
    # copy's identity certificate. Either complete certificate suffices alone.
    result = _build(values, saved=4)
    assert int(result.play_masks[0, 0]) == 4
    assert int(result.recognized_masks[0, 0]) == 4
    assert int(result.established_masks[0, 0]) == expected
    assert int(result.unsafe_masks[0, 0]) == 0
    assert int(result.unresolved_masks[0, 0]) == 0
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 1, 0, 0]
    assert result.routes.candidate_ids[0, 0, 0, 0].tolist() == [18, -1, -1, -1, -1]
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == [17, 4, -1, -1, -1]


@pytest.mark.jax
@pytest.mark.parametrize("old_copy_present", (True, False),
                         ids=("already-ordinary", "recipient-refinement-needed"))
def test_recipient_refinement_does_not_replace_an_existing_ordinary_save_overlap(
    old_copy_present,
):
    """Keep an existing Save overlap when an old supplier already explains it.

    Args:
        old_copy_present: Retain the original established outside Red Three.
    """
    # Red Two and Red Three already explain the saved Red Four. The actual
    # Four clue also tells the recipient their older Red Three/Four is Three.
    values = _chain("EE")
    _card(values, 17, 2, (1 << 2) | (1 << 3), protected=True)
    values["conditioned"][17] = np.uint32(1 << 2)
    values["restriction"][16:20] = np.uint32(((1 << 25) - 1) & ~_rank_word(4))
    values["restriction"][16] = np.uint32(_rank_word(4))
    if not old_copy_present:
        _remove_card(values, 8)

    # A newly understood extra copy is not a newly necessary dependency. Only
    # removing the old Three makes this recipient deduction resolve the Save.
    result = _build(values, saved=8)
    assert int(result.play_masks[0, 0]) == 8
    assert int(result.recognized_masks[0, 0]) == 8
    assert int(result.established_masks[0, 0]) == (0 if old_copy_present else 8)
    assert int(result.unsafe_masks[0, 0]) == 0
    assert int(result.unresolved_masks[0, 0]) == 0
    assert result.routes.stage_roles[0, 0, 0].tolist() == [1, 1, 0, 0]
    expected = [17, 8, -1, -1, -1] if old_copy_present else [17, -1, -1, -1, -1]
    assert result.routes.candidate_ids[0, 0, 0, 1].tolist() == expected
