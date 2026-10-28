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


def _assert_route(result, focus_rank, roles, candidates, *, recognized=True):
    """Check a complete original route against independently supplied meanings.

    Args:
        result: Actual shared-builder result.
        focus_rank: Expected one-based Red focus rank.
        roles: Expected four-stage role sequence, including inactive zeros.
        candidates: Expected original supplier for each active stage.
        recognized: Whether the giver has sufficient original source evidence.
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
    masks = [1 << (stage + 1) for stage in range(len(candidates))]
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
