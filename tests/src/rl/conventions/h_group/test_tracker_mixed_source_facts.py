"""Keep mixed original suppliers independent through actual discard events.

These tests declare the archived component premises through current records.
The actual knowledge producer supplies every support, duplicate and role word.
Selected moves then test the separate frozen verdict and no-learning contracts.
"""

from functools import partial

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import knowledge, provenance, records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import assertion_support, scenario_support


_TOPOLOGY = Topology.standard(2)
_CONTEXT = jax.jit(partial(knowledge.prepare_context, topology=_TOPOLOGY))


def _literal(game, card, word, *, positive=False):
    """Declare one original ordinary word in both matching literal inputs.

    Args:
        game: Copy-consistent physical boundary for the component premises.
        card: Held original stable card ID.
        word: Original physically possible unary identity word.
        positive: Whether the source supplies an earlier positive literal clue.
    """
    # Public ordinary knowledge and the tracker's literal ledger must agree.
    # A nonpositive source receives no useful touch merely by being identified.
    owner, slot = assertion_support.card_location(game.state, card)
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    game.authority = game.authority.replace(card_knowledge=
        game.authority.card_knowledge.at[0, owner, slot].set(
            ((bits & word) != 0).astype(game.authority.card_knowledge.dtype)))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, card].set(word),
        literal_positive=game.state.literal_positive.at[0, card].set(positive))


def _touch(state, card, word, *, strong=False):
    """Declare an original touch with its own stable-card evidence.

    Args:
        state: Current native component inputs before this independent record.
        card: Held original card receiving the supplied positive identity.
        word: Original identity alternatives, retained without choosing a face.
        strong: Whether this separate premise promises a useful copy.

    Returns:
        Current input state containing the supplied weak or strong touch.
    """
    # Each original carries its own dependency. Two identical weak words are
    # separate sources, rather than two labels for one compulsory useful copy.
    bank, group = state.clues, int(state.clues.count[0])
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set(1 - card // 5),
        target=bank.target.at[0, group].set(card // 5),
        kind=bank.kind.at[0, group].set(1),
        value=bank.value.at[0, group].set(((word & -word).bit_length() - 1) % 5),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(card),
        accepted=bank.accepted.at[0, :, group].set(True),
        touch_masks=bank.touch_masks.at[0, :, group, 0].set(word),
        touch_strength=bank.touch_strength.at[0, :, group, 0].set(2 if strong else 1),
        touch_dependencies=bank.touch_dependencies.at[0, :, group, 0].set(
            provenance.card_bits(jnp.int32(card))))
    return state.replace(clues=bank)


def _meaning(state, card, identities, *, save=False, supplier=None, retired=False):
    """Declare one native original focus with its separate response geometry.

    Args:
        state: Current native component inputs before this original group.
        card: Held original focus card.
        identities: Original alternatives belonging to this one focus group.
        save: Use a Two Save rather than Play alternatives when true.
        supplier: Optional original card and identity for an independent Finesse.
        retired: Retain only the original identity after its useful role retires.

    Returns:
        Current input state containing the exact supplied local alternatives.
    """
    # Typed constructors keep identity masks, role kinds and original members
    # aligned. This is a component premise, not a claim of public admission.
    bank, group, count = state.clues, int(state.clues.count[0]), len(identities)
    empty = records.empty_save_routes((1, 2)) if save else records.empty_play_routes((1, 2))
    ids = empty.identities.at[..., :count].set(jnp.asarray(identities, jnp.int8))
    alive = empty.alive.at[..., :count].set(True)
    if save:
        routes = records.make_save_routes(ids, empty.kinds.at[..., :count].set(4), alive)
    else:
        masks, kinds, candidates = empty.stage_identity_masks, empty.stage_roles, empty.candidate_ids
        if supplier is not None:
            masks = masks.at[..., 0, 0].set(supplier[1])
            kinds = kinds.at[..., 0, 0].set(3)
            candidates = candidates.at[..., 0, 0, 0].set(supplier[0])
        routes = records.make_play_routes(ids, alive, masks, kinds, candidates, empty.conditional)
        routes = routes.replace(retired=routes.retired.at[..., :count].set(retired))
    previous = bank.save_routes if save else bank.play_routes
    stored = jax.tree.map(lambda table, value: table.at[:, :, group].set(value), previous, routes)
    bank = bank.replace(count=bank.count.at[0].add(1),
        giver=bank.giver.at[0, group].set(1 - card // 5),
        target=bank.target.at[0, group].set(card // 5),
        kind=bank.kind.at[0, group].set(1),
        value=bank.value.at[0, group].set(identities[0] % 5),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(card),
        accepted=bank.accepted.at[0, :, group].set(True),
        **({"save_routes": stored} if save else {"play_routes": stored}))
    return state.replace(clues=bank)


def _prepare(game, state):
    """Publish real current facts from the declared native component records.

    Args:
        game: Genuine physical authority with matching ordinary literal words.
        state: Original literal and native convention inputs to be prepared.

    Returns:
        Production context exposing each original donor's actual provenance.
    """
    # The real shared producer supplies the bounded deductions and all compact
    # card facts. No expected support, certificate or readiness enters its input.
    context = _CONTEXT(state, game.authority)
    prepared = knowledge.project_ready(context, state.clues, _TOPOLOGY)
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return context


def _weak_pair_boundary(word, mixed, unrelated_strong, public_red, visible_red):
    """Keep the original weak pair beside its independent factual controls.

    Args:
        word: Original R1/G1=1025 or widened R1/Y1/G1=1057.
        mixed: Use different physical R1/G1 originals rather than two R1 copies.
        unrelated_strong: Supply the source's independent strong original R3.
        public_red: Earn the public Red1 board through an actual original play.
        visible_red: Identify Alice's separate original1 as an R1 competitor.

    Returns:
        Actual game boundary and the prepared current observer contexts.
    """
    # All physical worlds are legal deals. The public board, when requested,
    # comes from a real R1 play before the weak component premises are supplied.
    game = scenario_support.Scenario(2, {
        0: (0, 0 if visible_red else 11, 2, 7, 17),
        1: (0, 10 if mixed else 0, 6, 16, 21)}, draws=(1,))
    if public_red:
        selected = game.advance(5)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[int(public_red), 0, 0, 0, 0]]
    for card in (5, 6):
        _literal(game, card, word, positive=True)
    _literal(game, 2, 4)
    state = _touch(_touch(game.state, 5, word), 6, word)
    if unrelated_strong:
        state = _touch(state, 2, 4, strong=True)
    if visible_red:
        game.state = state
        _literal(game, 1, 1, positive=True)
        state = _touch(game.state, 1, 1)
    return game, _prepare(game, state)


@pytest.mark.jax
@pytest.mark.parametrize(
    "word,mixed,unrelated_strong,public_red,visible_red",
    ((1025, False, False, False, False), (1025, False, True, False, False),
     (1025, True, False, False, False), (1057, False, False, False, False),
     (1057, False, True, False, False), (1025, True, False, False, True),
     (1025, False, False, True, False), (1025, False, True, True, False),
     (1057, False, False, True, False), (1057, False, True, True, False)),
    ids=("weak-pair", "unrelated-strong", "different-physical-originals",
         "three-identities", "three-identities-unrelated-strong", "visible-independent-red",
         "public-red", "public-red-unrelated-strong", "public-red-three-identities",
         "public-red-three-identities-unrelated-strong"),
)
def test_original_weak_sources_keep_their_independent_mixed_identities(
        word, mixed, unrelated_strong, public_red, visible_red):
    """Keep every mixed factual control without inventing equality or a duty.

    Args:
        word: Original two- or three-identity weak source word.
        mixed: Distinct physical originals retain the same concealed knowledge.
        unrelated_strong: Independent strong R3 must not couple the weak pair.
        public_red: R1 is already public Trash, leaving useful alternatives.
        visible_red: Separate visible R1 qualifies duplication, not identity.
    """
    # Sources166/167 keep both strength controls, and168 keeps different actual
    # faces. The visible original can remove R1 from Good Touch alone.
    game, context = _weak_pair_boundary(word, mixed, unrelated_strong, public_red, visible_red)
    assert game.state.hand_card_ids[0, 1, :2].tolist() == [5, 6]
    assert context.base.raw[0, 1, 5:7].tolist() == [word, word]
    assert context.base.positive[0, 1, 5:7].tolist() == [word, word]
    assert context.base.strong[0, 1, 5:7].tolist() == [False, False]
    facts = game.state.ready
    duplicated = 1 if visible_red else 0
    useful = word & ~1 if public_red or visible_red else word
    assert facts.grounded_masks[0, 1, 1, :2].tolist() == [word, word]
    assert facts.support_masks[0, 1, 1, :2].tolist() == [word, word]
    assert facts.duplicated_masks[0, 1, 1, :2].tolist() == [duplicated, duplicated]
    assert facts.good_touch_masks[0, 1, 1, :2].tolist() == [useful, useful]
    assert facts.role_masks[0, 1, 1, :2].tolist() == [[0] * 6] * 2
    assert facts.ready_masks[0, 1, 1, :2].tolist() == [[0] * 3] * 2
    assert game.state.literal_masks[0, 5:7].tolist() == [word, word]


def _nonpositive_boundary(origin, draws=()):
    """Retain the source's three independently identified donor origins.

    Args:
        origin: Literal singleton, retained identity or visible-copy exhaustion.
        draws: Optional genuine replacement order, leaving factual defaults intact.

    Returns:
        Actual game, production context, original donor and unrelated word.
    """
    # The count control visibly exhausts all G1 in Bob's hand. His unrelated
    # original6 is Y1, so it cannot be a reader needed to exclude that G1.
    counted = origin == "counts"
    hands = ({0: (6, 0, 0, 18, 24), 1: (10, 5, 10, 10, 22)} if counted else
             {0: (6, 0, 8, 18, 24), 1: (7, 10, 0, 16, 22)})
    game = scenario_support.Scenario(2, hands, draws=draws)
    donor, ambiguous = (2, 33) if counted else (7, 1025)
    original = 1025 if counted else (33 if origin == "retained" else 1)
    _literal(game, 1, 1, positive=True)
    _literal(game, 6, ambiguous, positive=True)
    _literal(game, donor, original)
    state = _touch(_touch(game.state, 1, 1), 6, ambiguous)
    if origin == "retained":
        state = _meaning(state, donor, (0,), retired=True)
    return game, _prepare(game, state), donor, ambiguous


@pytest.mark.jax
@pytest.mark.parametrize("origin", ("literal", "retained", "counts"))
def test_nonpositive_original_donors_preserve_the_unrelated_hidden_alternative(origin):
    """Qualify all three donor origins without selecting an unrelated supplier.

    Args:
        origin: The literal, retained identity or copy-count producer.
    """
    # Each donor is identified independently of both the duplicate target and
    # the unrelated weak original. Production must retain those distinctions.
    game, context, donor, ambiguous = _nonpositive_boundary(origin)
    assert int(context.base.positive[0, 0, donor]) == 0
    assert not bool(context.base.strong[0, 0, donor])
    assert int(context.base.raw[0, 0, donor]) == (1025 if origin == "counts" else 1)
    if origin == "retained":
        assert int(game.state.literal_masks[0, donor]) == 33
        group = int(game.state.clues.count[0]) - 1
        assert game.state.clues.play_routes.retired[0, :, group, 0].tolist() == [True, True]
    if origin == "counts":
        source = context.self_count_sources
        assert int(context.inputs.ground[0, 0, 0, donor]) == 1
        assert int(source.masks[0, 0, donor]) == 1
        assert int(source.dependencies[0, 0, donor, 0]) == 420
        assert int(context.sources.masks[0, 0, 1, donor]) == 1
    facts = game.state.ready
    assert int(facts.support_masks[0, 0, 0, 1]) == 1
    assert int(facts.duplicated_masks[0, 0, 0, 1]) == 1
    assert int(facts.support_masks[0, 1, 1, 1]) == ambiguous
    assert int(facts.grounded_masks[0, 1, 1, 1]) == ambiguous
    assert facts.role_masks[0, 1, 1, 1].tolist() == [0] * 6
    assert facts.ready_masks[0, 1, 1, 1].tolist() == [0] * 3


@pytest.mark.jax
@pytest.mark.parametrize("origin", ("literal", "retained", "counts"))
def test_actual_duplicate_discard_keeps_each_nonpositive_supplier_and_hidden_alternative(origin):
    """Keep all three original hidden alternatives after the real R1 discard.

    Args:
        origin: The literal, retained identity or count-produced donor.
    """
    # Reuse the already verified exact donor premises, reserving a real R2
    # replacement. Available tokens are a public resource input, not evidence.
    game, _, donor, ambiguous = _nonpositive_boundary(origin, draws=(1,))
    game.authority = game.authority.replace(info_tokens=
        jnp.zeros_like(game.authority.info_tokens).at[0, :5].set(1))
    before, original = game.authority, game.state
    assert int(original.ready.duplicated_masks[0, 0, 0, 1]) == 1
    assert int(original.ready.support_masks[0, 1, 1, 1]) == ambiguous
    assert not bool(original.literal_positive[0, donor])
    preview = game.evaluate((1,))
    assert preview.follows.tolist() == [[True]]
    assert preview.violations.tolist() == [[False]]
    selected = game.advance(1)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Only Alpha's discarded original1 is revealed. Bob's original6 stays
    # ambiguous, and the R2 draw receives its own unmarked stable identity.
    assert int(game.state.revealed_identities[0, 1]) == 0
    assert game.state.hand_card_ids[0, 0].tolist() == [0, 2, 3, 4, 10]
    assert game.state.hand_card_ids[0, 1].tolist() == original.hand_card_ids[0, 1].tolist()
    assert int(game.state.ready.support_masks[0, 1, 1, 1]) == ambiguous
    assert int(game.state.literal_masks[0, 6]) == ambiguous
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 1
    assert int(game.authority.num_cards_dealt[0]) == int(before.num_cards_dealt[0]) + 1
    assert int(game.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 10])
    assert not bool(game.state.ready.role_masks[0, :, 0, 4].any())
    assert not bool(game.state.ready.ready_masks[0, :, 0, 4].any())
    assert int(game.state.clues.count[0]) == int(original.clues.count[0])


def _saved_two_finesse_boundary(draws=()):
    """Produce the original separate Save, duplicate and Finesse component facts.

    Args:
        draws: Genuine replacement order, leaving the factual default intact.

    Returns:
        Copy-valid physical game and its actual prepared original contexts.
    """
    # Sources165/194 supplied these earlier meanings. Their exact physical deal
    # contains both R2 copies, so a replacement cannot be a third reserved R2.
    game = scenario_support.Scenario(2, {
        0: (5, 1, 12, 18, 24), 1: (0, 1, 6, 16, 22)}, draws=draws)
    _literal(game, 1, 2, positive=True)
    _literal(game, 6, 2050, positive=True)
    state = _touch(_touch(game.state, 1, 2), 6, 2050)
    state = _meaning(state, 6, (1, 11), save=True)
    state = _meaning(state, 7, (6,), supplier=(0, 32))
    return game, _prepare(game, state)


@pytest.mark.jax
def test_hidden_saved_two_stays_mixed_beside_an_independent_required_finesse():
    """Keep original Save2050 beside duplicate R2 and the separate Y1 duty."""
    # The supplied native premises must coexist before any discard.
    # Production supplies their actual support, duplication, role and readiness.
    game, context = _saved_two_finesse_boundary()
    assert int(context.base.raw[0, 1, 6]) == 2050
    assert game.state.clues.save_routes.identities[0, 1, 2, :2].tolist() == [1, 11]
    assert game.state.clues.play_routes.candidate_ids[0, 0, 3, 0, 0, 0].item() == 0
    facts = game.state.ready
    assert int(facts.grounded_masks[0, 1, 1, 1]) == 2050
    assert int(facts.support_masks[0, 1, 1, 1]) == 2050
    assert int(facts.role_masks[0, 1, 1, 1, 4]) == 2050
    assert int(facts.duplicated_masks[0, 0, 0, 1]) == 2
    assert int(facts.role_masks[0, 0, 0, 0, 2]) == 32
    assert int(facts.ready_masks[0, 0, 0, 0, 2]) == 32
    assert facts.ready_masks[0, 1, 1, 1].tolist() == [0] * 3


@pytest.mark.jax
@pytest.mark.parametrize("action", (0, 1), ids=("discard-finesse-original", "discard-duplicate"))
def test_original_discards_keep_ordinary_verdicts_without_teaching_a_saved_supplier(action):
    """Allow the duplicate while retaining the Early Game Chop violation.

    Args:
        action: The ready Y1 or the duplicated R2 discard.
    """
    # The ready Y1 keeps Early Game Chop unavailable, while duplicated R2 has
    # its own discard permission. Public tokens make both requests game-legal.
    game, _ = _saved_two_finesse_boundary(draws=(0,))
    game.authority = game.authority.replace(info_tokens=
        jnp.zeros_like(game.authority.info_tokens).at[0, :5].set(1))
    original, before = game.state, game.authority
    assert int(original.ready.ready_masks[0, 0, 0, 0, 2]) == 32
    assert int(original.ready.duplicated_masks[0, 0, 0, 1]) == 2
    assert int(original.ready.support_masks[0, 1, 1, 1]) == 2050
    preview = game.evaluate((action,))
    assert preview.follows.tolist() == [[action == 1]]
    assert preview.violations.tolist() == [[action == 0]]
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(preview, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]

    # Physical revelation is unconditional on convention compliance. It does
    # not select Bob's R2/G2 Save or give Alpha's replacement the old duties.
    assert int(game.state.revealed_identities[0, action]) == (5 if action == 0 else 1)
    assert game.state.hand_card_ids[0, 0].tolist() == [card for card in range(5) if card != action] + [10]
    assert int(game.authority.num_cards_dealt[0]) == int(before.num_cards_dealt[0]) + 1
    assert int(game.authority.player_hands[0, 0, 4].argmax()) == 0
    assert int(game.state.ready.support_masks[0, 1, 1, 1]) == 2050
    assert int(game.state.ready.role_masks[0, 1, 1, 1, 4]) == 2050
    assert int(game.state.clues.count[0]) == int(original.clues.count[0])
    assert not bool((game.state.clues.play_routes.candidate_ids == 10).any())
    assert int(game.state.literal_masks[0, 10]) == (1 << 25) - 1
    assert not bool(game.state.literal_positive[0, 10])
    assert not bool(game.state.ready.good_touch_masks[0, :, 0, 4].any())
    assert not bool(game.state.ready.role_masks[0, :, 0, 4].any())
    assert not bool(game.state.ready.ready_masks[0, :, 0, 4].any())
