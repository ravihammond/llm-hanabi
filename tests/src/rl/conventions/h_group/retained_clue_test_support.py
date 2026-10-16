"""Share current original-record premises beside genuine clue and reveal events."""

from functools import partial

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    knowledge, provenance, records, role_projection, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import (
    assertion_support, established_supplier_test_support, scenario_support,
)


_prepare = jax.jit(knowledge.prepare_ready, static_argnames=("topology",))


def refresh(game):
    """Prepare actual facts from declared original records without supplying notes.

    Args:
        game: Matching genuine authority and current original input records.
    """
    # Only the real production producer decides the resulting identity or duty.
    topology = Topology.standard(game.state.hand_card_ids.shape[1])
    prepared = _prepare(game.state, game.authority, topology)
    assert prepared.unresolved.tolist() == [False]
    game.state = game.state.replace(ready=prepared.ready, unresolved=prepared.unresolved)


def append_original_group(state, routes, saves, focus, giver, target, *, observer=None):
    """Append an explicitly supplied old component group with original IDs.

    Args:
        state: Current original registry, distinct from the group's producer.
        routes: PlayRoutes with singleton game and all actual observer axes.
        saves: Separate same-focus SaveRoutes with the same axes.
        focus: Original stable focus ID prescribed by the component.
        giver: Original giver seat prescribed by the component.
        target: Original recipient seat prescribed by the component.
        observer: One accepted observer, or all observers when omitted.

    Returns:
        Updated immutable input state and the supplied group's ordinal.
    """
    # These records are premises, never evidence that a public history admitted
    # the original connection. Later events still use the genuine authority.
    bank = state.clues
    group = int(bank.count[0])
    accepted = jnp.arange(state.hand_card_ids.shape[1]) == observer if observer is not None else True
    play = jax.tree.map(lambda table, value: table.at[:, :, group].set(value), bank.play_routes, routes)
    save = jax.tree.map(lambda table, value: table.at[:, :, group].set(value), bank.save_routes, saves)
    bank = bank.replace(
        count=bank.count.at[0].add(1), giver=bank.giver.at[0, group].set(giver),
        target=bank.target.at[0, group].set(target),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(focus),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(focus),
        accepted=bank.accepted.at[0, :, group].set(accepted),
        play_routes=play, save_routes=save)
    return state.replace(clues=bank), group


def weak_rank_two_supplier():
    """Keep the old weak W2/B2 source separate from its genuine positive clue.

    Returns:
        Real Alice boundary before the incoming Rank3 clue to Bob.
    """
    # GREEN101's actual source history supplies Bob's original8 Rank2. The
    # archive separately prescribes its weak W2/B2 meaning, rather than Play.
    game = established_supplier_test_support.rank_three_supplier_boundary(1)
    public = game.state.clues
    assert int(public.touched_card_ids[0, 4, 1]) == 8
    empty = records.empty(1, Topology.standard(3))
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    bank = empty.replace(**{name: getattr(public, name) for name in fields})
    bank = bank.replace(
        accepted=bank.accepted.at[0, :, 4].set(True),
        touch_masks=bank.touch_masks.at[0, :, 4, 1].set(jnp.uint32(2162688)),
        touch_strength=bank.touch_strength.at[0, :, 4, 1].set(jnp.uint8(1)),
        touch_dependencies=bank.touch_dependencies.at[0, :, 4, 1].set(
            provenance.card_bits(jnp.int32(8))))
    game.state = game.state.replace(clues=bank)
    established_supplier_test_support.declare_original_source_words(
        game, (8,), (2164802,))
    return game


def protected_blue_before_independent_white():
    """Build actual White1/Blue1 before supplying the original protected Blue2.

    Returns:
        Real Alice boundary with Bob5 old B2 and Cathy11 original blind W2.
    """
    # Both predecessor stacks are genuine successful plays. Fillers touch only
    # Alice's Ones, leaving Bob5 and Cathy's newest White2 originally unclued.
    game = scenario_support.Scenario(
        4, {0: (15, 22, 0, 5), 1: (20, 21, 1, 6),
            2: (3, 8, 23, 16), 3: (17, 2, 7, 12)}, draws=(24, 19, 14))
    for action in (4, 4, 28, 23):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[0, 0, 0, 1, 1]]
    assert assertion_support.card_location(game.state, 5) == (1, 0)
    assert assertion_support.card_location(game.state, 11) == (2, 3)
    assert not bool(game.state.literal_positive[0, 5])
    assert not bool(game.state.literal_positive[0, 11])
    allowed = ((jnp.uint32(2162688) >> jnp.arange(25, dtype=jnp.uint32)) & 1)
    game.authority = game.authority.replace(
        card_knowledge=game.authority.card_knowledge.at[0, 1, 0].set(
            allowed.astype(game.authority.card_knowledge.dtype)))
    game.state = game.state.replace(
        literal_masks=game.state.literal_masks.at[0, 5].set(jnp.uint32(2162688)))

    # Current records preserve B2 protection without attaching a W2 role to the
    # source's unprotected literal sibling. Whole-world guard rows are retired.
    old = records.empty_play_routes((1, 4))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(22), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(2097152),
        old.stage_roles.at[..., 0, 0].set(3),
        old.candidate_ids.at[..., 0, 0, 0].set(5), old.conditional)
    game.state, _ = append_original_group(
        game.state, routes, records.empty_save_routes((1, 4)), 1, 3, 0)
    refresh(game)
    return game


def refocus_two_original_prompts():
    """Keep both original Prompt candidates before Bob's real Rank1 re-clue.

    Returns:
        Genuine Bob turn, original supplied Prompt group and frozen candidate IDs.
    """
    # Rank2 and Rank1 messages make the source's ordinary clues real. The old
    # Prompt itself remains an explicitly supplied component relationship.
    game = scenario_support.Scenario(
        2, {0: (20, 0, 2, 7, 12), 1: (1, 6, 11, 16, 21)})
    for action in (16, 15):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    public = game.state.clues
    empty = records.empty(1, Topology.standard(2))
    fields = ("count", "giver", "target", "kind", "value", "touched_card_ids")
    game.state = game.state.replace(
        clues=empty.replace(**{name: getattr(public, name) for name in fields}))
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    for slot, word in enumerate((1048577, 1025)):
        known = ((bits & jnp.uint32(word)) != 0).astype(game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, 0, slot].set(known))
        game.state = game.state.replace(
            literal_masks=game.state.literal_masks.at[0, slot].set(jnp.uint32(word)))
    old = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        old.identities.at[..., 0].set(1), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(1),
        old.stage_roles.at[..., 0, 0].set(2),
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray((1, 0), jnp.int32)),
        old.conditional)
    game.state, group = append_original_group(
        game.state, routes, records.empty_save_routes((1, 2)), 5, 1, 1)
    refresh(game)
    filler = game.advance(11)
    assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
    assert int(game.authority.cur_player_idx[0].argmax()) == 1
    return game, group, game.state.clues.play_routes.candidate_ids[0, :, group]


def _declare_prefix_unaries(game):
    """Align the source's literal Rank2 premises without claiming admission.

    Args:
        game: Real Red1/Green1 boundary containing originals2 and3.
    """
    # The first broad literal still permits B2. A separate prior-safe identity
    # record below, rather than this input setter, must exclude that identity.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    for slot, (original, word) in enumerate(((2, 2099202), (3, 2050))):
        known = ((bits & jnp.uint32(word)) != 0).astype(game.authority.card_knowledge.dtype)
        game.authority = game.authority.replace(
            card_knowledge=game.authority.card_knowledge.at[0, 0, slot].set(known),
            ranks_revealed=game.authority.ranks_revealed.at[0, 0, slot, 1].set(1))
        game.state = game.state.replace(
            literal_masks=game.state.literal_masks.at[0, original].set(jnp.uint32(word)),
            literal_positive=game.state.literal_positive.at[0, original].set(True))


def _retain_prior_safe_identity(game):
    """Declare the previously established safe identity as nonpositive history.

    Args:
        game: Genuine board with the source's separately supplied old unaries.

    Returns:
        Original Prompt ordinal whose actual public retirement is tested later.
    """
    # This fixture already assumes an established safe R2/G2 prefix. The current
    # component stores that prior identity explicitly; it does not claim that
    # arbitrary frozen prefix readers can be reconstructed after expiry.
    old = records.empty_play_routes((1, 2))
    prior = records.make_play_routes(
        old.identities.at[..., :2].set(jnp.asarray((1, 11), jnp.int8)),
        old.alive.at[..., :2].set(True), old.stage_identity_masks,
        old.stage_roles, old.candidate_ids, old.conditional)
    prior = prior.replace(retired=prior.retired.at[..., :2].set(True))
    game.state, _ = append_original_group(
        game.state, prior, records.empty_save_routes((1, 2)), 2, 1, 0)
    prompt = records.make_play_routes(
        old.identities.at[..., 0].set(2), old.alive.at[..., 0].set(True),
        old.stage_identity_masks.at[..., 0, 0].set(2),
        old.stage_roles.at[..., 0, 0].set(2),
        old.candidate_ids.at[..., 0, 0, :2].set(jnp.asarray((2, 3), jnp.int32)),
        old.conditional)
    game.state, group = append_original_group(
        game.state, prompt, records.empty_save_routes((1, 2)), 6, 0, 1)
    refresh(game)
    return group


def retired_safe_prefix_boundary(original_supplier):
    """Retire the same prior safe prefix through actual original/external Red2.

    Args:
        original_supplier: Reveal Alice3, or reveal Bob5's independent Red2.

    Returns:
        Actual returned boundary and the original retired Prompt group ordinal.
    """
    # Two real predecessor plays establish the board. The old safe identity and
    # Prompt are explicit component premises, matching the archive's setup.
    game = scenario_support.Scenario(
        2, {0: (0, 10, 11, 1, 12), 1: (1, 2, 6, 16, 21)},
        draws=(17, 22, 3, 8))
    for action in (5, 15, 5):
        selected = game.advance(action)
        assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert game.authority.fireworks.sum(-1).tolist() == [[1, 0, 1, 0, 0]]
    _declare_prefix_unaries(game)
    group = _retain_prior_safe_identity(game)
    assertion_support.assert_card_facts(game.state, 0, 2, literal=2099202, support=2050)
    if original_supplier:
        filler = game.advance(4)
        assert filler.capacity_overflow.tolist() == filler.unresolved.tolist() == [False]
        assert assertion_support.card_location(game.state, 3) == (0, 1)
    original = 3 if original_supplier else 5
    action = 6 if original_supplier else 5
    before = game.evaluate((action,))
    selected = game.advance(action)
    for name in ("follows", "violations", "capacity_overflow", "unresolved"):
        assert getattr(selected, name).tolist() == getattr(before, name)[:, 0].tolist()
    assert selected.capacity_overflow.tolist() == selected.unresolved.tolist() == [False]
    assert int(game.state.revealed_identities[0, original]) == 1
    assert game.authority.fireworks.sum(-1).tolist() == [[2, 0, 1, 0, 0]]
    return game, group


@partial(jax.jit, static_argnames=("diagnostics",))
def component_facts(state, dead, playable, *, diagnostics=False):
    """Project declared records through native base, scope and role consumers.

    Args:
        state: Explicit current component records, with no physical-history claim.
        dead: Supplied public Trash identity word for this local component.
        playable: Supplied next-rank identity word for this local component.
        diagnostics: Request certified possible roles instead of shared duties.

    Returns:
        Original base facts and observer-zero identity, role and response words.
    """
    # The component inputs are fixed before any deduction. Native consumers
    # decide which identities remain while separately retiring useful duties.
    players = state.hand_card_ids.shape[1]
    base = knowledge._base_facts(state, jnp.arange(players)[None])
    cards = state.hand_card_ids[0].reshape(-1)
    words, proof = base.raw[0, 0], base.dependencies[0, 0]
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    capacity = capacity - ((dead >> jnp.arange(25, dtype=jnp.uint32)) & 1).astype(jnp.int32)
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], words, words,
        base.positive[0, 0], base.strong[0, 0], proof,
        jnp.ones_like(cards, jnp.bool_), jnp.ones_like(cards, jnp.bool_), capacity,
        dead, playable, provenance.card_bits(cards))
    support, dependencies, sources = scope_records.advance(words, proof, state.clues, 0, 0, scope)
    roles, ready, _ = scope_records.project_clues(
        support, dependencies, sources, state.clues, 0, 0, scope,
        diagnostics=diagnostics)
    good = support & base.positive[0, 0] & ~dead
    roles, ready = role_projection.finish(roles, ready, support, good, playable, dead)
    return base, support, roles, ready
