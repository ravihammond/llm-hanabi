"""Declare original observation premises without claiming public clue admission."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import (
    knowledge, matching, observed_sources, provenance, records, scope_records,
)
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import scenario_support


_prepare_ready = jax.jit(knowledge.prepare_ready, static_argnames=("topology",))


class ObservationCase(NamedTuple):
    """Keep one original clue and its independent, observer-safe card inputs."""

    bank: object
    scope: object
    support: jax.Array
    dependencies: jax.Array


def observation_case():
    """Arrange the archived hidden candidate before one visible Red1.

    Returns:
        Native original records and separately declared current scope premises.
    """
    # Alice's first three unknown originals may each be R1, R2 or R3. Bob's
    # visible focus5 is R2 and visible supplier6 is R1; neither is Alice's card.
    cards = jnp.arange(10, dtype=jnp.int32)
    raw = jnp.asarray((7, 7, 7, 8, 16, 2, 1, 128, 256, 512), jnp.uint32)
    hidden = cards < 5
    capacity = jnp.asarray((3, 2, 2, 2, 1) * 5, jnp.int32)
    capacity -= jnp.asarray((1, 1, 0, 0, 0, 0, 0, 1, 1, 1) + (0,) * 15)
    physical = matching.support(raw, hidden, capacity)
    assert bool(physical.feasible)
    # Grounded contains the ordinary answer for concealed originals. Their
    # actual faces never enter this observer's supplied knowledge or readers.
    words = jnp.where(hidden, physical.masks, raw)
    scope = scope_records.ScopeInputs(
        cards, jnp.full(50, -1, jnp.int32), raw, words,
        jnp.zeros(10, jnp.uint32), jnp.zeros(10, jnp.bool_),
        jnp.zeros((10, 2), jnp.uint32), hidden, hidden, capacity,
        jnp.uint32(0), jnp.uint32(1082401), provenance.card_bits(cards))
    return ObservationCase(_observation_bank(), scope, words,
                           jnp.zeros((10, 2), jnp.uint32))


def _observation_bank():
    """Store the supplied conditional Red1 window before original focus5 Red2.

    Returns:
        The current clue bank, with evidence retained only for observer Alice.
    """
    # These are original component premises. No accepted clue or ready result
    # is fabricated as the outcome of a selected public move.
    bank = records.empty(1, Topology.standard(2))
    routes = records.empty_play_routes(())
    routes = records.make_play_routes(
        routes.identities.at[0].set(1), routes.alive.at[0].set(True),
        routes.stage_identity_masks.at[0, 0].set(1),
        routes.stage_roles.at[0, 0].set(3),
        routes.candidate_ids.at[0, 0, :2].set(jnp.asarray((2, 6))),
        routes.conditional.at[0, 0].set(True))
    stored = jax.tree.map(lambda table, value: table.at[0, 0, 0].set(value),
                          bank.play_routes, routes)
    return bank.replace(
        count=bank.count.at[0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 0, 0].set(5),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=stored)


@partial(jax.jit, static_argnames=("diagnostics",))
def collect_observation(case, *, diagnostics=False):
    """Run the real visible-source producer on the declared original premises.

    Args:
        case: Original accepted group and independently prepared card inputs.
        diagnostics: Request the inspection profile instead of strict proofs.

    Returns:
        Produced identity words and, by default, strict source-proof provenance.
    """
    # Both profiles use the production producer. The fixture supplies original
    # premises rather than annotations or a second implementation of the rule.
    return observed_sources.collect(case.support, case.dependencies, case.bank,
                                    0, 0, case.scope, diagnostics=diagnostics)


def retain_group(case, routes, *, focus=5, group=0, observer=0, saves=None):
    """Retain one declared original group without supplying its conclusions.

    Args:
        case: Current component input and original-card registry.
        routes: Explicit Play alternatives for this one original clue.
        focus: Original stable focus ID shared by those alternatives.
        group: Chronological original group slot to populate.
        observer: Observer whose independent notebook retains this premise.
        saves: Optional stage-free original Save alternatives.

    Returns:
        Component inputs containing the supplied group and unchanged card facts.
    """
    # Each observer reads their own original alternatives. Sharing a physical
    # card geometry does not copy another observer's accepted explanation.
    bank = case.bank
    stored = jax.tree.map(lambda old, new: old.at[0, observer, group].set(new),
                          bank.play_routes, routes)
    save_rows = bank.save_routes
    if saves is not None:
        save_rows = jax.tree.map(
            lambda old, new: old.at[0, observer, group].set(new), save_rows, saves)
    return case._replace(bank=bank.replace(
        count=bank.count.at[0].set(jnp.maximum(bank.count[0], group + 1)),
        focus_card_ids=bank.focus_card_ids.at[0, observer, group].set(focus),
        accepted=bank.accepted.at[0, observer, group].set(True),
        play_routes=stored, save_routes=save_rows))


def reorder_originals(case, order):
    """Move original cards and their independent facts together between slots.

    Args:
        case: Original observer component before a declared hand movement.
        order: Current-card positions in the new requested slot order.

    Returns:
        The same original evidence aligned with its new physical hand positions.
    """
    # Only current-card arrays move. Original group memberships and their IDs
    # stay fixed, so a new card cannot silently become a former candidate.
    order = jnp.asarray(order, jnp.int32)
    scope = case.scope
    names = ("cards", "raw", "ground", "positive", "strong",
             "original_dependencies", "hidden", "owned", "bits")
    scope = scope._replace(**{name: getattr(scope, name)[order] for name in names})
    return case._replace(scope=scope, support=case.support[order],
                         dependencies=case.dependencies[order])


def component_game(case=None, *, hidden_swap=False):
    """Produce canonical facts from declared original records and literal inputs.

    Args:
        case: Optional independently declared original observation premises.
        hidden_swap: Exchange Alice's actual hidden R2/R3, preserving all counts.

    Returns:
        Physically consistent scenario with actual production-derived ready facts.
    """
    # The old observation sources supply their original relationship and unary
    # premises directly. This boundary claims no public clue admission history.
    case = observation_case() if case is None else case
    own = (0, 2, 1, 3, 4) if hidden_swap else (0, 1, 2, 3, 4)
    game = scenario_support.Scenario(2, {0: own, 1: (1, 0, 7, 8, 9)})
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    allowed = ((case.scope.raw[..., None] & bits) != 0).reshape((1, 2, 5, 25))
    game.authority = game.authority.replace(
        card_knowledge=allowed.astype(game.authority.card_knowledge.dtype))
    bank = case.bank.replace(giver=case.bank.giver.at[0, 0].set(0),
        target=case.bank.target.at[0, 0].set(1),
        kind=case.bank.kind.at[0, 0].set(1), value=case.bank.value.at[0, 0].set(1),
        touched_card_ids=case.bank.touched_card_ids.at[0, 0, 0].set(5))
    state = game.state.replace(clues=bank,
        literal_masks=game.state.literal_masks.at[0, :10].set(case.scope.raw))

    # The actual shared calculation must derive every support, role and ready
    # word; neither a supplied expected cache nor a diagnostic result feeds it.
    prepared = _prepare_ready(state, game.authority, Topology.standard(2))
    assert prepared.unresolved.tolist() == [False]
    game.state = state.replace(ready=prepared.ready, unresolved=prepared.unresolved)
    return game


@jax.jit
def observations_for_all(state, authority):
    """Read separate SELF certificates for both genuine current observer scopes.

    Args:
        state: Native original evidence and current-card registry.
        authority: Physically consistent boundary with concealed faces masked by production.

    Returns:
        Actual produced SELF source certificates, keeping both observer columns.
    """
    # The same shared preparation used by canonical inspection owns masking.
    # A second observer's empty explanation never enters the first one's group.
    context = knowledge.prepare_context(state, authority, Topology.standard(2))
    return knowledge.observed_self(context, state.clues)
