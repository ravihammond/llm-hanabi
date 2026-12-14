"""Declare native original supplier groups for duplicate component contracts."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rl.conventions.h_group import knowledge, provenance, records, scope_records
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_SUPPORT, PROJECT_DUPLICATES,
)


BASE_FACTS = jax.jit(knowledge._base_facts)
COHORT_SCOPE = jax.jit(knowledge._cohort_scope)
PROJECT_CLUES = jax.jit(scope_records.project_clues, static_argnames=("include_guarantees",))


class OriginalDuplicateResult(NamedTuple):
    """Keep current producer answers beside their original supplier provenance.

    Attributes:
        support: Actual current ordinary and retained identity words.
        proof: Dependencies of those original identity restrictions.
        sources: Current original supplier certificates.
        roles: Current named card roles, independently produced from records.
        guarantee: Useful identities common to each accepted local group.
        dependencies: Original-card evidence for each useful group guarantee.
        cohort: Actual qualified useful-card minima and original evidence.
        duplicate: Actual duplicate words for every current original card.
    """

    support: object
    proof: object
    sources: object
    roles: object
    guarantee: object
    dependencies: object
    cohort: object
    duplicate: object


def append_supplier_group(state, candidates, *, masks=(1,), role=2):
    """Declare one original group with its complete supplier window.

    Args:
        state: Current original component state before the supplied group.
        candidates: Original stable IDs in the unchanged response order.
        masks: Required singleton supplier identity for each local alternative.
        role: Current existing Play1, Prompt2 or Finesse3 stage kind.

    Returns:
        Immutable state carrying these native original alternatives.
    """
    # Original5 is the separate fixed focus. Different masks describe local
    # siblings in one group, never a product with another clue's alternatives.
    bank, group, count = state.clues, int(state.clues.count[0]), len(masks)
    empty = records.empty_play_routes((1, 2))
    routes = records.make_play_routes(
        empty.identities.at[..., :count].set(3),
        empty.alive.at[..., :count].set(True),
        empty.stage_identity_masks.at[..., :count, 0].set(jnp.asarray(masks, jnp.uint32)),
        empty.stage_roles.at[..., :count, 0].set(role),
        empty.candidate_ids.at[..., :count, 0, :len(candidates)].set(
            jnp.asarray(candidates, jnp.int32)), empty.conditional)
    stored = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.play_routes, routes)
    bank = bank.replace(
        count=bank.count.at[0].add(1), accepted=bank.accepted.at[0, :, group].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(5), play_routes=stored)
    return state.replace(clues=bank)


def project_original_groups(state, scope, observer=0, *, geometry=None,
                            initial_support=None):
    """Pass original group answers through the actual shared duplicate consumer.

    Args:
        state: Native original records supplied as independent component inputs.
        scope: Original unary knowledge, physical counts and source provenance.
        observer: Actual original observer whose accepted group is being read.
        geometry: Optional prepared positions for the same original records.
        initial_support: Optional scoped words after permitted visible grounding.

    Returns:
        Current local meanings, useful guarantees and published duplicates.
    """
    # Every original group is read in chronology. The production reducer keeps
    # local alternatives together without selecting cross-clue interpretations.
    support = scope.raw if initial_support is None else initial_support
    support, proof, sources = scope_records.advance(
        support, scope.original_dependencies, state.clues, 0, observer, scope,
        geometry=geometry)
    concealed = scope.hidden & (scope.cards >= 0)
    physical = FIND_SUPPORT(support, concealed, scope.capacity)
    assert bool(physical.feasible)
    physical_support = jnp.where(concealed, physical.masks, support)
    roles, _, _, guaranteed, evidence = PROJECT_CLUES(
        support, proof, sources, state.clues, 0, observer, scope,
        include_guarantees=True, geometry=geometry)
    # The production qualifier keeps dead originals in physical support while
    # admitting only entirely live mandatory cards to the useful minimum.
    cohort = COHORT_SCOPE(physical_support, proof,
        jnp.arange(scope.cards.size, dtype=jnp.int32), concealed, scope)
    assert bool(cohort.feasible)
    duplicate = PROJECT_DUPLICATES(
        support=physical_support, raw=scope.raw, ground=scope.ground,
        positive=scope.positive, strong=scope.strong, dependencies=proof,
        card_bits=scope.bits, hidden=scope.hidden, owned=scope.owned,
        capacity=scope.capacity, dead=scope.dead,
        source_masks=sources.masks, source_dependencies=sources.dependencies,
        required_mask=cohort.mask, cohort_dependencies=cohort.dependencies,
        reserved_mask=guaranteed, reserved_dependencies=evidence)
    return OriginalDuplicateResult(physical_support, proof, sources, roles,
                                   guaranteed, evidence, cohort, duplicate)


def read_original_source_scope(state, cards, positions, capacity, live, hidden):
    """Read native source evidence while retaining its original card coordinates.

    Args:
        state: Current literal ledger and independently accepted native records.
        cards: Stable IDs, with minus1 for absent original positions.
        positions: Corresponding positions in the flattened current hand registry.
        capacity: Original remaining physical copies for all identities.
        live: Publicly useful identity word, before source qualification.
        hidden: Which supplied positions belong to the concealed modeled hand.

    Returns:
        Current scope built from actual accepted facts and literal knowledge.
    """
    # Read all observer rows together, then retain only observer zero's current
    # inputs. A visible original remains outside that observer's useful cohort.
    base = BASE_FACTS(state, jnp.asarray(((0, 1),), jnp.int32))
    valid = cards >= 0
    hidden = valid & jnp.asarray(hidden, jnp.bool_)
    ground = jnp.where(valid, state.literal_masks[0, jnp.maximum(cards, 0)], 0)
    return scope_records.ScopeInputs(
        cards, state.revealed_identities[0], base.raw[0, 0, positions], ground,
        base.positive[0, 0, positions], base.strong[0, 0, positions],
        base.dependencies[0, 0, positions], hidden, hidden,
        jnp.asarray(capacity, jnp.int32), jnp.uint32(((1 << 25) - 1) ^ live),
        jnp.uint32(1), provenance.card_bits(cards))


def five_original_source_state(original_domains, replacement):
    """Declare the original five-candidate Prompt in observer one's native row.

    Args:
        original_domains: One original five-position unary control, using A/B/AB.
        replacement: Replace current original41 with new ID49 when True.

    Returns:
        Native current state, current stable IDs and the five original IDs.
    """
    # A and B are two rank-one colors, so all six original ambiguous cards fit
    # the standard three-copy counts. The supplier OR replaces retired equality.
    originals = jnp.asarray((41, 38, 5, 12, 34), jnp.int32)
    cards = jnp.concatenate((originals.at[0].set(49) if replacement else originals,
                             jnp.asarray((1, 0), jnp.int32)))
    translated = {1: 1, 2: 32, 3: 33}
    words = jnp.asarray(tuple(translated[word] for word in original_domains)
                        + (2, 33), jnp.uint32)
    state = record_support.prepared_state(2)
    hands = jnp.full_like(state.hand_card_ids, -1)
    hands = hands.at[0, 0].set(cards[:5]).at[0, 1, :2].set(cards[5:])
    bank = state.clues
    old = bank.play_routes
    routes = records.make_play_routes(
        old.identities.at[0, 1, 0, 0].set(1),
        old.alive.at[0, 1, 0, 0].set(True),
        old.stage_identity_masks.at[0, 1, 0, 0, 0].set(1),
        old.stage_roles.at[0, 1, 0, 0, 0].set(2),
        old.candidate_ids.at[0, 1, 0, 0, 0].set(originals), old.conditional)
    bank = bank.replace(
        count=bank.count.at[0].set(1), accepted=bank.accepted.at[0, 1, 0].set(True),
        giver=bank.giver.at[0, 0].set(0), target=bank.target.at[0, 0].set(1),
        focus_card_ids=bank.focus_card_ids.at[0, 1, 0].set(1),
        touched_card_ids=bank.touched_card_ids.at[0, 0, 0].set(1), play_routes=routes)
    state = state.replace(
        hand_card_ids=hands, literal_masks=state.literal_masks.at[0, cards].set(words),
        clues=bank)
    return state, cards, originals


def five_original_source_scope(state, cards, observer):
    """Read one observer's actual accepted facts in the two concealed hands.

    Args:
        state: Native original touch records and current card registry.
        cards: Current stable IDs, preserving the original unsorted hand order.
        observer: Original observer zero or one, whose facts stay independent.

    Returns:
        Production's unary facts and aligned current source component inputs.
    """
    # Observer zero has the same literals without the accepted original Prompt.
    # A missing41 cannot transfer its response membership to replacement49.
    base = BASE_FACTS(state, jnp.asarray(((observer,),), jnp.int32))
    raw = base.raw[0, 0, :7]
    owned = jnp.arange(7) < 5 if observer == 1 else jnp.arange(7) >= 5
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], raw, state.literal_masks[0, cards],
        base.positive[0, 0, :7], base.strong[0, 0, :7],
        base.dependencies[0, 0, :7], jnp.ones(7, jnp.bool_), owned,
        jnp.asarray((3, 2, 0, 0, 0, 3) + (0,) * 19, jnp.int32),
        jnp.uint32(0), jnp.uint32(33), provenance.card_bits(cards))
    return base, scope
