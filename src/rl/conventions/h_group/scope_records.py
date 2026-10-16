"""Read accepted groups in chronology inside one temporary numerical scope."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import clue_sources, duplicates, provenance, role_projection, support_lanes, support_rules


class ScopeInputs(NamedTuple):
    """Collect immutable premises for a single observer and modeled owner."""

    cards: jax.Array
    revealed: jax.Array
    raw: jax.Array
    ground: jax.Array
    positive: jax.Array
    strong: jax.Array
    original_dependencies: jax.Array
    hidden: jax.Array
    owned: jax.Array
    capacity: jax.Array
    dead: jax.Array
    playable: jax.Array
    bits: jax.Array


def group_at(bank, game, observer, group):
    """Read one original group without broadcasting its bank over all scopes."""
    # Gathering inside a worker keeps the live route workspace bounded by tiles.
    def read(value):
        """Select the same original observer/group from each declared field."""
        # All route leaves share these three leading retained-record axes.
        return value[game, observer, group]

    return (jax.tree.map(read, bank.play_routes),
            jax.tree.map(read, bank.save_routes),
            bank.focus_card_ids[game, observer, group],
            bank.accepted[game, observer, group])


def views(routes, saves, focus, support, proof, scope):
    """Use one shared lane projection for support, roles and conditions.

    Args:
        routes: One original group's Play alternatives.
        saves: Its separate Save alternatives.
        focus: Original stable focus ID.
        support: Shared current-card identity domains.
        proof: Dependencies of those domains.
        scope: Immutable observer and modeled-owner premises.

    Returns:
        The group's ten lane views in original Play-then-Save order.
    """
    # No consumer selects a convenient interpretation from another consumer.
    return support_lanes.group_views(
        routes, saves, focus, scope.cards, scope.revealed, support, proof, scope.strong,
        scope.hidden, scope.capacity, scope.dead, scope.playable)


def _reader_dependencies(routes, focus, proof, scope):
    """Retain the original readers responsible for a group's unary consequence."""
    # A passed cursor changes response order but does not erase earlier evidence.
    positions = jnp.arange(routes.candidate_ids.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> positions) & 1) != 0
    original = routes.candidate_ids
    readers = jnp.any((original[..., None] == scope.cards) & enabled[..., None]
                      & (original[..., None] >= 0), axis=(0, 1, 2))
    readers |= (scope.cards == focus) & (focus >= 0)
    return provenance.card_bits(focus) | provenance.union(jnp.where(readers[:, None], proof, 0), 0)


def join_clues(support, proof, bank, game, observer, scope):
    """Meet each original group's union before reading the next clue group."""
    # Alternatives join inside one group; independent groups never multiply.
    def join(index, current):
        """Apply one chronological group's necessary unary consequences."""
        # An empty local interpretation supplies no fabricated contradiction fix.
        words, evidence = current
        routes, saves, focus, accepted = group_at(bank, game, observer, index)
        local = views(routes, saves, focus, words, evidence, scope)
        possible = local.possible & accepted
        union = provenance.union(jnp.where(possible[:, None], local.domains, 0), 0)
        narrowed = words & union
        changed = possible.any() & (narrowed != 0) & (narrowed != words)
        dependency = _reader_dependencies(routes, focus, evidence, scope)
        return (jnp.where(changed, narrowed, words),
                evidence | jnp.where(changed[:, None], dependency, 0))

    return jax.lax.fori_loop(0, jnp.minimum(bank.count[game], 64), join, (support, proof))


def certify_clues(support, proof, bank, game, observer, scope):
    """Collect independent supplier identities from the same retained records."""
    # Separate proofs may establish the same identity without sharing targets.
    def certify(index, current):
        """Keep each group's certificate under its own original readers."""
        # Rejected groups cannot certify identities even if physical cards fit.
        routes, saves, focus, accepted = group_at(bank, game, observer, index)
        candidate = clue_sources.group_proofs(
            routes, saves, focus, scope.cards, scope.revealed, scope.raw, support,
            scope.ground, proof, scope.hidden, scope.owned,
            scope.original_dependencies, scope.playable)
        candidate = candidate._replace(masks=jnp.where(accepted, candidate.masks, 0))
        return clue_sources.choose(current, candidate)

    return jax.lax.fori_loop(
        0, jnp.minimum(bank.count[game], 64), certify, clue_sources.empty(support.shape[0]))


# All preparation and candidate paths share this scalar scope program. Keeping
# its trace reusable avoids rebuilding the same group loops for every caller.
@jax.jit
def advance(support, proof, bank, game, observer, scope):
    """Apply the shared count, group and independent-certificate phase order."""
    # A source certificate follows the group joins and remains separate evidence.
    support, proof = support_rules.advance(
        support, proof, scope.strong, scope.hidden, scope.capacity, scope.dead, scope.bits)
    support, proof = join_clues(support, proof, bank, game, observer, scope)
    sources = certify_clues(support, proof, bank, game, observer, scope)
    support, proof = clue_sources.apply(support, proof, sources)
    return support, proof, sources


def window_readers(support, sources, scope):
    """Keep original outer-hidden response windows independent of SELF counts."""
    # Established Play/Prompt identities may cross only permitted reader frames.
    outer = scope.hidden & ~scope.owned
    words = jnp.where(outer, scope.raw & scope.ground, support)
    concealed = provenance.union(jnp.where(scope.owned[:, None], scope.bits, 0), 0)
    safe = sources.established & ~provenance.intersects(sources.readers, concealed)
    return words & jnp.where(outer & safe, sources.masks, jnp.uint32((1 << 25) - 1))


def _project_group(index, current, support, proof, bank, game,
                   observer, scope, original, qualified, diagnostics, include_guarantees):
    """Read one group's laws and useful guarantees from the same local lanes.

    Args:
        index: Original chronological clue group.
        current: Accumulated laws plus separate group and side source packets.
        support: Shared scoped card identities.
        proof: Existing scoped semantic reader dependencies.
        bank: Retained original clue groups.
        game: Original physical game index.
        observer: Actual observer reading this scope.
        scope: Immutable masked reader premises.
        original: Original safe conditional-window words.
        qualified: Original supplier qualifications prepared once per scope.
        diagnostics: Existing static choice of requested display projection.
        include_guarantees: Static request for the private supplier packet.

    Returns:
        Three law fields, plus separate group and side packets when requested.
    """
    # Current compatibility and original stage lookup are shared by every law.
    roles, ready, conditions = current[:3]
    routes, saves, focus, accepted = group_at(bank, game, observer, index)
    local = views(routes, saves, focus, support, proof, scope)
    outer = scope.hidden & ~scope.owned & (scope.cards != focus)
    windows = jnp.where(outer[None], original[None], local.domains)
    possible = local.possible & accepted
    if diagnostics:
        extra_roles, extra_ready = role_projection.group_diagnostics(
            routes, saves, focus, scope.cards, support, local.domains,
            possible, local.certified, windows, scope.playable)
    else:
        rows = role_projection._group_rows(
            routes, saves, focus, scope.cards, local.domains, possible,
            windows, scope.playable)
        extra_roles, extra_ready = role_projection._laws_from_rows(
            rows[:2], scope.cards == focus, support, local.domains, possible)
        if include_guarantees:
            word, evidence = role_projection._group_guarantee(
                routes, saves, focus, possible, rows[2], qualified, scope)
            collective = role_projection._merge_group_guarantee(current[3:5], word, evidence)
            active = accepted & (jnp.any(routes.alive) | jnp.any(saves.alive))
            side = duplicates._merge_reserved_group(
                current[5:7], bank.side_reserved_masks[game, observer, index],
                bank.side_reserved_dependencies[game, observer, index], active, scope)
    extra_conditions = role_projection.group_condition_words(
        routes, saves, focus, scope.cards, support, local.domains, possible,
        windows, scope.dead)
    if not diagnostics:
        extra_conditions = jnp.any(extra_conditions != 0, axis=-1)
    # A newer focused Play replaces old response labels, while the original
    # stage constraints and other candidates keep their independent meanings.
    replaced = jnp.where(scope.cards == focus, extra_roles[:, 0], 0)
    roles = roles.at[:, 1:3].set(roles[:, 1:3] & ~replaced[:, None])
    ready = ready.at[:, 1:3].set(ready[:, 1:3] & ~replaced[:, None])
    result = roles | extra_roles, ready | extra_ready, conditions | extra_conditions
    return result + collective + side if include_guarantees else result


def project_clues(support, proof, sources, bank, game, observer, scope, *,
                  diagnostics=False, include_guarantees=False):
    """Reduce original groups into semantic permissions or requested diagnostics.

    Args:
        support: Shared supported current-card identities [C].
        proof: Dependencies of those original shared domains [C,2].
        sources: Independent source certificates for original window readers.
        bank: Immutable retained clue groups.
        game: Original game index.
        observer: Original observer seat.
        scope: Current masked observer/owner premises.
        diagnostics: Static request for certified meanings and full paired words.
        include_guarantees: Static semantic request for the private supplier packet.

    Returns:
        Roles, responses and conditions. The guarantee profile also returns a
        combined side/group word and its per-identity dependencies [25,2].
    """
    # Role-only and display callers retain three outputs. Only final knowledge
    # preparation asks for the compact packet beside the same original views.
    include_guarantees = include_guarantees and not diagnostics
    condition_shape = support.shape * 2 if diagnostics else support.shape
    condition_dtype = jnp.uint32 if diagnostics else jnp.bool_
    initial = (jnp.zeros((support.shape[0], 6), jnp.uint32),
               jnp.zeros((support.shape[0], 3), jnp.uint32),
               jnp.zeros(condition_shape, condition_dtype))
    qualified = ()
    if include_guarantees:
        qualified = role_projection._group_supplier_inputs(proof, sources, scope)
        empty_packet = (jnp.uint32(0), jnp.zeros((25, 2), jnp.uint32))
        # Keep GROUP and SIDE reductions separate throughout this one visit.
        # Their final merge below retains the original global SIDE-first order.
        initial += empty_packet + empty_packet
    original = window_readers(support, sources, scope)

    def project(index, current):
        """Share each group's current lanes without another scope traversal."""
        # Worker-local arrays remain temporary, in the same chronological loop.
        return _project_group(index, current, support, proof, bank, game,
                              observer, scope, original, qualified, diagnostics,
                              include_guarantees)

    result = jax.lax.fori_loop(0, jnp.minimum(bank.count[game], 64), project, initial)
    if not include_guarantees:
        return result
    # Finish every SIDE proof before merging GROUP proofs, so chronological
    # interleaving cannot displace an equally short SIDE reader set.
    reserved = role_projection._merge_group_guarantee(result[5:7], *result[3:5])
    return result[:3] + reserved
