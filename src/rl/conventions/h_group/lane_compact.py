"""Carry only adjustable lane words through stage closure and the group join."""

import jax
import jax.numpy as jnp

from . import lane_closure, lane_stages, support_lanes, workers


def _save(save, focus, cards, revealed, support, stages, original):
    """Condition a stage-free original Save in the same compact card frame.

    Args:
        save: One retained stage-free Save alternative.
        focus: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        stages: Shared inverse position map for this scope's concealed
            workspace.
        original: Prepared immutable focus and route geometry for the original
            group.

    Returns:
        A compact Save lane with focus compatibility and no supplier stages.
    """

    # Keep each Save as its own focus-only alternative beside the original Play
    # lanes.
    words, possible = lane_stages.focus_words(
        save.identities,
        save.alive,
        focus,
        cards,
        revealed,
        support,
        stages,
        original,
    )
    return support_lanes.LaneView(words, possible, jnp.bool_(True))


def _close(words, possible, certified, cards, geometry):
    """Execute all four closures without an intervening full-card scatter.

    Args:
        words: Mutable identity words at the prepared adjustable positions.
        possible: Whether this original alternative remains compatible with its
            readers.
        certified: Whether this alternative has sufficient local supplier
            certificates.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        geometry: Shared adjustable positions, capacity words and fixed visible
            donor facts.

    Returns:
        Compact closed words with compatibility and certificate flags.
    """

    # Stage restriction has already checked omitted visible focus/prefix words.
    # Remaining external useful-copy conflicts are checked in every strong pass.
    words, possible = lane_closure.close_words(words, possible, geometry)
    safe = jnp.minimum(geometry.indices, cards.shape[0] - 1)
    occupied = geometry.valid & (cards[safe] >= 0)
    possible &= jnp.all(~occupied | (words != 0))
    return support_lanes.LaneView(words, possible, certified & possible)


def _gpu_views(routes, saves, focus, cards, revealed, support, playable,
               original, stages, closure):
    """Condition the ten original meanings before one fused GPU calculation.

    Args:
        routes: Prepared Play program for this observer.
        saves: Stage-free Save alternatives.
        focus: Stable card ID of the original focus.
        cards: Current hand positions.
        revealed: Public reveal ledger.
        support: Identity words before this clue.
        playable: Publicly playable ranks.
        original: Prepared immutable group geometry.
        stages: Shared adjustable slot map.
        closure: Physical counts and fixed donors for the current scope.

    Returns:
        Closed lane words before the shared evidence projection.
    """
    # Read the focus with the same public-reveal and hidden-hand rules as
    # the ordinary path. The kernel needs only the compact resulting words.
    from . import lane_kernel

    identities = jnp.concatenate((routes.identities, saves.identities))
    alive = jnp.concatenate((routes.alive, saves.alive))
    words, possible = jax.vmap(
        lane_stages.focus_words, in_axes=(0, 0) + (None,) * 6)(
            identities, alive, focus, cards, revealed, support, stages, original)
    geometry = original.routes
    safe = jnp.minimum(closure.indices, cards.shape[0] - 1)
    occupied = closure.valid & (cards[safe] >= 0)
    return lane_kernel.close(lane_kernel.Inputs(
        words, possible, support, stages.slots, playable,
        routes.stage_identity_masks, routes.stage_words, routes.window_words,
        geometry.positions, geometry.flags, geometry.wait_masks,
        geometry.wait_sources, closure.hidden, closure.strong, occupied,
        closure.capacity_words, closure.external_once, closure.external_twice,
        closure.dead))


@jax.jit
def views(
    routes,
    saves,
    focus,
    cards,
    revealed,
    support,
    playable,
    lookup,
    original,
    stages,
    closure,
):
    """Return ten local alternatives with only their two hidden hands retained.

    Args:
        routes: The original group's five retained Play alternatives.
        saves: The original group's five retained stage-free Save alternatives.
        focus: Original focus stable card ID, or -1 for an unused group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity ledger indexed by stable card ID [50].
        support: Current shared identity words [C] before this local deduction.
        playable: Packed identities currently available for a safe response.
        lookup: Optional stable-ID-to-position-plus-one table; zero means
            absent.
        original: Prepared immutable focus and route geometry for the original
            group.
        stages: Shared inverse position map for this scope's concealed
            workspace.
        closure: Shared capacities and fixed visible donors for this scope.

    Returns:
        Ten compact lane views in the original Play-then-Save order.
    """

    # Restrict every original meaning separately and close them with the same
    # shared premises.
    route_geometry = None if original is None else original.routes
    if (workers.parallel_tiles() and hasattr(routes, "stage_words")
            and route_geometry is not None and route_geometry.wait_masks is not None
            and route_geometry.wait_sources is not None
            and route_geometry.positions.shape == (5, 4, 4)
            and cards.shape == (20,) and stages.indices.shape == (8,)):
        local = _gpu_views(routes, saves, focus, cards, revealed, support, playable,
                           original, stages, closure)
    else:
        play = jax.vmap(
            lane_stages.restrict_words, in_axes=(0,) + (None,) * 8 + (0,)
        )(routes, focus, cards, revealed, support, playable, lookup, stages,
          original, route_geometry)
        save = jax.vmap(_save, in_axes=(0,) + (None,) * 6)(
            saves, focus, cards, revealed, support, stages, original
        )
        provisional = jax.tree.map(
            lambda a, b: jnp.concatenate((a, b), 0), play, save
        )
        local = jax.vmap(_close, in_axes=(0, 0, 0, None, None))(
            *provisional, cards, closure
        )
    # Publish through the same evidence rule as full scopes, after all original
    # connector assumptions have passed their compatibility checks.
    indices = jnp.minimum(stages.indices, cards.shape[0] - 1)
    focus_here = stages.valid & (cards[indices] == focus) & (focus >= 0)
    words = jnp.where(stages.valid, support[indices], 0)
    return support_lanes.export_view(
        local, words, focus_here, routes.evidence_allowed
    )


def meet(local, support, proof, dependency, accepted, stages):
    """Join compact alternatives before publishing one full-scope update.

    Args:
        local: Ten compact lane views in original Play-then-Save order.
        support: Current shared identity words [C] before this local deduction.
        proof: Original reader dependency pairs [C, 2] for the supplied words.
        dependency: Complete original-reader dependency pair for this group
            update.
        accepted: Whether this observer accepted the original clue group.
        stages: Shared inverse position map for this scope's concealed
            workspace.

    Returns:
        Full-scope support and proof after this chronological group
        contribution.
    """

    # Combine compatible alternatives first, then publish one nonempty
    # hidden-card update.
    possible = local.possible & accepted
    words = support[jnp.minimum(stages.indices, support.shape[0] - 1)]
    union = jax.lax.reduce(
        jnp.where(possible[:, None], local.domains, 0),
        jnp.uint32(0),
        jax.lax.bitwise_or,
        (0,),
    )
    narrowed = words & union
    changed = (
        stages.valid & possible.any() & (narrowed != 0) & (narrowed != words)
    )
    values = jnp.where(changed, narrowed, words)
    evidence = proof[jnp.minimum(stages.indices, support.shape[0] - 1)]
    evidence |= jnp.where(changed[:, None], dependency, 0)
    return (
        support.at[stages.indices].set(values, mode="drop"),
        proof.at[stages.indices].set(evidence, mode="drop"),
    )
