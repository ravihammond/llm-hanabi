"""Replace contradictory convention assumptions with existing physical knowledge."""

import jax
import jax.numpy as jnp


def clear(values, simplified):
    """Remove a semantic field in the scopes whose assumptions were withdrawn.

    Args:
        values: Semantic arrays beginning with the supplied scope axes.
        simplified: Boolean scope mask, broadcastable across those axes.

    Returns:
        The original field with simplified scopes cleared together.
    """
    # One scope decision applies to every trailing card, identity and proof.
    shape = simplified.shape + (1,) * (values.ndim - simplified.ndim)
    return jnp.where(simplified.reshape(shape), jnp.zeros_like(values), values)


def clear_sources(sources, simplified):
    """Withdraw whole supplier packets instead of leaving detached evidence.

    Args:
        sources: Aligned identity, dependency and qualification arrays.
        simplified: Scope decisions shared by every packet field.

    Returns:
        Packets with all evidence removed from simplified scopes.
    """
    # A cleared identity cannot retain a certificate for a later reader.
    return jax.tree.map(lambda value: clear(value, simplified), sources)


def close(scopes, observer_ids):
    """Include the modeled owners that depend on a simplified SELF scope.

    Args:
        scopes: Boolean decisions with game, observer and owner axes.
        observer_ids: Actual observer seats for the local observer columns.

    Returns:
        Decisions closed under the one-way SELF-to-owner dependency.
    """
    # Different observers never borrow one another's private calculations.
    games, columns = jnp.indices(observer_ids.shape)
    return scopes | scopes[games, columns, observer_ids][..., None]


def decisions(previous, failures, physical, observer_ids):
    """Choose semantic simplification while preserving physical failures.

    Args:
        previous: Scopes already simplified during this calculation.
        failures: Newly inconsistent observer/owner calculations.
        physical: Whether each game's ordinary physical frames are possible.
        observer_ids: Actual observer seats for the local observer columns.

    Returns:
        Scope decisions including every dependent owner of a simplified SELF.
    """
    # Only convention assumptions can be withdrawn. A physically impossible
    # input remains visible even when other scopes had already simplified.
    return close((previous | failures) & physical[:, None, None], observer_ids)


def _stage_replacement(values):
    """Withdraw one stage's support and evidence together when required.

    Args:
        values: Aligned support, proofs, certificates, Grounded, and scope flags.

    Returns:
        Grounded support and empty evidence for the simplified scopes.
    """
    # All source fields follow the same decision; no detached certificate can
    # survive the replacement and enter the next deduction pass.
    words, proof, sources, ground, simplified = values
    return (jnp.where(simplified[..., None], ground, words),
            clear(proof, simplified), clear_sources(sources, simplified))


def stage(words, proof, sources, inputs, simplified, physical, failures=False):
    """Carry a coherent scope through one existing deduction pass.

    Args:
        words: Current identity support for each queued scope.
        proof: Dependencies belonging to those identity words.
        sources: Aligned supplier certificates produced by the same pass.
        inputs: Original scope premises, including already-computed Grounded.
        simplified: Scope decisions retained from earlier passes.
        physical: Whether each game's ordinary physical frames are possible.
        failures: Optional failures reported by an existing matching calculation.

    Returns:
        Support, dependencies, certificates and persistent scope decisions.
    """
    # Detect cheap occupied-card contradictions before another scope imports
    # this stage. Collective impossibility stays with the existing final graph.
    failed = jnp.any((inputs.cards >= 0) & (words == 0), axis=-1)
    valid = physical.reshape(physical.shape + (1,) * (failed.ndim - 1))
    simplified = (simplified | failed | failures) & valid

    # Keep each owner's recovery decision next to its words. A batch-wide
    # conditional would make the host wait for the last healthy owner at
    # every barrier before deciding whether to launch the same selection.
    values = (words, proof, sources, inputs.ground, simplified)
    updated = _stage_replacement(values)
    return (*updated, simplified)


def ready(facts, simplified):
    """Withdraw cached convention claims for a candidate's simplified scopes.

    Args:
        facts: Original compact knowledge whose literal fields remain valid.
        simplified: Newly simplified observer/owner calculations.

    Returns:
        Compact knowledge with every affected convention claim withdrawn.
    """
    # Every candidate reader shares this packet, so a removed restriction
    # cannot survive indirectly as a role, useful promise or supplier demand.
    simplified |= facts.simplified
    receiver = facts.receiver
    if receiver is not None:
        # Grounded receiver history survives, while derived accepted-clue
        # reservations leave with the failed convention assumptions.
        receiver = receiver.replace(
            side_exclusions=clear(receiver.side_exclusions, simplified))
    return facts.replace(
        support_masks=jnp.where(simplified[..., None], facts.grounded_masks,
                                facts.support_masks),
        good_touch_masks=clear(facts.good_touch_masks, simplified),
        duplicated_masks=clear(facts.duplicated_masks, simplified),
        role_masks=clear(facts.role_masks, simplified),
        ready_masks=clear(facts.ready_masks, simplified),
        focus_plays=jax.tree.map(lambda masks: clear(masks, simplified), facts.focus_plays),
        condition_flags=clear(facts.condition_flags, simplified),
        useful_copy_guaranteed=clear(facts.useful_copy_guaranteed, simplified),
        required_masks=clear(facts.required_masks, simplified),
        simplified=simplified, receiver=receiver)


def repair(context, failures):
    """Keep a temporary scope physically usable after semantic contradiction.

    Args:
        context: Prepared scopes and their already-computed physical support.
        failures: Newly detected semantic inconsistencies in those scopes.

    Returns:
        A context with coherent physical fallback and no rejected certificates.
    """
    # Physical corruption is still an operational failure, never a convention
    # assumption that can be repaired by choosing another interpretation.
    physical = jnp.all(context.physical.feasible, axis=-1)
    simplified = decisions(context.simplified, failures, physical, context.observer_ids)
    games, columns = jnp.indices(context.observer_ids.shape)
    own = (games, columns, context.observer_ids)
    self_mask = simplified[own]
    ground = context.inputs.ground[own]
    if context.self_support.shape[-1] == 4:
        # Compact training snapshots keep exactly the four concealed slots.
        positions = context.observer_ids[..., None] * 4 + jnp.arange(4)
        ground = jnp.take_along_axis(ground, positions, axis=-1)

    # Keep immutable raw premises for reconsideration on a later boundary.
    # Current readers receive Grounded plus empty semantic evidence as a unit.
    return context._replace(
        support=jnp.where(simplified[..., None], context.inputs.ground,
                          context.support),
        dependencies=clear(context.dependencies, simplified),
        sources=clear_sources(context.sources, simplified),
        self_support=jnp.where(self_mask[None, ..., None],
                               ground[None], context.self_support),
        self_dependencies=clear(context.self_dependencies, self_mask[None]),
        self_sources=clear_sources(context.self_sources, self_mask[None]),
        self_count_sources=clear_sources(context.self_count_sources, self_mask),
        feasible=(context.feasible | simplified) & physical[:, None, None],
        simplified=simplified)


def validate(context):
    """Resolve semantic inconsistencies without hiding impossible literals.

    Args:
        context: Completed ordinary or conditioned observer/owner scopes.

    Returns:
        Physically supported scopes ready for shared rule consumers.
    """
    # Matching fits hidden cards; visible occupied cards must also agree with
    # the interpretation before any rule may consume it.
    occupied = context.inputs.cards >= 0
    consistent = jnp.all(~occupied | (context.support != 0), axis=-1)
    failures = (~context.feasible | ~consistent) & context.base.retained[..., None]
    repaired = repair(context, failures)

    # A corrupt physical reader still invalidates every owner relying on its
    # SELF view. This gate is separate from successful semantic simplification.
    invalid = close(failures & ~repaired.simplified, context.observer_ids)
    invalid |= (~jnp.all(context.physical.feasible, axis=-1)[:, None, None]
                & context.base.retained[..., None])
    return repaired._replace(
        feasible=repaired.feasible & ~invalid,
        support=clear(repaired.support, invalid),
        dependencies=clear(repaired.dependencies, invalid),
        sources=clear_sources(repaired.sources, invalid))


def withheld(context):
    """Identify scopes that cannot supply retained convention evidence.

    Args:
        context: Prepared and validated physical and convention scopes.

    Returns:
        Simplified scopes and unrepaired operationally invalid scopes.
    """
    # Both cases withdraw convention claims, but only simplification supplies
    # a usable Grounded replacement and a settled action judgment.
    return context.simplified | ~context.feasible
