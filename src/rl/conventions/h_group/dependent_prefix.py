# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Lower fixed-board live Prompt readers to unary masks and observer counters."""

import jax
import jax.numpy as jnp

from rl.conventions.h_group import hsm_types
from rl.conventions.h_group import mask_reductions
from rl.conventions.h_group import occurrence_counters
from rl.conventions.h_group import promise_records
from rl.conventions.h_group import prompt_order
from rl.conventions.h_group import route_constraints

_ENABLED = 1 << 10
_INDEPENDENT_SHIFT = 11
_COLOR = 1 << 15
_COLOR_MASKS = tuple(31 << (5 * color) for color in range(5))
_COLOR_UNIONS = tuple(
    sum(mask for color, mask in enumerate(_COLOR_MASKS) if subset & (1 << color))
    for subset in range(32)
)


def enabled(certificate):
    """Read whether a packed Route certificate permits dependent lowering.

    Args:
        certificate: Packed uint16 Route certificate, scalar or array.

    Returns:
        Boolean flags with the certificate shape.
    """
    # Independent-stage bits cannot enable a dependent fixed-reader certificate.
    return (certificate & jnp.uint16(_ENABLED)) != 0


def pack_independent(stages):
    """Encode independent live-stage proofs beside the dependent certificate.

    Args:
        stages: Boolean proofs with a final axis of at most four Route stages.

    Returns:
        Uint16 words with independent stages in bits eleven through fourteen.

    Raises:
        ValueError: The supplied geometry exceeds the four-stage Route bound.
    """
    # The low eleven bits remain free for mandatory, forbidden, and enabled facts.
    if stages.shape[-1] > hsm_types.MAX_PREREQUISITES:
        raise ValueError("Independent prefix certificates support at most four stages.")
    bits = jnp.uint16(1) << (jnp.arange(stages.shape[-1], dtype=jnp.uint16) + _INDEPENDENT_SHIFT)
    return mask_reductions.union(jnp.where(stages, bits, jnp.uint16(0)), -1)


def independent(certificate, stage):
    """Read one independent stage without expanding a stored certificate array.

    Args:
        certificate: Packed Route proofs with broadcastable leading dimensions.
        stage: Original stage index, from zero through three.

    Returns:
        Boolean independent-fold eligibility on the broadcast coordinates.
    """
    # Callers inside traversal select the Route first, keeping this a scalar read.
    bit = jnp.uint16(1) << (jnp.asarray(stage, jnp.uint16) + _INDEPENDENT_SHIFT)
    return (certificate & bit) != 0


def source_stage(plan, row):
    """Find the first active original stage with a preceding attempted card.

    Args:
        plan: Prepared original connector and attempt geometry.
        row: Original Route row.

    Returns:
        Source stage index, or zero when no original prefix exists. Certification
        separately requires a nonempty prefix and unique active connectors.
    """
    # For a singleton connector bit, subtracting one selects all earlier slots.
    # Inactive stages must stay excluded when zero wraps during subtraction.
    candidates = plan.candidate_bits[row]
    prefix = (candidates != 0) & ((plan.attempted_bits[row] & (candidates - jnp.uint8(1))) != 0)
    # A scalar minimum avoids carrying argmax's value/index reduction pair.
    stages = jnp.arange(candidates.size, dtype=jnp.int32)
    return jnp.min(jnp.where(prefix, stages, candidates.size)) % candidates.size


def _color_mode(certificate):
    """Read whether a dependent source has a certified hidden terminal reader.

    Args:
        certificate: Packed scalar Route certificate.

    Returns:
        Whether this Route needs a distinct-color rather than identity counter.
    """
    # The last free certificate bit leaves all existing independent proofs intact.
    return (certificate & jnp.uint16(_COLOR)) != 0


def _successors(identities):
    """Find immediate same-color successors without crossing a rank-five edge.

    Args:
        identities: Fixed source-playable identity mask.

    Returns:
        Mask of existing successor identities in those same colors.
    """
    # Shifting a five must not manufacture the next color's rank one.
    first = jnp.uint32(sum(1 << (5 * color) for color in range(5)))
    return (identities << jnp.uint32(1)) & hsm_types.FULL_IDENTITY_MASK & ~first


def _geometry(state, plan, row, stage, consumed):
    """Recover fixed selected and preceding original cards for one stage.

    Args:
        state: Scalar retained Route bank.
        plan: Original connector and attempt geometry.
        row: Original Route row.
        stage: Original prerequisite position.
        consumed: Stable-card flags played at earlier stages.

    Returns:
        Card IDs, clipped indices, prefix flags, and selected flags.
    """
    # Applicability separately requires at most one connector at each stage.
    cards = state.route_candidate_card_ids[0, row, stage]
    bits = jnp.uint8(1) << jnp.arange(cards.size, dtype=jnp.uint8)
    selected = (plan.candidate_bits[row, stage] & bits) != 0
    attempted = (plan.attempted_bits[row, stage] & bits) != 0
    safe = jnp.clip(cards, 0, hsm_types.MAX_CARDS - 1)
    prefix = attempted & (jnp.cumsum(selected) == 0) & ~consumed[safe]
    prefix &= (cards >= 0) & jnp.any(selected)
    return cards, safe, prefix, selected


def _consume(consumed, cards, played):
    """Remember fixed original-card consumption across a certified Route.

    Args:
        consumed: Stable-card consumption flags.
        cards: Original candidate IDs.
        played: Original positions actually attempted or selected.

    Returns:
        Consumption flags including the current played positions.
    """
    # Duplicate or absent nonplayed entries must not overwrite a true flag.
    slots = jnp.where(played & (cards >= 0), cards, hsm_types.MAX_CARDS)
    return consumed.at[slots].set(True, mode="drop")


def _earlier_connectors(state, plan, row, source):
    """Recover deterministic consumption before the first original prefix.

    Args:
        state: Scalar original Route bank.
        plan: Prepared unique connector geometry.
        row: Original Route row.
        source: First active stage with a nonempty original prefix.

    Returns:
        Consumed Stable Card ID flags for the earlier selected connectors.
    """
    # Earlier original prefixes are empty. Only one selected ID per stage needs
    # scattering; the existing uniqueness guard rejects multiconnector rows.
    candidates = plan.candidate_bits[row]
    earlier = (jnp.arange(candidates.size) < source) & (candidates != 0)
    cards = state.route_candidate_card_ids[0, row]
    slots = jax.lax.population_count(candidates - jnp.uint8(1))
    slots = jnp.minimum(slots, cards.shape[-1] - 1).astype(jnp.int32)
    selected = jnp.take_along_axis(cards, slots[:, None], axis=-1)[:, 0]
    return _consume(jnp.zeros((hsm_types.MAX_CARDS,), jnp.bool_), selected, earlier)


def _constant_stage(state, plan, row, stage, source_playable, carry):
    """Translate one later constant response into mandatory and forbidden colors.

    Args:
        state: Scalar retained Route bank.
        plan: Fixed query geometry and visible constants.
        row: Original Route row.
        stage: Later prerequisite index.
        source_playable: Source-stage playable identities excluding its connector.
        carry: Certificate validity, mandatory/forbidden colors, fixed board, IDs.

    Returns:
        Updated certificate and deterministic later-stage state.
    """
    # Playability of a constant depends only on the optional source bit of its
    # own color. Testing all optional bits together therefore gives its on case.
    valid, mandatory, forbidden, completed, consumed = carry
    cards, safe, prefix, selected = _geometry(state, plan, row, stage, consumed)
    active = plan.candidate_bits[row, stage] != 0
    played = prefix | selected
    physical = plan.stable[safe]
    domains = physical & plan.owner_domains[safe]
    exact_visible = (plan.frame_positions[safe] < 0) & (jax.lax.population_count(domains) == 1)
    valid &= ~active | jnp.all(~played | ((cards >= 0) & exact_visible))
    colors = mask_reductions.union(jnp.where(
        (physical[:, None] & jnp.asarray(_COLOR_MASKS, jnp.uint32)) != 0,
        jnp.uint32(1) << jnp.arange(5, dtype=jnp.uint32), 0,
    ), -1)
    prefix_colors = mask_reductions.union(jnp.where(prefix, colors, 0))
    valid &= ~active | (jax.lax.population_count(prefix_colors) == jnp.sum(prefix))
    unavailable = prompt_order.stage_unavailable_mask(state, row, stage, plan.unavailable | completed)
    required = state.route_prerequisite_identity_masks[0, row, stage]
    off = (physical & prompt_order.playable_mask(unavailable) & ~required) != 0
    on = (physical & prompt_order.playable_mask(unavailable | source_playable) & ~required) != 0
    valid &= ~active | jnp.all(~prefix | off | on)
    mandatory |= mask_reductions.union(jnp.where(prefix & ~off & on, colors, 0))
    forbidden |= mask_reductions.union(jnp.where(prefix & off & ~on, colors, 0))
    completed |= jnp.where(active, required | mask_reductions.union(jnp.where(prefix, physical, 0)), 0)
    return valid, mandatory, forbidden, completed, _consume(consumed, cards, played)


def _source_facts(state, plan, row, isolated, source):
    """Certify a fixed-board hidden source before checking its reader language.

    Args:
        state: Scalar retained Route bank.
        plan: Query geometry before any complete choice is decoded.
        row: Original Route row.
        isolated: Source has no other-group dependent domain reader.
        source: First active stage with a nonempty original prefix.

    Returns:
        Prefix flags, playable identities, reader-loop state, and observer locality.
    """
    # Earlier connectors run normally during decoding. Their fixed prescriptions
    # seed this proof without substituting physical truth for a hidden identity.
    consumed = _earlier_connectors(state, plan, row, source)
    cards, safe, prefix, selected = _geometry(state, plan, row, source, consumed)
    positions = plan.frame_positions[safe]
    hidden = (positions >= 0) & (positions < plan.frame_cards.size)
    observer = jnp.all(~prefix | (positions < state.hand_card_ids.shape[-1]))
    active = plan.candidate_bits[row] != 0
    history = route_constraints.stages(state)[0, row]
    required = state.route_prerequisite_identity_masks[0, row]
    unique = jax.lax.population_count(plan.candidate_bits[row]) <= 1
    single = jax.lax.population_count(required) == 1
    valid = isolated & plan.membership[row] & plan.conditional[row] & (plan.weights[row] > 0)
    valid &= active[source] & jnp.any(active & (jnp.arange(active.size) > source)) & jnp.any(prefix)
    valid &= jnp.all(~active | (unique & single & ~history))
    valid &= jnp.all(~prefix | hidden) & ~independent(plan.prefix_certificates[row], source)
    # This helper includes every earlier prescribed identity at the source and
    # each later reader, so carrying their union separately would be redundant.
    unavailable = prompt_order.stage_unavailable_mask(state, row, source, plan.unavailable)
    source_playable = prompt_order.playable_mask(unavailable) & ~required[source]
    valid &= jnp.all(jax.lax.population_count(
        source_playable & jnp.asarray(_COLOR_MASKS, jnp.uint32)
    ) <= 1)
    consumed = _consume(consumed, cards, prefix | selected)
    initial = (valid, jnp.uint32(0), jnp.uint32(0), required[source], consumed)
    return prefix, source_playable, initial, observer


def _fixed_certificate(state, plan, row, source_playable, prefix, initial, source):
    """Keep the existing mandatory/forbidden proof for later visible constants.

    Args:
        state: Scalar retained Route bank.
        plan: Query geometry before decoding.
        row: Original Route row.
        source_playable: Fixed optional source identities.
        prefix: Original hidden source-prefix flags.
        initial: Common source validity and deterministic consumed-card state.
        source: Original stage whose variable outcomes this certificate replaces.

    Returns:
        Existing fixed-reader certificate and its positive counter radix.
    """
    # Later exact constants translate to the same original M/F conjunction.

    def inspect(stage, carry):
        """Accumulate fixed reader facts without enumerating source outcomes.

        Args:
            stage: Later original prerequisite index.
            carry: Current syntactic certificate and fixed board effects.

        Returns:
            Certificate after checking that later response.
        """
        # Every stage is visited once; inactive padding contributes no prefix.
        return _constant_stage(state, plan, row, stage, source_playable, carry)

    valid, mandatory, forbidden, _, _ = jax.lax.fori_loop(
        source + 1, plan.candidate_bits.shape[-1], inspect, initial
    )
    budget = jnp.sum(prefix) - jax.lax.population_count(mandatory).astype(jnp.int32)
    valid &= (mandatory & forbidden) == 0
    valid &= budget >= 0
    word = (jnp.uint32(_ENABLED) | mandatory | (forbidden << 5)).astype(jnp.uint16)
    radix = jnp.where(valid & (budget < jnp.sum(prefix)), budget + 1, 1)
    return jnp.where(valid, word, jnp.uint16(0)), radix


def _hidden_certificate(state, plan, row, isolated, source_playable, prefix, initial, source):
    """Certify one successor-only hidden reader in the terminal second stage.

    Args:
        state: Scalar retained Route bank.
        plan: Fixed original candidate and owner-domain geometry.
        row: Original Route row.
        isolated: Other-group reader exclusions for all original stages.
        source_playable: Optional fixed source-playable identities.
        prefix: Original source-prefix flags.
        initial: Common validity and consumed source originals.
        source: Derived original source stage, required to remain zero in color mode.

    Returns:
        Color-mode certificate and bounded rank-interior counter radix.
    """
    # B1 followed by B2 is representative: after removing the selected B2
    # identity, every terminal candidate can play only a source-color successor.
    valid, _, _, _, consumed = initial
    valid &= source == 0
    cards, safe, reader, selected = _geometry(state, plan, row, 1, consumed)
    required = state.route_prerequisite_identity_masks[0, row]
    valid &= isolated[1] & (state.route_prerequisite_count[0, row] == 2)
    valid &= (state.route_cursor[0, row] == 0) & (plan.candidate_bits[row, 1] != 0)
    valid &= (required[0] & prompt_order.playable_mask(plan.unavailable)) == required[0]
    valid &= required[1] == _successors(required[0])
    positions = plan.frame_positions[safe]
    hidden = (cards >= 0) & (positions >= 0) & (positions < state.hand_card_ids.shape[-1])
    domains = plan.stable[safe] & plan.owner_domains[safe] & ~required[1]
    successors = _successors(source_playable)
    valid &= jnp.any(reader) & jnp.all(~reader | hidden)
    valid &= jnp.all(~reader | ((domains != 0) & ((domains & ~successors) == 0)))
    valid &= jnp.all(~selected | ((cards >= 0) & ~consumed[safe]))
    # Color mode reuses the unused M/F bits for fixed observer geometry. Stage
    # zero starts unconsumed, so both cohorts and its budget cannot vary by choice.
    source_cards = state.route_candidate_card_ids[0, row, 0]
    source_positions = plan.frame_positions[jnp.clip(source_cards, 0, hsm_types.MAX_CARDS - 1)]
    cohort = _cohort(prefix, source_positions) | _cohort(reader, positions)
    budget = jnp.sum(prefix)
    word = jnp.uint16(_ENABLED | _COLOR) | cohort.astype(jnp.uint16)
    word |= budget.astype(jnp.uint16) << 5
    radix = 2 * budget + 1
    return jnp.where(valid, word, jnp.uint16(0)), jnp.where(valid, radix, 1)


def _route_certificate(state, plan, row, isolated):
    """Select one proved reader language while retaining unsupported traversal.

    Args:
        state: Scalar retained Route bank.
        plan: Fixed original query geometry.
        row: Original Route row.
        isolated: Conservative reader exclusions on original stage coordinates.

    Returns:
        One compatible packed certificate and its preflight radix.
    """
    # Without mandatory padding, m cards use at most m colors. When mandatory
    # colors fill all m places, unary masks require every card to use those colors.
    # Both reductions hold in either hand; nontrivial counters stay observer-only.
    source = source_stage(plan, row)
    prefix, playable, initial, observer = _source_facts(state, plan, row, isolated[source], source)
    fixed, fixed_radix = _fixed_certificate(state, plan, row, playable, prefix, initial, source)
    mandatory_count = jax.lax.population_count(fixed & jnp.uint16(31))
    unary = (mandatory_count == 0) | (mandatory_count == jnp.sum(prefix))
    fixed_supported = observer | unary
    fixed = jnp.where(fixed_supported, fixed, jnp.uint16(0))
    fixed_radix = jnp.where(fixed_supported, fixed_radix, 1)
    # The color proof must retain its observer-only source premise even though
    # common preparation now also admits hidden cards from the other frame hand.
    observer_initial = (initial[0] & observer,) + initial[1:]
    hidden, hidden_radix = _hidden_certificate(
        state, plan, row, isolated, playable, prefix, observer_initial, source
    )
    return jnp.where(enabled(fixed), fixed, hidden), jnp.where(enabled(fixed), fixed_radix, hidden_radix)


def certificates(state, plan, isolated, allow):
    """Preflight every potential positive radix before enabling any lowering.

    Args:
        state: Scalar retained Route bank.
        plan: Complete query geometry.
        isolated: Conservative other-group reader exclusion per Route and stage.
        allow: Existing omission and certainty preservation certificate.

    Returns:
        Packed uint16 certificates per Route, zero when joint capacity fails.
    """
    # Counting every eligible row is conservative for alternative Routes. It
    # never truncates the conjunction chosen later and needs no dense group map.
    def inspect(row, carry):
        """Store one source certificate and its bounded radix product.

        Args:
            row: Original retained Route index.
            carry: Packed certificate array and saturated product.

        Returns:
            Updated certificate bank and exact product while at most sixteen.
        """
        # Saturation preserves the sole preflight distinction: fits or exceeds.
        words, product = carry
        word, radix = _route_certificate(state, plan, row, isolated[row])
        return words.at[row].set(word), jnp.minimum(17, product * radix)

    words, product = promise_records.apply_active_records(
        plan.membership & plan.conditional & (plan.weights > 0), inspect,
        (jnp.zeros(plan.keys.shape, jnp.uint16), jnp.int32(1)),
    )
    return jnp.where(allow & (product <= 16), words, jnp.uint16(0))


def stage_attempts(certificate, attempted, selected, required, unavailable, domains):
    """Replace one certified source outcome by its exact cardinality relation.

    Args:
        certificate: Enabled fixed-reader or hidden-color certificate.
        attempted: Unconsumed supplier-eligible original positions.
        selected: Unique fixed connector position.
        required: Singleton connector identity mask.
        unavailable: Fixed original source board.
        domains: Current decoder domains, including earlier pointwise restrictions.

    Returns:
        Restrictions, played positions, fixed mandatory effects, and outcome count.
    """
    # A used-color set extends to an old size-m outcome iff its union with M
    # has size at most m, is inside B=A\F, and m is at most the size of B.
    playable = prompt_order.playable_mask(unavailable)
    restrictions, played = prompt_order.attempt_masks(attempted, selected, required, playable)
    prefix = played & ~selected
    source = playable & ~required
    colors = jnp.asarray(_COLOR_UNIONS, jnp.uint32)
    # Color certificates store geometry in these bits, never M/F constraints.
    fixed = jnp.where(_color_mode(certificate), jnp.uint16(0), certificate)
    mandatory = source & colors[fixed & 31]
    forbidden = colors[(fixed >> 5) & 31]
    available = source & mask_reductions.union(jnp.where(prefix, domains & restrictions, 0))
    allowed = available & ~forbidden
    budget = jnp.sum(prefix) - jax.lax.population_count(mandatory).astype(jnp.int32)
    possible = (mandatory & ~allowed) == 0
    possible &= jnp.sum(prefix) <= jax.lax.population_count(allowed)
    possible &= budget >= 0
    # Zero residual budget is unary: every prefix card must use a mandatory color.
    narrowed = jnp.where(budget == 0, allowed & mandatory, allowed)
    possible &= jnp.all(~prefix | ((domains & narrowed) != 0))
    restrictions = jnp.where(prefix, narrowed, restrictions)
    # Hidden successor-only readers consume the union A. The shared color factor
    # supplies the common size-m outcome; no later stage reads this union board.
    completed = jnp.where(_color_mode(certificate), allowed, mandatory) | required
    return restrictions, played, completed, possible.astype(jnp.int32)


def _cohort(prefix, positions):
    """Pack the hidden positions of one original prefix.

    Args:
        prefix: Original positions participating in the relation.
        positions: Hidden-frame coordinates of original stage cards.

    Returns:
        Packed hidden-card subset, without visible or absent positions.
    """
    # Stable-card lookup already fixes the observer-relative position mapping.
    bits = jnp.uint32(1) << jnp.maximum(positions, 0).astype(jnp.uint32)
    return mask_reductions.union(jnp.where(prefix & (positions >= 0), bits, 0))


def _identity_factor(certificate, prefix, positions, restrictions):
    """Describe the existing nonmandatory identity-distinct source factor.

    Args:
        certificate: Packed fixed-reader certificate.
        prefix: Actual original positions preceding the connector.
        positions: Hidden-frame coordinates of those positions.
        restrictions: Allowed source identities per original position.

    Returns:
        Cohort, counted identities, budget, and whether the factor is nontrivial.
    """
    # Prefix restrictions already apply all unary and zero-budget conditions.
    # Empty mandatory colors give budget m, which the m-card cohort cannot exceed.
    # Mandatory colors filling the prefix give budget zero and unary masks only.
    # Neither admitted actor source can append a counter.
    mandatory_colors = jnp.asarray(_COLOR_UNIONS, jnp.uint32)[certificate & 31]
    mandatory_count = jax.lax.population_count((certificate & 31).astype(jnp.uint32))
    budget = jnp.sum(prefix) - mandatory_count.astype(jnp.int32)
    identities = mask_reductions.union(jnp.where(prefix, restrictions & ~mandatory_colors, 0))
    cohort = _cohort(prefix, positions)
    active = (budget > 0) & (jax.lax.population_count(identities) > budget)
    active &= jax.lax.population_count(cohort) > budget
    return cohort, identities, budget, active


def _color_factor(certificate, prefix, restrictions):
    """Describe one common-color relation across source and terminal reader.

    Args:
        certificate: Color certificate with fixed cohort and source budget.
        prefix: Actual source positions preceding its connector.
        restrictions: Source identities allowed by the current decoded domains.

    Returns:
        Joint cohort, marked identity mask, source budget, and nontriviality.
    """
    # Only geometry is cached: available colors still reflect earlier decoded
    # restrictions. Shared terminal cards remain joint counter variables.
    cohort = (certificate & 31).astype(jnp.uint32)
    budget = ((certificate >> 5) & 7).astype(jnp.int32)
    available = mask_reductions.union(jnp.where(prefix, restrictions, 0))
    active = (jax.lax.population_count(available) > budget)
    active &= jax.lax.population_count(cohort) > budget
    identities = occurrence_counters.color_mask(available | _successors(available))
    return cohort, identities, budget, active


def append(counters, certificate, is_source, prefix, positions, restrictions):
    """Append the selected source's certified observer-local count relation.

    Args:
        counters: Four query-local observer factors accumulated so far.
        certificate: Packed proof for the chosen original Route.
        is_source: Whether this is the same derived stage used by certification.
        prefix: Actual original positions preceding the current connector.
        positions: Hidden-frame coordinates of those originals.
        restrictions: Current stage restrictions at those original positions.

    Returns:
        Four factors with the source appended, or the unchanged descriptor.
    """
    # All-row preflight bounds the positive mixed radices before any source folds.
    cohort, identities, budget, active = jax.lax.cond(
        _color_mode(certificate),
        lambda: _color_factor(certificate, prefix, restrictions),
        lambda: _identity_factor(certificate, prefix, positions, restrictions),
    )
    active &= enabled(certificate) & is_source
    slot = jnp.sum(counters.positions != 0)
    slot = jnp.where(active, slot, counters.positions.size)
    return occurrence_counters.Counters(
        counters.positions.at[slot].set(cohort, mode="drop"),
        counters.identities.at[slot].set(identities, mode="drop"),
        counters.budgets.at[slot].set(budget.astype(counters.budgets.dtype), mode="drop"),
    )
