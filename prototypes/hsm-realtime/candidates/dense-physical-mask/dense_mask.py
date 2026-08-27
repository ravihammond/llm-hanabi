"""Exact dense physical-model masks for the reviewed four-card HSM seam."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

NUM_IDENTITIES = 25
MAX_FRONTIER = 4
ASSIGNMENT_COUNT = NUM_IDENTITIES**MAX_FRONTIER
WORD_BITS = 32
WORD_COUNT = (ASSIGNMENT_COUNT + WORD_BITS - 1) // WORD_BITS
PADDED_ASSIGNMENT_COUNT = WORD_COUNT * WORD_BITS
FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
LAST_WORD_MASK = (1 << (ASSIGNMENT_COUNT % WORD_BITS)) - 1
MAX_CARDS = 50


def _assignment_axes() -> jax.Array:
    """Return the four base-25 identity digits for every padded tuple."""

    index = jnp.arange(ASSIGNMENT_COUNT, dtype=jnp.int32)
    divisors = jnp.asarray(
        [NUM_IDENTITIES**power for power in reversed(range(MAX_FRONTIER))],
        dtype=jnp.int32,
    )
    return (index[None, :] // divisors[:, None]) % NUM_IDENTITIES


ASSIGNMENT_AXES = _assignment_axes()


def _valid_prefix(valid: jax.Array) -> jax.Array:
    """Return whether a four-slot Boolean vector is a true prefix."""

    prior_false = jnp.cumsum((~valid).astype(jnp.int8)) > 0
    return ~jnp.any(valid & prior_false)


def pack_words(values: jax.Array) -> jax.Array:
    """Pack exactly `ASSIGNMENT_COUNT` Booleans into little-endian words."""

    if values.shape != (ASSIGNMENT_COUNT,):
        raise ValueError("physical relation has the wrong assignment width")
    padded = jnp.pad(values, (0, PADDED_ASSIGNMENT_COUNT - ASSIGNMENT_COUNT))
    bits = jnp.left_shift(
        jnp.uint32(1), jnp.arange(WORD_BITS, dtype=jnp.uint32)
    )
    return jnp.sum(
        padded.reshape(WORD_COUNT, WORD_BITS).astype(jnp.uint32) * bits,
        axis=1,
        dtype=jnp.uint32,
    )


def unpack_words(words: jax.Array) -> jax.Array:
    """Unpack a canonical word mask to the unpadded assignment axis."""

    if words.shape != (WORD_COUNT,):
        raise ValueError("packed relation has the wrong word width")
    shifts = jnp.arange(WORD_BITS, dtype=jnp.uint32)
    unpacked = ((words[:, None] >> shifts[None, :]) & jnp.uint32(1)) != 0
    return unpacked.reshape(-1)[:ASSIGNMENT_COUNT]


@jax.jit
def build_physical_base(
    frontier_valid: jax.Array,
    frontier_domains: jax.Array,
    residual_counts: jax.Array,
    evidence_feasible: jax.Array,
) -> jax.Array:
    """Build the exact packed relation for four compacted ambiguous cards."""

    identities = ASSIGNMENT_AXES
    bits = jnp.left_shift(jnp.uint32(1), identities.astype(jnp.uint32))
    allowed = (frontier_domains[:, None] & bits) != 0
    domain_ok = jnp.all((~frontier_valid[:, None]) | allowed, axis=0)
    padding_ok = jnp.all(frontier_valid[:, None] | (identities == 0), axis=0)

    def occurrence_count(chosen: jax.Array) -> jax.Array:
        return jnp.sum(
            frontier_valid[:, None] & (identities == chosen[None, :]),
            axis=0,
            dtype=jnp.int8,
        )

    occurrences = jax.vmap(occurrence_count)(identities)
    selected_capacity = residual_counts[identities]
    used_capacity_ok = jnp.all(
        (~frontier_valid[:, None]) | (occurrences <= selected_capacity), axis=0
    )
    shape_ok = (
        (frontier_valid.shape == (MAX_FRONTIER,))
        & (frontier_domains.shape == (MAX_FRONTIER,))
        & (residual_counts.shape == (NUM_IDENTITIES,))
    )
    globally_valid = (
        evidence_feasible
        & shape_ok
        & _valid_prefix(frontier_valid)
        & jnp.all(residual_counts >= 0)
    )
    return pack_words(
        globally_valid & domain_ok & padding_ok & used_capacity_ok
    )


@jax.jit
def supported_domains(
    base_words: jax.Array, frontier_valid: jax.Array
) -> jax.Array:
    """Return the exact identity support of each compact frontier card."""

    base = unpack_words(base_words)
    identity_axis = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)

    def axis_support(axis: jax.Array) -> jax.Array:
        supported = jnp.any(
            base[None, :] & (ASSIGNMENT_AXES[axis][None, :] == identity_axis[:, None]),
            axis=1,
        )
        bits = jnp.left_shift(jnp.uint32(1), identity_axis.astype(jnp.uint32))
        return jnp.sum(supported.astype(jnp.uint32) * bits, dtype=jnp.uint32)

    domains = jax.vmap(axis_support)(jnp.arange(MAX_FRONTIER, dtype=jnp.int32))
    return jnp.where(frontier_valid, domains, jnp.uint32(0))


@partial(jax.jit, static_argnames=("group_count",))
def compile_rectangle_groups(
    rectangle_valid: jax.Array,
    rectangle_group: jax.Array,
    rectangle_axis_masks: jax.Array,
    *,
    group_count: int,
) -> jax.Array:
    """Compile exact OR groups of normalized four-axis rectangles."""

    relation = jnp.zeros(
        (group_count, ASSIGNMENT_COUNT), dtype=jnp.bool_
    )

    def add_rectangle(index: int, groups: jax.Array) -> jax.Array:
        masks = rectangle_axis_masks[index]
        identity_bits = jnp.left_shift(
            jnp.uint32(1), ASSIGNMENT_AXES.astype(jnp.uint32)
        )
        active = jnp.all((masks[:, None] & identity_bits) != 0, axis=0)
        group = rectangle_group[index].astype(jnp.int32)
        in_range = (group >= 0) & (group < group_count)
        safe_group = jnp.clip(group, 0, group_count - 1)
        updated = groups[safe_group] | active
        write = rectangle_valid[index] & in_range
        return groups.at[safe_group].set(jnp.where(write, updated, groups[safe_group]))

    relation = jax.lax.fori_loop(0, rectangle_valid.size, add_rectangle, relation)
    return jax.vmap(pack_words)(relation)


@jax.jit
def compile_rectangle_union_matmul(
    rectangle_valid: jax.Array,
    rectangle_axis_masks: jax.Array,
) -> jax.Array:
    """Compile one rectangle union through an exact pairwise integer join."""

    identity = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity)
    membership = (rectangle_axis_masks[:, :, None] & identity_bits) != 0
    membership &= rectangle_valid[:, None, None]
    left = (
        membership[:, 0, :, None] & membership[:, 1, None, :]
    ).reshape(rectangle_valid.size, NUM_IDENTITIES**2)
    right = (
        membership[:, 2, :, None] & membership[:, 3, None, :]
    ).reshape(rectangle_valid.size, NUM_IDENTITIES**2)
    joined = jnp.matmul(
        left.T.astype(jnp.int8),
        right.astype(jnp.int8),
        preferred_element_type=jnp.int32,
    )
    return pack_words(joined.reshape(-1) > 0)


@partial(jax.jit, static_argnames=("group_count",))
def compile_rectangle_groups_matmul(
    rectangle_valid: jax.Array,
    rectangle_group: jax.Array,
    rectangle_axis_masks: jax.Array,
    *,
    group_count: int,
) -> tuple[jax.Array, jax.Array]:
    """Compile exact grouped unions with one batched integer pair join."""

    if group_count <= 0:
        raise ValueError("rectangle group count must be positive")
    identity = jnp.arange(NUM_IDENTITIES, dtype=jnp.uint32)
    identity_bits = jnp.left_shift(jnp.uint32(1), identity)
    low_bits_only = jnp.all(
        ~rectangle_valid[:, None]
        | ((rectangle_axis_masks & ~jnp.uint32(FULL_IDENTITY_MASK)) == 0)
    )
    groups_in_range = jnp.all(
        ~rectangle_valid
        | ((rectangle_group >= 0) & (rectangle_group < group_count))
    )
    valid_input = (
        _valid_prefix(rectangle_valid) & low_bits_only & groups_in_range
    )
    membership = (rectangle_axis_masks[:, :, None] & identity_bits) != 0
    group_axis = jnp.arange(group_count, dtype=jnp.int32)
    row_active = (
        rectangle_valid[None, :]
        & (rectangle_group[None, :] == group_axis[:, None])
    )
    membership = membership[None, :, :, :] & row_active[:, :, None, None]
    left = (
        membership[:, :, 0, :, None] & membership[:, :, 1, None, :]
    ).reshape(group_count, rectangle_valid.size, NUM_IDENTITIES**2)
    right = (
        membership[:, :, 2, :, None] & membership[:, :, 3, None, :]
    ).reshape(group_count, rectangle_valid.size, NUM_IDENTITIES**2)
    joined = jnp.matmul(
        jnp.swapaxes(left.astype(jnp.int8), 1, 2),
        right.astype(jnp.int8),
        preferred_element_type=jnp.int32,
    )
    words = jax.vmap(pack_words)(joined.reshape(group_count, -1) > 0)
    return jnp.where(valid_input, words, jnp.uint32(0)), valid_input


@partial(jax.jit, static_argnames=("classifier_count",))
def historical_violation_query(
    base_words: jax.Array,
    grouped_words: jax.Array,
    *,
    classifier_count: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Reduce positive/negative Violation groups over exact physical worlds."""

    if classifier_count <= 0 or grouped_words.shape[0] != 2 * classifier_count:
        raise ValueError("historical classifier mask shape is invalid")
    canonical_tail = jnp.uint32(LAST_WORD_MASK)
    valid_input = (
        jnp.all((base_words[-1] & ~canonical_tail) == 0)
        & jnp.all((grouped_words[:, -1] & ~canonical_tail) == 0)
    )
    positive = grouped_words[:classifier_count]
    negative = grouped_words[classifier_count : 2 * classifier_count]
    rule_violation = positive & ~negative
    final_violation = jnp.bitwise_or.reduce(rule_violation, axis=0)
    satisfiable = jnp.any(base_words != 0)
    outside_rule = base_words[None, :] & ~rule_violation
    outside_final = base_words & ~final_violation
    universal_rule = satisfiable & ~jnp.any(outside_rule != 0, axis=1)
    universal_final = satisfiable & ~jnp.any(outside_final != 0)
    return (
        valid_input,
        valid_input & satisfiable,
        valid_input & universal_rule,
        valid_input & universal_final,
    )


def _validate_source_shapes(
    source_by_transition,
    source_valid,
    source_literal,
    source_transition,
    source_available,
    source_focus_card,
    source_words,
    root_evaluable,
    root_is_play,
    root_boundary,
    played_stable_card,
    disabled_by_cut,
) -> None:
    """Reject incompatible static Source-scan tensor geometry while tracing."""

    transition_count = source_by_transition.size
    if source_by_transition.ndim != 1 or transition_count <= 0:
        raise ValueError("Source transition axis is invalid")
    if source_words.ndim != 2 or source_words.shape[1] != WORD_COUNT:
        raise ValueError("Source word table has the wrong packed width")
    source_count = source_words.shape[0]
    if source_count <= 0:
        raise ValueError("Source row axis is empty")
    if any(
        value.shape != (source_count,)
        for value in (
            source_valid,
            source_literal,
            source_transition,
            source_available,
            source_focus_card,
        )
    ):
        raise ValueError("Source metadata axes disagree")
    if any(
        value.shape != (transition_count,)
        for value in (
            root_evaluable,
            root_is_play,
            root_boundary,
            played_stable_card,
        )
    ):
        raise ValueError("historical root axes disagree")
    if disabled_by_cut.ndim != 2 or disabled_by_cut.shape[1] != source_count:
        raise ValueError("disabled Source cuts have the wrong width")


def _source_fragment_is_valid(
    source_by_transition,
    source_valid,
    source_literal,
    source_transition,
    source_available,
    source_focus_card,
    source_words,
    root_evaluable,
    root_is_play,
    root_boundary,
    played_stable_card,
) -> jax.Array:
    """Validate bidirectional Source ownership and chronological metadata."""

    transition_count = source_by_transition.size
    source_count = source_words.shape[0]
    source_axis = jnp.arange(source_count, dtype=jnp.int32)
    transition_axis = jnp.arange(transition_count, dtype=jnp.int32)
    mapped_count = jnp.sum(
        source_by_transition[:, None] == source_axis[None, :],
        axis=0,
        dtype=jnp.int32,
    )
    metadata_ok = (~source_valid) | (
        ~source_literal
        & (mapped_count == 1)
        & (source_transition >= 0)
        & (source_transition < transition_count)
        & (source_available == source_transition + 1)
        & (source_focus_card >= 0)
        & (source_focus_card < MAX_CARDS)
    )
    source_in_range = (source_by_transition >= 0) & (
        source_by_transition < source_count
    )
    safe_references = jnp.clip(source_by_transition, 0, source_count - 1)
    references_ok = jnp.all(
        (source_by_transition == -1)
        | (source_in_range & source_valid[safe_references])
    )
    safe_transitions = jnp.clip(source_transition, 0, transition_count - 1)
    reverse_ok = (
        (source_transition >= 0)
        & (source_transition < transition_count)
        & (source_by_transition[safe_transitions] == source_axis)
    )
    root_geometry_ok = jnp.all(
        ~root_evaluable
        | (
            (root_boundary == transition_axis)
            & (
                ~root_is_play
                | ((played_stable_card >= 0) & (played_stable_card < MAX_CARDS))
            )
        )
    )
    canonical_words = jnp.all(
        (~source_valid[:, None] & (source_words == 0))
        | (
            source_valid[:, None]
            & (
                (jnp.arange(WORD_COUNT)[None, :] < WORD_COUNT - 1)
                | ((source_words & ~jnp.uint32(LAST_WORD_MASK)) == 0)
            )
        )
    )
    return (
        references_ok
        & jnp.all(metadata_ok)
        & jnp.all(~source_valid | reverse_ok)
        & _valid_prefix(source_valid)
        & _valid_prefix(root_evaluable)
        & root_geometry_ok
        & canonical_words
    )


@jax.jit
def chronological_source_masks(
    source_by_transition: jax.Array,
    source_valid: jax.Array,
    source_literal: jax.Array,
    source_transition: jax.Array,
    source_available: jax.Array,
    source_focus_card: jax.Array,
    source_words: jax.Array,
    root_evaluable: jax.Array,
    root_is_play: jax.Array,
    root_boundary: jax.Array,
    played_stable_card: jax.Array,
    disabled_by_cut: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Aggregate Source response masks by chronological Stable Card."""

    _validate_source_shapes(
        source_by_transition,
        source_valid,
        source_literal,
        source_transition,
        source_available,
        source_focus_card,
        source_words,
        root_evaluable,
        root_is_play,
        root_boundary,
        played_stable_card,
        disabled_by_cut,
    )
    transition_count = source_by_transition.size
    source_count, word_count = source_words.shape
    transition_axis = jnp.arange(transition_count, dtype=jnp.int32)
    fragment_ok = _source_fragment_is_valid(
        source_by_transition,
        source_valid,
        source_literal,
        source_transition,
        source_available,
        source_focus_card,
        source_words,
        root_evaluable,
        root_is_play,
        root_boundary,
        played_stable_card,
    )
    initial = jnp.zeros(
        (disabled_by_cut.shape[0], MAX_CARDS, word_count), dtype=jnp.uint32
    )

    def visit(card_acc: jax.Array, transition: jax.Array):
        played = played_stable_card[transition].astype(jnp.int32)
        played_ok = (played >= 0) & (played < MAX_CARDS)
        safe_played = jnp.clip(played, 0, MAX_CARDS - 1)
        root_ok = (
            root_evaluable[transition]
            & root_is_play[transition]
            & (root_boundary[transition] == transition_axis[transition])
            & played_ok
        )
        result = jnp.where(root_ok, card_acc[:, safe_played], jnp.uint32(0))

        source = source_by_transition[transition].astype(jnp.int32)
        source_in_range = (source >= 0) & (source < source_count)
        safe_source = jnp.clip(source, 0, source_count - 1)
        focus = source_focus_card[safe_source].astype(jnp.int32)
        focus_ok = (focus >= 0) & (focus < MAX_CARDS)
        safe_focus = jnp.clip(focus, 0, MAX_CARDS - 1)
        add_ok = (
            source_in_range
            & source_valid[safe_source]
            & ~source_literal[safe_source]
            & (source_transition[safe_source] == transition)
            & (source_available[safe_source] == transition + 1)
            & focus_ok
        )
        prior = card_acc[:, safe_focus]
        add_by_cut = add_ok & ~disabled_by_cut[:, safe_source]
        updated = prior | jnp.where(
            add_by_cut[:, None], source_words[safe_source], jnp.uint32(0)
        )
        card_acc = card_acc.at[:, safe_focus].set(updated)
        return card_acc, result

    _, outputs = jax.lax.scan(visit, initial, transition_axis)
    outputs = jnp.swapaxes(outputs, 0, 1)
    return jnp.where(fragment_ok, outputs, jnp.uint32(0)), fragment_ok
