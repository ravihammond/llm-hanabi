"""Compile and propagate exact identity and Play Connection relations.

Static package relations align executable connection rows before search.
Frame preparation then applies guarded equalities, restrictions, cardinalities,
and copy feasibility monotonically to produce one consistent identity domain.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import lax

from ..replay.limits import (
    MAX_CARDS,
    MAX_HAND_SIZE,
    NUM_IDENTITIES,
    STANDARD_IDENTITY_COPY_COUNTS,
)
from .executable import GuardedTemporalConstraintProgram

_FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1
_COPY_SLOT_IDENTITIES = jnp.asarray(
    [
        identity
        for identity, count in enumerate(STANDARD_IDENTITY_COPY_COUNTS)
        for _ in range(count)
    ],
    dtype=jnp.int8,
)

from .predicates import (
    PredicateFormulaTruth,
    _evidence_is_available,
    _guard_is_true,
    _physical_predicate_set_conjunction_truth,
    _predicate_formula_gate_holds,
    _provenance_activation,
    _source_is_active,
    predicate_formula_truth,
)
from .state import SolverState


@struct.dataclass
class _PlayConnectionPackageStaticRelations:
    """Program-static indices for canonical Play Connection packages."""

    prerequisite_connection_exists: jnp.ndarray
    safe_connection_decisions: jnp.ndarray
    safe_prerequisite_decisions: jnp.ndarray
    safe_connection_cards: jnp.ndarray
    safe_prerequisite_cards: jnp.ndarray
    owned_prerequisite_id: jnp.ndarray
    owned_prerequisite_valid: jnp.ndarray


@struct.dataclass
class _ExactStaticPlan:
    """Program-static structure shared by every exact semantic cell."""

    output_destination_order: jnp.ndarray
    connection_packages: _PlayConnectionPackageStaticRelations


def _compile_play_connection_package_static_relations(
    program: GuardedTemporalConstraintProgram,
) -> _PlayConnectionPackageStaticRelations:
    """Compile structural Play Connection relations once per exact program."""

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    connection_axis = jnp.arange(connections.valid.size, dtype=jnp.int32)
    safe_prerequisite_connections = jnp.clip(
        prerequisites.connection_id,
        0,
        connections.valid.size - 1,
    )
    prerequisite_connection_exists = (
        (prerequisites.connection_id >= 0)
        & (prerequisites.connection_id < connections.valid.size)
        & connections.valid[safe_prerequisite_connections]
    )
    prerequisite_slot = jnp.arange(MAX_HAND_SIZE, dtype=jnp.int32)
    owned_prerequisite_id = (
        connections.prerequisite_start[:, None] + prerequisite_slot[None, :]
    )
    safe_owned_prerequisite_id = jnp.clip(
        owned_prerequisite_id,
        0,
        prerequisites.valid.size - 1,
    )
    owned_prerequisite_valid = (
        connections.valid[:, None]
        & (prerequisite_slot[None, :] < connections.prerequisite_count[:, None])
        & (owned_prerequisite_id >= 0)
        & (owned_prerequisite_id < prerequisites.valid.size)
        & prerequisites.valid[safe_owned_prerequisite_id]
        & prerequisite_connection_exists[safe_owned_prerequisite_id]
        & (
            prerequisites.connection_id[safe_owned_prerequisite_id]
            == connection_axis[:, None]
        )
    )
    return _PlayConnectionPackageStaticRelations(
        prerequisite_connection_exists=prerequisite_connection_exists,
        safe_connection_decisions=jnp.maximum(
            connections.identity_decision_id,
            0,
        ),
        safe_prerequisite_decisions=jnp.maximum(
            prerequisites.identity_decision_id,
            0,
        ),
        safe_connection_cards=jnp.maximum(connections.focus_card_id, 0),
        safe_prerequisite_cards=jnp.maximum(prerequisites.card_id, 0),
        owned_prerequisite_id=safe_owned_prerequisite_id,
        owned_prerequisite_valid=owned_prerequisite_valid,
    )


def compile_exact_static_plan(
    program: GuardedTemporalConstraintProgram,
) -> _ExactStaticPlan:
    """Compile exact reducer structure that is invariant across search cells."""

    outputs = program.output_contributions
    row_ids = jnp.arange(outputs.valid.shape[0], dtype=jnp.int32)
    return _ExactStaticPlan(
        output_destination_order=jnp.lexsort(
            (
                row_ids,
                outputs.auxiliary_index,
                outputs.target_index,
                outputs.kind.astype(jnp.int32),
                ~outputs.valid,
            )
        ),
        connection_packages=(
            _compile_play_connection_package_static_relations(program)
        ),
    )


@struct.dataclass
class _PlayConnectionPackageRelations:
    """Resolved predicates shared by connection propagation and projection."""

    connection_active: jnp.ndarray
    focus_card_id: jnp.ndarray
    focus_identity_mask: jnp.ndarray
    prerequisite_active: jnp.ndarray
    prerequisite_card_id: jnp.ndarray
    prerequisite_identity_mask: jnp.ndarray
    owned_prerequisite_id: jnp.ndarray
    owned_prerequisite_valid: jnp.ndarray


def _play_connection_package_relations(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    static_relations: _PlayConnectionPackageStaticRelations | None = None,
    formula_truth: PredicateFormulaTruth | None = None,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> _PlayConnectionPackageRelations:
    """Resolve canonical focus-and-prerequisite Play Connection packages.

    The returned masks are observer-relative compiler domains narrowed only by
    their declared Identity Decisions. No archive physical identity is read.
    Consumers may therefore use this one representation both to propagate a
    Knowledge Frame and to test a verified exact symbolic cell.
    """

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    static_relations = (
        _compile_play_connection_package_static_relations(program)
        if static_relations is None
        else static_relations
    )
    card_valid = physical_identity_domains != 0
    focus_identity_mask = connections.focus_identity_mask & jnp.where(
        connections.identity_decision_id >= 0,
        state.decision_domains[static_relations.safe_connection_decisions],
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    prerequisite_identity_mask = prerequisites.identity_mask & jnp.where(
        prerequisites.identity_decision_id >= 0,
        state.decision_domains[static_relations.safe_prerequisite_decisions],
        jnp.uint32(_FULL_IDENTITY_MASK),
    )
    connection_predicate_sets_proven = _physical_predicate_set_conjunction_truth(
        program.physical_predicate_sets,
        connections.physical_predicate_set_count,
        connections.physical_predicate_set_ids,
        connections.physical_predicate_set_expected,
        physical_identity_domains,
        predicate_set_truth,
    )[1]
    formula_truth = (
        predicate_formula_truth(
            program,
            frame_id,
            state,
            physical_identity_domains,
            predicate_set_truth=predicate_set_truth,
        )
        if formula_truth is None
        else formula_truth
    )
    connection_formula_active = _predicate_formula_gate_holds(
        formula_truth,
        connections.formula_id,
        connections.formula_expected,
    )
    connection_active = (
        connections.valid
        & card_valid[static_relations.safe_connection_cards]
        & connection_predicate_sets_proven
        & connection_formula_active
        & jax.vmap(
            lambda guard_id: _guard_is_true(
                program,
                state.decision_domains,
                guard_id,
            )
        )(connections.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(
                program,
                state,
                source_id,
                frame_id,
            )
        )(connections.source_id)
    )
    prerequisite_active = (
        prerequisites.valid
        & static_relations.prerequisite_connection_exists
        & card_valid[static_relations.safe_prerequisite_cards]
        & jax.vmap(
            lambda guard_id: _guard_is_true(
                program,
                state.decision_domains,
                guard_id,
            )
        )(prerequisites.guard_id)
        & jax.vmap(
            lambda source_id: _source_is_active(
                program,
                state,
                source_id,
                frame_id,
            )
        )(prerequisites.source_id)
    )
    return _PlayConnectionPackageRelations(
        connection_active=connection_active,
        focus_card_id=static_relations.safe_connection_cards,
        focus_identity_mask=focus_identity_mask,
        prerequisite_active=prerequisite_active,
        prerequisite_card_id=static_relations.safe_prerequisite_cards,
        prerequisite_identity_mask=prerequisite_identity_mask,
        owned_prerequisite_id=static_relations.owned_prerequisite_id,
        owned_prerequisite_valid=static_relations.owned_prerequisite_valid,
    )


def _play_connection_package_holds(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    physical_identity_domains: jnp.ndarray,
    static_relations: _PlayConnectionPackageStaticRelations | None = None,
    formula_truth: PredicateFormulaTruth | None = None,
    predicate_set_truth: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> jnp.ndarray:
    """Return which canonical Play Connection packages hold in one exact cell."""

    relations = _play_connection_package_relations(
        program,
        frame_id,
        state,
        physical_identity_domains,
        static_relations,
        formula_truth,
        predicate_set_truth,
    )
    focus_supported = (
        physical_identity_domains[relations.focus_card_id]
        & relations.focus_identity_mask
    ) != 0
    prerequisite_supported = (
        physical_identity_domains[relations.prerequisite_card_id]
        & relations.prerequisite_identity_mask
    ) != 0
    owned_prerequisite_active = (
        relations.owned_prerequisite_valid
        & relations.prerequisite_active[relations.owned_prerequisite_id]
    )
    complete_package = (
        jnp.sum(owned_prerequisite_active, axis=1, dtype=jnp.int32)
        == program.play_connections.prerequisite_count
    )
    owned_prerequisite_supported = prerequisite_supported[
        relations.owned_prerequisite_id
    ]
    prerequisites_supported = jnp.all(
        ~owned_prerequisite_active | owned_prerequisite_supported,
        axis=1,
    )
    return (
        relations.connection_active
        & focus_supported
        & complete_package
        & prerequisites_supported
    )


def _apply_identity_relations(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    identity_domains: jnp.ndarray,
    card_valid: jnp.ndarray,
) -> jnp.ndarray:
    """Apply active typed card--Identity relations without guessing guards."""

    provenance_active = _provenance_activation(program, state, frame_id)

    def apply_table(
        table,
        card_field: str,
        mask_field: str,
        decision_field: str,
        provenance_field: str | None = None,
        row_enabled: jnp.ndarray | None = None,
        row_active: jnp.ndarray | None = None,
        resolved_masks: jnp.ndarray | None = None,
    ):
        """Apply one typed relation table to the shared card domains."""

        cards = getattr(table, card_field)
        masks = getattr(table, mask_field)
        decision_ids = getattr(table, decision_field)
        if row_enabled is None:
            row_enabled = jnp.ones_like(table.valid)

        def apply_row(index, domains):
            """Intersect one active relation row into its referenced card."""

            card = cards[index]
            safe_card = jnp.maximum(card, 0)
            decision = decision_ids[index]
            safe_decision = jnp.maximum(decision, 0)
            if resolved_masks is None:
                relation_mask = masks[index].astype(jnp.uint32) & jnp.where(
                    decision >= 0,
                    state.decision_domains[safe_decision],
                    jnp.uint32(_FULL_IDENTITY_MASK),
                )
            else:
                relation_mask = resolved_masks[index]
            provenance_id = (
                jnp.asarray(-1, dtype=jnp.int32)
                if provenance_field is None
                else getattr(table, provenance_field)[index]
            )
            safe_provenance = jnp.maximum(provenance_id, 0)
            base_active = (
                card_valid[safe_card]
                & _guard_is_true(
                    program,
                    state.decision_domains,
                    table.guard_id[index],
                )
                & _source_is_active(
                    program,
                    state,
                    table.source_id[index],
                    frame_id,
                )
                if row_active is None
                else row_active[index]
            )
            active = (
                table.valid[index]
                & row_enabled[index]
                & base_active
                & ((provenance_id < 0) | provenance_active[safe_provenance])
            )
            narrowed = (domains[safe_card] & relation_mask).astype(jnp.uint32)
            return domains.at[safe_card].set(
                jnp.where(active, narrowed, domains[safe_card])
            )

        return lax.fori_loop(0, table.count, apply_row, identity_domains)

    connections = program.play_connections
    prerequisites = program.play_prerequisites
    connection_axis = jnp.arange(connections.valid.size, dtype=jnp.int32)
    safe_prerequisite_connections = jnp.clip(
        prerequisites.connection_id,
        0,
        connections.valid.size - 1,
    )
    prerequisite_connection_exists = (
        (prerequisites.connection_id >= 0)
        & (prerequisites.connection_id < connections.valid.size)
        & connections.valid[safe_prerequisite_connections]
    )

    # Historical clue lanes share one accepted-source guard.  Each connection
    # and its prerequisite slice is a disjunctive package; different Sources
    # remain independent conjuncts.
    packaged_connections = connections.valid & (connections.guard_id >= 0)
    packaged_prerequisites = (
        prerequisites.valid
        & prerequisite_connection_exists
        & packaged_connections[safe_prerequisite_connections]
    )
    relations = _play_connection_package_relations(
        program,
        frame_id,
        state,
        identity_domains,
    )

    identity_domains = apply_table(
        connections,
        "focus_card_id",
        "focus_identity_mask",
        "identity_decision_id",
        row_enabled=~packaged_connections,
        row_active=relations.connection_active,
        resolved_masks=relations.focus_identity_mask,
    )
    identity_domains = apply_table(
        prerequisites,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        row_enabled=~packaged_prerequisites,
        row_active=relations.prerequisite_active,
        resolved_masks=relations.prerequisite_identity_mask,
    )
    identity_domains = apply_table(
        program.witnesses,
        "card_id",
        "identity_mask",
        "identity_decision_id",
        "provenance_id",
    )

    connection_masks = relations.focus_identity_mask
    prerequisite_masks = relations.prerequisite_identity_mask
    safe_connection_cards = relations.focus_card_id
    safe_prerequisite_cards = relations.prerequisite_card_id
    connection_active = packaged_connections & relations.connection_active
    prerequisite_active = packaged_prerequisites & relations.prerequisite_active
    owned_prerequisite = (
        relations.owned_prerequisite_valid
        & prerequisite_active[relations.owned_prerequisite_id]
    )
    owned_prerequisite_cards = safe_prerequisite_cards[
        relations.owned_prerequisite_id
    ]
    owned_prerequisite_masks = prerequisite_masks[
        relations.owned_prerequisite_id
    ]
    card_axis = jnp.arange(MAX_CARDS, dtype=jnp.int32)
    prerequisite_for_card = owned_prerequisite[:, :, None] & (
        owned_prerequisite_cards[:, :, None] == card_axis[None, None, :]
    )
    package_mentions_card = jnp.any(prerequisite_for_card, axis=1)
    package_card_masks = jnp.bitwise_and.reduce(
        jnp.where(
            prerequisite_for_card,
            owned_prerequisite_masks[:, :, None],
            jnp.uint32(_FULL_IDENTITY_MASK),
        ),
        axis=1,
    )
    same_package_group = (
        packaged_connections[:, None]
        & packaged_connections[None, :]
        & (connections.source_id[:, None] == connections.source_id[None, :])
        & (connections.guard_id[:, None] == connections.guard_id[None, :])
        & (connections.focus_card_id[:, None] == connections.focus_card_id[None, :])
    )
    earlier_connection = connection_axis[None, :] < connection_axis[:, None]
    package_group_leader = packaged_connections & ~jnp.any(
        same_package_group & earlier_connection,
        axis=1,
    )

    def apply_package_group(index, domains):
        """Narrow one equivalent connection-package group by joint support."""

        group = same_package_group[index]
        focus_card = safe_connection_cards[index]
        focus_compatible = (domains[safe_connection_cards] & connection_masks) != 0
        prerequisites_compatible = jnp.all(
            ~package_mentions_card | ((domains[None, :] & package_card_masks) != 0),
            axis=1,
        )
        compatible = (
            group & connection_active & focus_compatible & prerequisites_compatible
        )
        focus_support = jnp.bitwise_or.reduce(
            jnp.where(compatible, connection_masks, jnp.uint32(0))
        )
        group_mentions_card = jnp.any(
            group[:, None] & package_mentions_card,
            axis=0,
        )
        # A compatible package that omits a card leaves that card unconstrained.
        package_card_support = jnp.where(
            package_mentions_card,
            package_card_masks,
            jnp.uint32(_FULL_IDENTITY_MASK),
        )
        prerequisite_support = jnp.bitwise_or.reduce(
            jnp.where(
                compatible[:, None],
                package_card_support,
                jnp.uint32(0),
            ),
            axis=0,
        )
        narrowed = jnp.where(
            group_mentions_card,
            domains & prerequisite_support,
            domains,
        )
        narrowed = narrowed.at[focus_card].set(narrowed[focus_card] & focus_support)
        group_active = package_group_leader[index] & connection_active[index]
        return jnp.where(group_active, narrowed, domains)

    # Package compatibility is domain-dependent, so independent source groups
    # are propagated to a monotone fixed point rather than relying on row order.
    def package_condition(loop_state):
        """Continue package propagation while domains change within its bound."""

        iteration, _, changed = loop_state
        return changed & (iteration < MAX_CARDS * NUM_IDENTITIES)

    def package_body(loop_state):
        """Apply every package-group leader once to the current domains."""

        iteration, domains, _ = loop_state
        narrowed = lax.fori_loop(
            0,
            connections.count,
            apply_package_group,
            domains,
        )
        return iteration + jnp.int32(1), narrowed, jnp.any(narrowed != domains)

    _, identity_domains, _ = lax.while_loop(
        package_condition,
        package_body,
        (
            jnp.asarray(0, dtype=jnp.int32),
            identity_domains,
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    return identity_domains


def prepare_knowledge_frame_domains(
    program: GuardedTemporalConstraintProgram,
    frame_id: jnp.ndarray,
    state: SolverState,
    assumed_card_id: jnp.ndarray,
    assumed_identity_mask: jnp.ndarray,
    assumed_identity_domains: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Build the exact domains entering cardinality propagation."""

    restrictions = program.identity_restrictions
    domains = jnp.full((MAX_CARDS,), _FULL_IDENTITY_MASK, dtype=jnp.uint32)
    card_valid = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)

    def apply_restriction(index, restriction_state):
        """Apply one available frame-local identity restriction to a card."""

        current_domains, current_valid = restriction_state
        card = restrictions.card_id[index]
        safe_card = jnp.maximum(card, 0)
        applies = (
            restrictions.valid[index]
            & (restrictions.frame_id[index] == frame_id)
            & _guard_is_true(
                program, state.decision_domains, restrictions.guard_id[index]
            )
            & _source_is_active(program, state, restrictions.source_id[index], frame_id)
            & _evidence_is_available(
                program, state, restrictions.evidence_id[index], frame_id
            )
            & (card >= 0)
            & (card < MAX_CARDS)
        )
        narrowed = (
            current_domains[safe_card] & restrictions.allowed_identity_mask[index]
        )
        current_domains = current_domains.at[safe_card].set(
            jnp.where(applies, narrowed, current_domains[safe_card])
        )
        current_valid = current_valid.at[safe_card].set(
            current_valid[safe_card] | applies
        )
        return current_domains, current_valid

    domains, card_valid = lax.fori_loop(
        0,
        restrictions.count,
        apply_restriction,
        (domains, card_valid),
    )
    safe_assumed_card = jnp.maximum(assumed_card_id, 0)
    assumption_applies = (assumed_card_id >= 0) & (assumed_card_id < MAX_CARDS)
    assumed_domain = domains[safe_assumed_card] & assumed_identity_mask
    domains = domains.at[safe_assumed_card].set(
        jnp.where(
            assumption_applies,
            assumed_domain,
            domains[safe_assumed_card],
        )
    )
    card_valid = card_valid.at[safe_assumed_card].set(
        card_valid[safe_assumed_card] | assumption_applies
    )
    assumed_valid = assumed_identity_domains != 0
    domains = jnp.where(
        assumed_valid,
        domains & assumed_identity_domains,
        domains,
    )
    card_valid |= assumed_valid
    domains = _apply_identity_relations(program, frame_id, state, domains, card_valid)
    nonempty = jnp.all(jnp.where(card_valid, domains != 0, True))
    return domains, card_valid, nonempty
