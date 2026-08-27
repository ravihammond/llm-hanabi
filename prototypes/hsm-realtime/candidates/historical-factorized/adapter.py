"""Device-only canonical accepted-plan adapter for factorized history."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp

from obl.obl_train.conventions.h_group.rules.meaning import Classifier, FocusedMeaning
from obl.obl_train.conventions.h_group.history.fixed_point import (
    MistakenActionResolution,
    _disable_proven_sources,
    _mistaken_actions_from_proofs,
    _proven_historical_roots,
    empty_mistaken_actions,
)
from obl.obl_train.conventions.h_group.solver.plan_compilation import knowledge_frame_id
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
    NUM_CLASSIFIERS,
    PhysicalPredicatePolarity,
)

import factorized


_HERE = Path(__file__).resolve().parent
_INTEGRATED = _HERE.parent / "integrated-dense-engine"
_FULL = jnp.uint32(factorized.FULL_IDENTITY_MASK)
_SAVE_MEANING = jnp.asarray(
    (
        int(FocusedMeaning.FIVE_SAVE),
        int(FocusedMeaning.TWO_SAVE),
        int(FocusedMeaning.CRITICAL_SAVE),
    ),
    dtype=jnp.int32,
)
_SCALAR_ALLOWED = jnp.asarray(
    (False, True, False, False, False, False, True, True, True),
    dtype=jnp.bool_,
)


def _load_integrated(name: str):
    """Load one reviewed integrated helper without package mutation."""

    path = _INTEGRATED / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"factorized_adapter_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


normalizer = _load_integrated("normalizer")
historical_dense = _load_integrated("historical_dense")
accepted_history = _load_integrated("accepted_history")
selected_classifier = _load_integrated("selected_classifier")


class _SetSemantics(NamedTuple):
    """Exact semantic ownership of every physical predicate set."""

    finesse: jax.Array
    two_save: jax.Array
    root_boundary: jax.Array
    action_id: jax.Array
    valid_input: jax.Array


class _Routes(NamedTuple):
    """Rectangle routes, scalar channels, and writer-census validity."""

    focused: jax.Array
    finesse: jax.Array
    two_save: jax.Array
    good_touch: jax.Array
    scalar: jax.Array
    valid_input: jax.Array


class FactorizedMistakenResult(NamedTuple):
    """Two-pass Mistaken result from one cut-independent primitive compilation."""

    resolution: MistakenActionResolution
    within_capacity: jax.Array
    valid_input: jax.Array
    pass_count: jax.Array


class _AtomicInputs(NamedTuple):
    """Values derived together from one boundary/request/compiler coordinate."""

    history: object
    context: object
    played_stable_card: jax.Array
    accepted_complete: jax.Array
    coordinate_valid: jax.Array


def _two_save_gate_certificate(plan, safe_output, safe_set, two_row):
    """Prove each guarded 2-Save set implies its direct focus mask."""

    sets = plan.physical_predicate_sets
    outputs = plan.output_contributions
    interpretations = plan.focused_interpretations
    clauses = sets.clause_count[safe_set].astype(jnp.int32)
    clause_axis = jnp.arange(sets.atom_count.shape[1], dtype=jnp.int32)
    clause_active = clause_axis[None, :] < clauses[:, None]
    atoms = sets.atom_count[safe_set].astype(jnp.int32)
    atom_axis = jnp.arange(sets.physical_card_ids.shape[2], dtype=jnp.int32)
    atom_active = clause_active[:, :, None] & (
        atom_axis[None, None, :] < atoms[:, :, None]
    )
    cards = sets.physical_card_ids[safe_set]
    masks = sets.identity_masks[safe_set]
    polarity = sets.polarity[safe_set]
    on_focus = atom_active & (
        cards == interpretations.focus_card_id[:, None, None]
    )
    exclude = polarity == int(PhysicalPredicatePolarity.EXCLUDE)
    focus_constraint = jnp.where(
        on_focus,
        jnp.where(exclude, _FULL & ~masks, masks),
        _FULL,
    )
    allowed_focus = jnp.bitwise_and.reduce(focus_constraint, axis=-1)
    direct = outputs.identity_mask[safe_output]
    clause_implies = (allowed_focus & ~direct[:, None]) == 0
    expected_true = jnp.all(
        outputs.physical_predicate_set_expected[safe_output], axis=1
    )
    direct_ok = (direct != 0) & ((direct & ~_FULL) == 0)
    return jnp.all(
        ~two_row
        | (
            expected_true
            & direct_ok
            & jnp.all(~clause_active | clause_implies, axis=1)
        )
    )


def _set_semantics(plan) -> _SetSemantics:
    """Type each stored physical set through its paired focused output."""

    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    output_id = interpretations.output_start.astype(jnp.int32)
    output_in_range = (output_id >= 0) & (output_id < outputs.valid.size)
    safe_output = jnp.clip(output_id, 0, outputs.valid.size - 1)
    set_count = outputs.physical_predicate_set_count[safe_output].astype(jnp.int32)
    set_id = outputs.physical_predicate_set_ids[safe_output, 0].astype(jnp.int32)
    set_in_range = (set_id >= 0) & (set_id < plan.physical_predicate_sets.valid.size)
    meaning = interpretations.meaning.astype(jnp.int32)
    set_valid_at_output = plan.physical_predicate_sets.valid[
        jnp.clip(set_id, 0, plan.physical_predicate_sets.valid.size - 1)
    ]
    mapped = (
        interpretations.valid
        & output_in_range
        & outputs.valid[safe_output]
        & (set_count == 1)
        & set_in_range
        & set_valid_at_output
    )
    finesse_row = mapped & (meaning == int(FocusedMeaning.PLAY))
    two_row = mapped & (meaning == int(FocusedMeaning.TWO_SAVE))
    set_axis = jnp.arange(plan.physical_predicate_sets.valid.size, dtype=jnp.int32)
    matches = set_id[:, None] == set_axis[None, :]
    finesse_count = jnp.sum(finesse_row[:, None] & matches, axis=0, dtype=jnp.int32)
    two_count = jnp.sum(two_row[:, None] & matches, axis=0, dtype=jnp.int32)
    mapped_count = jnp.sum(mapped[:, None] & matches, axis=0, dtype=jnp.int32)
    source_id = interpretations.source_id.astype(jnp.int32)
    source_in_range = (source_id >= 0) & (source_id < plan.sources.valid.size)
    source_safe = jnp.clip(source_id, 0, plan.sources.valid.size - 1)
    source_transition = plan.sources.source_transition_index[source_safe]
    root_by_set = jnp.max(
        jnp.where(mapped[:, None] & matches, source_transition[:, None], -1), axis=0
    )
    action_by_set = jnp.max(
        jnp.where(mapped[:, None] & matches, interpretations.action_id[:, None], -1),
        axis=0,
    )
    paired = (
        interpretations.valid
        & output_in_range
        & outputs.valid[safe_output]
        & source_in_range
        & plan.sources.valid[source_safe]
        & (outputs.source_id[safe_output] == interpretations.source_id)
        & (outputs.physical_card_id[safe_output] == interpretations.focus_card_id)
    )
    set_valid = plan.physical_predicate_sets.valid
    allowed_owner = finesse_row | two_row
    output_set_padding = jnp.all(
        outputs.physical_predicate_set_ids[safe_output, 1:] == -1, axis=1
    )
    two_gate_ok = _two_save_gate_certificate(
        plan, safe_output, jnp.clip(set_id, 0, set_valid.size - 1), two_row
    )
    valid = (
        jnp.all(~set_valid | (mapped_count == 1))
        & jnp.all(~mapped | allowed_owner)
        & jnp.all(~mapped | output_set_padding)
        & jnp.all(~interpretations.valid | paired)
        & jnp.all(~interpretations.valid | (set_count <= 1))
        & jnp.all(~interpretations.valid | (set_count == 0) | mapped)
        & two_gate_ok
    )
    return _SetSemantics(
        finesse_count == 1,
        two_count == 1,
        root_by_set,
        action_by_set,
        valid,
    )


def _guarded_pair_certificate(plan, sets: _SetSemantics):
    """Authenticate the exact Follow/negative-Violation pair for each set."""

    licenses = plan.action_licenses
    set_count = licenses.physical_predicate_set_count.astype(jnp.int32)
    set_id = licenses.physical_predicate_set_ids[:, 0].astype(jnp.int32)
    set_capacity = plan.physical_predicate_sets.valid.size
    in_range = (set_id >= 0) & (set_id < set_capacity)
    safe_set = jnp.clip(set_id, 0, set_capacity - 1)
    candidate = (
        licenses.valid
        & (licenses.source_id == -1)
        & (set_count == 1)
        & (licenses.classifier_id == int(Classifier.FOCUSED_CLUE))
    )
    payload = (
        in_range
        & plan.physical_predicate_sets.valid[safe_set]
        & (licenses.classifier_id == int(Classifier.FOCUSED_CLUE))
        & (licenses.decision_id == -1)
        & (licenses.guard_id == -1)
        & (licenses.required_source_count == 0)
        & jnp.all(licenses.required_source_ids == -1, axis=1)
        & (licenses.physical_predicate_count == 0)
        & jnp.all(licenses.physical_card_ids == -1, axis=1)
        & jnp.all(licenses.physical_identity_masks == 0, axis=1)
        & jnp.all(licenses.physical_predicate_set_ids[:, 1:] == -1, axis=1)
        & jnp.all(licenses.physical_predicate_set_expected, axis=1)
        & (licenses.formula_id == -1)
        & licenses.formula_expected
        & (licenses.root_boundary == sets.root_boundary[safe_set])
        & (licenses.action_id == sets.action_id[safe_set])
    )
    follow = candidate & payload & licenses.positive & (
        licenses.kind == int(LicenseKind.FOLLOW)
    )
    violation = candidate & payload & ~licenses.positive & (
        licenses.kind == int(LicenseKind.VIOLATION)
    )
    follow_count = jnp.zeros((set_capacity,), jnp.int32).at[safe_set].add(
        follow.astype(jnp.int32)
    )
    violation_count = jnp.zeros((set_capacity,), jnp.int32).at[safe_set].add(
        violation.astype(jnp.int32)
    )
    owned = plan.physical_predicate_sets.valid
    canonical_rows = jnp.all(~candidate | (follow | violation))
    exact_pairs = jnp.all(~owned | ((follow_count == 1) & (violation_count == 1)))
    no_orphans = jnp.all(~(follow | violation) | owned[safe_set])
    return canonical_rows & exact_pairs & no_orphans


def _license_routes(plan, roots, ir, sets: _SetSemantics) -> _Routes:
    """Classify every Violation row and normalized rectangle exactly once."""

    licenses = plan.action_licenses
    rows = ir.rectangle_license_id.astype(jnp.int32)
    kind = licenses.kind.astype(jnp.int32)
    classifier = licenses.classifier_id.astype(jnp.int32)
    source = licenses.source_id.astype(jnp.int32)
    set_count = licenses.physical_predicate_set_count.astype(jnp.int32)
    direct_count = licenses.physical_predicate_count.astype(jnp.int32)
    set_id = licenses.physical_predicate_set_ids[:, 0].astype(jnp.int32)
    safe_set = jnp.clip(set_id, 0, plan.physical_predicate_sets.valid.size - 1)
    violation = licenses.valid & (kind == int(LicenseKind.VIOLATION))
    focus = violation & licenses.positive & (source == -1) & (
        classifier == int(Classifier.FOCUSED_CLUE)
    ) & (set_count == 0) & (direct_count == 1)
    guarded = violation & ~licenses.positive & (source == -1) & (
        classifier == int(Classifier.FOCUSED_CLUE)
    ) & (set_count == 1) & (direct_count == 0)
    finesse = guarded & sets.finesse[safe_set]
    two_save = guarded & sets.two_save[safe_set]
    good = violation & licenses.positive & (source == -1) & (
        classifier == int(Classifier.GOOD_TOUCH)
    ) & (set_count == 0) & (direct_count >= 1)
    classifier_in_range = (classifier >= 0) & (classifier < NUM_CLASSIFIERS)
    scalar = (
        violation
        & licenses.positive
        & (source == -1)
        & (set_count == 0)
        & (direct_count == 0)
        & classifier_in_range
        & _SCALAR_ALLOWED[jnp.clip(classifier, 0, NUM_CLASSIFIERS - 1)]
    )
    sourced = violation & licenses.positive & (source >= 0) & (
        classifier == int(Classifier.PLAY_RESPONSE)
    )
    root = licenses.root_boundary.astype(jnp.int32)
    root_in_range = (root >= 0) & (root < factorized.ROOT_CAPACITY)
    safe_root = jnp.clip(root, 0, factorized.ROOT_CAPACITY - 1)
    root_ok = root_in_range & roots.valid[safe_root] & (
        licenses.action_id == roots.action_id[safe_root]
    ) & (
        licenses.root_boundary == roots.pre_action_boundary[safe_root]
    )
    supported = focus | finesse | two_save | good | scalar | sourced
    guarded_root = (~guarded) | (sets.root_boundary[safe_set] == root)
    valid = jnp.all(~violation | (supported & root_ok & guarded_root))
    active = ir.rectangle_valid
    return _Routes(
        active & focus[rows],
        active & finesse[rows],
        active & two_save[rows],
        active & good[rows],
        _scatter_scalar(scalar, root, classifier),
        valid,
    )


def _scatter_scalar(rows: jax.Array, roots: jax.Array, classifiers: jax.Array):
    """Scatter scalar routes in linear license work and fixed output space."""

    root_ok = (roots >= 0) & (roots < factorized.ROOT_CAPACITY)
    classifier_ok = (classifiers >= 0) & (classifiers < NUM_CLASSIFIERS)
    active = rows & root_ok & classifier_ok
    safe_root = jnp.clip(roots, 0, factorized.ROOT_CAPACITY - 1)
    safe_classifier = jnp.clip(classifiers, 0, NUM_CLASSIFIERS - 1)
    flat = safe_root * NUM_CLASSIFIERS + safe_classifier
    counts = jnp.zeros(
        (factorized.ROOT_CAPACITY * NUM_CLASSIFIERS,), dtype=jnp.int32
    ).at[flat].add(active.astype(jnp.int32))
    return counts.reshape(factorized.ROOT_CAPACITY, NUM_CLASSIFIERS) != 0


def _pack_route(route, rows, masks, capacity: int):
    """Pack one rectangle family independently for every historical root."""

    root_axis = jnp.arange(factorized.ROOT_CAPACITY, dtype=jnp.int32)

    def pack(root):
        selected = route & (rows == root)
        count = jnp.sum(selected, dtype=jnp.int32)
        ids = jnp.nonzero(selected, size=capacity, fill_value=0)[0]
        valid = jnp.arange(capacity, dtype=jnp.int32) < count
        return valid, jnp.where(valid[:, None], masks[ids], jnp.uint32(0)), count <= capacity

    return jax.vmap(pack)(root_axis)


def _source_interpretations(plan, history, context):
    """Build ordinary Source boxes and validate every paired Save output."""

    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    output_id = interpretations.output_start.astype(jnp.int32)
    in_range = (output_id >= 0) & (output_id < outputs.valid.size)
    safe_output = jnp.clip(output_id, 0, outputs.valid.size - 1)
    meaning = interpretations.meaning.astype(jnp.int32)
    save = interpretations.valid & jnp.any(meaning[:, None] == _SAVE_MEANING, axis=1)
    source = interpretations.source_id.astype(jnp.int32)
    source_in_range = (source >= 0) & (source < plan.sources.valid.size)
    safe_source = jnp.clip(source, 0, plan.sources.valid.size - 1)
    set_count = outputs.physical_predicate_set_count[safe_output].astype(jnp.int32)
    paired = (
        in_range
        & outputs.valid[safe_output]
        & source_in_range
        & plan.sources.valid[safe_source]
        & (outputs.source_id[safe_output] == source)
        & (outputs.physical_card_id[safe_output] == interpretations.focus_card_id)
    )
    source_axis = jnp.arange(plan.sources.valid.size, dtype=jnp.int32)
    ordinary = save & paired & (set_count == 0)
    owner = ordinary[:, None] & (source[:, None] == source_axis[None, :])
    merged = jnp.bitwise_or.reduce(
        jnp.where(owner, outputs.identity_mask[safe_output, None], jnp.uint32(0)), axis=0
    )
    transition = plan.sources.source_transition_index.astype(jnp.int32)
    safe_transition = jnp.clip(transition, 0, factorized.ROOT_CAPACITY - 1)
    source_focus = jnp.where(
        plan.sources.valid,
        history.source_graph.chronology.focus_card_id[safe_transition],
        0,
    )
    box_valid, boxes, unary_ok = _normalize_unary(source_focus, merged, context)
    output_ok = jnp.all(~save | paired) & jnp.all(
        ~save | (interpretations.focus_card_id == source_focus[safe_source])
    )
    return box_valid, boxes, source_focus, output_ok & unary_ok


def _normalize_unary(cards, masks, context):
    """Normalize merged ordinary Source masks against the shared frontier."""

    in_range = (cards >= 0) & (cards < 50)
    safe_card = jnp.clip(cards, 0, 49)
    matches = context.frontier_valid[None, :] & (
        cards[:, None] == context.frontier_cards[None, :]
    )
    match_count = jnp.sum(matches, axis=1, dtype=jnp.int32)
    domain = context.identity_domains[safe_card]
    singleton = (domain != 0) & (jax.lax.population_count(domain) == 1)
    fixed_true = singleton & ((domain & masks) != 0)
    truth = (match_count == 1) | ((match_count == 0) & fixed_true)
    boxes = jnp.where(matches, masks[:, None], _FULL)
    valid = (masks != 0) & truth
    canonical = jnp.all(
        (masks == 0) | (in_range & (match_count <= 1) & ((masks & ~_FULL) == 0))
    )
    return valid, jnp.where(valid[:, None], boxes, jnp.uint32(0)), canonical


def _source_license_certificate(plan, roots, played, root_is_play):
    """Validate each root's ordered Source-response prefix exactly."""

    licenses = plan.action_licenses
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    output_id = interpretations.output_start.astype(jnp.int32)
    output_ok = (output_id >= 0) & (output_id < outputs.valid.size)
    safe_output = jnp.clip(output_id, 0, outputs.valid.size - 1)
    meaning = interpretations.meaning.astype(jnp.int32)
    save = interpretations.valid & output_ok & jnp.any(
        meaning[:, None] == _SAVE_MEANING, axis=1
    )
    source = interpretations.source_id.astype(jnp.int32)
    safe_source = jnp.clip(source, 0, plan.sources.valid.size - 1)
    sourced = licenses.valid & (licenses.source_id >= 0)
    root_boundary = roots.pre_action_boundary.astype(jnp.int32)
    eligible = (
        save[None, :]
        & root_is_play[:, None]
        & (played[:, None] == interpretations.focus_card_id[None, :])
        & (
            plan.sources.source_transition_index[safe_source][None, :]
            < root_boundary[:, None]
        )
    )
    actual = (
        sourced[None, :]
        & (licenses.root_boundary[None, :] == root_boundary[:, None])
        & (licenses.action_id[None, :] == roots.action_id[:, None])
    )
    actual_count = jnp.sum(actual, axis=1, dtype=jnp.int32)
    expected_count = jnp.sum(eligible, axis=1, dtype=jnp.int32)
    capacity = interpretations.valid.size
    positions = jnp.arange(capacity, dtype=jnp.int32)[None, :]
    actual_id = jax.vmap(
        lambda mask: jnp.nonzero(mask, size=capacity, fill_value=0)[0]
    )(actual)
    expected_id = jax.vmap(
        lambda mask: jnp.nonzero(mask, size=capacity, fill_value=0)[0]
    )(eligible)
    active = positions < expected_count[:, None]
    payload_equal = _source_payload_equal(
        plan, actual_id, expected_id, safe_output
    )
    counts_equal = (actual_count == expected_count) & (actual_count <= capacity)
    return jnp.all(counts_equal) & jnp.all(~active | payload_equal)


def _source_payload_equal(plan, actual_id, expected_id, safe_output):
    """Compare one ordered license/output pair at every packed position."""

    licenses = plan.action_licenses
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    output_id = safe_output[expected_id]
    expected_count = (outputs.identity_mask[output_id] != 0).astype(jnp.int32)
    same = licenses.source_id[actual_id] == interpretations.source_id[expected_id]
    same &= licenses.positive[actual_id]
    same &= licenses.kind[actual_id] == int(LicenseKind.VIOLATION)
    same &= licenses.classifier_id[actual_id] == int(Classifier.PLAY_RESPONSE)
    same &= licenses.decision_id[actual_id] == -1
    same &= licenses.guard_id[actual_id] == interpretations.guard_id[expected_id]
    same &= licenses.required_source_count[actual_id] == 0
    same &= jnp.all(licenses.required_source_ids[actual_id] == -1, axis=-1)
    same &= licenses.physical_predicate_count[actual_id] == expected_count
    same &= licenses.physical_card_ids[actual_id, 0] == interpretations.focus_card_id[
        expected_id
    ]
    same &= licenses.physical_identity_masks[actual_id, 0] == outputs.identity_mask[
        output_id
    ]
    same &= jnp.all(licenses.physical_card_ids[actual_id, 1:] == -1, axis=-1)
    same &= jnp.all(licenses.physical_identity_masks[actual_id, 1:] == 0, axis=-1)
    same &= licenses.physical_predicate_set_count[actual_id] == (
        outputs.physical_predicate_set_count[output_id]
    )
    same &= jnp.all(
        licenses.physical_predicate_set_ids[actual_id]
        == outputs.physical_predicate_set_ids[output_id],
        axis=-1,
    )
    same &= jnp.all(
        licenses.physical_predicate_set_expected[actual_id]
        == outputs.physical_predicate_set_expected[output_id],
        axis=-1,
    )
    same &= licenses.formula_id[actual_id] == outputs.formula_id[output_id]
    same &= licenses.formula_expected[actual_id] == outputs.formula_expected[output_id]
    return same


def _root_fit_and_frames(plan, roots):
    """Compute exact selected-row fits and required historical ONTIC frames."""

    licenses = plan.action_licenses
    selected = licenses.valid[None, :] & (
        licenses.root_boundary[None, :] == roots.pre_action_boundary[:, None]
    ) & (licenses.action_id[None, :] == roots.action_id[:, None])
    count = jnp.sum(selected, axis=1, dtype=jnp.int32)
    width = jnp.all(~selected | (licenses.physical_predicate_count[None, :] <= 4), axis=1)
    fit = ~roots.valid | ((count <= 181) & width)
    frames = plan.knowledge_frames
    matches = frames.valid[None, :] & (
        frames.kind[None, :] == int(KnowledgeFrameKind.ONTIC)
    ) & (frames.boundary[None, :] == roots.pre_action_boundary[:, None]) & (
        frames.observer_player[None, :] == roots.observer
    )
    frame_count = jnp.sum(matches, axis=1, dtype=jnp.int32)
    return fit, jnp.all(~roots.valid | (frame_count == 1))


def _assemble_descriptors(families, source_map, ordinary_valid, ordinary_boxes):
    """Concatenate fixed family prefixes and the source-keyed ordinary slot."""

    safe_source = jnp.clip(source_map, 0, factorized.SOURCE_CAPACITY - 1)
    mapped = (
        (source_map >= 0)
        & (source_map < factorized.SOURCE_CAPACITY)
        & ordinary_valid[safe_source]
    )
    valid = jnp.concatenate(
        tuple(item[0] for item in families) + (mapped[:, None],), axis=1
    )
    ordinary = jnp.where(
        mapped[:, None], ordinary_boxes[safe_source], jnp.uint32(0)
    )[:, None, :]
    masks = jnp.concatenate(
        tuple(item[1] for item in families) + (ordinary,), axis=1
    )
    return valid, masks


def _played_stable_cards(boundary, history):
    """Derive accepted-play Stable Cards from canonical public hand geometry."""

    roots = history.historical_roots
    hand_size = boundary.hand_size.astype(jnp.int32)
    action = roots.action_id.astype(jnp.int32)
    actor = roots.historical_actor.astype(jnp.int32)
    root_boundary = roots.pre_action_boundary.astype(jnp.int32)
    play_slot = action - hand_size
    root_in_range = (root_boundary >= 0) & (
        root_boundary < boundary.actors.hand_card_ids_by_player.shape[0]
    )
    actor_in_range = (actor >= 0) & (actor < boundary.replay.num_players)
    slot_in_range = (play_slot >= 0) & (play_slot < hand_size)
    safe_boundary = jnp.clip(
        root_boundary, 0, boundary.actors.hand_card_ids_by_player.shape[0] - 1
    )
    safe_actor = jnp.clip(actor, 0, boundary.actors.hand_card_ids_by_player.shape[1] - 1)
    safe_slot = jnp.clip(play_slot, 0, boundary.actors.hand_card_ids_by_player.shape[2] - 1)
    card = boundary.actors.hand_card_ids_by_player[
        safe_boundary, safe_actor, safe_slot
    ].astype(jnp.int32)
    cell = boundary.actors.hand_valid_by_player[
        safe_boundary, safe_actor, safe_slot
    ]
    is_play = roots.valid & slot_in_range
    geometry = jnp.all(
        ~roots.valid
        | ~slot_in_range
        | (root_in_range & actor_in_range & cell & (card >= 0) & (card < 50))
    )
    return jnp.where(is_play, card, -1), geometry


def _coordinate_certificate(boundary, compilation, request, history, context):
    """Authenticate every externally visible request/boundary coordinate."""

    replay = boundary.replay
    roots = history.historical_roots
    axis = jnp.arange(roots.valid.size, dtype=jnp.int16)
    target = request.target_boundary.astype(jnp.int32)
    expected_frame = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    target_in_range = (target >= 0) & (target < replay.current_player.size)
    safe_target = jnp.clip(target, 0, replay.current_player.size - 1)
    expected_valid = axis < request.target_boundary
    root_prefix = jnp.array_equal(roots.valid, expected_valid)
    root_rows = jnp.all(
        ~roots.valid
        | (
            (roots.pre_action_boundary == axis)
            & (roots.historical_actor == replay.current_player[axis])
            & (roots.action_id == replay.transition_action_id[axis])
        )
    )
    topology_action_count = 2 * replay.hand_size + 10 * (replay.num_players - 1) + 1
    compiled_masks = compilation.candidate_identity_masks
    prepared_masks = boundary.candidate_identity_masks
    mask_geometry = jnp.all(
        jnp.where(
            boundary.cell_valid,
            (compiled_masks != 0)
            & ((compiled_masks & ~_FULL) == 0)
            & ((compiled_masks & ~prepared_masks) == 0),
            compiled_masks == 0,
        )
    )
    current_fields = (
        jnp.array_equal(compilation.hand_card_ids, boundary.hand_card_ids)
        & jnp.array_equal(compilation.hand_valid, boundary.cell_valid)
        & mask_geometry
    )
    return (
        (replay.target_boundary == request.target_boundary)
        & (replay.evidence_boundary == request.evidence_boundary)
        & (replay.perspective_player == request.perspective_player)
        & (replay.num_players == 5)
        & (replay.hand_size == 4)
        & (boundary.hand_size == replay.hand_size)
        & target_in_range
        & (boundary.actor == replay.current_player[safe_target])
        & (roots.observer == request.perspective_player)
        & (history.source_graph.built_through_boundary == request.target_boundary)
        & (context.frame_id == expected_frame)
        & (request.action_count == topology_action_count)
        & (request.noop_action_id == request.action_count - 1)
        & root_prefix
        & root_rows
        & current_fields
    )


def _atomic_inputs_from_compilation(boundary, compilation, request) -> _AtomicInputs:
    """Build test-only raw-compilation inputs; selected code does not call this."""

    accepted = accepted_history.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = selected_classifier.build_dense_physical_context(
        accepted.history.plan, frame_id
    )
    played, played_valid = _played_stable_cards(boundary, accepted.history)
    coordinate_valid = _coordinate_certificate(
        boundary, compilation, request, accepted.history, context
    )
    return _AtomicInputs(
        accepted.history,
        context,
        played,
        accepted.accepted_complete_fit,
        coordinate_valid & played_valid,
    )


def _atomic_inputs_from_trusted_chronology(boundary, chronology, request):
    """Immediately consume one opaque compiler-produced chronology result."""

    values = _atomic_inputs_from_compilation(
        boundary, chronology.compilation, request
    )
    upstream_valid = (
        chronology.validity.exact_output & chronology.validity.protocol_valid
    )
    return _AtomicInputs(
        values.history,
        values.context,
        values.played_stable_card,
        values.accepted_complete,
        values.coordinate_valid & upstream_valid,
    )


def _build_factorized_history(
    history,
    context,
    played_stable_card,
    accepted_complete,
    coordinate_valid,
    disabled_by_cut,
) -> factorized.FactorizedHistory:
    """Adapt values emitted by the atomic compiler to factorized IR."""

    plan = history.plan
    roots = history.historical_roots
    ir = normalizer.normalize_action_license_rectangles(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    sets = _set_semantics(plan)
    guarded_pairs_ok = _guarded_pair_certificate(plan, sets)
    routes = _license_routes(plan, roots, ir, sets)
    rectangle_rows = plan.action_licenses.root_boundary[
        ir.rectangle_license_id.astype(jnp.int32)
    ].astype(jnp.int32)
    families = (
        _pack_route(routes.focused, rectangle_rows, ir.axis_masks, 1),
        _pack_route(routes.finesse, rectangle_rows, ir.axis_masks, 1),
        _pack_route(routes.two_save, rectangle_rows, ir.axis_masks, 5),
        _pack_route(routes.good_touch, rectangle_rows, ir.axis_masks, 34),
    )
    ordinary_valid, ordinary_boxes, source_focus, source_output_ok = (
        _source_interpretations(plan, history, context)
    )
    source_map = history.source_by_transition[: factorized.ROOT_CAPACITY]
    descriptor_valid, descriptor_masks = _assemble_descriptors(
        families, source_map, ordinary_valid, ordinary_boxes
    )
    root_fit, frames_ok = _root_fit_and_frames(plan, roots)
    root_is_play = roots.valid & (roots.action_id >= 4) & (roots.action_id < 8)
    ranks_ok = jnp.all(jnp.stack(tuple(item[2] for item in families)))
    source_license_ok = _source_license_certificate(
        plan, roots, played_stable_card, root_is_play
    )
    accepted_safe = historical_dense.accepted_plan_source_guard_certificate(history)
    base_tail = (context.base_words[-1] & ~jnp.uint32(factorized.LAST_WORD_MASK)) == 0
    played_valid = jnp.all(
        ~roots.valid
        | jnp.where(
            root_is_play,
            (played_stable_card >= 0) & (played_stable_card < 50),
            played_stable_card == -1,
        )
    )
    ir_valid = (
        ir.valid_input & sets.valid_input & routes.valid_input & ranks_ok
        & guarded_pairs_ok & source_output_ok & source_license_ok & frames_ok
        & played_valid & coordinate_valid
    )
    return factorized.FactorizedHistory(
        context.base_words,
        descriptor_valid,
        descriptor_masks,
        routes.scalar,
        source_map,
        plan.sources.valid,
        plan.sources.literal,
        plan.sources.source_transition_index,
        plan.sources.available_from_boundary,
        source_focus,
        roots.valid,
        root_is_play,
        roots.pre_action_boundary,
        played_stable_card,
        root_fit,
        disabled_by_cut,
        accepted_safe,
        accepted_complete,
        context.valid_input & base_tail,
        ir_valid,
    )


def _factorized_from_atomic_inputs(values, disabled_by_cut):
    """Build one cheap-to-validate IR before any pair-family compilation."""

    return _build_factorized_history(
        values.history,
        values.context,
        values.played_stable_card,
        values.accepted_complete,
        values.coordinate_valid,
        disabled_by_cut,
    )


def _build_test_only_factorized_history(
    boundary,
    compilation,
    request,
    disabled_by_cut,
) -> factorized.FactorizedHistory:
    """Expose raw chronology only to isolated differential tests."""

    values = _atomic_inputs_from_compilation(boundary, compilation, request)
    return _factorized_from_atomic_inputs(values, disabled_by_cut)


_build_test_only_factorized_history_jit = jax.jit(
    _build_test_only_factorized_history
)


def _query_one(compiled, disabled_sources):
    """Query exactly one dynamic Source cut while retaining a static cut axis."""

    return factorized.query_compiled_history(compiled, disabled_sources[None, :])


def _finalize(request, history, result, disabled_sources):
    """Apply protected Mistaken proof and monotone Source transfer semantics."""

    fit = result.within_capacity & result.valid_input
    proven = _proven_historical_roots(
        request,
        history,
        result.satisfiable,
        result.universal_final_violation[0],
        fit,
    )
    disabled = _disable_proven_sources(history, proven, disabled_sources)
    return proven, disabled, fit


def _resolve_positive_compiled(
    request,
    history,
    compiled,
) -> FactorizedMistakenResult:
    """Query one authenticated positive history and its optional second cut."""

    empty = jnp.zeros_like(history.plan.sources.valid)
    stage0 = _query_one(compiled, empty)
    _, disabled1, fit0 = _finalize(request, history, stage0, empty)
    run_second = fit0 & jnp.any(disabled1)
    final = jax.lax.cond(
        run_second,
        lambda _: _query_one(compiled, disabled1),
        lambda _: stage0,
        None,
    )
    proven, disabled_final, final_fit = _finalize(
        request, history, final, disabled1
    )
    stable = (
        fit0
        & final_fit
        & (final.within_capacity == stage0.within_capacity)
        & jnp.array_equal(disabled_final, disabled1)
    )
    mistaken = _mistaken_actions_from_proofs(
        history,
        proven & stable,
        final.universal_rule_violation[0],
    )
    return FactorizedMistakenResult(
        MistakenActionResolution(mistaken, disabled1),
        stage0.within_capacity & final.within_capacity,
        stage0.valid_input & final.valid_input & stable,
        jnp.where(run_second, jnp.int32(2), jnp.int32(1)),
    )


def _has_positive_historical_violation(request, history):
    """Detect authenticated positive work before compiling rectangle families."""

    licenses = history.plan.action_licenses
    return jnp.any(
        licenses.valid
        & licenses.positive
        & (licenses.kind == int(LicenseKind.VIOLATION))
        & (licenses.root_boundary >= 0)
        & (licenses.root_boundary < request.target_boundary)
    )


def _no_family_result(history, within_capacity, valid_input):
    """Return the exact empty result for invalid or no-positive histories."""

    empty = jnp.zeros_like(history.plan.sources.valid)
    return FactorizedMistakenResult(
        MistakenActionResolution(empty_mistaken_actions(), empty),
        within_capacity,
        valid_input,
        jnp.asarray(0, dtype=jnp.int32),
    )


def _resolve_prepared_bucketed(request, history, value):
    """Guard all pair joins with cheap fail-closed history validation."""

    within_capacity, valid_input = factorized.factorized_history_status(value)
    has_positive = _has_positive_historical_violation(request, history)
    return jax.lax.cond(
        valid_input & has_positive,
        lambda _: _resolve_positive_compiled(
            request,
            history,
            factorized.compile_factorized_history_bucketed(value),
        ),
        lambda _: _no_family_result(history, within_capacity, valid_input),
        None,
    )


def _resolve_trusted_chronology_bucketed(boundary, chronology, request):
    """Consume opaque retained chronology without exposing its raw compilation."""

    values = _atomic_inputs_from_trusted_chronology(boundary, chronology, request)
    empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    value = _factorized_from_atomic_inputs(values, empty_cut)
    return _resolve_prepared_bucketed(request, values.history, value)


def _resolve_test_only_atomic_bucketed(boundary, compilation, request):
    """Retain a raw-record differential seam outside selected integration."""

    values = _atomic_inputs_from_compilation(boundary, compilation, request)
    empty_cut = jnp.zeros((1, factorized.SOURCE_CAPACITY), dtype=jnp.bool_)
    value = _factorized_from_atomic_inputs(values, empty_cut)
    return _resolve_prepared_bucketed(request, values.history, value)


_resolve_test_only_atomic_bucketed_jit = jax.jit(
    _resolve_test_only_atomic_bucketed
)
