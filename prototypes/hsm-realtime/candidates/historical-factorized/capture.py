"""Canonical-plan adapter and independent dense oracle for captured histories."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from obl.obl_train.conventions.h_group.history.interpretation import (
    compile_chronological_knowledge,
)
from obl.obl_train.conventions.h_group.rules.meaning import Classifier, FocusedMeaning
from obl.obl_train.conventions.h_group.solver.plan_compilation import knowledge_frame_id
from obl.obl_train.conventions.h_group.solver.vocabulary import (
    KnowledgeFrameKind,
    LicenseKind,
    NUM_CLASSIFIERS,
)

import factorized


_HERE = Path(__file__).resolve().parent
_INTEGRATED = _HERE.parent / "integrated-dense-engine"
_FULL = np.uint32(factorized.FULL_IDENTITY_MASK)
_SAVE_MEANINGS = {
    int(FocusedMeaning.FIVE_SAVE),
    int(FocusedMeaning.TWO_SAVE),
    int(FocusedMeaning.CRITICAL_SAVE),
}
_ASSIGNMENT_INDEX = np.arange(factorized.ASSIGNMENT_COUNT, dtype=np.int32)
_ASSIGNMENT_DIVISORS = np.asarray([25**3, 25**2, 25, 1], dtype=np.int32)
_ASSIGNMENT_AXES = (
    _ASSIGNMENT_INDEX[None, :] // _ASSIGNMENT_DIVISORS[:, None]
) % 25
_ASSIGNMENT_BITS = np.left_shift(np.uint32(1), _ASSIGNMENT_AXES.astype(np.uint32))


def _load_module(name: str):
    """Load one isolated integrated-candidate helper read-only."""

    path = _INTEGRATED / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"factorized_capture_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class CapturedCase:
    """One protected-plan capture plus exact normalized row evidence."""

    value: factorized.FactorizedHistory
    plan: object
    history: object
    context: object
    rectangle_ir: object
    request: object
    boundary: object
    compilation: object
    boundary_count: int
    accepted_safe: bool
    accepted_complete: bool


def _prepare_capture(boundary_count: int, *, mcvp_enabled: bool = False):
    """Build protected-compatible history, context, and capacity certificates."""

    fixture = _load_module("trusted_fixture")
    selected = _load_module("selected_classifier")
    accepted = _load_module("accepted_history")
    historical = _load_module("historical_dense")
    boundary, request, shape, compilation, history = fixture.prepared_history(
        boundary_count, seed=0
    )
    if mcvp_enabled:
        request = request.replace(mcvp_enabled=True)
        compilation = compile_chronological_knowledge(boundary, request, shape)
    normalized = accepted.interpret_accepted_actions_with_fit(
        boundary, compilation, request
    )
    frame_id = knowledge_frame_id(
        request.target_boundary,
        request.perspective_player,
        boundary.replay.num_players,
        KnowledgeFrameKind.ONTIC,
    )
    context = selected.build_dense_physical_context(normalized.history.plan, frame_id)
    safe = historical.accepted_plan_source_guard_certificate(normalized.history)
    jax.block_until_ready((normalized, context, safe))
    same_as_protected = jax.tree_util.tree_all(
        jax.tree.map(jnp.array_equal, normalized.history, history)
    )
    if not mcvp_enabled and not same_as_protected:
        raise ValueError("activation-normalized compiler changed the protected plan")
    history = normalized.history
    return boundary, request, compilation, history, context, bool(safe), bool(
        normalized.accepted_complete_fit
    )


def _normalize_licenses(plan, context):
    """Run the reviewed exact row-to-rectangle normalizer once per plan."""

    normalizer = _load_module("normalizer")
    result = normalizer.normalize_action_license_rectangles_jit(
        plan.action_licenses,
        plan.physical_predicate_sets,
        plan.action_licenses.valid,
        context.frontier_valid,
        context.frontier_cards,
        context.identity_domains,
        context.card_valid,
        context.satisfiable,
    )
    jax.block_until_ready(result)
    if not bool(result.valid_input):
        raise ValueError("captured plan is outside the reviewed rectangle normal form")
    return result


def _set_kind_map(plan) -> dict[int, str]:
    """Recover Finesse versus 2-Save set ownership through paired outputs."""

    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    kinds: dict[int, str] = {}
    for row in np.flatnonzero(np.asarray(interpretations.valid)):
        output_id = int(interpretations.output_start[row])
        if output_id < 0 or not bool(outputs.valid[output_id]):
            raise ValueError("focused interpretation has no paired output")
        if int(outputs.physical_predicate_set_count[output_id]) == 0:
            continue
        set_id = int(outputs.physical_predicate_set_ids[output_id, 0])
        meaning = int(interpretations.meaning[row])
        kind = "two_save" if meaning == int(FocusedMeaning.TWO_SAVE) else "finesse"
        if meaning not in (int(FocusedMeaning.TWO_SAVE), int(FocusedMeaning.PLAY)):
            raise ValueError("guarded focused output has an unknown meaning")
        if set_id in kinds and kinds[set_id] != kind:
            raise ValueError("one physical set has conflicting semantic owners")
        kinds[set_id] = kind
    return kinds


def _store_descriptor(valid, masks, counts, root, start, capacity, box):
    """Append one exact box to a fixed per-root family slice."""

    offset = counts[root, start]
    if offset >= capacity:
        raise ValueError(f"root {root} exceeds descriptor rank at slot {start}")
    slot = start + offset
    valid[root, slot] = True
    masks[root, slot] = box
    counts[root, start] += 1


def _violation_route(licenses, row: int, set_kinds: dict[int, str]):
    """Classify one stored Violation row under the reviewed writer census."""

    classifier = int(licenses.classifier_id[row])
    positive = bool(licenses.positive[row])
    set_count = int(licenses.physical_predicate_set_count[row])
    direct_count = int(licenses.physical_predicate_count[row])
    if int(licenses.source_id[row]) >= 0:
        if not positive or classifier != int(Classifier.PLAY_RESPONSE):
            raise ValueError("Source-sensitive Violation is not positive Play Response")
        return "source", -1, 0
    if classifier == int(Classifier.FOCUSED_CLUE) and positive and set_count == 0:
        return "boxes", 0, 1
    if classifier == int(Classifier.FOCUSED_CLUE) and not positive and set_count == 1:
        set_id = int(licenses.physical_predicate_set_ids[row, 0])
        if set_kinds.get(set_id) == "two_save":
            return "boxes", 2, 5
        if set_kinds.get(set_id) == "finesse":
            return "boxes", 1, 1
        raise ValueError("guarded Focused row has no paired semantic owner")
    if classifier == int(Classifier.GOOD_TOUCH) and positive and set_count == 0:
        return "boxes", 7, 34
    if positive and set_count == 0 and direct_count == 0:
        return "scalar", classifier, 0
    raise ValueError("Violation row is outside the reviewed writer census")


def _map_violation_rectangles(plan, roots, ir):
    """Map every normalized Violation rectangle into the 42 primitive slots."""

    valid = np.zeros((factorized.ROOT_CAPACITY, factorized.PRIMITIVE_RANK), bool)
    masks = np.zeros((factorized.ROOT_CAPACITY, factorized.PRIMITIVE_RANK, 4), np.uint32)
    counts = np.zeros((factorized.ROOT_CAPACITY, factorized.PRIMITIVE_RANK), np.int16)
    scalar = np.zeros((factorized.ROOT_CAPACITY, NUM_CLASSIFIERS), bool)
    licenses = plan.action_licenses
    set_kinds = _set_kind_map(plan)
    rect_valid = np.asarray(ir.rectangle_valid)
    rect_rows = np.asarray(ir.rectangle_license_id)
    rect_masks = np.asarray(ir.axis_masks)
    violation_rows = np.flatnonzero(
        np.asarray(licenses.valid)
        & (np.asarray(licenses.kind) == int(LicenseKind.VIOLATION))
    )
    routes = {}
    for row in violation_rows:
        root = int(licenses.root_boundary[row])
        if root < 0 or root >= factorized.ROOT_CAPACITY:
            raise ValueError("Violation row has an invalid historical root")
        if int(licenses.action_id[row]) != int(roots.action_id[root]):
            raise ValueError("Violation row action disagrees with its accepted root")
        routes[int(row)] = _violation_route(licenses, int(row), set_kinds)
        if routes[int(row)][0] == "scalar":
            scalar[root, routes[int(row)][1]] = True
    for rectangle in np.flatnonzero(rect_valid):
        row = int(rect_rows[rectangle])
        if row not in routes:
            continue
        root = int(licenses.root_boundary[row])
        route, start, capacity = routes[row]
        if route == "boxes":
            _store_descriptor(
                valid, masks, counts, root, start, capacity, rect_masks[rectangle]
            )
    return valid, masks, scalar


def _unary_box(card: int, identity_mask: int, context):
    """Normalize one direct Stable-Card mask against the shared frontier."""

    box = np.full((4,), _FULL, dtype=np.uint32)
    matches = np.flatnonzero(
        np.asarray(context.frontier_valid)
        & (np.asarray(context.frontier_cards) == card)
    )
    if len(matches) == 1:
        box[matches[0]] = np.uint32(identity_mask)
        return identity_mask != 0, box
    if len(matches) > 1 or card < 0 or card >= 50:
        raise ValueError("source focus is not one canonical Stable Card")
    domain = int(context.identity_domains[card])
    if domain == 0 or domain & (domain - 1):
        raise ValueError("nonfrontier source focus is not singleton")
    return bool(domain & identity_mask), box


def _append_source_ordinary(plan, history, context, valid, masks):
    """Merge ordinary Save meanings and validate guarded 2-Save ownership."""

    sources = plan.sources
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    merged = np.zeros((factorized.SOURCE_CAPACITY,), np.uint32)
    focus = np.full((factorized.SOURCE_CAPACITY,), -1, np.int32)
    for row in np.flatnonzero(np.asarray(interpretations.valid)):
        if int(interpretations.meaning[row]) not in _SAVE_MEANINGS:
            continue
        source = int(interpretations.source_id[row])
        output = int(interpretations.output_start[row])
        card = int(interpretations.focus_card_id[row])
        if source < 0 or not bool(sources.valid[source]) or not bool(outputs.valid[output]):
            raise ValueError("Save interpretation has invalid Source/output ownership")
        if focus[source] not in (-1, card):
            raise ValueError("one Source names multiple focus Stable Cards")
        focus[source] = card
        if int(outputs.physical_predicate_set_count[output]) == 0:
            merged[source] |= np.uint32(outputs.identity_mask[output])
        elif int(interpretations.meaning[row]) != int(FocusedMeaning.TWO_SAVE):
            raise ValueError("only guarded 2-Save may feed a Save Source")
    for source in np.flatnonzero(merged):
        transition = int(sources.source_transition_index[source])
        box_valid, box = _unary_box(int(focus[source]), int(merged[source]), context)
        if box_valid:
            if valid[transition, factorized.SOURCE_ORDINARY_SLOT]:
                raise ValueError("ordinary Source slot was written twice")
            valid[transition, factorized.SOURCE_ORDINARY_SLOT] = True
            masks[transition, factorized.SOURCE_ORDINARY_SLOT] = box


def _root_geometry(boundary, history):
    """Derive play flags and played Stable Cards from observer-legal hands."""

    roots = history.historical_roots
    actions = np.asarray(roots.action_id, dtype=np.int32)
    actors = np.asarray(roots.historical_actor, dtype=np.int32)
    root_valid = np.asarray(roots.valid)
    hand_size = int(boundary.hand_size)
    is_play = root_valid & (actions >= hand_size) & (actions < 2 * hand_size)
    slots = np.clip(actions - hand_size, 0, hand_size - 1)
    root_axis = np.arange(factorized.ROOT_CAPACITY)
    safe_actor = np.clip(actors, 0, 4)
    cards = np.asarray(boundary.actors.hand_card_ids_by_player)[
        root_axis, safe_actor, slots
    ]
    return is_play, np.where(is_play, cards, -1).astype(np.int32)


def _root_capacity_fit(plan, roots):
    """Reproduce the raw 181-row and four-direct-predicate root checks."""

    licenses = plan.action_licenses
    fit = np.ones((factorized.ROOT_CAPACITY,), bool)
    for root in np.flatnonzero(np.asarray(roots.valid)):
        selected = (
            np.asarray(licenses.valid)
            & (np.asarray(licenses.root_boundary) == int(roots.pre_action_boundary[root]))
            & (np.asarray(licenses.action_id) == int(roots.action_id[root]))
        )
        fit[root] = np.sum(selected) <= 181 and np.all(
            np.asarray(licenses.physical_predicate_count)[selected] <= 4
        )
    return fit


def _validate_source_response_rows(plan, history, root_is_play, played) -> None:
    """Check Source-response row completeness and paired-output payloads."""

    licenses = plan.action_licenses
    interpretations = plan.focused_interpretations
    outputs = plan.output_contributions
    saves = []
    for row in np.flatnonzero(np.asarray(interpretations.valid)):
        if int(interpretations.meaning[row]) not in _SAVE_MEANINGS:
            continue
        source = int(interpretations.source_id[row])
        output = int(interpretations.output_start[row])
        if source >= 0:
            saves.append((row, source, output, int(interpretations.focus_card_id[row])))
    roots = history.historical_roots
    for root in np.flatnonzero(np.asarray(roots.valid)):
        actual = np.flatnonzero(
            np.asarray(licenses.valid)
            & (np.asarray(licenses.root_boundary) == root)
            & (np.asarray(licenses.action_id) == int(roots.action_id[root]))
            & (np.asarray(licenses.source_id) >= 0)
        )
        expected = [
            item
            for item in saves
            if root_is_play[root]
            and int(plan.sources.source_transition_index[item[1]]) < root
            and item[3] == int(played[root])
        ]
        if len(actual) != len(expected):
            raise ValueError(f"root {root} Source-response count is incomplete")
        for license_id in actual:
            source = int(licenses.source_id[license_id])
            matches = []
            for item in expected:
                output = item[2]
                same = source == item[1]
                same &= int(licenses.physical_card_ids[license_id, 0]) == item[3]
                same &= int(licenses.physical_identity_masks[license_id, 0]) == int(
                    outputs.identity_mask[output]
                )
                same &= int(licenses.physical_predicate_set_count[license_id]) == int(
                    outputs.physical_predicate_set_count[output]
                )
                if same and int(outputs.physical_predicate_set_count[output]) == 1:
                    same &= int(licenses.physical_predicate_set_ids[license_id, 0]) == int(
                        outputs.physical_predicate_set_ids[output, 0]
                    )
                matches.append(same)
            if not any(matches):
                raise ValueError("Source-response payload disagrees with paired output")


def capture_case(
    boundary_count: int,
    disabled_by_cut=None,
    *,
    mcvp_enabled: bool = False,
) -> CapturedCase:
    """Convert one seed-0 accepted plan into exact factorized primitive IR."""

    boundary, request, compilation, history, context, safe, complete = _prepare_capture(
        boundary_count, mcvp_enabled=mcvp_enabled
    )
    plan = history.plan
    rectangle_ir = _normalize_licenses(plan, context)
    valid, masks, scalar = _map_violation_rectangles(
        plan, history.historical_roots, rectangle_ir
    )
    _append_source_ordinary(plan, history, context, valid, masks)
    root_is_play, played = _root_geometry(boundary, history)
    _validate_source_response_rows(plan, history, root_is_play, played)
    sources = plan.sources
    transition = np.asarray(sources.source_transition_index, dtype=np.int32)
    safe_transition = np.clip(transition, 0, factorized.ROOT_CAPACITY - 1)
    focus_by_transition = np.asarray(history.source_graph.chronology.focus_card_id)
    source_focus = np.where(np.asarray(sources.valid), focus_by_transition[safe_transition], 0)
    cuts = np.zeros((2, factorized.SOURCE_CAPACITY), bool) if disabled_by_cut is None else disabled_by_cut
    value = factorized.FactorizedHistory(
        jnp.asarray(context.base_words),
        jnp.asarray(valid),
        jnp.asarray(masks),
        jnp.asarray(scalar),
        history.source_by_transition[: factorized.ROOT_CAPACITY],
        sources.valid,
        sources.literal,
        sources.source_transition_index,
        sources.available_from_boundary,
        jnp.asarray(source_focus),
        history.historical_roots.valid,
        jnp.asarray(root_is_play),
        history.historical_roots.pre_action_boundary,
        jnp.asarray(played),
        jnp.asarray(_root_capacity_fit(plan, history.historical_roots)),
        jnp.asarray(cuts),
        jnp.asarray(safe),
        jnp.asarray(complete),
        jnp.asarray(context.valid_input),
        jnp.asarray(True),
    )
    return CapturedCase(
        value,
        plan,
        history,
        context,
        rectangle_ir,
        request,
        boundary,
        compilation,
        boundary_count,
        safe,
        complete,
    )


def _rectangle_truth(box: np.ndarray) -> np.ndarray:
    """Enumerate one normalized box independently of the pair-join kernel."""

    return np.all((box[:, None] & _ASSIGNMENT_BITS) != 0, axis=0)


def dense_oracle(case: CapturedCase) -> dict[str, np.ndarray | bool]:
    """Evaluate canonical rows directly over all 25^4 assignments."""

    licenses = case.plan.action_licenses
    ir = case.rectangle_ir
    row_masks: dict[int, np.ndarray] = {}
    for rectangle in np.flatnonzero(np.asarray(ir.rectangle_valid)):
        row = int(ir.rectangle_license_id[rectangle])
        if int(licenses.kind[row]) != int(LicenseKind.VIOLATION):
            continue
        truth = _rectangle_truth(np.asarray(ir.axis_masks[rectangle]))
        row_masks[row] = row_masks.get(row, np.zeros_like(truth)) | truth
    base = np.asarray(factorized.dense_mask.unpack_words(case.value.base_words))
    roots = case.history.historical_roots
    cuts = np.asarray(case.value.disabled_by_cut)
    rule = np.zeros((cuts.shape[0], factorized.ROOT_CAPACITY, NUM_CLASSIFIERS), bool)
    final = np.zeros((cuts.shape[0], factorized.ROOT_CAPACITY), bool)
    for cut in range(cuts.shape[0]):
        for root in np.flatnonzero(np.asarray(roots.valid)):
            selected = np.asarray(licenses.valid) & (
                np.asarray(licenses.root_boundary) == int(roots.pre_action_boundary[root])
            ) & (np.asarray(licenses.action_id) == int(roots.action_id[root]))
            positive = np.zeros((NUM_CLASSIFIERS, base.size), bool)
            negative = np.zeros_like(positive)
            for row in np.flatnonzero(selected):
                if row not in row_masks:
                    continue
                source = int(licenses.source_id[row])
                active = source < 0 or (
                    int(case.plan.sources.source_transition_index[source]) < root
                    and not cuts[cut, source]
                )
                if active:
                    target = positive if bool(licenses.positive[row]) else negative
                    target[int(licenses.classifier_id[row])] |= row_masks[row]
            reduced = positive & ~negative
            base_sat = np.any(base)
            rule[cut, root] = base_sat & (
                np.any(base[None, :] & ~reduced, axis=1) == 0
            )
            final[cut, root] = base_sat and not np.any(
                base & ~np.any(reduced, axis=0)
            )
    valid = case.accepted_safe and case.accepted_complete and bool(
        np.all(~np.asarray(case.value.root_evaluable) | np.asarray(case.value.root_capacity_fit))
    )
    satisfiable = np.asarray(roots.valid) & np.any(base)
    return {
        "valid_input": valid,
        "within_capacity": bool(np.all(case.value.root_capacity_fit[np.asarray(roots.valid)])),
        "satisfiable": satisfiable if valid else np.zeros_like(satisfiable),
        "universal_rule_violation": rule if valid else np.zeros_like(rule),
        "universal_final_violation": final if valid else np.zeros_like(final),
    }
