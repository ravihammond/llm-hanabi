"""Preserve original duplicate controls through current shared source producers."""

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import provenance, records, scope_records, support_lanes
from tests.src.rl.conventions.h_group import record_support
from tests.src.rl.conventions.h_group.original_duplicate_cohort_test_support import (
    BASE_FACTS, append_supplier_group, five_original_source_scope,
    five_original_source_state, project_original_groups, read_original_source_scope,
)
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, FIND_SUPPORT, PROJECT_DUPLICATES,
)


def _original_three_card_state(domains=(7, 7, 7)):
    """Declare the original three-card palette beside its independent focus.

    Args:
        domains: Original literal words before convention meanings or guards.

    Returns:
        Current component state and the four retained stable card IDs.
    """
    # Only originals0/1/2 vary. Original5 is a separate fixed focus for source
    # stages; its fourth identity cannot supply any of the three tested colors.
    state = record_support.prepared_state(2)
    cards = jnp.asarray((0, 1, 2, 5), jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1)
    hands = hands.at[0, 0, :3].set(cards[:3]).at[0, 1, 0].set(5)
    literal = state.literal_masks.at[0, cards].set(jnp.asarray(domains + (8,), jnp.uint32))
    return state.replace(hand_card_ids=hands, literal_masks=literal), cards


def _append_focus(state, card, word):
    """Declare original direct Play alternatives without supplying card facts.

    Args:
        state: Current component records before this independent clue.
        card: Original stable focus ID.
        word: Identity word retained by the original direct meaning.

    Returns:
        Immutable state containing the original accepted Play record.
    """
    # The current record constructor owns identity and active-role projections.
    # This is an explicit prior premise, without claiming public clue admission.
    bank = state.clues
    group = int(bank.count[0])
    empty = records.empty_play_routes((1, 2))
    identities = tuple(identity for identity in range(25) if word & (1 << identity))
    count = len(identities)
    routes = records.make_play_routes(
        empty.identities.at[..., :count].set(jnp.asarray(identities, jnp.int8)),
        empty.alive.at[..., :count].set(True), empty.stage_identity_masks,
        empty.stage_roles, empty.candidate_ids, empty.conditional)
    stored = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.play_routes, routes)
    bank = bank.replace(
        count=bank.count.at[0].add(1), accepted=bank.accepted.at[0, :, group].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(card), play_routes=stored)
    return state.replace(clues=bank)


def _append_touch(state, card, word, *, strong=True):
    """Declare an original useful or weak touch through native current records.

    Args:
        state: Current component state before this original clue.
        card: Original stable card receiving the independent identity claim.
        word: Original allowed identity word.
        strong: Whether the original touch promises a distinct useful copy.

    Returns:
        Immutable state carrying only the declared original touch premise.
    """
    # A touch retains identity and useful strength separately. Its own stable
    # card remains in the proof, preventing that card from donating to itself.
    bank, group = state.clues, int(state.clues.count[0])
    bank = bank.replace(
        count=bank.count.at[0].add(1), accepted=bank.accepted.at[0, :, group].set(True),
        touched_card_ids=bank.touched_card_ids.at[0, group, 0].set(card),
        touch_masks=bank.touch_masks.at[0, :, group, 0].set(word),
        touch_strength=bank.touch_strength.at[0, :, group, 0].set(2 if strong else 1),
        touch_dependencies=bank.touch_dependencies.at[0, :, group, 0].set(
            provenance.card_bits(jnp.int32(card))))
    return state.replace(clues=bank)


def _append_save(state, card, word):
    """Declare the source's independently protective Save meaning.

    Args:
        state: Current original state before this protective clue.
        card: Original stable card protected by the Save.
        word: Original singleton Save identity.

    Returns:
        Immutable state with the current stage-free Save record.
    """
    # Save protects a useful copy without instructing a Play. Its different
    # record kind reaches the same production source-strength reader.
    bank, group = state.clues, int(state.clues.count[0])
    empty = records.empty_save_routes((1, 2))
    saves = records.make_save_routes(
        empty.identities.at[..., 0].set(word.bit_length() - 1),
        empty.kinds.at[..., 0].set(5), empty.alive.at[..., 0].set(True))
    stored = jax.tree.map(
        lambda table, value: table.at[:, :, group].set(value), bank.save_routes, saves)
    bank = bank.replace(
        count=bank.count.at[0].add(1), accepted=bank.accepted.at[0, :, group].set(True),
        focus_card_ids=bank.focus_card_ids.at[0, :, group].set(card), save_routes=stored)
    return state.replace(clues=bank)


def _append_guard(state, card, word):
    """Retain an identity-only original guard without a useful-copy promise.

    Args:
        state: Current input records before the original guard restriction.
        card: Original card whose own identity evidence is restricted.
        word: Singleton identity retained by that original restriction.

    Returns:
        Immutable state whose native retired identity grants no active role.
    """
    # The new tracker retains an old identity in a retired focus record.
    # That premise can narrow its owner but cannot become its own duplicate.
    group = int(state.clues.count[0])
    state = _append_focus(state, card, word)
    routes = state.clues.play_routes
    routes = routes.replace(retired=routes.retired.at[0, :, group, 0].set(True))
    return state.replace(clues=state.clues.replace(play_routes=routes))


def _original_scope(state, cards, capacities=(2, 2, 2)):
    """Read current accepted records before building the original numerical scope.

    Args:
        state: Original literal ledger and independently declared native records.
        cards: Stable IDs in the component's four original positions.
        capacities: Original physical counts for the three variable identities.

    Returns:
        Current unary producer output and aligned immutable scope premises.
    """
    # The production unary reader decides useful strength and dependencies;
    # expected output masks never enter the fixture's prepared card cache.
    base = BASE_FACTS(state, jnp.asarray(((0, 1),), jnp.int32))
    words = base.raw[0, 0, cards]
    counts = jnp.asarray(capacities + (1,) + (0,) * 21, jnp.int32)
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], words, state.literal_masks[0, cards],
        base.positive[0, 0, cards], base.strong[0, 0, cards],
        base.dependencies[0, 0, cards], jnp.ones(4, jnp.bool_),
        jnp.ones(4, jnp.bool_), counts, jnp.uint32(0), jnp.uint32(15),
        provenance.card_bits(cards))
    return base, scope


def _ordinary_duplicates(scope):
    """Carry actual shared physical and useful answers into duplicate projection.

    Args:
        scope: Original words, accepted role qualification and independent proof.

    Returns:
        Physical support, mandatory cohort and actual duplicate identity words.
    """
    # One physical calculation and one mandatory useful calculation answer all
    # originals together. No target omission or alternative product is solved.
    valid = scope.cards >= 0
    physical = FIND_SUPPORT(scope.raw, valid, scope.capacity)
    cohort = FIND_REQUIRED(physical.masks, valid & scope.strong,
                           scope.cards, scope.original_dependencies)
    size = scope.cards.size
    duplicate = PROJECT_DUPLICATES(
        support=physical.masks, raw=scope.raw, ground=scope.ground,
        positive=scope.positive, strong=scope.strong,
        dependencies=scope.original_dependencies, card_bits=scope.bits,
        hidden=scope.hidden, owned=scope.owned, capacity=scope.capacity,
        dead=scope.dead, source_masks=jnp.zeros(size, jnp.uint32),
        source_dependencies=jnp.zeros((size, 2), jnp.uint32),
        required_mask=cohort.mask, cohort_dependencies=cohort.dependencies,
        reserved_mask=jnp.uint32(0), reserved_dependencies=jnp.zeros((25, 2), jnp.uint32))
    return physical, cohort, duplicate


@pytest.mark.jax
def test_original_direct_meanings_supply_only_independent_outside_duplicates():
    """Retain the direct original control without reviving omitted-world queries."""
    # Source redundancy_projection546[direct] independently protects A and B.
    # The third original can still physically be either, but both are redundant.
    state, cards = _original_three_card_state()
    state = _append_focus(_append_focus(state, 0, 1), 1, 2)
    base, scope = _original_scope(state, cards)
    physical, cohort, duplicate = _ordinary_duplicates(scope)
    assert base.raw[0, 0, cards].tolist() == [1, 2, 7, 8]
    assert scope.positive.tolist() == [1, 2, 0, 0]
    assert scope.strong.tolist() == [True, True, False, False]
    assert bool(physical.feasible) and physical.masks.tolist() == [1, 2, 7, 8]
    assert bool(cohort.feasible) and int(cohort.mask) == 3
    assert duplicate.tolist() == [2, 1, 3, 0]
    assert not int(duplicate[0]) & 1 and not int(duplicate[1]) & 2
    assert state.literal_masks[0, cards].tolist() == [7, 7, 7, 8]


@pytest.mark.jax
@pytest.mark.parametrize(
    "meaning, expected, required",
    (("good-touch", [2, 1, 3, 0], 3), ("save", [2, 1, 3, 0], 3),
     ("correlated", [0, 0, 3, 0], 3), ("physical-exhaustion", [0] * 4, 2)),
)
def test_original_independent_meaning_kinds_keep_their_shared_duplicate_law(
        meaning, expected, required):
    """Retain four original direct and ordinary-cohort controls.

    Args:
        meaning: Original useful touch, protective Save, cohort or copy control.
        expected: Independently worked duplicate words in original card order.
        required: Identities protected by the actual mandatory useful graph.
    """
    # Source redundancy_projection546 keeps each old meaning kind as a real
    # native premise, rather than assigning expected strong or duplicate flags.
    raw = (3, 1, 4) if meaning == "physical-exhaustion" else (7, 7, 7)
    state, cards = _original_three_card_state(raw)
    if meaning == "physical-exhaustion":
        state = _append_focus(state, 0, 2)
    elif meaning == "correlated":
        state = _append_touch(_append_touch(state, 0, 3), 1, 3)
    else:
        first = _append_save(state, 0, 1) if meaning == "save" else _append_touch(state, 0, 1)
        state = _append_touch(first, 1, 2)
    counts = (1, 2, 2) if meaning == "physical-exhaustion" else (2, 2, 2)
    _, scope = _original_scope(state, cards, counts)
    physical, cohort, duplicate = _ordinary_duplicates(scope)
    assert bool(physical.feasible) and bool(cohort.feasible)
    assert int(cohort.mask) == required
    assert duplicate.tolist() == expected
    if meaning == "correlated":
        assert physical.masks.tolist() == [3, 3, 7, 8]
        assert cohort.dependencies[:2].tolist() == [[3, 0], [3, 0]]
    if meaning == "physical-exhaustion":
        literal = FIND_SUPPORT(scope.ground, cards >= 0, scope.capacity)
        assert literal.masks.tolist() == physical.masks.tolist() == [2, 1, 4, 8]
    assert state.literal_masks[0, cards].tolist() == list(raw) + [8]


@pytest.mark.jax
@pytest.mark.parametrize(
    "case, target, own_identity, expected_raw",
    (("own-guard", 0, 1, [1, 2, 7, 8]),
     ("other-guard", 1, 1, [7, 1, 7, 8]),
     ("rebuild-before-inference", 0, 1, [1, 3, 4, 8])),
)
def test_original_guard_controls_cannot_supply_their_own_duplicate(
        case, target, own_identity, expected_raw):
    """Exclude circular evidence in all three retained original guard controls.

    Args:
        case: Original guarded target, guarded other card or later rebuild.
        target: Original whose own guard cannot justify its duplication.
        own_identity: Identity supplied only by that original's own restriction.
        expected_raw: Original retained unary words before shared projection.
    """
    # The approved SPLIT keeps guard independence, rather than exact old
    # reopened support after solving a separate omitted-target interpretation.
    state, cards = _original_three_card_state()
    if case == "rebuild-before-inference":
        state = _append_touch(_append_touch(state, 1, 3), 2, 4)
    else:
        state = _append_touch(state, 1, 7 if case == "other-guard" else 2)
    state = _append_guard(state, target, own_identity)
    _, scope = _original_scope(state, cards)
    physical, cohort, duplicate = _ordinary_duplicates(scope)
    assert scope.raw.tolist() == expected_raw
    assert bool(physical.feasible) and bool(cohort.feasible)
    assert not int(duplicate[target]) & own_identity
    assert bool(provenance.intersects(scope.original_dependencies[target], scope.bits[target]))
    assert state.literal_masks[0, cards].tolist() == [7, 7, 7, 8]


@pytest.mark.jax
def test_original_finesse_role_does_not_qualify_its_own_foreign_reader():
    """Retain the Finesse control's role without an automatic foreign supplier."""
    # Source redundancy_projection546[finesse] has a real current Fin stage on
    # original0. Its own lane's pin cannot independently qualify that same duty.
    state, cards = _original_three_card_state()
    state = append_supplier_group(state, (0,), role=3)
    state = _append_touch(state, 1, 2)
    _, scope = _original_scope(state, cards)
    result = project_original_groups(state, scope)
    assert int(result.roles[0, 2]) == 1
    assert int(result.sources.masks[0]) == 1
    assert not bool(result.sources.established[0])
    assert not int(result.guarantee) & 1
    assert not int(result.duplicate[0]) & 1

    # A different owner still reads original0's broad independent word. Its
    # possible Finesse cannot be imported as an established Play or Prompt.
    foreign = scope._replace(owned=jnp.zeros(4, jnp.bool_))
    windows = scope_records.window_readers(result.support, result.sources, foreign)
    assert int(windows[0]) == int(scope.raw[0]) == 7
    assert state.literal_masks[0, cards].tolist() == [7, 7, 7, 8]


@pytest.mark.jax
@pytest.mark.parametrize(
    "case, candidates, protected, excluded",
    (("singleton-prompt", (0,), 2, (0,)),
     ("candidate-usefulness", (0, 1), 2, (0, 1)),
     ("overlapping-groups", (0, 1), 2, (1,)),
     ("unrelated-group", (1, 2), 0, (1, 2))),
)
def test_original_prompt_groups_keep_membership_without_false_self_duplication(
        case, candidates, protected, excluded):
    """Retain all four original Prompt membership and qualification controls.

    Args:
        case: Original singleton, useful candidate, overlapping or unrelated law.
        candidates: Complete original supplier window of the first group.
        protected: Outside original that may independently be duplicated in A.
        excluded: Originals whose own group membership cannot certify A.
    """
    # The approved SPLIT keeps each original group and no false duplication.
    # It does not demand complete joint marginals across overlapping clues.
    state, cards = _original_three_card_state()
    if case == "singleton-prompt":
        state = _append_touch(state, 1, 2)
    elif case == "candidate-usefulness":
        state = _append_touch(state, 2, 2)
    elif case == "unrelated-group":
        state = _append_focus(state, 0, 2)
    first = int(state.clues.count[0])
    state = append_supplier_group(state, candidates)
    if case == "overlapping-groups":
        state = append_supplier_group(state, (1, 2))
    _, scope = _original_scope(state, cards)
    result = project_original_groups(state, scope)
    assert int(result.guarantee) & 1
    assert int(result.duplicate[protected]) & 1
    assert not any(int(result.duplicate[target]) & 1 for target in excluded)
    retained = state.clues.play_routes.candidate_ids[0, 0, first, 0, 0]
    assert retained.tolist() == list(candidates) + [-1] * (5 - len(candidates))
    for target in excluded:
        assert bool(provenance.intersects(result.dependencies[0], scope.bits[target]))
    if case == "singleton-prompt":
        assert bool(result.sources.established[0])
        assert int(result.roles[0, 1]) == 1
    if case == "overlapping-groups":
        assert state.clues.play_routes.candidate_ids[0, 0, first + 1, 0, 0, :2].tolist() == [1, 2]
    assert state.literal_masks[0, cards].tolist() == [7, 7, 7, 8]


@pytest.mark.jax
@pytest.mark.parametrize(
    "strong_domain, supported, duplicated, guaranteed",
    ((2, [1, 2, 1, 8], [1, 0, 1, 0], 2),
     (4, [3, 4, 1, 8], [1, 0, 0, 0], 4),
     (6, [3, 6, 1, 8], [1, 0, 0, 0], 0)),
    ids=("weak-copy-forced", "sole-copy-possible", "alternatives-unioned"),
)
def test_original_finesse_alternatives_require_independent_weak_copy_coverage(
        strong_domain, supported, duplicated, guaranteed):
    """Retain all three original strong-domain and weak-copy controls.

    Args:
        strong_domain: Original B, C or BC literal word on the useful source.
        supported: Independently worked current ordinary support words.
        duplicated: Independently worked current duplicate words.
        guaranteed: Independently qualified B/C word common to local meanings.
    """
    # Source redundancy_projection504 gives original0 a weak AB touch, original1
    # a useful BC Play, and original2 literal A. Copies remain exactly2/1/1.
    state, cards = _original_three_card_state((3, strong_domain, 1))
    state = _append_touch(state, 0, 3, strong=False)
    state = _append_focus(state, 1, 6)
    state = append_supplier_group(state, (1,), masks=(2, 4), role=3)
    _, scope = _original_scope(state, cards, (2, 1, 1))
    result = project_original_groups(state, scope)
    assert scope.raw.tolist() == [3, strong_domain, 1, 8]
    assert scope.positive.tolist() == [3, 6, 0, 8]
    assert scope.strong.tolist() == [False, True, False, True]
    assert scope.capacity[:3].tolist() == [2, 1, 1]
    assert result.support.tolist() == supported
    assert result.duplicate.tolist() == duplicated
    assert int(result.guarantee) & 6 == guaranteed

    # The fixed literal A always duplicates A on original0. Only independent
    # B exhaustion can identify that weak card as A and duplicate original2.
    assert int(result.duplicate[0]) == 1
    assert int(result.duplicate[2]) == (1 if strong_domain == 2 else 0)
    assert state.clues.play_routes.stage_identity_masks[0, 0, 2, :2, 0].tolist() == [2, 4]
    assert state.clues.play_routes.candidate_ids[0, 0, 2, :2, 0, 0].tolist() == [1, 1]
    assert state.literal_masks[0, cards].tolist() == [3, strong_domain, 1, 8]


@pytest.mark.jax
@pytest.mark.parametrize(
    "control, original_domains, replacement, duplicated",
    (("forced-a", (1, 3, 3, 3, 3), False, (1, 1)),
     ("forced-b", (2, 3, 3, 3, 3), False, (32, 33)),
     ("ambiguous", (3, 3, 3, 3, 3), False, (0, 1)),
     ("opposite-original-pins", (1, 2, 3, 3, 3), False, (33, 33)),
     ("selected-original-pair", (3, 3, 3, 3, 3), False, (0, 1)),
     ("replacement49", (3, 3, 3, 3, 3), True, (0, 1))),
    ids=("forced-a", "forced-b", "ambiguous", "opposite-original-pins",
         "selected-original-pair", "replacement49"),
)
def test_original_five_source_ids_keep_observer_scope_and_exclude_replacement(
        control, original_domains, replacement, duplicated):
    """Preserve all six original source-coordinate and replacement controls.

    Args:
        control: Original unary or selected-membership example being retained.
        original_domains: Original A/B/AB words before their rank-one color map.
        replacement: Replace current41 with new49, leaving the original window.
        duplicated: Worked outside-probe words for observers zero and one.
    """
    # Source relationship_rules127 retains original membership and observer
    # safety. Its old none-or-all equality and precise truth words are retired;
    # opposite A/B pins are valid for this current original supplier OR.
    state, cards, originals = five_original_source_state(original_domains, replacement)
    assert originals.tolist() == [41, 38, 5, 12, 34]
    assert state.clues.accepted[0, :, 0].tolist() == [False, True]
    route = jax.tree.map(lambda value: value[0, 1, 0, 0], state.clues.play_routes)
    for observer in (0, 1):
        _, scope = five_original_source_scope(state, cards, observer)
        result = project_original_groups(state, scope, observer)
        assert int(result.support[6]) == 33
        assert int(result.duplicate[6]) == duplicated[observer]
        assert bool(int(result.guarantee) & 1) is bool(observer)
        if observer == 1:
            assert result.dependencies[0].tolist() == [4130, 580]
            positions, present = support_lanes.candidate_positions(
                route, 0, cards, jnp.zeros(7, jnp.bool_),
                focus_id=state.clues.focus_card_ids[0, 1, 0])
            assert positions.tolist() == [0, 1, 2, 3, 4]
            assert present.tolist() == [not replacement, True, True, True, True]
            if control == "selected-original-pair":
                assert cards[positions[jnp.asarray((2, 1))]].tolist() == [5, 38]
            if replacement:
                assert int(cards[0]) == 49
                assert int(result.sources.masks[0]) == 0
                assert result.roles[0].tolist() == [0] * 6
                assert not bool(provenance.intersects(result.dependencies[0], scope.bits[0]))
        else:
            assert not bool(result.roles.any())
    assert route.candidate_ids[0].tolist() == [41, 38, 5, 12, 34]


@pytest.mark.jax
def test_removed_observer_touch_cannot_reuse_the_previous_boundary_evidence():
    """Keep the original accepted touch separate from its removed membership."""
    # Source program_queries16 supplies Alice's R1 meaning on Bob's original.
    # Current standard hands preserve their original R1/Y1 literal premises;
    # this component reads accepted inputs without claiming physical admission.
    state = record_support.prepared_state(2)
    state = state.replace(literal_masks=state.literal_masks.at[0, (0, 5)].set(33))
    state = _append_touch(state, 5, 1)
    bank = state.clues.replace(accepted=state.clues.accepted.at[0, 1, 0].set(False))
    original = state.replace(clues=bank)
    observers = jnp.asarray(((0, 1),), jnp.int32)
    before = BASE_FACTS(original, observers)
    assert before.raw[0, :, 5].tolist() == [1, 33]
    assert before.positive[0, :, 5].tolist() == [1, 0]
    assert before.strong[0, :, 5].tolist() == [True, False]
    assert before.dependencies[0, :, 5].tolist() == [[32, 0], [0, 0]]
    assert before.retained.tolist() == [[True, False]]

    # Removing only acceptance preserves the original stored payload. Reading
    # the next boundary must rebuild its facts instead of sharing stale trust.
    removed = original.replace(clues=bank.replace(
        accepted=bank.accepted.at[0, 0, 0].set(False)))
    after = BASE_FACTS(removed, observers)
    assert after.raw[0, :, 5].tolist() == [33, 33]
    assert not bool(after.positive.any())
    assert not bool(after.strong.any())
    assert not bool(after.dependencies.any())
    assert after.retained.tolist() == [[False, False]]
    assert original.clues.accepted[0, :, 0].tolist() == [True, False]
    assert original.clues.touch_masks[0, :, 0, 0].tolist() == [1, 1]
    assert removed.clues.touch_masks[0, :, 0, 0].tolist() == [1, 1]
    assert original.literal_masks[0, (0, 5)].tolist() == [33, 33]
    for old, reread in zip(jax.tree.leaves(before),
                           jax.tree.leaves(BASE_FACTS(original, observers)), strict=True):
        assert bool(jnp.array_equal(old, reread))


@pytest.mark.jax
@pytest.mark.parametrize("case", ("connected", "whole", "partial", "partial_later"))
def test_original_focus_unions_supply_only_target_independent_duplicates(case):
    """Keep every original unselected group independent of its duplicate target.

    Args:
        case: Original connected, whole, partial or later preparation control.
    """
    # Source promise_ledger373 gives these last three controls the same
    # unselected records. Their later cache selections and omitted union words
    # are retired; the existing stage-union test retains the worked selections.
    state, cards = _original_three_card_state((3, 3, 4))
    state = state.replace(literal_masks=state.literal_masks.at[0, 5].set(3))
    state = _append_focus(_append_focus(state, 0, 3), 2, 4)
    if case == "connected":
        old = state.clues.play_routes
        routes = records.make_play_routes(
            old.identities, old.alive,
            old.stage_identity_masks.at[0, :, 0, 1, 0].set(1),
            old.stage_roles.at[0, :, 0, 1, 0].set(2),
            old.candidate_ids.at[0, :, 0, 1, 0, 0].set(1), old.conditional)
        state = state.replace(clues=state.clues.replace(play_routes=routes))
    _, scope = _original_scope(state, cards)
    result = project_original_groups(state, scope)

    # Either focus0 is A, or its B interpretation needs A on original1. This
    # same-clue guarantee has no fixed donor and cannot duplicate either reader.
    # Original5 lies outside that proof; the separate C focus remains unchanged.
    connected = case == "connected"
    assert result.support.tolist() == [3, 3, 4, 3]
    assert result.sources.masks[:2].tolist() == [0, 0]
    assert int(result.guarantee) == (5 if connected else 4)
    assert result.dependencies[0].tolist() == ([3, 0] if connected else [0, 0])
    assert result.dependencies[2].tolist() == [4, 0]
    assert result.duplicate.tolist() == [0, 0, 0, int(connected)]
    assert result.roles[0, 0].tolist() == 3
    assert result.roles[2].tolist() == [4, 0, 0, 0, 0, 0]
    assert state.literal_masks[0, cards].tolist() == [3, 3, 4, 3]
    candidates = state.clues.play_routes.candidate_ids[0, 0, 0, 1, 0]
    assert candidates.tolist() == ([1, -1, -1, -1, -1] if connected else [-1] * 5)


@pytest.mark.jax
@pytest.mark.parametrize(
    "groups,same_focus", ((0, False), (1, False), (2, False), (9, True)),
    ids=("no-group", "one-focus", "two-focuses", "nine-groups-one-focus"))
def test_original_group_counts_qualify_distinct_focuses_without_recounting_one(
        groups, same_focus):
    """Count original useful cards independently of repeated clue membership.

    Args:
        groups: Original zero, one, two or nine independent clue groups.
        same_focus: Keep every repeated group on original1 when True.
    """
    # Source route_implications128 supplied R1/W1 and two R2/Y2 originals,
    # with three physical copies per identity. Its complete cross-group R1 pin
    # is retired; native focus records retain the distinct useful-card premise.
    state, originals = _original_three_card_state((32769, 66, 66))
    state = state.replace(hand_card_ids=state.hand_card_ids.at[0, 1, 0].set(-1))
    cards = originals[:3]
    focuses = [1 if same_focus else 1 + group % 2 for group in range(groups)]
    for focus in focuses:
        state = _append_focus(state, focus, 66)
    base = BASE_FACTS(state, jnp.asarray(((0, 1),), jnp.int32))
    raw = base.raw[0, 0, cards]
    strong = base.strong[0, 0, cards]
    physical = FIND_SUPPORT(raw, jnp.ones(3, jnp.bool_), jnp.full(25, 3, jnp.int32))
    cohort = FIND_REQUIRED(physical.masks, strong, cards, base.dependencies[0, 0, cards])

    # Two distinct useful R2/Y2 cards require both identities once. Nine clues
    # about original1 still describe one card, and cannot recruit original2.
    distinct_pair = groups == 2
    assert bool(physical.feasible) and bool(cohort.feasible)
    assert physical.masks.tolist() == raw.tolist() == [32769, 66, 66]
    assert strong.tolist() == [False, groups > 0, distinct_pair]
    assert int(cohort.mask) == (66 if distinct_pair else 0)
    for identity in (1, 6):
        expected = [6, 0] if distinct_pair else [0, 0]
        assert cohort.members[identity].tolist() == expected
        assert cohort.dependencies[identity].tolist() == expected
    assert int(state.clues.count[0]) == groups
    assert state.clues.focus_card_ids[0, 0, :groups].tolist() == focuses
    assert state.literal_masks[0, cards].tolist() == [32769, 66, 66]


@pytest.mark.jax
@pytest.mark.parametrize("independent_a", (False, True),
                         ids=("ambiguous-strong-only", "independent-native-a"))
def test_original_strong_minimum_keeps_weak_duplication_separate_from_dead_c(
        independent_a):
    """Keep original physical C copies beside independently established A.

    Args:
        independent_a: Supply an actual accepted A meaning on strong original0.
    """
    # Source occurrence_grounding267 used an arbitrary A floor and equality.
    # Keep its literal words, copy counts and strong flags without either rule;
    # this explicit component instead lets a native original Play establish A.
    state = record_support.prepared_state(2)
    cards = jnp.arange(4, dtype=jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, :4].set(cards)
    state = state.replace(hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, cards].set(jnp.asarray((3, 3, 4, 4), jnp.uint32)))
    state = _append_touch(_append_touch(state, 0, 3), 2, 4)
    base = BASE_FACTS(state, jnp.asarray(((0, 1),), jnp.int32))
    scope = scope_records.ScopeInputs(
        cards, state.revealed_identities[0], base.raw[0, 0, :4],
        state.literal_masks[0, cards], base.positive[0, 0, :4],
        base.strong[0, 0, :4], base.dependencies[0, 0, :4],
        jnp.ones(4, jnp.bool_), jnp.ones(4, jnp.bool_),
        jnp.asarray((2, 2, 2) + (0,) * 22, jnp.int32),
        jnp.uint32(4), jnp.uint32(3), provenance.card_bits(cards))
    if independent_a:
        state = _append_focus(state, 0, 1)
    result = project_original_groups(state, scope)

    # Ambiguous strong AB alone guarantees neither identity. An independent A
    # meaning supplies weak original1, while its B possibility stays supported.
    # Dead C remains physical Trash and cannot enter the useful-card minimum.
    assert scope.raw.tolist() == [3, 3, 4, 4]
    assert scope.strong.tolist() == [True, False, True, False]
    assert result.support.tolist() == [1 if independent_a else 3, 3, 4, 4]
    assert int(result.cohort.mask) == int(independent_a)
    assert result.cohort.members[0].tolist() == ([1, 0] if independent_a else [0, 0])
    assert result.cohort.dependencies[0].tolist() == ([1, 0] if independent_a else [0, 0])
    assert result.cohort.members[2].tolist() == [0, 0]
    assert result.duplicate.tolist() == [0, int(independent_a), 0, 0]
    assert (result.support & scope.dead).tolist() == [0, 0, 4, 4]
    assert (result.duplicate & scope.dead).tolist() == [0, 0, 0, 0]
    assert state.literal_masks[0, cards].tolist() == [3, 3, 4, 4]


def _original_supplier_eligibility_boundary(upper_b, visible, live, strong_target):
    """Declare the original weak A and strong C beside independent B evidence.

    Args:
        upper_b: Replace the retired zero ceiling with a native useful B source.
        visible: Original qualified visible B word, or zero when absent.
        live: Original public useful identities.
        strong_target: Whether original0 already carries a mandatory useful claim.

    Returns:
        Native component state and its original aligned source scope.
    """
    # Original0/1/2 keep AB/A/C and two physical copies of every identity.
    # Consumed hidden B room and visible B use separate originals and proofs.
    state = record_support.prepared_state(2)
    cards = jnp.asarray((0, 1, 2, 3 if upper_b == 0 else -1,
                         5 if visible else -1), jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1)
    hands = hands.at[0, 0, :4].set(cards[:4]).at[0, 1, 0].set(cards[4])
    state = state.replace(hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, jnp.asarray((0, 1, 2, 3, 5))].set(
            jnp.asarray((3, 1, 4, 2, 2), jnp.uint32)))
    state = _append_touch(state, 0, 3, strong=strong_target)
    state = _append_touch(_append_touch(state, 1, 1, strong=False), 2, 4)
    if upper_b == 0:
        state = _append_touch(state, 3, 2)
    if visible:
        state = _append_touch(state, 5, visible, strong=False)
    scope = read_original_source_scope(
        state, cards, jnp.asarray((0, 1, 2, 3, 5)), (2,) * 25, live,
        (True, True, True, True, False))
    return state, scope


@pytest.mark.jax
@pytest.mark.parametrize(
    "upper_b,visible,live,eligible,strong_target,duplicated,remaining", (
        (1, 0, 7, 3, False, 1, 2), (0, 0, 7, 3, False, 3, 0),
        (1, 2, 7, 3, False, 3, 0), (1, 0, 5, 3, False, 1, 0),
        (1, 0, 7, 1, False, 1, 0), (1, 0, 7, 3, True, 1, 2)),
    ids=("original-room", "consumed-b-room", "qualified-visible-b", "dead-b",
         "raw-a-eligibility", "already-strong-target"))
def test_original_eligibility_keeps_live_sources_and_consumed_room_distinct(
        upper_b, visible, live, eligible, strong_target, duplicated, remaining):
    """Retain all six source controls without asking an absence-existence query.

    Args:
        upper_b: Original useful B room, now backed by independent B when zero.
        visible: Independently qualified visible source, distinct from hidden room.
        live: Public useful identity word.
        eligible: Original requested identity word, distinct from literal support.
        strong_target: Whether original0 already promises its own useful copy.
        duplicated: Worked current duplicate word for original0.
        remaining: Worked eligible live word after current duplicate projection.
    """
    # Source occurrence_grounding117's eligibility selects identities to inspect;
    # it cannot rewrite literal AB. These are current independent source facts,
    # not a claim that every old prepared absence result has been reproduced.
    state, scope = _original_supplier_eligibility_boundary(
        upper_b, visible, live, strong_target)
    result = project_original_groups(state, scope)
    assert scope.raw[:3].tolist() == result.support[:3].tolist() == [3, 1, 4]
    assert scope.capacity.tolist() == [2] * 25
    assert scope.positive[:3].tolist() == [3, 1, 4]
    assert scope.strong[:3].tolist() == [strong_target, False, True]
    assert int(result.cohort.mask) == (6 if upper_b == 0 else 4)
    assert result.cohort.dependencies[2].tolist() == [4, 0]
    assert result.cohort.dependencies[1].tolist() == ([8, 0] if upper_b == 0 else [0, 0])
    assert not bool(provenance.intersects(result.proof[1], scope.bits[0]))
    assert int(result.duplicate[0]) == duplicated
    assert int(result.support[0] & eligible & live & ~result.duplicate[0]) == remaining
    assert int(result.support[0] & scope.dead) == (0 if live == 7 else 2)
    assert int(result.duplicate[2]) == 0
    assert int(scope.ground[4]) == visible
    assert not bool(scope.hidden[4]) and not bool(scope.strong[4])
    assert int(state.literal_masks[0, 0]) == 3


@pytest.mark.jax
@pytest.mark.parametrize(
    "strong_target,required_identity,target_identities,cohort_word,required_word,eligible_word", (
        (False, 0, 1, 2, 0, 1), (True, 0, 1, 3, 1, 1),
        (False, 1, 1, 2, 2, 1), (False, 1, 2, 2, 2, 0)),
    ids=("unbacked-a", "target-owned-a", "independent-b", "b-outside-target-literal"))
def test_original_useful_obligations_keep_target_and_supplier_dependencies_separate(
        strong_target, required_identity, target_identities, cohort_word,
        required_word, eligible_word):
    """Retain all four original source controls without injecting a useful floor.

    Args:
        strong_target: Whether original0 already promises its own useful A copy.
        required_identity: Original useful identity selected from the shared packet.
        target_identities: Original requested target identities, distinct from facts.
        cohort_word: Worked current mandatory useful identity word.
        required_word: Selected identity backed by actual native evidence, or zero.
        eligible_word: Requested identities consistent with original0's literal A.
    """
    # Source occurrence_grounding87's A floor is not a new independent donor.
    # Keep original A/B and unit physical copies; native useful evidence alone
    # decides whether A joins B in the shared packet, without an absence query.
    state = record_support.prepared_state(2)
    cards = jnp.arange(2, dtype=jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0, :2].set(cards)
    state = state.replace(hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, cards].set(jnp.asarray((1, 2), jnp.uint32)))
    state = _append_touch(state, 0, 1, strong=strong_target)
    state = _append_touch(state, 1, 2)
    scope = read_original_source_scope(
        state, cards, cards, (1,) * 25, (1 << 25) - 1, (True, True))
    result = project_original_groups(state, scope)

    # A target-owned A obligation is real but cannot establish its own duplicate.
    # Original1 independently supplies B; requesting B cannot replace literal A.
    assert scope.raw.tolist() == result.support.tolist() == [1, 2]
    assert scope.capacity.tolist() == [1] * 25
    assert scope.strong.tolist() == [strong_target, True]
    assert int(result.cohort.mask) == cohort_word
    assert int(result.cohort.mask) & (1 << required_identity) == required_word
    assert result.cohort.dependencies[0].tolist() == ([1, 0] if strong_target else [0, 0])
    assert result.cohort.dependencies[1].tolist() == [2, 0]
    selected = result.cohort.dependencies[required_identity]
    assert bool(provenance.intersects(selected, scope.bits[0])) is bool(
        strong_target and required_identity == 0)
    assert int(result.support[0]) & target_identities == eligible_word
    assert result.duplicate.tolist() == [0, 0]
    assert state.literal_masks[0, cards].tolist() == [1, 2]


@pytest.mark.jax
def test_original_play_connection_keeps_its_nonmatching_member_in_group_evidence():
    """Keep an existing Play relation independent of every original target."""
    # Source route_implications45 gives original1 literal Y1. It cannot supply
    # R1, but it remains an original member of the group's unchanged window.
    # Exact omitted-stage masks and the old promise-frame layout are retired.
    state = record_support.prepared_state(2)
    cards = jnp.arange(5, dtype=jnp.int32)
    hands = jnp.full_like(state.hand_card_ids, -1).at[0, 0].set(cards)
    state = state.replace(hand_card_ids=hands,
        literal_masks=state.literal_masks.at[0, cards].set(
            jnp.asarray((33, 32, 2, 1024, 32768), jnp.uint32)))
    state = _append_focus(state, 2, 2)
    old = state.clues.play_routes
    routes = records.make_play_routes(
        old.identities, old.alive,
        old.stage_identity_masks.at[0, :, 0, 0, 0].set(1),
        old.stage_roles.at[0, :, 0, 0, 0].set(1),
        old.candidate_ids.at[0, :, 0, 0, 0, :2].set(jnp.asarray((0, 1))), old.conditional)
    state = state.replace(clues=state.clues.replace(play_routes=routes))
    scope = read_original_source_scope(
        state, cards, cards, (3, 2, 2, 2, 1) * 5, (1 << 25) - 1, (True,) * 5)
    scope = scope._replace(playable=jnp.uint32(1082401))
    ordinary = FIND_SUPPORT(scope.raw, jnp.ones(5, jnp.bool_), scope.capacity)
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == [33, 32, 2, 1024, 32768]
    result = project_original_groups(state, scope)

    # The native clause identifies original0 as R1 without inventing Prompt or
    # Fin. Its collective proof still names original1, so neither member can
    # use that whole-group packet as its own independent duplicate evidence.
    assert result.support.tolist() == [1, 32, 2, 1024, 32768]
    assert int(result.sources.masks[0]) == 1 and bool(result.sources.established[0])
    assert result.roles[0].tolist() == [1, 0, 0, 0, 0, 0]
    assert not bool(result.roles[1].any())
    assert int(result.guarantee) == 3
    assert result.dependencies[0].tolist() == [7, 0]
    assert bool(provenance.intersects(result.dependencies[0], scope.bits[1]))
    assert result.duplicate.tolist() == [32, 0, 0, 0, 0]
    assert scope.raw.tolist() == [33, 32, 2, 1024, 32768]
    assert routes.candidate_ids[0, 0, 0, 0, 0].tolist() == [0, 1, -1, -1, -1]
