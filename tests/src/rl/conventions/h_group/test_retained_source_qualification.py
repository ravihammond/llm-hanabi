"""Separate original identity evidence from accepted useful-source premises."""

import jax.numpy as jnp
import pytest

from rl.conventions.h_group import hsm_types, knowledge, records, scope_records
from rl.conventions.h_group.game_topology import Topology
from tests.src.rl.conventions.h_group import matching_oracle, scenario_support
from tests.src.rl.conventions.h_group.matching_test_support import (
    FIND_REQUIRED, FIND_SUPPORT, PROJECT_DUPLICATES, _hidden_supplier_scope,
    _impossible_original_literal_frame,
)


def _retained_live_supplier_scope(established):
    """Declare the original mixed source and its separate evidence strength.

    Args:
        established: Whether the original source retains an accepted useful role.

    Returns:
        Current pair inputs, occupied positions and their original stable IDs.
    """
    # Public Red1 and Cathy's visible hand determine the original pair counts.
    # Both source alternatives remain physical; the target independently is R2.
    counts = [(3, 2, 2, 2, 1)[identity % 5] for identity in range(25)]
    for identity in (0, 5, 8, 13, 18, 23):
        counts[identity] -= 1
    inputs = _hidden_supplier_scope((3, 2), (established, False), counts, dead=1)
    full = (1 << 25) - 1
    inputs.update(ground=jnp.full(2, full, jnp.uint32),
                  positive=jnp.asarray((3 if established else 0, 2), jnp.uint32),
                  owned=jnp.asarray((False, True), jnp.bool_),
                  dependencies=inputs["card_bits"])

    # The hidden outer source keeps its original unary ambiguity. Only the
    # supplied strong-positive control can qualify its sole live alternative.
    return inputs, jnp.ones(2, jnp.bool_), jnp.arange(2, dtype=jnp.int32)


def _retained_group_scenario(profile):
    """Keep the original stable sources beside the appropriate real public board.

    Args:
        profile: Fresh known R1 copies or retained dead-R1/live-R2 alternatives.

    Returns:
        Actual authority scenario with both original sources still in hand.
    """
    # Both parent fixtures keep original Alpha0 and Bob5 in their original hands.
    # Their physical identity is R1 on the fresh board, or R2 beside public Red1.
    assert profile in ("known-ones", "retired-red")
    identity = 0 if profile == "known-ones" else 1
    cathy_first = 5 if profile == "known-ones" else 0
    scenario = scenario_support.Scenario(
        3, {0: (identity, 6, 11, 16, 21), 1: (identity, 7, 12, 17, 22),
            2: (cathy_first, 8, 13, 18, 23)}, draws=(() if identity == 0 else (5,)))
    if identity == 1:
        # Two truthful Rank4 clues spend tokens before Cathy actually plays R1.
        # Her replacement restores the parent's exact visible Y1/Y4/G4/W4/B4.
        for turn, action in enumerate((28, 23, 5)):
            update = scenario.advance(action)
            assert update.capacity_overflow.tolist() == [False], (turn, action)
            assert update.unresolved.tolist() == [False], (turn, action)
            assert scenario.state.unresolved.tolist() == [False], (turn, action)
    return scenario


def _retained_original_group_context(profile):
    """Prepare original identity and retirement premises through typed records.

    Args:
        profile: Fresh cross-hand R1 identity or one retired/live Red group.

    Returns:
        Actual scenario, native prepared context and standard topology.
    """
    # The declared groups replace component premises, not public clue admission.
    # Actual moves supply only the physical board and copy-consistent geometry.
    scenario = _retained_group_scenario(profile)
    topology = Topology.standard(3)
    bank = records.empty(1, topology)
    original = bank.play_routes
    identities = (0, -1) if profile == "known-ones" else (1, 0)
    alive = (True, False) if profile == "known-ones" else (True, True)
    retired = (True, False) if profile == "known-ones" else (False, True)
    touch = 1 if profile == "known-ones" else 2
    routes = records.make_play_routes(
        original.identities.at[0, :, 0, :2].set(jnp.asarray(identities, jnp.int8)),
        original.alive.at[0, :, 0, :2].set(jnp.asarray(alive, jnp.bool_)),
        original.stage_identity_masks, original.stage_roles,
        original.candidate_ids, original.conditional)
    routes = routes.replace(retired=routes.retired.at[0, :, 0, :2].set(
        jnp.asarray(retired, jnp.bool_)))

    # The stage-free Alpha focus keeps original identities separate from current
    # roles. Bob's separate weak touch identifies a copy without reserving it.
    bank = bank.replace(
        count=bank.count.at[0].set(2),
        giver=bank.giver.at[0, :2].set(jnp.asarray((2, 0), jnp.int32)),
        target=bank.target.at[0, :2].set(jnp.asarray((0, 1), jnp.int32)),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(0),
        accepted=bank.accepted.at[0, :, :2].set(True), play_routes=routes,
        touched_card_ids=bank.touched_card_ids.at[0, 1, 0].set(5),
        touch_masks=bank.touch_masks.at[0, :, 1, 0].set(touch),
        touch_strength=bank.touch_strength.at[0, :, 1, 0].set(1),
        touch_dependencies=bank.touch_dependencies.at[0, :, 1, 0, 0].set(1 << 5))
    scenario.state = scenario.state.replace(clues=bank)
    context = knowledge.prepare_context(scenario.state, scenario.authority, topology)
    return scenario, context, topology


@pytest.mark.jax
@pytest.mark.parametrize("established, expected", ((False, 0), (True, 2)),
                         ids=("identity-only", "live-role"))
def test_original_dead_alternative_qualifies_only_an_established_live_source(
    established, expected,
):
    """Keep both original evidence controls for the same mixed source identity.

    Args:
        established: Original strong-positive or identity-only source premise.
        expected: Original target's published R2 duplication word.
    """
    # This fixture declares its evidence kind directly. The current component
    # keeps dead R1/live R2 support without claiming a public clue admits it.
    inputs, valid, original_ids = _retained_live_supplier_scope(established)
    assert inputs["raw"].tolist() == inputs["support"].tolist() == [3, 2]
    assert inputs["positive"].tolist() == [3 if established else 0, 2]
    assert inputs["strong"].tolist() == [established, False]
    assert inputs["hidden"].tolist() == [True, True]
    assert inputs["owned"].tolist() == [False, True]
    assert int(inputs["dead"]) == 1
    assert inputs["capacity"][:2].tolist() == [2, 2]
    ordinary = FIND_SUPPORT(inputs["raw"], valid, inputs["capacity"])
    oracle = matching_oracle.support((3, 2), (True, True),
                                     tuple(inputs["capacity"].tolist()))
    assert oracle.feasible and oracle.masks == (3, 2)
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == [3, 2]

    # A mixed dead/live source never becomes a mandatory all-live cohort.
    # Only its separately declared useful role can certify the live identity.
    eligible = valid & inputs["strong"] & ((inputs["support"] & inputs["dead"]) == 0)
    cohort = FIND_REQUIRED(inputs["support"], eligible, original_ids,
                           inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert int(actual[1]) == expected
    assert inputs["support"].tolist() == [3, 2]


@pytest.mark.jax
def test_original_retired_identity_still_duplicates_both_known_red_ones():
    """Keep a retained identity after its original useful role has retired."""
    # This fixture directly declares two identities, then removes Alpha's positive
    # evidence. Current typed records preserve that supplied retirement premise.
    scenario, context, topology = _retained_original_group_context("known-ones")
    bank = scenario.state.clues
    assert int(scenario.authority.fireworks.sum()) == 0
    assert scenario.state.hand_card_ids[0, :2, 0].tolist() == [0, 5]
    assert bank.play_routes.identities[0, :, 0, 0].tolist() == [0] * 3
    assert bank.play_routes.alive[0, :, 0, 0].tolist() == [True] * 3
    assert bank.play_routes.retired[0, :, 0, 0].tolist() == [True] * 3
    assert bank.focus_masks[0, :, 0].tolist() == [1] * 3
    assert bank.active_focus_masks[0, :, 0].tolist() == [0] * 3
    assert context.base.raw[0][:, [0, 5]].tolist() == [[1, 1]] * 3
    assert context.base.positive[0][:, [0, 5]].tolist() == [[0, 1]] * 3
    assert context.base.strong[0][:, [0, 5]].tolist() == [[False, False]] * 3

    # Published notes identify the two copies independently. Neither copy gets
    # useful Good Touch, a current role or a permission inherited from retirement.
    result = knowledge.project_ready(context, bank, topology)
    ready = result.ready
    assert ready.grounded_masks[0, :, :2, 0].tolist() == [
        [hsm_types.FULL_IDENTITY_MASK] * 2] * 3
    assert ready.support_masks[0, :, :2, 0].tolist() == [[1, 1]] * 3
    assert ready.duplicated_masks[0, :, :2, 0].tolist() == [[1, 1]] * 3
    assert ready.good_touch_masks[0, :, :2, 0].tolist() == [[0, 0]] * 3
    assert ready.role_masks[0, :, :2, 0].tolist() == [[[0] * 6] * 2] * 3
    assert ready.ready_masks[0, :, :2, 0].tolist() == [[[0] * 3] * 2] * 3
    assert result.unresolved.tolist() == [False]


@pytest.mark.jax
def test_original_same_group_retired_red_one_cannot_guarantee_red_two():
    """Keep the retired identity alternative as a counterexample to live donation."""
    # This fixture declares one group with live R2 and identity-only retired R1.
    # Alice's model of Bob conceals both originals; she cannot promise useful R2.
    scenario, context, topology = _retained_original_group_context("retired-red")
    bank = scenario.state.clues
    assert int(scenario.authority.fireworks[0, 0].sum()) == 1
    assert int(scenario.authority.discard_pile.sum()) == 0
    assert scenario.state.hand_card_ids[0, :2, 0].tolist() == [0, 5]
    assert int(scenario.state.revealed_identities[0, 10]) == 0
    assert bank.play_routes.identities[0, :, 0, :2].tolist() == [[1, 0]] * 3
    assert bank.play_routes.alive[0, :, 0, :2].tolist() == [[True, True]] * 3
    assert bank.play_routes.retired[0, :, 0, :2].tolist() == [[False, True]] * 3
    assert bank.focus_masks[0, :, 0].tolist() == [3] * 3
    assert bank.active_focus_masks[0, :, 0].tolist() == [2] * 3
    assert context.base.raw[0][:, [0, 5]].tolist() == [[3, 2]] * 3
    assert context.base.positive[0][:, [0, 5]].tolist() == [[2, 2]] * 3
    assert context.inputs.hidden[0, 0, 1, [0, 5]].tolist() == [True, True]
    assert context.inputs.capacity[0, 0, 1, :2].tolist() == [2, 2]

    # Dead R1 on Alpha and live R2 on Bob are a legitimate physical witness.
    # The original negative concerns Alice's hidden-pair reader, not an observer
    # who can legitimately see Alpha's actual useful R2 outside that pair.
    capacity = tuple(context.inputs.capacity[0, 0, 1].tolist())
    witness = matching_oracle.support((1, 2), (True, True), capacity)
    assert witness.feasible and witness.masks == (1, 2)
    result = knowledge.project_ready(context, bank, topology)
    assert result.ready.support_masks[0, :, 0, 0].tolist() == [3] * 3
    assert result.ready.support_masks[0, :, 1, 0].tolist() == [2] * 3
    assert int(result.ready.duplicated_masks[0, 0, 1, 0]) == 0
    assert result.unresolved.tolist() == [False]


def _original_foreign_count_scope(profile, original):
    """Keep foreign original evidence separate from its ordinary count result.

    Args:
        profile: Four-card retained unary evidence, or a two-card literal singleton.
        original: Retained original unary source word3 or independently known2.

    Returns:
        Current source inputs, physical literal words and modeled target slot.
    """
    # Both original scopes numerically identify the outer source as R2. The
    # original retained evidence stays broad3 or independently singleton2.
    if profile == "retained_unary":
        physical = (3, 64, 34, 128)
        known = (2, 64, 34, 128)
        owned, target = (False, False, True, True), 2
        counts = (0, 2, 0, 0, 0, 1, 1, 1) + (0,) * 17
    else:
        assert profile == "literal_singleton"
        physical, known = (original, 34), (2, 34)
        owned, target = (False, True), 1
        counts = (0, 2, 0, 0, 0, 1) + (0,) * 19
    size = len(known)
    inputs = _hidden_supplier_scope(
        known, (False,) * size, counts, dead=1 if profile == "literal_singleton" else 0)
    inputs.update(raw=jnp.asarray((original,) + known[1:], jnp.uint32),
                  owned=jnp.asarray(owned, jnp.bool_))

    # No supplied original SELF certificate is present in this foreign reader.
    # Ordinary grounding alone must not invent that separate evidence channel.
    return inputs, physical, target


@pytest.mark.jax
@pytest.mark.parametrize("profile", ("retained_unary", "literal_singleton"))
@pytest.mark.parametrize("original, expected", ((3, 0), (2, 2)),
                         ids=("count-projection-is-private", "original-singleton"))
def test_original_foreign_count_projection_needs_original_unary_source_evidence(
    profile, original, expected,
):
    """Preserve both original foreign qualification controls at the current seam.

    Args:
        profile: Both original physical palettes and hidden owner geometries.
        original: Original source unary word, separate from count-known support.
        expected: Original independent target duplication word0 or2.
    """
    # These are the explicit original this fixture raw-versus-grounding controls.
    # They supply no independently imported SELF source proof or useful role.
    inputs, physical, target = _original_foreign_count_scope(profile, original)
    size = len(physical)
    valid, ids = jnp.ones(size, jnp.bool_), jnp.arange(size, dtype=jnp.int32)
    ordinary = FIND_SUPPORT(jnp.asarray(physical, jnp.uint32), valid,
                            inputs["capacity"])
    oracle = matching_oracle.support(physical, (True,) * size,
                                     tuple(inputs["capacity"].tolist()))
    assert oracle.feasible and oracle.masks[0] == 2
    assert bool(ordinary.feasible) and ordinary.masks.tolist() == inputs["ground"].tolist()
    assert int(inputs["raw"][0]) == original
    assert inputs["support"].tolist() == inputs["ground"].tolist()
    assert inputs["positive"].tolist() == inputs["source_masks"].tolist() == [0] * size
    assert inputs["strong"].tolist() == [False] * size
    assert bool(inputs["hidden"][0]) and not bool(inputs["owned"][0])
    assert int(inputs["dead"]) == (1 if profile == "literal_singleton" else 0)
    cohort = FIND_REQUIRED(inputs["support"], valid & inputs["strong"],
                           ids, inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert actual.tolist() == [expected if slot == target else 0 for slot in range(size)]


@pytest.mark.jax
def test_public_self_count_certificate_still_supplies_a_foreign_hidden_target():
    """Keep an actual independent SELF proof after ordinary foreign gating."""
    # Public R1 exhaustion independently identifies the source as R2. The
    # SELF reader sees a Y1 target, which cannot contribute to excluding R1.
    inputs, _, target = _original_foreign_count_scope("literal_singleton", 3)
    self_scope = scope_records.ScopeInputs(
        cards=jnp.arange(2, dtype=jnp.int32),
        revealed=jnp.full(50, -1, jnp.int32), raw=inputs["raw"],
        ground=jnp.asarray((2, 32), jnp.uint32), positive=inputs["positive"],
        strong=inputs["strong"], original_dependencies=inputs["dependencies"],
        hidden=jnp.asarray((True, False)), owned=jnp.asarray((True, False)),
        capacity=inputs["capacity"].at[5].set(0), dead=inputs["dead"],
        playable=jnp.uint32(2 | 32 | 1024 | 32768 | 1048576),
        bits=inputs["card_bits"])
    assert self_scope.capacity[:6].tolist() == [0, 2, 0, 0, 0, 0]
    empty = knowledge.empty_sources((2,))
    ordinary = knowledge.self_count_sources(self_scope)
    source = knowledge.import_self_sources(empty, empty, self_scope.owned, ordinary)
    assert source.masks.tolist() == [2, 0]
    assert source.dependencies.tolist() == [[1, 0], [0, 0]]
    assert source.readers.tolist() == [[0, 0], [0, 0]]

    # The foreign reader conceals both cards and restores the Y1 copy. Only
    # the actual producer's returned certificate can bypass its broad raw3.
    inputs.update(source_masks=source.masks, source_dependencies=source.dependencies)
    assert inputs["raw"].tolist() == [3, 34]
    assert inputs["ground"].tolist() == [2, 34]
    assert inputs["capacity"][:6].tolist() == [0, 2, 0, 0, 0, 1]
    assert inputs["owned"].tolist() == [False, True]
    assert inputs["hidden"].tolist() == [True, True]
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=jnp.uint32(0),
        cohort_dependencies=jnp.zeros((25, 2), jnp.uint32))
    assert int(actual[target]) == 2


def _original_visible_reader_scope(target_word):
    """Keep original visible clues separate from seen and projected identities.

    Args:
        target_word: Original Bob5 word33 or the distinct R1/R2 consumer probe3.

    Returns:
        Current source-consumer inputs with Cathy and Bob concealed together.
    """
    # Alice's actual R1..R5 hand is visible. Charge those standard physical
    # copies while preserving her original first clue3 beside projected/seen1.
    raw = (3, 2, 4, 8, 16, target_word, 32, 64, 128, 256,
           1025, 1024, 2048, 4096, 8192)
    counts = [3, 2, 2, 2, 1] * 5
    for identity in range(5):
        counts[identity] -= 1
    inputs = _hidden_supplier_scope(raw, (False,) * 15, counts)
    projected = inputs["raw"].at[0].set(jnp.uint32(1))
    positions = jnp.arange(15, dtype=jnp.int32)
    inputs.update(support=projected, ground=projected, hidden=positions >= 5,
                  owned=(positions >= 5) & (positions < 10))
    return inputs


@pytest.mark.jax
@pytest.mark.parametrize("target_word, duplicated", ((33, 0), (3, 2)),
                         ids=("original-query100-target", "additional-known-r2-consumer"))
def test_original_visible_supplier_reads_unary_clues_before_seen_or_projected_identity(
    target_word, duplicated,
):
    """Keep the broad visible R1 and neighboring known R2 separate.

    Args:
        target_word: Original Bob5 word33 or separate R1/R2 consumer probe3.
        duplicated: Expected R1/R2 duplicate bits, absent or independently knownR2.
    """
    # Cathy models Bob with both of their hands concealed. Alice's same visible
    # hand has an ambiguous original R1/R2 and a separately known original R2.
    # These are declared current reader premises, not a clue-admission history.
    inputs = _original_visible_reader_scope(target_word)
    original = ((3, 2, 4, 8, 16), (33, 32, 64, 128, 256),
                (1025, 1024, 2048, 4096, 8192))
    expected = [list(hand) for hand in original]
    expected[1][0] = target_word
    assert inputs["raw"].reshape(3, 5).tolist() == expected
    assert inputs["ground"][:5].tolist() == [1, 2, 4, 8, 16]
    assert int(inputs["support"][0]) == 1
    assert inputs["hidden"].tolist() == [False] * 5 + [True] * 10
    assert inputs["owned"].tolist() == [False] * 5 + [True] * 5 + [False] * 5
    assert inputs["positive"].tolist() == inputs["source_masks"].tolist() == [0] * 15
    assert inputs["strong"].tolist() == [False] * 15
    assert inputs["capacity"][:5].tolist() == [2, 1, 1, 1, 0]
    assert inputs["dependencies"].tolist() == [[0, 0]] * 15
    oracle = matching_oracle.support(tuple(inputs["raw"][5:].tolist()),
                                     (True,) * 10, tuple(inputs["capacity"].tolist()))
    ordinary = FIND_SUPPORT(inputs["raw"], inputs["hidden"], inputs["capacity"])
    assert oracle.feasible and bool(ordinary.feasible)
    assert ordinary.masks[5:].tolist() == list(oracle.masks) == inputs["raw"][5:].tolist()

    # The original target33 exposes R1 denial through actual duplicate output.
    # A separately labeled target3 adds R2 possibility only to observe the same
    # visible hand's independent known2 positive; it is not an original vector.
    cohort = FIND_REQUIRED(inputs["support"], inputs["hidden"] & inputs["strong"],
                           jnp.arange(15, dtype=jnp.int32), inputs["dependencies"])
    assert bool(cohort.feasible) and int(cohort.mask) == 0
    actual = PROJECT_DUPLICATES(
        **inputs, required_mask=cohort.mask, cohort_dependencies=cohort.dependencies)
    assert int(inputs["support"][5]) == target_word
    assert int(actual[5]) & 3 == duplicated


def _original_compact_observer_context():
    """Prepare Cathy's actual owner frames in the single compact reader column.

    Returns:
        Declared literal state, copy-consistent authority and prepared context.
    """
    import jax
    from tests.src.rl.conventions.h_group import record_support

    # The real deal places all three R1 copies on Alice and Cathy. Bob holds
    # R2, while his declared original clue remains the ambiguous R1/R2 word3.
    hands = {0: (0, 0, 2, 3, 4), 1: (1, 5, 6, 7, 8),
             2: (0, 10, 11, 12, 13)}
    physical = scenario_support.arranged_authority(3, hands)
    authority = jax.tree.map(lambda value: value[None], physical)
    authority = authority.replace(
        cur_player_idx=jnp.asarray(((0, 0, 1),), authority.cur_player_idx.dtype))
    state = record_support.prepared_state(3)
    words = jnp.asarray(tuple(1 << identity for hand in hands.values()
                              for identity in hand), jnp.uint32).at[5].set(3)
    state = state.replace(literal_masks=state.literal_masks.at[0, :15].set(words))

    # Actual preparation owns the four SELF stages and the shared owner jobs.
    # Only reader identity is compacted; Cathy's physical seat stays two.
    context = knowledge.prepare_context(
        state, authority, Topology.standard(3), jnp.asarray(((2,),), jnp.int32))
    return state, authority, context


@pytest.mark.jax
def test_compact_observer_column_reads_its_original_physical_owner_frame():
    """Keep query60's raw3, supported2 and capacity1 on Cathy's actual seat."""
    # Cathy is actual observer2 in compact column0. Alice's visible twoR1s
    # leave one hidden copy, which Cathy's original knownR1 already consumes.
    state, authority, context = _original_compact_observer_context()
    assert int(authority.cur_player_idx[0].argmax()) == 2
    assert context.observer_ids.tolist() == [[2]]
    assert context.support.shape == (1, 1, 3, 15)
    scope = knowledge.select_inputs(context.inputs, (0, 0, 1))
    assert scope.cards.tolist() == list(range(15))
    assert scope.hidden.tolist() == [False] * 5 + [True] * 10
    assert scope.owned.tolist() == [False] * 5 + [True] * 5 + [False] * 5
    assert scope.ground[:5].tolist() == [1, 1, 4, 8, 16]
    assert int(scope.raw[5]) == 3
    assert int(scope.ground[5]) == int(context.support[0, 0, 1, 5]) == 2
    assert int(scope.capacity[0]) == 1
    assert int(context.physical.grounded_masks[0, 0, 1, 0]) == 2
    assert int(context.physical.capacities[0, 0, 1, 0]) == 1
    oracle = matching_oracle.support(tuple(scope.raw[5:].tolist()),
                                     (True,) * 10, tuple(scope.capacity.tolist()))
    assert oracle.feasible and oracle.masks[0] == 2
    assert scope.ground[5:].tolist() == list(oracle.masks)

    # Ordinary matching does not replace the original reader word. Only these
    # three real owner answers survive worker restoration; padded jobs cannot
    # become another observer column. Exact disabled/partial-tile controls also
    # live in test_worker_isolation.py's already verified native worker family.
    assert int(context.base.raw[0, 0, 5]) == 3
    assert context.base.positive[0, 0].tolist() == [0] * 15
    assert context.base.strong[0, 0].tolist() == [False] * 15
    assert context.feasible.tolist() == [[[True] * 3]]
    assert not bool(state.clues.accepted.any())


def _original_failed_owner_inspection():
    """Project an original response beside failed and inactive observer evidence.

    Returns:
        Real physical boundary with current facts produced from declared records.
    """
    # This already verified physical fixture has a failed Alice SELF and a
    # feasible Bob/Alpha pair. Its deliberate bad literal input is the premise;
    # no accepted public history is claimed to produce the corrupt clue words.
    scenario = _impossible_original_literal_frame()
    state, bank = scenario.state, scenario.state.clues
    original = bank.play_routes
    routes = records.make_play_routes(
        original.identities.at[0, :, 0, 0].set(jnp.int8(1)),
        original.alive.at[0, :, 0, 0].set(True),
        original.stage_identity_masks.at[0, :, 0, 0, 0].set(1),
        original.stage_roles.at[0, :, 0, 0, 0].set(3),
        original.candidate_ids.at[0, :, 0, 0, 0, 0].set(0),
        original.conditional)

    # The same original Finesse payload is active only for Alice. Bob must
    # ignore his inactive row even though his modeled owner frame can fit it.
    bank = bank.replace(
        count=bank.count.at[0].set(1), giver=bank.giver.at[0, 0].set(1),
        target=bank.target.at[0, 0].set(0),
        focus_card_ids=bank.focus_card_ids.at[0, :, 0].set(1),
        accepted=bank.accepted.at[0, 0, 0].set(True), play_routes=routes)
    state = state.replace(clues=bank)
    result = knowledge.prepare_ready(state, scenario.authority, Topology.standard(2))
    scenario.state = state.replace(ready=result.ready, unresolved=result.unresolved)
    return scenario


@pytest.mark.jax
def test_failed_owner_and_inactive_observer_keep_canonical_permissions_empty():
    """Publish owner95's failed and inactive diagnostics without borrowing a role."""
    # The source-reader pair separately proves independent and concealed reader
    # barriers. This component carries real failed preparation into canonical
    # inspection, keeping the original route payload present in both observers.
    scenario = _original_failed_owner_inspection()
    state, bank = scenario.state, scenario.state.clues
    assert state.literal_masks[0, :5].tolist() == [3, 3, 3, 8, 16]
    assert bank.accepted[0, :, 0].tolist() == [True, False]
    assert bank.focus_card_ids[0, :, 0].tolist() == [1, 1]
    assert bank.play_routes.alive[0, :, 0, 0].tolist() == [True, True]
    assert bank.play_routes.stage_roles[0, :, 0, 0, 0].tolist() == [3, 3]
    assert bank.play_routes.candidate_ids[0, :, 0, 0, 0, 0].tolist() == [0, 0]
    assert state.unresolved.tolist() == [True]
    assert state.capacity_overflow.tolist() == [False]
    assert state.ready.support_masks[0, 0, 0].tolist() == [0] * 5
    assert state.ready.support_masks[0, 1, 0, :3].tolist() == [3] * 3
    assert bool((state.ready.support_masks[0, 1, 1] != 0).all())

    # Alice's actual failed SELF must not turn empty support into a certified
    # negative, a useful note, an observed Finesse or an obligation to respond.
    failed = scenario.inspect_cards()
    assert not bool(failed.card_note_masks[0, 0, :, 1:].any())
    assert not bool(failed.ready_masks[0, 0].any())
    assert not bool(failed.conditional_finesses.identity_masks[0, 0].any())
    assert not bool(failed.observed_finesse_masks[0, 0].any())
    assert not bool(failed.known_trash_by_card[0, 0].any())
    assert failed.required_finesse_card_ids[0].tolist() == [-1] * 5
    assert int(failed.prioritized_finesse_card_id[0]) == -1
    assert not bool(failed.complete.card_notes[0, 0].any())
    assert not bool(failed.complete.ready[0, 0].any())

    # Bob's modeled Alpha pair is physically feasible. Its identical original
    # record is inactive for Bob, so this empty permission is an acceptance
    # check rather than another consequence of Alice's failed SELF calculation.
    scenario.authority = scenario.authority.replace(
        cur_player_idx=jnp.asarray(((0, 1),), scenario.authority.cur_player_idx.dtype))
    inactive = scenario.inspect_cards()
    assert inactive.card_note_masks[0, 0, :3, 0].tolist() == [3] * 3
    assert not bool(inactive.card_note_masks[0, 0, :, 1:8].any())
    assert not bool(inactive.ready_masks[0, 0].any())
    assert not bool(inactive.conditional_finesses.identity_masks[0, 0].any())
    assert bool((inactive.card_note_masks[0, 1, :, 0] != 0).all())
    assert bool(inactive.complete.card_notes[0, 1, :, 0].all())
