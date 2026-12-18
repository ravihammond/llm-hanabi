"""Check ordinary physical card support through the current matching seam."""

import itertools
import random

import jax
import jax.numpy as jnp
import pytest

from rl.conventions.h_group import matching, provenance
from tests.src.rl.conventions.h_group import matching_oracle
from tests.src.rl.conventions.h_group.matching_test_support import (
    _original_copy_control_rows, _original_redundancy_control_rows,
)


EVALUATE_SUPPORT = jax.jit(matching.support)
EVALUATE_BATCH = jax.jit(jax.vmap(matching.support))
EVALUATE_REQUIRED = jax.jit(matching.required)
EVALUATE_REQUIRED_BATCH = jax.jit(jax.vmap(matching.required))
EVALUATE_GRID = jax.jit(jax.vmap(jax.vmap(matching.support)))


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 8])
def test_transfer_loop_preserves_exact_card_choices(monkeypatch, width):
    """Compare each chosen card, remaining copy and failure across both schedules."""
    # Insert a card that forces the longest possible chain of transfers.
    # The other hands contain ties, missing endpoints, repeats and empty slots.
    bits = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    links = bits[:width - 1] | bits[1:width]
    chain = jnp.concatenate((links, bits[:1]))
    rng = random.Random(41)
    hands = [[rng.randrange(1 << width) for _ in range(width)] for _ in range(256)]
    words = jnp.concatenate((chain[None], jnp.asarray(hands, jnp.uint32)))
    counts = jnp.ones((words.shape[0], 25), jnp.int32)
    counts = counts.at[1::3, 0].set(2)
    counts = counts.at[2::3, width - 1].set(0)
    words = words & jnp.where(counts[:, width - 1:width] == 0, ~bits[width - 1], ~jnp.uint32(0))
    valid = words != 0

    # Trace fresh functions so changing the device schedule cannot reuse the
    # other calculation's compiled result. Both paths receive identical hands.
    def assign(parallel):
        """Trace the transfer schedule used by the requested device."""
        # The 25 identity bits keep this numerical check independent of Triton.
        monkeypatch.setattr(matching.workers, "parallel_tiles", lambda: parallel)
        run = jax.jit(jax.vmap(matching._assignment, in_axes=(0, 0, 0, None)))
        return run(words, valid, counts, bits)

    reference, packed = assign(False), assign(True)
    assert reference[0][0].tolist() == (bits[1:width].tolist() + [1])
    for original, accelerated in zip(reference, packed, strict=True):
        assert jnp.array_equal(original, accelerated)


@pytest.mark.jax
@pytest.mark.parametrize("width", [4, 8])
def test_slot_labels_keep_every_supported_edge(monkeypatch, width):
    """Check the packed slot labels against the ordinary identity graph."""
    # Cover saturated hands, forced transfers, extra copies and empty slots.
    rng = random.Random(711)
    hands = [[rng.randrange(1 << width) for _ in range(width)] for _ in range(256)]
    hands.extend([[1] * width, [3, 1] + [0] * (width - 2), [7] * width])
    words = jnp.array(hands, jnp.uint32)
    valid = words != 0
    copies = jnp.ones((words.shape[0], 25), jnp.int32)
    copies = copies.at[::3, :3].set(3).at[1::3, 0].set(0)
    expected = EVALUATE_BATCH(words, valid, copies)

    # Use the same OR on CPU while exercising the padded GPU representation.
    monkeypatch.setattr(matching, "_reduction", lambda _: provenance.union)
    padded = jnp.pad(copies, ((0, 0), (0, 7)))

    def evaluate(hand, occupied, stock):
        """Apply the inline calculation used inside each packed hand."""
        # Each hand has its own independent supply and concealed slots.
        return matching.support(hand, occupied, stock, inline=True)

    actual = jax.jit(jax.vmap(evaluate))(words, valid, padded)
    for original, packed in zip(expected, actual, strict=True):
        assert jnp.array_equal(original, packed)


@pytest.mark.jax
@pytest.mark.parametrize("copies, expected", [(0, False), (7, False), (8, False), (9, True)])
def test_spare_copy_prefix_keeps_all_eight_slots(copies, expected):
    """Check the strict spare-copy test on either side of a full eight-card pair."""
    # All positions could use any of the same three identities. Exactly eight
    # copies admit a matching, but only the ninth makes every edge safe here
    # by the strict surplus criterion used to skip a matching calculation.
    domains = jnp.full(8, 7, jnp.uint32)
    valid = jnp.ones(8, jnp.bool_)
    stock = jnp.clip(copies - 3 * jnp.arange(25), 0, 3)
    identities = jnp.uint32(1) << jnp.arange(25, dtype=jnp.uint32)
    spare, _, _ = matching._spare_copies(domains, valid, stock, identities)
    assert bool(spare) is expected


@pytest.mark.jax
@pytest.mark.parametrize("diagonal", [False, True])
def test_concealed_proof_tracks_original_cards_across_both_words(diagonal):
    """Compare the short copy proof to all original 50-card dependencies."""
    # The first two cards guarantee both identities together. One reads a
    # card in the second hand, while a third reads an unrelated public card.
    ids = jnp.array([0, 32, 12, 35, 49, 22, 31, 44])
    if diagonal:
        ids = ids.at[4:].set(ids[:4])
    occupied = (jnp.arange(8) < 4) | jnp.bool_(not diagonal)
    domains = jnp.array([3, 3, 4, 8, 16, 32, 64, 128], jnp.uint32)
    evidence = provenance.card_bits(jnp.array([49, -1, 47, 0, 35, -1, -1, -1]))
    inputs = domains, occupied, ids, evidence
    original = matching.required(*inputs)
    compact = matching.required(*inputs, frame=True)

    # A SELF frame repeats the owner's four positions as inactive padding.
    # The same stable card must veto a circular proof in either position.
    held = provenance.card_bits(ids)
    reads = jnp.any((original.dependencies[:, None] & held[None]) != 0, axis=-1)
    expected = jnp.sum(reads * (1 << jnp.arange(8)), axis=-1)
    assert compact.dependencies.tolist() == expected.tolist()
    assert int(compact.mask) == int(original.mask) == (15 if diagonal else 255)
    assert int(compact.members) == 15
    assert bool(compact.feasible)


def _original_redundancy_physical_frames():
    """Place the shared original Random83 physical records on their source axes.

    Returns:
        Domain, validity and physical-count arrays retaining 128 source ordinals.
    """
    # Physical matching keeps every original count even when useful roles fail.
    # The qualified-source consumer borrows these rows without narrowing them.
    words, valid, counts, _, _ = zip(*_original_redundancy_control_rows())

    # The two leading axes identify source rows only. One shared operation
    # returns all card masks without restoring the former per-target pipeline.
    return (jnp.asarray(words, jnp.uint32).reshape(2, 64, 4),
            jnp.asarray(valid, jnp.bool_).reshape(2, 64, 4),
            jnp.asarray(counts, jnp.int32).reshape(2, 64, 25))


def _original_mixed_live_dead_control_rows():
    """Recreate every retained field of the original 72 live/dead controls.

    Returns:
        Original domain, strong-role, live-word and physical-count rows in order.
    """
    # Preserve the original outer-to-inner product order. The three physical
    # palettes keep their source ordinals even though useful bounds are retired.
    domains = ((1, 3, 7), (3, 6, 5), (7, 7, 7), (4, 4, 4))
    strong = ((True, True, False), (False, True, False), (True, True, True))
    physical = ((1, 2, 1), (2, 2, 2), (2, 1, 1))
    return [(cards, roles, live, counts + (0,) * 22)
            for cards, roles, live, counts in itertools.product(
                domains, strong, (0b110, 0b101), physical)]


def _original_grounding_support_physical_cases():
    """Recreate only the ordinary fields of the original Random7401 fixtures.

    Returns:
        Three curated and 61 random physical frames in their original order.
    """
    # Preserve the source's first three controls before its random fixture family.
    cases = [
        ((3, 1, 0, 0), (True, True, False, False), (1, 1, 0) + (0,) * 22),
        ((3, 3, 0, 0), (True, True, False, False), (2, 2, 0) + (0,) * 22),
        ((1, 1, 2, 0), (True, True, True, False), (2, 1, 0) + (0,) * 22),
    ]
    generator = random.Random(7401)
    for _ in range(61):
        witness = tuple(generator.randrange(3) for _ in range(4))
        valid = tuple(generator.random() < .8 for _ in range(4))
        strong = tuple(generator.choice((False, True)) for _ in range(4))
        retain_witness = generator.choice((False, True))
        domains = tuple(generator.randrange(8) | ((1 << identity) if retain_witness else 0)
                        for identity in witness)
        physical = tuple(sum(present and identity == current
                             for present, identity in zip(valid, witness))
                         for current in range(3))
        useful = tuple(sum(present and flag and identity == current
                           for present, flag, identity in zip(valid, strong, witness))
                       for current in range(3))
        capacity = tuple(count + generator.randrange(2) if retain_witness
                         else generator.randrange(4) for count in physical)

        # Retired useful maxima/minima still consumed random draws in the source.
        # Consume those same draws without passing either bound to any solver.
        for _ in range(3):
            generator.randrange(2)
        for count in useful:
            generator.randrange(count + 1 if retain_witness else 3)
        cases.append((domains, valid, capacity + (0,) * 22))
    return cases


def _original_leading_axis_frames():
    """Build the original four differently constrained physical card pairs.

    Returns:
        Domain and validity arrays shaped [2, 2, 2] with capacities [2, 2, 25].
    """
    # Original row and column positions identify distinct identity/copy examples.
    domains = jnp.asarray((((3, 1), (4, 12)), ((16, 17), (6, 6))), jnp.uint32)
    valid = jnp.ones(domains.shape, jnp.bool_)
    capacity = jnp.asarray((
        ((1, 1) + (0,) * 23, (0, 0, 1, 1) + (0,) * 21),
        ((1, 0, 0, 0, 1) + (0,) * 20, (0, 1, 1) + (0,) * 22),
    ), jnp.int32)
    return domains, valid, capacity


def _original_fresh_physical_frames(profile):
    """Build the original empty, full-width or twelve-row physical fixture.

    Args:
        profile: Source fixture label; former minimum labels share physical data.

    Returns:
        Fixed-slot scalar arrays or the original mixed [2, 6, 8] frame arrays.

    Raises:
        ValueError: The source fixture label is unknown.
    """
    # Mixed controls retain their original empty, no-copy and empty-domain rows.
    # Useful-role changes never alter these ordinary domains or occupancies.
    if profile in ("mixed", "mixed_minimums"):
        domains = [(3, 1, 6) + (7,) * 5] * 12
        valid = [(True,) * 3 + (False,) * 5] * 12
        capacity = [(1, 1, 1) + (0,) * 22] * 12
        capacity[1] = (0,) * 25
        valid[4] = (False,) * 8
        domains[5] = (0, 1, 6) + (7,) * 5
        return (
            jnp.asarray(domains, jnp.uint32).reshape(2, 6, 8),
            jnp.asarray(valid, jnp.bool_).reshape(2, 6, 8),
            jnp.asarray(capacity, jnp.int32).reshape(2, 6, 25),
        )

    # Empty contexts use the real fixed card geometry with no occupied cards.
    # The ten singleton originals exercise full width without enumerating hands.
    if profile not in ("copy-empty", "empty", "empty_minimums", "full_width"):
        raise ValueError("Unknown original fresh physical fixture.")
    full = profile == "full_width"
    domains = tuple(1 << (slot % 5) for slot in range(10)) if full else (0,) * 10
    capacity = (0,) * 25 if profile == "copy-empty" else (2,) * 25
    return (jnp.asarray(domains, jnp.uint32),
            jnp.asarray((full,) * 10, jnp.bool_), jnp.asarray(capacity, jnp.int32))


def _original_matching_path_frames(scenario):
    """Build exact ordinary inputs from the original six path families.

    Args:
        scenario: Original direct, chain, saturated, inactive, minimum or mixed.

    Returns:
        Scalar four-slot inputs or all five original rows shaped [5, 4].

    Raises:
        ValueError: The source fixture label is unknown.
    """
    # Old names identify the original physical examples. No prior matching,
    # prior-feasibility flag or useful-copy minimum survives in their inputs.
    families = {
        "direct": (1, 2, 4, 16),
        "chain": (3, 6, 12, 1),
        "saturated": (1, 1, 1, 1),
        "inactive": (3, 6, 12, 1),
        "minimum": (3, 3, 0, 0),
    }
    names = tuple(families) if scenario == "mixed" else (scenario,)
    if any(name not in families for name in names):
        raise ValueError("Unknown original matching path fixture.")
    domains = [families[name] for name in names]
    valid = [(True, True, False, False) if name == "minimum" else (True,) * 4
             for name in names]
    capacity = [(1,) * 5 + (0,) * 20] * len(names)

    # Mixed order remains direct, chain, saturated, formerly inactive, minimum.
    # Individual cases keep the original scalar geometry rather than a fake job.
    if scenario != "mixed":
        domains, valid, capacity = domains[0], valid[0], capacity[0]
    return (jnp.asarray(domains, jnp.uint32), jnp.asarray(valid, jnp.bool_),
            jnp.asarray(capacity, jnp.int32))


def _assert_exact_support(result, domains, valid, capacity):
    """Compare each declared ordinary frame with independent tiny enumeration.

    Args:
        result: Scalar or parallel mapped support result at the approved seam.
        domains: Identity words with one trailing card axis.
        valid: Occupied-slot flags with the same card geometry.
        capacity: Physical counts with matching leading axes and 25 identities.
    """
    # Leading axes name independent fixtures, rather than alternative hands.
    # The oracle examines one declared tiny problem at each original coordinate.
    assert result.masks.dtype == jnp.uint32
    assert result.feasible.dtype == jnp.bool_
    axes = (range(length) for length in domains.shape[:-1])
    for coordinate in itertools.product(*axes):
        expected = matching_oracle.support(
            tuple(domains[coordinate].tolist()),
            tuple(valid[coordinate].tolist()),
            tuple(capacity[coordinate].tolist()),
        )
        assert bool(result.feasible[coordinate]) is expected.feasible, coordinate
        assert tuple(result.masks[coordinate].tolist()) == expected.masks, coordinate


@pytest.mark.jax
def test_shared_copy_limits_preserve_both_supplier_arrangements():
    """Reserve two copies without choosing which ambiguous card supplies each."""
    # The first two cards occupy identities 0 and 1 in either order. The last
    # card therefore needs identity 2, while both original alternatives survive.
    domains = (3, 3, 7)
    valid = (True, True, True)
    capacity = (1, 1, 1) + (0,) * 22
    expected = matching_oracle.support(domains, valid, capacity)
    result = EVALUATE_SUPPORT(
        jnp.asarray(domains, jnp.uint32),
        jnp.asarray(valid, jnp.bool_),
        jnp.asarray(capacity, jnp.int32),
    )

    # Enumeration is an independent check; the literal answer also guards the
    # test oracle against accidentally accepting an over-capacity assignment.
    assert expected.masks == (3, 3, 4)
    assert bool(result.feasible) is expected.feasible is True
    assert tuple(result.masks.tolist()) == expected.masks
    assert result.masks.dtype == jnp.uint32


@pytest.mark.jax
@pytest.mark.parametrize("domains,valid,leading_capacity", [
    pytest.param((3, 1, 5, 2), (True,) * 4, (2, 2, 1), id="frame-flow-0"),
    pytest.param((3, 1, 5, 2), (True,) * 4, (1, 2, 1), id="frame-flow-1"),
    pytest.param((3, 1, 5, 2), (True,) * 4, (2, 2, 1), id="frame-flow-2"),
    pytest.param((0,) * 4, (False,) * 4, (0, 0, 0), id="frame-flow-3"),
    pytest.param((0,) * 4, (False,) * 4, (1, 0, 0), id="frame-flow-4"),
    pytest.param((7,) * 4, (True,) * 4, (2, 2, 2), id="frame-flow-5"),
])
def test_physical_counts_and_padding_match_tiny_assignments(
    domains, valid, leading_capacity,
):
    """Preserve all ordinary controls from the old useful-floor fixture.

    Args:
        domains: Original four-card identity possibilities.
        valid: Whether each original slot is occupied.
        leading_capacity: Physical counts of the fixture's three identities.
    """
    # Dead and live convention roles cannot change the physical copies a card
    # consumes. This slice retains all six physical controls without old floors.
    capacity = leading_capacity + (0,) * 22
    expected = matching_oracle.support(domains, valid, capacity)
    result = EVALUATE_SUPPORT(
        jnp.asarray(domains, jnp.uint32),
        jnp.asarray(valid, jnp.bool_),
        jnp.asarray(capacity, jnp.int32),
    )

    # Present cards use real copies, and absent slots never publish an identity.
    assert bool(result.feasible) is expected.feasible
    assert tuple(result.masks.tolist()) == expected.masks
    assert result.masks.dtype == jnp.uint32


@pytest.mark.jax
@pytest.mark.parametrize("domains,valid,leading_capacity,known_masks,feasible", [
    pytest.param((1 | (1 << 24), 1), (True, True), (2,), (1, 1), True,
                 id="exhausted-unique"),
    pytest.param((1, 2), (False, False), (0, 0), (0, 0), True,
                 id="nonempty-padding"),
    pytest.param((0, 1), (True, True), (2,), (0, 0), False,
                 id="empty-present-domain"),
    pytest.param((3, 3, 6), (True,) * 3, (1, 1, 1), (3, 3, 4), True,
                 id="hall-set"),
    pytest.param((3, 5, 0), (True, True, False), (1, 1, 1), (3, 5, 0), True,
                 id="spare-copy-path"),
    pytest.param((3, 6, 5), (True,) * 3, (1, 1, 1), (3, 6, 5), True,
                 id="alternating-cycle"),
    pytest.param((3,) * 5, (True,) * 5, (3, 2), (3,) * 5, True,
                 id="rank-multiplicities"),
    pytest.param((16, 16, 3), (True, True, False), (0, 0, 0, 0, 1),
                 (0, 0, 0), False, id="impossible-with-padding"),
    pytest.param((39, 39, 39, 8, 16), (True,) * 5, (2, 2, 2, 1, 1, 1),
                 (39, 39, 39, 8, 16), True, id="query95-self-yellow-spare"),
])
def test_ordinary_support_preserves_original_copy_controls(
    domains, valid, leading_capacity, known_masks, feasible,
):
    """Keep explicit physical examples without exposing a chosen assignment.

    Args:
        domains: Original identity possibilities from the source fixture.
        valid: Original occupied-slot flags.
        leading_capacity: Copy counts before trailing unused identities.
        known_masks: Independently worked ordinary support of the original cards.
        feasible: Whether a complete physical assignment exists.
    """
    # Original cards keep their slots. Extra invalid slots let these examples
    # share the full two-hand geometry and a single compiled operation.
    padding = 10 - len(domains)
    padded_domains = domains + (0,) * padding
    padded_valid = valid + (False,) * padding
    capacity = leading_capacity + (0,) * (25 - len(leading_capacity))
    expected = matching_oracle.support(padded_domains, padded_valid, capacity)
    result = EVALUATE_SUPPORT(
        jnp.asarray(padded_domains, jnp.uint32),
        jnp.asarray(padded_valid, jnp.bool_),
        jnp.asarray(capacity, jnp.int32),
    )

    # Copy impossibility clears every row, including padding. A valid exchange
    # preserves each supported edge rather than just one selected arrangement.
    assert expected.feasible is feasible
    assert expected.masks == known_masks + (0,) * padding
    assert bool(result.feasible) is feasible
    assert tuple(result.masks.tolist()) == expected.masks


@pytest.mark.jax
@pytest.mark.parametrize("domains,leading_capacity", [
    pytest.param((3, 1), (1, 1), id="small-oracle-0"),
    pytest.param((3, 6, 5), (1, 1, 1), id="small-oracle-1"),
    pytest.param((1, 3, 2, 6), (1, 2, 1), id="small-oracle-2"),
    pytest.param((17, 16, 3, 6, 20), (2, 1, 1, 0, 1), id="small-oracle-3"),
])
def test_curated_ordinary_frames_match_independent_assignments(
    domains, leading_capacity,
):
    """Keep all four original tiny oracle examples with exact physical support.

    Args:
        domains: Original overlapping identity words, without convention roles.
        leading_capacity: Original physical limits before unused identities.
    """
    # These fixtures share the production two-hand width. Extra absent slots
    # preserve the original examples while keeping the compiled shape identical.
    padding = 10 - len(domains)
    valid = (True,) * len(domains) + (False,) * padding
    padded_domains = domains + (0,) * padding
    capacity = leading_capacity + (0,) * (25 - len(leading_capacity))
    expected = matching_oracle.support(padded_domains, valid, capacity)
    result = EVALUATE_SUPPORT(
        jnp.asarray(padded_domains, jnp.uint32),
        jnp.asarray(valid, jnp.bool_),
        jnp.asarray(capacity, jnp.int32),
    )

    # The reference counts complete assignments directly; no assignment chosen
    # internally by matching can hide another physically possible identity.
    assert bool(result.feasible) is expected.feasible
    assert tuple(result.masks.tolist()) == expected.masks


@pytest.mark.jax
def test_all_three_card_unit_capacity_inputs_match_independent_assignments():
    """Preserve every original three-card domain and unit-copy combination."""
    # The source has 7^3 domain combinations and 2^3 capacity combinations.
    # Enumeration inside any one oracle fixture visits at most 27 assignments.
    cases = [
        (domains, capacity + (0,) * 22)
        for domains in itertools.product(range(1, 8), repeat=3)
        for capacity in itertools.product(range(2), repeat=3)
    ]
    expected = [
        matching_oracle.support(domains, (True,) * 3, capacity)
        for domains, capacity in cases
    ]

    # Fixed 128-frame calls reuse one compiled shape. Final padding cannot
    # contribute to the independently checked original fixture coordinates.
    for beginning in range(0, len(cases), 128):
        selected = cases[beginning:beginning + 128]
        count = len(selected)
        frames = selected + [((0,) * 3, (0,) * 25)] * (128 - count)
        valid = [(True,) * 3] * count + [(False,) * 3] * (128 - count)
        result = EVALUATE_BATCH(
            jnp.asarray([frame[0] for frame in frames], jnp.uint32),
            jnp.asarray(valid, jnp.bool_),
            jnp.asarray([frame[1] for frame in frames], jnp.int32),
        )

        # Compare every supported edge, including cases with no valid complete
        # assignment; merely finding one feasible hand would not satisfy this.
        reference = expected[beginning:beginning + count]
        context = f"Original three-card controls beginning at {beginning}"
        assert result.feasible.tolist()[:count] == [
            item.feasible for item in reference
        ], context
        assert result.masks.tolist()[:count] == [
            list(item.masks) for item in reference
        ], context


@pytest.mark.jax
def test_original_random_physical_frames_match_independent_assignments():
    """Keep all 128 original four-card fixtures from the seed-zero generator."""
    # Preserve the source's exact draw order: four nonempty words, four occupied
    # flags, then four copy counts. Each oracle visits at most 256 assignments.
    generator = random.Random(0)
    cases = [
        (
            tuple(generator.randrange(1, 16) for _ in range(4)),
            tuple(generator.choice((False, True)) for _ in range(4)),
            tuple(generator.randrange(4) for _ in range(4)) + (0,) * 21,
        )
        for _ in range(128)
    ]
    expected = [matching_oracle.support(*case) for case in cases]
    result = EVALUATE_BATCH(
        jnp.asarray([case[0] for case in cases], jnp.uint32),
        jnp.asarray([case[1] for case in cases], jnp.bool_),
        jnp.asarray([case[2] for case in cases], jnp.int32),
    )

    # Mixed feasible and impossible rows remain independent. Every original
    # coordinate is checked, so one plausible assignment is never sufficient.
    assert result.feasible.tolist() == [item.feasible for item in expected]
    assert result.masks.tolist() == [list(item.masks) for item in expected]


@pytest.mark.jax
@pytest.mark.parametrize(
    "pair,source_valid,physical_valid,copies,expected_required", [
        pytest.param(66, (True, True, False), (True,) * 3, 2, 66,
                     id="R2-Y2-original-two-sources"),
        pytest.param(33, (True, True, False), (True, True, False), 1, 33,
                     id="R1-Y1-both-gotten"),
        pytest.param(33, (True, False, False), (True, True, False), 1, 0,
                     id="R1-Y1-one-gotten"),
    ],
)
def test_qualified_original_cohorts_guarantee_identities_without_singletons(
    pair, source_valid, physical_valid, copies, expected_required,
):
    """Certify changing original suppliers only when both independently qualify.

    Args:
        pair: Original two-identity possibility word.
        source_valid: Independently qualified mandatory-live source flags.
        physical_valid: All physically present cards, including weak outsiders.
        copies: Available physical copies of either original identity.
        expected_required: Identity word guaranteed by the qualified cohort.
    """
    # Qualification is a declared premise at this component seam. A physically
    # present, unqualified card cannot be recruited to complete a source cohort.
    domains = jnp.asarray((pair,) * 3, jnp.uint32)
    capacity = tuple(copies if pair & (1 << identity) else 0
                     for identity in range(25))
    physical = EVALUATE_SUPPORT(
        domains, jnp.asarray(physical_valid, jnp.bool_),
        jnp.asarray(capacity, jnp.int32),
    )
    result = EVALUATE_REQUIRED(
        domains, jnp.asarray(source_valid, jnp.bool_), jnp.arange(3, dtype=jnp.int32),
        jnp.asarray(((1 << 20, 0), (0, 1 << 10), (1 << 21, 1 << 11)), jnp.uint32),
    )
    # Independently enumerate this tiny qualified cohort. The certificate says
    # which identities must occur, while both original donors stay ambiguous.
    oracle = matching_oracle.required((pair,) * 3, source_valid)
    assert oracle.feasible and oracle.mask == expected_required

    # Both identities can move between original cards 0 and 1. Their certificate
    # keeps both IDs and independent evidence; unused card 2 contributes neither.
    members = [[3, 0] if expected_required & (1 << identity) else [0, 0]
               for identity in range(25)]
    evidence = [[3 | (1 << 20), 1 << 10]
                if expected_required & (1 << identity) else [0, 0]
                for identity in range(25)]
    assert bool(physical.feasible) is True
    assert physical.masks.tolist() == [pair if present else 0
                                      for present in physical_valid]
    assert bool(result.feasible) is True
    assert int(result.mask) == oracle.mask
    assert result.members.tolist() == members
    assert result.dependencies.tolist() == evidence


@pytest.mark.jax
def test_five_card_copy_bottleneck_rejects_without_changing_input():
    """Expose the original collective impossibility while preserving its inputs."""
    # Three occupied cards share only two copies. Two unrelated fixed cards
    # cannot provide either missing copy, even though every local mask is nonempty.
    raw_domains = (3, 3, 3, 8, 16)
    raw_valid = (True,) * 5
    raw_capacity = (1,) * 5 + (0,) * 20
    domains = jnp.asarray(raw_domains, jnp.uint32)
    valid = jnp.asarray(raw_valid, jnp.bool_)
    capacity = jnp.asarray(raw_capacity, jnp.int32)
    expected = matching_oracle.support(raw_domains, raw_valid, raw_capacity)
    result = EVALUATE_SUPPORT(domains, valid, capacity)

    # Shared support reports failure and publishes no identity. Cleanup decides
    # what to retire later; it receives the original records without mutation.
    assert expected.feasible is False
    assert bool(result.feasible) is False
    assert result.masks.tolist() == [0] * 5
    assert tuple(domains.tolist()) == raw_domains
    assert tuple(valid.tolist()) == raw_valid
    assert tuple(capacity.tolist()) == raw_capacity


@pytest.mark.jax
def test_original_512_physical_controls_preserve_the_source_draw_order():
    """Keep every original Random23 physical fixture without useful-floor inputs."""
    # Share the same original input generator with the qualified-source test.
    # This consumer requests physical support, not arbitrary useful bounds.
    cases = _original_copy_control_rows()
    expected = [matching_oracle.support(*case[:3]) for case in cases]

    # The original 8-by-64 fixture order is preserved in four 128-frame calls.
    # A source-control index still identifies its original row and column.
    for beginning in range(0, 512, 128):
        selected = cases[beginning:beginning + 128]
        result = EVALUATE_BATCH(
            jnp.asarray([case[0] for case in selected], jnp.uint32),
            jnp.asarray([case[1] for case in selected], jnp.bool_),
            jnp.asarray([case[2] for case in selected], jnp.int32),
        )

        # Only ordinary counts are compared. General promise bounds are retired
        # inputs, and mandatory-live cohort certificates have their own checks.
        reference = expected[beginning:beginning + 128]
        context = f"Original Random23 controls beginning at {beginning}"
        assert result.feasible.tolist() == [
            item.feasible for item in reference
        ], context
        assert result.masks.tolist() == [
            list(item.masks) for item in reference
        ], context


@pytest.mark.jax
@pytest.mark.parametrize("positions", [
    pytest.param((0, 1, 2, 3), id="original-prefix"),
    pytest.param((0, 2, 5, 7), id="original-interleaved"),
    pytest.param((4, 5, 6, 7), id="original-suffix"),
])
def test_original_sparse_placements_preserve_all_physical_support(positions):
    """Keep all 66 original physical fixtures at each original sparse placement.

    Args:
        positions: Original destination slots for the four source cards.
    """
    # The source has 64 curated/random frames plus two distinct empty controls.
    # Retired useful floors cannot change their ordinary physical possibilities.
    cases = _original_grounding_support_physical_cases()
    cases += [((0,) * 4, (False,) * 4, (1, 1, 1) + (0,) * 22)] * 2
    frames = []
    for domains, valid, capacity in cases:
        masks, present = [0] * 8, [False] * 8
        for card, position in enumerate(positions):
            masks[position], present[position] = domains[card], valid[card]
        frames.append((tuple(masks), tuple(present), capacity))
    expected = [matching_oracle.support(*frame) for frame in frames]

    # All three placements reuse one batch of 128 eight-slot frames.
    # Extra worker rows are invalid and removed from the published comparison.
    count = len(frames)
    padded = frames + [((0,) * 8, (False,) * 8, (0,) * 25)] * (128 - count)
    result = EVALUATE_BATCH(
        jnp.asarray([frame[0] for frame in padded], jnp.uint32),
        jnp.asarray([frame[1] for frame in padded], jnp.bool_),
        jnp.asarray([frame[2] for frame in padded], jnp.int32),
    )

    # Every original edge remains at its original destination. A gap never
    # consumes a physical copy or borrows support from the neighboring frame.
    assert count == 66
    assert result.feasible.tolist()[:count] == [item.feasible for item in expected]
    assert result.masks.tolist()[:count] == [list(item.masks) for item in expected]


@pytest.mark.jax
def test_original_leading_axes_preserve_every_independent_frame():
    """Keep the original two-by-two physical fixtures under parallel mapping."""
    # Each original frame has its own copy counts. Mapping both leading axes
    # must preserve their coordinates while applying the same ordinary operator.
    domains, valid, capacity = _original_leading_axis_frames()
    result = EVALUATE_GRID(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # Shape is part of this mapped boundary; no saved matching is published.
    assert result.masks.shape == domains.shape == (2, 2, 2)
    assert result.feasible.shape == (2, 2)
    assert result.feasible.tolist() == [[True, True], [True, True]]


@pytest.mark.jax
def test_original_eager_and_jit_frames_have_identical_exact_support():
    """Keep both original eager-versus-compiled ordinary physical examples."""
    # The first frame forces the flexible card away from a fixed neighbor.
    # The second permits a complete exchange cycle among all three cards.
    domains = jnp.asarray(((3, 1, 4), (3, 6, 5)), jnp.uint32)
    valid = jnp.ones(domains.shape, jnp.bool_)
    capacity = jnp.asarray(((1, 1, 1) + (0,) * 22,) * 2, jnp.int32)
    eager = jax.vmap(matching.support)(domains, valid, capacity)
    compiled = EVALUATE_BATCH(domains, valid, capacity)

    # Both execution modes answer the independently specified physical problem;
    # their agreement alone would not establish that either answer is correct.
    _assert_exact_support(eager, domains, valid, capacity)
    _assert_exact_support(compiled, domains, valid, capacity)
    assert eager.feasible.tolist() == compiled.feasible.tolist()
    assert eager.masks.tolist() == compiled.masks.tolist()


@pytest.mark.jax
@pytest.mark.parametrize("profile", [
    "copy-empty", "empty", "empty_minimums", "full_width", "mixed",
    "mixed_minimums",
])
def test_original_fresh_boundaries_keep_exact_ordinary_support(profile):
    """Keep empty, full-width and mixed physical controls from fresh grounding.

    Args:
        profile: Original physical fixture family, including former floor aliases.
    """
    # Old floor/output options do not enter ordinary matching. Empty card sets
    # use fixed invalid slots, while all twelve original mixed rows keep their axes.
    domains, valid, capacity = _original_fresh_physical_frames(profile)
    evaluate = EVALUATE_SUPPORT if domains.ndim == 1 else EVALUATE_GRID
    result = evaluate(domains, valid, capacity)
    repeated = evaluate(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # Reusing a compiled calculation with identical public inputs preserves all
    # consumed answers; there is no preferred witness or duplicate output mode.
    assert result.feasible.tolist() == repeated.feasible.tolist()
    assert result.masks.tolist() == repeated.masks.tolist()


@pytest.mark.jax
@pytest.mark.parametrize("scenario", [
    "direct", "chain", "saturated", "inactive", "minimum", "mixed",
])
def test_original_path_families_keep_complete_physical_support(scenario):
    """Keep all original path-fixture physical controls without repair inputs.

    Args:
        scenario: Original direct, chain, impossible, padded or mixed fixture label.
    """
    # Former inactive/minimum labels select only their original physical data.
    # Prior failure, useful floors and preferred assignments are retired inputs.
    domains, valid, capacity = _original_matching_path_frames(scenario)
    evaluate = EVALUATE_SUPPORT if domains.ndim == 1 else EVALUATE_BATCH
    result = evaluate(domains, valid, capacity)
    repeated = evaluate(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # The mixed family includes every original row, preserving independent
    # failure and complete alternative masks when the compiled call is reused.
    assert result.feasible.tolist() == repeated.feasible.tolist()
    assert result.masks.tolist() == repeated.masks.tolist()


@pytest.mark.jax
@pytest.mark.parametrize("hand_size", (4, 5))
def test_original_compact_plain_hands_keep_every_physical_alternative(hand_size):
    """Keep plain four- and five-card compact examples without witness choices.

    Args:
        hand_size: Original occupied SELF geometry, four or five cards.
    """
    # The first three original cards can permute three unit copies. Remaining
    # originals are fixed; every identity still has its original unit capacity.
    raw_domains = (7, 7, 7) + tuple(1 << slot for slot in range(3, hand_size))
    domains = jnp.asarray(raw_domains, jnp.uint32)
    valid = jnp.ones(hand_size, jnp.bool_)
    capacity = jnp.ones(25, jnp.int32)
    result = EVALUATE_SUPPORT(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # Knowing that the originals collectively fill these copies must not
    # select a particular permutation or invent a singleton identity note.
    assert bool(result.feasible) is True
    assert tuple(result.masks.tolist()) == raw_domains


@pytest.mark.jax
def test_original_foreign_and_compact_frames_keep_separate_copy_constraints():
    """Keep both original geometries without borrowing the other frame's cards."""
    # The additional foreign-hand original occupies the only identity 0 copy.
    # Both ambiguous cards then need identity 1, which has two physical copies.
    capacity = jnp.ones(25, jnp.int32).at[1].set(2)
    foreign_domains = jnp.asarray((3, 3, 4, 8, 1, 16, 32, 64), jnp.uint32)
    foreign_valid = jnp.ones(8, jnp.bool_)
    foreign = EVALUATE_SUPPORT(foreign_domains, foreign_valid, capacity)
    _assert_exact_support(foreign, foreign_domains, foreign_valid, capacity)

    # The compact frame has only its four original cards. Its first two
    # possibilities stay ambiguous because no extra identity 0 card is present.
    own_domains = jnp.asarray((3, 3, 4, 8), jnp.uint32)
    own_valid = jnp.ones(4, jnp.bool_)
    own = EVALUATE_SUPPORT(own_domains, own_valid, capacity)
    _assert_exact_support(own, own_domains, own_valid, capacity)
    combined = jnp.stack((foreign.masks, jnp.pad(own.masks, (0, 4))))

    # Restore the original shared comparison layout with padding only after the
    # independently constrained calculations have finished.
    assert bool(foreign.feasible) is bool(own.feasible) is True
    assert combined.tolist() == [
        [2, 2, 4, 8, 1, 16, 32, 64],
        [3, 3, 4, 8, 0, 0, 0, 0],
    ]


@pytest.mark.jax
def test_original_changed_recipient_keeps_both_physical_supplier_arrangements():
    """Keep the original ten-slot support after all recipient domains change."""
    # The five recipient originals now have fixed identities. The two supplier
    # originals can still exchange identities 0 and 1 in a complete assignment.
    raw_domains = (3, 3, 0, 0, 0, 4, 8, 16, 32, 64)
    domains = jnp.asarray(raw_domains, jnp.uint32)
    valid = jnp.asarray((True, True, False, False, False) + (True,) * 5)
    capacity = jnp.asarray((1,) * 12 + (0,) * 13, jnp.int32)
    result = EVALUATE_SUPPORT(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # Recompute the current physical problem without an old chosen assignment,
    # useful minimum or allowance that could hide the alternative supplier.
    assert bool(result.feasible) is True
    assert tuple(result.masks.tolist()) == raw_domains


@pytest.mark.jax
@pytest.mark.parametrize("words, qualified, counts, required_word, certificates", [
    ((1, 3), (True, True), (2, 2) + (0,) * 23, 3,
     {0: ((1, 0), (1 | (1 << 20), 0)),
      1: ((3, 0), (3 | (1 << 20), 1 << 10))}),
    (((1 << 23) | (1 << 24),) * 2, (True, True),
     (0,) * 23 + (1, 1), (1 << 23) | (1 << 24),
     {23: ((3, 0), (3 | (1 << 20), 1 << 10)),
      24: ((3, 0), (3 | (1 << 20), 1 << 10))}),
    ((1, 1), (True, False), (2,) + (0,) * 24, 1,
     {0: ((1, 0), (1 | (1 << 20), 0))}),
    ((1, 1), (True, True), (2,) + (0,) * 24, 0, {}),
], ids=("exact-qualified", "ambiguous-qualified", "weak-physical-copy",
        "impossible-qualified-pair"))
def test_original_qualified_copy_controls_keep_separate_physical_evidence(
    words, qualified, counts, required_word, certificates,
):
    """Keep original unit-useful controls without changing physical copy limits.

    Args:
        words: Original two-card identity words.
        qualified: Independently qualified mandatory-live source flags.
        counts: Original physical copy limits for all identities.
        required_word: Independently specified guaranteed identity word.
        certificates: Literal expected membership and evidence for each guarantee.
    """
    # Necessity is checked by a tiny independent assignment oracle. Physical
    # cards still fit their original counts even when their useful roles conflict.
    expected = matching_oracle.required(words, qualified)
    domains = jnp.asarray(words, jnp.uint32)
    physical = EVALUATE_SUPPORT(domains, jnp.ones(2, jnp.bool_),
                                jnp.asarray(counts, jnp.int32))
    _assert_exact_support(physical, domains, jnp.ones(2, jnp.bool_),
                          jnp.asarray(counts, jnp.int32))
    result = EVALUATE_REQUIRED(
        domains, jnp.asarray(qualified, jnp.bool_), jnp.asarray((0, 1), jnp.int32),
        jnp.asarray(((1 << 20, 0), (0, 1 << 10)), jnp.uint32))

    # Certificates name the original supplier cards and every premise needed
    # for that identity. An impossible cohort publishes no trusted certificate.
    assert bool(physical.feasible) is True
    assert int(result.mask) == expected.mask == required_word
    assert bool(result.feasible) is expected.feasible
    members, dependencies = [[0, 0] for _ in range(25)], [[0, 0] for _ in range(25)]
    for identity, (membership, evidence) in certificates.items():
        members[identity], dependencies[identity] = list(membership), list(evidence)
    assert result.members.tolist() == members
    assert result.dependencies.tolist() == dependencies


@pytest.mark.jax
def test_original_72_live_dead_controls_keep_physical_and_qualified_channels():
    """Keep every original mixed-live/dead ordinary and qualified-source control."""
    # Every source ordinal retains its original domains, roles, public live word
    # and physical count palette. Arbitrary old useful bounds are not inputs.
    cases = _original_mixed_live_dead_control_rows()
    words, strong, live, counts = zip(*cases)
    domains = jnp.asarray(words, jnp.uint32)
    valid = jnp.ones(domains.shape, jnp.bool_)
    capacity = jnp.asarray(counts, jnp.int32)
    physical = EVALUATE_BATCH(domains, valid, capacity)
    _assert_exact_support(physical, domains, valid, capacity)

    # A strong source qualifies only when every retained identity is live.
    # A mixed dead/live source cannot silently become a useful-card requirement.
    qualified = [tuple(flag and word != 0 and word & public_live == word
                       for word, flag in zip(cards, roles))
                 for cards, roles, public_live, _ in cases]
    expected = [matching_oracle.required(cards, roles)
                for (cards, _, _, _), roles in zip(cases, qualified)]
    sources = EVALUATE_REQUIRED_BATCH(
        domains, jnp.asarray(qualified, jnp.bool_),
        jnp.broadcast_to(jnp.arange(3, dtype=jnp.int32), domains.shape),
        jnp.zeros(domains.shape + (2,), jnp.uint32))

    # These are separate component answers. The public caller still needs a
    # feasible ordinary context before publishing any useful consequence.
    assert len(cases) == 72
    assert sources.mask.tolist() == [item.mask for item in expected]
    assert sources.feasible.tolist() == [item.feasible for item in expected]
    assert sources.dependencies.tolist() == sources.members.tolist()
    for index, item in enumerate(expected):
        if item.mask == 0:
            assert sources.members[index].tolist() == [[0, 0]] * 25


@pytest.mark.jax
@pytest.mark.parametrize("identity, physical_copies, expected", [
    (1, 2, True), (1, 1, False), (11, 2, False),
], ids=("two-dead-physical-copies", "one-dead-physical-copy",
        "two-live-useful-sources"))
def test_original_dead_and_live_copy_controls_keep_both_capacity_channels(
    identity, physical_copies, expected,
):
    """Charge dead cards physically and live useful sources to both limits.

    Args:
        identity: Original R2 or G2 identity held by both source cards.
        physical_copies: Original remaining physical count, one or two.
        expected: Original independently specified combined feasibility.
    """
    # Both originals have the same literal identity. Publicly dead R2 does not
    # acquire a useful reservation, while a mandatory-live G2 source does.
    words = (1 << identity,) * 2
    domains = jnp.asarray(words, jnp.uint32)
    valid = jnp.ones(2, jnp.bool_)
    capacity = jnp.zeros(25, jnp.int32).at[identity].set(physical_copies)
    physical = EVALUATE_SUPPORT(domains, valid, capacity)
    _assert_exact_support(physical, domains, valid, capacity)
    qualified = (identity == 11,) * 2
    expected_sources = matching_oracle.required(words, qualified)
    sources = EVALUATE_REQUIRED(
        domains, jnp.asarray(qualified, jnp.bool_), jnp.arange(2, dtype=jnp.int32),
        jnp.zeros((2, 2), jnp.uint32))

    # Two live G2 reservations conflict even when both physical cards fit.
    # A failed physical or useful channel cannot publish a trusted guarantee.
    assert bool(sources.feasible) is expected_sources.feasible
    assert int(sources.mask) == expected_sources.mask == 0
    assert sources.members.tolist() == [[0, 0]] * 25
    assert sources.dependencies.tolist() == [[0, 0]] * 25
    assert (bool(physical.feasible) and bool(sources.feasible)) is expected


@pytest.mark.jax
def test_original_redundancy_frames_keep_all_128_physical_controls():
    """Preserve ten controlled and 118 Random83 original physical examples."""

    # A shared ordinary answer contains every original card's possibilities.
    # Former target, role and useful-bound draws cannot change the source RNG.
    domains, valid, capacity = _original_redundancy_physical_frames()
    result = EVALUATE_GRID(domains, valid, capacity)
    _assert_exact_support(result, domains, valid, capacity)

    # Leading coordinates keep source ordinals traceable; they do not create
    # requested-target solves or combine any unrelated interpretation records.
    assert result.masks.shape == domains.shape == (2, 64, 4)
    assert result.feasible.shape == (2, 64)


@pytest.mark.jax
def test_original_redundancy_frames_keep_all_128_qualified_source_controls():
    """Keep the original Random83 strong-source flags under useful unit limits."""

    # These source cards keep their original roles and occupancies. The old
    # arbitrary useful ceilings, minima and requested target are retired inputs.
    cases = _original_redundancy_control_rows()
    words, valid, _, strong, targets = zip(*cases)
    qualified = [tuple(present and promised
                       for present, promised in zip(occupied, roles))
                 for occupied, roles in zip(valid, strong)]
    expected = [matching_oracle.required(cards, roles)
                for cards, roles in zip(words, qualified)]
    domains = jnp.asarray(words, jnp.uint32)
    result = EVALUATE_REQUIRED_BATCH(
        domains, jnp.asarray(qualified, jnp.bool_),
        jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), domains.shape),
        jnp.zeros(domains.shape + (2,), jnp.uint32))

    # Every ordinary fixture has its own useful-copy answer. Failed useful
    # cohorts cannot publish membership, and all certificates name originals.
    assert len(cases) == 128
    assert targets[:10] == (2, 2, 0, 0, 2, 2, 2, 2, 2, 2)
    assert targets[10] == 3
    assert all(occupied[target] for occupied, target in zip(valid, targets))
    assert [item.mask for item in expected[:10]] == [3, 0, 3, 3, 3, 3, 3, 0, 2, 3]
    assert [item.feasible for item in expected[:10]] == [True] * 7 + [False, True, True]
    assert result.mask.tolist() == [item.mask for item in expected]
    assert result.feasible.tolist() == [item.feasible for item in expected]
    assert result.dependencies.tolist() == result.members.tolist()
    for row, certificates in enumerate(result.members.tolist()):
        for identity, (low, high) in enumerate(certificates):
            assert high == 0 and low & ~15 == 0, (row, identity)
            if not expected[row].mask & (1 << identity):
                assert low == 0, (row, identity)
                continue

            # Any sufficient original cohort is acceptable. Prove its returned
            # identity with independent counting rather than a chosen matching.
            membership = tuple(bool(low & (1 << card)) for card in range(4))
            assert low != 0
            assert all(not named or allowed
                       for named, allowed in zip(membership, qualified[row]))
            proved = matching_oracle.required(words[row], membership)
            assert proved.feasible and proved.mask & (1 << identity)


@pytest.mark.jax
def test_original_512_qualified_cohorts_keep_independent_unit_copy_guarantees():
    """Retain the original Random23 occupied strong sources in shared cohorts."""

    # Keep every original role/occupancy control, while arbitrary injected
    # useful ceilings and minima remain retired from the current contract.
    cases = _original_copy_control_rows()
    expected = [matching_oracle.required(
        cards, tuple(present and promised for present, promised in zip(valid, strong)))
                for cards, valid, _, strong in cases]
    assert len(cases) == 512
    for beginning in range(0, 512, 128):
        selected = cases[beginning:beginning + 128]
        domains = jnp.asarray([case[0] for case in selected], jnp.uint32)
        qualified = [tuple(present and promised
                           for present, promised in zip(case[1], case[3]))
                     for case in selected]
        result = EVALUATE_REQUIRED_BATCH(
            domains, jnp.asarray(qualified, jnp.bool_),
            jnp.broadcast_to(jnp.arange(4, dtype=jnp.int32), domains.shape),
            jnp.zeros(domains.shape + (2,), jnp.uint32))
        reference = expected[beginning:beginning + 128]
        assert result.mask.tolist() == [item.mask for item in reference], beginning
        assert result.feasible.tolist() == [item.feasible for item in reference], beginning
        assert result.dependencies.tolist() == result.members.tolist(), beginning

        # A returned certificate can choose any sufficient original cohort.
        # Check its necessity independently instead of requiring one matching.
        members = result.members.tolist()
        for row, item in enumerate(reference):
            for identity, (low, high) in enumerate(members[row]):
                assert high == 0 and low & ~15 == 0, (beginning, row, identity)
                if not item.mask & (1 << identity):
                    assert low == 0, (beginning, row, identity)
                    continue
                certificate = tuple(bool(low & (1 << card)) for card in range(4))
                assert low != 0
                assert all(not named or allowed
                           for named, allowed in zip(certificate, qualified[row]))
                proved = matching_oracle.required(selected[row][0], certificate)
                assert proved.feasible and proved.mask & (1 << identity)


@pytest.mark.jax
def test_original_literal_projection_reuse_keeps_all_eight_controls():
    """Reuse broad ordinary masks without losing narrowed or impossible inputs."""

    # Repeated controls differ only in retired useful metadata, including an
    # invalid useful flag. Source row five narrows the target; row seven lacks
    # physical copies. Preserve each original ordinary input and source ordinal.
    words = [(3, 3, 3, 0)] * 8
    words[5] = (3, 3, 1, 0)
    domains = jnp.asarray(words, jnp.uint32)
    valid = jnp.asarray([(True, True, True, False)] * 8, jnp.bool_)
    counts = [(2, 2) + (0,) * 23] * 7 + [(1, 1) + (0,) * 23]
    capacity = jnp.asarray(counts, jnp.int32)
    broad = jnp.where(valid, jnp.uint32(3), jnp.uint32(0))
    literal = EVALUATE_BATCH(broad, valid, capacity)
    original = EVALUATE_BATCH(domains, valid, capacity)
    reused = EVALUATE_BATCH(domains & literal.masks, valid, capacity)

    # Compare both routes with original tiny inputs, not with the reused masks.
    # A failed broad context cannot turn its empty projection into trusted data.
    _assert_exact_support(original, domains, valid, capacity)
    _assert_exact_support(reused, domains, valid, capacity)
    assert original.masks.tolist() == reused.masks.tolist()
    assert original.feasible.tolist() == reused.feasible.tolist() == [True] * 7 + [False]
    assert reused.masks[5].tolist() == [3, 3, 1, 0]
    assert reused.masks[7].tolist() == [0, 0, 0, 0]


@pytest.mark.jax
@pytest.mark.parametrize("former_minimum", (0, 1))
@pytest.mark.parametrize("obligation", ("none", "focus", "retained-touch"))
def test_original_direct_meaning_controls_keep_independent_useful_obligations(
    former_minimum, obligation,
):
    """Retain direct focus/touch checks with separate physical and useful limits.

    Args:
        former_minimum: Original zero/one floor profile, now implied by strong R1.
        obligation: Original none, direct-focus or retained-touch source control.
    """

    # The original strong R1 independently supplies the useful requirement.
    # Its former floor aliases do not become a restored solver input.
    assert former_minimum in (0, 1)
    words, strong = [1, 2, 3, 3], [True, False, False, False]
    if obligation != "none":
        words[2] = 2 if obligation == "focus" else 1
        strong[2] = True
    domains = jnp.asarray(words, jnp.uint32)
    valid = jnp.ones(4, jnp.bool_)
    capacity = jnp.asarray((2, 2) + (0,) * 23, jnp.int32)
    physical = EVALUATE_SUPPORT(domains, valid, capacity)
    _assert_exact_support(physical, domains, valid, capacity)
    expected = matching_oracle.required(tuple(words), tuple(strong))
    sources = EVALUATE_REQUIRED(
        domains, jnp.asarray(strong, jnp.bool_), jnp.arange(4, dtype=jnp.int32),
        jnp.zeros((4, 2), jnp.uint32))

    # Both physical copies fit even when two retained useful R1s conflict.
    # A focus R2 instead produces its own independent R2 necessity certificate.
    known = {"none": ([1, 2, 3, 3], 1), "focus": ([1, 2, 2, 1], 3),
             "retained-touch": ([1, 2, 1, 2], 0)}
    masks, required_word = known[obligation]
    assert bool(physical.feasible) is True
    assert physical.masks.tolist() == masks
    assert int(sources.mask) == expected.mask == required_word
    assert bool(sources.feasible) is expected.feasible is (obligation != "retained-touch")
    assert sources.dependencies.tolist() == sources.members.tolist()
    if not expected.feasible:
        assert sources.members.tolist() == [[0, 0]] * 25
