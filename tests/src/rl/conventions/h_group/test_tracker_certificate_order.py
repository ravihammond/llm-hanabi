"""Keep source-certificate priority separate for each reserved identity."""

import jax.numpy as jnp
import numpy as np
import pytest

from rl.conventions.h_group import duplicates, provenance, role_projection


def _identity_proofs(red, yellow, *, green=None):
    """Declare independent original-reader pairs for named identity packets.

    Args:
        red: Original Red1 reader pair, including any target dependence.
        yellow: Original Yellow1 reader pair, separate from Red1's readers.
        green: Optional disjoint Green1 reader pair in the group packet.

    Returns:
        Current per-identity dependency input, with unused identities empty.
    """
    # Original IDs0 and1 are the two probes. Higher-word readers32 through35
    # make a proof's cost depend on both uint32 words rather than just the first.
    proof = jnp.zeros((25, 2), jnp.uint32)
    proof = proof.at[0].set(jnp.asarray(red, jnp.uint32))
    proof = proof.at[5].set(jnp.asarray(yellow, jnp.uint32))
    if green is not None:
        proof = proof.at[10].set(jnp.asarray(green, jnp.uint32))
    return proof


def _duplicate_probe(packet, target_indices=None):
    """Ask the actual duplicate consumer about two independent original probes.

    Args:
        packet: Current reserved identity word and its original proof table.
        target_indices: Optional requested original positions in caller order.

    Returns:
        Duplicate words for all four originals or only the requested positions.
    """
    # All four cards remain R1/Y1; none is a separately known useful donor.
    # R1,Y1,R1,Y1 is a physical witness within the standard three-copy limits.
    words = jnp.full(4, 33, jnp.uint32)
    bits = provenance.card_bits(jnp.arange(4, dtype=jnp.int32))
    no_sources = jnp.zeros(4, jnp.uint32)
    no_proof = jnp.zeros((4, 2), jnp.uint32)
    capacity = jnp.zeros(25, jnp.int32).at[0].set(3).at[5].set(3)
    # The default still exercises the established full-card contract. Selected
    # requests retain the same four source cards behind their narrower output.
    requested = {} if target_indices is None else {
        "target_indices": jnp.asarray(target_indices, jnp.int32)}
    return duplicates.project(
        support=words, raw=words, ground=words, positive=no_sources,
        strong=jnp.zeros(4, jnp.bool_), dependencies=bits, card_bits=bits,
        hidden=jnp.ones(4, jnp.bool_), owned=jnp.ones(4, jnp.bool_),
        capacity=capacity, dead=jnp.uint32(0), source_masks=no_sources,
        source_dependencies=no_proof, required_mask=jnp.uint32(0),
        cohort_dependencies=jnp.zeros((25, 2), jnp.uint32),
        reserved_mask=packet[0], reserved_dependencies=packet[1], **requested)


@pytest.mark.jax
@pytest.mark.parametrize("target_indices", (None, (1, 0)),
                         ids=("all-targets", "requested-reversed"))
@pytest.mark.parametrize("side_first", (True, False), ids=("side-first", "group-first"))
@pytest.mark.parametrize(
    "side_red,group_red,side_yellow,group_yellow,side_expected,group_expected,side_dup,group_dup",
    (((5, 0), (12, 0), (10, 1), (8, 0), ((5, 0), (8, 0)),
      ((12, 0), (8, 0)), (32, 33), (33, 33)),
     ((5, 0), (12, 2), (10, 0), (12, 0), ((5, 0), (10, 0)),
      ((5, 0), (12, 0)), (32, 1), (32, 33)),
     ((5, 1), (12, 0), (10, 0), (12, 2), ((12, 0), (10, 0)),
      ((12, 0), (10, 0)), (33, 1), (33, 1))),
    ids=("red-tie-yellow-shorter-group", "red-shorter-side-yellow-tie",
         "red-shorter-group-yellow-shorter-side"))
def test_certificate_merge_keeps_first_ties_and_shortest_identity_readers(
        target_indices, side_first, side_red, group_red, side_yellow, group_yellow,
        side_expected, group_expected, side_dup, group_dup):
    """Retain ordered ties, strict improvements and each target's own exclusion.

    Args:
        target_indices: Optional original probe positions, preserving their order.
        side_first: Put the existing SIDE packet before or after the GROUP packet.
        side_red: SIDE's literal Red1 dependency pair.
        group_red: GROUP's separate Red1 dependency pair.
        side_yellow: SIDE's literal Yellow1 dependency pair.
        group_yellow: GROUP's separate Yellow1 dependency pair.
        side_expected: Hand-worked winning Red1/Yellow1 proofs when SIDE is first.
        group_expected: Hand-worked winning proofs when GROUP is first.
        side_dup: Expected probe duplicate words when SIDE is first.
        group_dup: Expected probe duplicate words when GROUP is first.
    """
    # This is the existing packet-reduction seam, not a new producer API. The
    # production policy places all SIDE proofs first: even a chronologically
    # earlier GROUP must not displace an equal-cost SIDE proof by interleaving.
    side = (jnp.uint32(33), _identity_proofs(side_red, side_yellow))
    group = (jnp.uint32(1057), _identity_proofs(
        group_red, group_yellow, green=(12, 12)))
    first, second = (side, group) if side_first else (group, side)
    actual = role_projection._merge_group_guarantee(first, *second)
    red, yellow = side_expected if side_first else group_expected
    expected = _identity_proofs(red, yellow, green=(12, 12))
    assert int(actual[0]) == 1057
    np.testing.assert_array_equal(actual[1], expected)

    # Equal-cost proofs intentionally retain their first reader set. A strictly
    # shorter proof wins in either order, separately for each identity. The
    # actual duplicate consumer must still exclude the target used by its proof.
    duplicate = _duplicate_probe(actual, target_indices)
    expected_words = list(side_dup if side_first else group_dup)
    if target_indices is None:
        assert duplicate.shape == (4,)
        assert duplicate[:2].tolist() == expected_words
    else:
        # Requesting originals1 then0 changes only output shape and order. The
        # other two physical originals remain available to the real consumer.
        assert duplicate.shape == (2,)
        assert duplicate.tolist() == expected_words[::-1]
