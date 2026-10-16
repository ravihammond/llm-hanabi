"""Enumerate tiny ordinary card fixtures independently of runtime matching."""

from collections import Counter
import itertools
import math
from typing import NamedTuple


MAX_CARDS = 10
MAX_ASSIGNMENTS = 4096
IDENTITIES = 25


class SupportResult(NamedTuple):
    """Describe identities seen in complete physically possible assignments."""

    masks: tuple[int, ...]
    feasible: bool


class RequiredResult(NamedTuple):
    """Describe identities needed by every complete qualified-source assignment."""

    mask: int
    feasible: bool


def support(domains, valid, capacity):
    """Count complete assignments in one explicitly tiny ordinary fixture.

    Args:
        domains: Identity words for at most ten fixed card slots.
        valid: Occupied-slot flags, with one flag per domain.
        capacity: Available physical copy counts for all 25 identities.

    Returns:
        Feasibility and the union of witnessed identities for every card slot.

    Raises:
        ValueError: The input shape or mask is invalid, or more than 4,096
            concrete assignments would be examined.
    """
    # Padding has one harmless choice. Present cards use their declared domains;
    # there are no convention relationships or useful-copy promises to resolve.
    if len(domains) != len(valid) or len(domains) > MAX_CARDS:
        raise ValueError("Use at most ten card slots with matching validity flags.")
    if len(capacity) != IDENTITIES:
        raise ValueError("Declare all 25 physical copy counts.")
    if any(mask < 0 or mask >= 1 << IDENTITIES for mask in domains):
        raise ValueError("Identity words must contain only the 25 identities.")
    choices = [
        tuple(identity for identity in range(IDENTITIES) if mask & (1 << identity))
        if present else (-1,)
        for mask, present in zip(domains, valid)
    ]
    if math.prod(map(len, choices)) > MAX_ASSIGNMENTS:
        raise ValueError("This oracle examines at most 4,096 assignments.")

    # Count copies directly rather than sharing the production graph algorithm.
    masks, feasible = [0] * len(domains), False
    for assignment in itertools.product(*choices):
        counts = Counter(identity for identity in assignment if identity >= 0)
        if any(counts[identity] > available
               for identity, available in enumerate(capacity)):
            continue
        feasible = True
        for slot, identity in enumerate(assignment):
            if identity >= 0:
                masks[slot] |= 1 << identity
    return SupportResult(tuple(masks), feasible)


def required(domains, valid):
    """Prove tiny unit-copy necessities by independently forbidding each identity.

    Args:
        domains: Identity words for the explicitly tiny original card fixture.
        valid: Flags selecting independently qualified mandatory-live sources.

    Returns:
        Necessary identity word and whether a unit-copy assignment exists.

    Raises:
        ValueError: The existing tiny assignment bound or input contract is exceeded.
    """
    # This test-only oracle counts literal complete assignments with one copy of
    # each useful identity. A failed context cannot provide a trusted guarantee.
    capacity = (1,) * IDENTITIES
    feasible = support(domains, valid, capacity).feasible
    if not feasible:
        return RequiredResult(0, False)

    # An identity is necessary precisely when forbidding it eliminates every
    # tiny assignment. This shares no graph, witness or residual reachability.
    mask = 0
    for identity in range(IDENTITIES):
        without_identity = capacity[:identity] + (0,) + capacity[identity + 1:]
        if not support(domains, valid, without_identity).feasible:
            mask |= 1 << identity
    return RequiredResult(mask, True)


def _validate_source_certificates(plain, mask, members, dependencies):
    """Validate a shared certificate independently without choosing its members.

    Args:
        plain: Declared fully concealed current input fields.
        mask: Identities certified by the shared mandatory-source calculation.
        members: Original member words for each identity.
        dependencies: Original member and contextual evidence for each identity.

    Returns:
        Validated low-word evidence for each identity in this four-card family.
    """
    # Any sufficient original cohort is permitted. Unit-copy counting proves
    # each returned cohort rather than assuming the producer selected correctly.
    words = tuple(plain["support"])
    qualified = tuple(present and strong and word != 0 for present, strong, word
                      in zip(plain["hidden"], plain["strong"], words))
    assert len(members) == len(dependencies) == IDENTITIES
    for identity, (membership, proof) in enumerate(zip(members, dependencies)):
        low, high = membership
        assert high == proof[1] == 0 and low & ~15 == 0
        if not mask & (1 << identity):
            assert low == proof[0] == 0
            continue
        selected = tuple(bool(low & (1 << slot)) for slot in range(len(words)))
        assert low and all(not named or valid for named, valid in zip(selected, qualified))
        proved = required(words, selected)
        assert proved.feasible and proved.mask & (1 << identity)
        expected = low
        for slot, named in enumerate(selected):
            if named:
                assert plain["dependencies"][slot][1] == 0
                expected |= plain["dependencies"][slot][0]
        assert proof[0] == expected
    return tuple(proof[0] for proof in dependencies)


def _minimum_identity_charge(word, count, identity, capacity):
    """Count a tiny equal-domain group's minimum demand for one identity.

    Args:
        word: One original ambiguous identity domain shared by the group.
        count: Number of independent nonsupplier members, at most four.
        identity: Identity whose additional physical demand is checked.
        capacity: Original independent physical copy counts.

    Returns:
        Least demand across this one group's tiny assignments.
    """
    # Other identities keep their full original copies. Giving the queried
    # identity enough temporary copies isolates this group's necessary demand.
    assert 0 <= count <= 4 and 0 < word < 16
    options = tuple(current for current in range(IDENTITIES) if word & (1 << current))
    smallest = count
    for assignment in itertools.product(options, repeat=count):
        copies = Counter(assignment)
        if all(current == identity or copies[current] <= available
               for current, available in enumerate(capacity)):
            smallest = min(smallest, copies[identity])
    return smallest


def _additional_identity_charge(words, eligible, identity, capacity):
    """Keep fixed occupants and the largest single ambiguous-group demand.

    Args:
        words: Current independently supported card domains.
        eligible: Independent nonsupplier flags for this target and identity.
        identity: Identity whose physical copies are compared.
        capacity: Original independent copy counts.

    Returns:
        The current local physical lower bound, without combining groups.
    """
    # Fixed cards cannot move. Distinct ambiguous groups remain separate; this
    # contract takes their greatest demand instead of inventing a joint proof.
    bit = 1 << identity
    fixed = sum(present and word == bit for word, present in zip(words, eligible))
    groups = {word for word, present in zip(words, eligible)
              if present and word & bit and word & (word - 1)}
    charges = [_minimum_identity_charge(
        word, sum(present and current == word for current, present in zip(words, eligible)),
        identity, capacity) for word in groups]
    return fixed + max(charges, default=0)


def _independent_copy_fits(plain, mask, evidence, target, identity):
    """Check one target against independent suppliers and local copy needs.

    Args:
        plain: Declared fully concealed four-card fields.
        mask: Mandatory useful identities from one validated shared cohort.
        evidence: That cohort's original contextual dependencies per identity.
        target: Original queried card position.
        identity: Target identity whose duplication is checked.

    Returns:
        Whether the current independent-copy contract supplies that identity.
    """
    # Exact ordinary cards supply their known identities without strong roles.
    # The shared cohort contributes at most one copy and cannot contain target.
    words, occupied = plain["support"], plain["hidden"]
    proof = [value[0] for value in plain["dependencies"]]
    bits = [value[0] for value in plain["card_bits"]]
    bit, queried = 1 << identity, bits[target]
    independent = [present and not queried & (reason | member)
                   for present, reason, member in zip(occupied, proof, bits)]
    donors = [eligible and word == bit for eligible, word in zip(independent, words)]
    collective = bool(mask & bit and not queried & evidence[identity])
    suppliers = max(sum(donors), int(collective))
    if not suppliers:
        return False

    # Never charge an original supplier or certificate participant twice.
    held = [donor or bool(collective and member & evidence[identity])
            for donor, member in zip(donors, bits)]
    eligible = [allowed and not reserved for allowed, reserved in zip(independent, held)]
    occupied_copies = sum(allowed and word == bit
                          for allowed, word in zip(independent, words))
    extra = _additional_identity_charge(words, eligible, identity, plain["capacity"])
    needed = max(suppliers, occupied_copies, suppliers + extra)
    return needed < plain["capacity"][identity]


def current_duplicates(plain, mask, members, dependencies):
    """Specify current duplicate words for one tiny fully concealed live frame.

    Args:
        plain: Current fields with independent counts and explicit card evidence.
        mask: Shared mandatory useful identity certificate.
        members: Original qualified source membership for each identity.
        dependencies: Shared original/contextual certificate evidence.

    Returns:
        Expected duplicate words under the current local source/copy contract.
    """
    # This oracle deliberately covers the original four-card random families.
    # Visibility, mixed dead roles and protected SELF imports are other contracts.
    assert len(plain["support"]) == 4 and plain["dead"] == 0
    assert plain["hidden"] == plain["owned"]
    assert plain["ground"] == plain["support"]
    assert plain["source_masks"] == [0] * 4 and plain["reserved_mask"] == 0
    evidence = _validate_source_certificates(plain, mask, members, dependencies)
    expected = []
    for target, word in enumerate(plain["support"]):
        duplicate = 0
        if plain["hidden"][target]:
            for identity in range(IDENTITIES):
                if word & (1 << identity) and _independent_copy_fits(
                        plain, mask, evidence, target, identity):
                    duplicate |= 1 << identity
        expected.append(duplicate)
    return tuple(expected)
