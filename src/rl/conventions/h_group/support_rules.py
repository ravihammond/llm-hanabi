"""Share bounded physical-count and useful-copy propagation rules."""

import jax.numpy as jnp

from . import duplicates, provenance


def proof_for_changes(changed, donor_masks, dependencies):
    """Join exactly the donor evidence used by each removed identity.

    Args:
        changed: Removed identity words for the current original cards.
        donor_masks: Original identity words that justified those removals.
        dependencies: Two-word evidence for each donor.

    Returns:
        Two-word evidence containing only donors of removed identities.
    """
    # Aggregate by identity once, then share those proofs across all targets.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    contributes = (donor_masks[:, None] & bits) != 0
    proofs = provenance.union(jnp.where(contributes[..., None], dependencies[:, None], 0), 0)
    removed = (changed[:, None] & bits) != 0
    return provenance.union(jnp.where(removed[..., None], proofs[None], 0), 1)


def count_sweep(support, dependencies, hidden, capacity):
    """Remove identities whose physical copies are already forced elsewhere.

    Args:
        support: Current identity words for the original card positions.
        dependencies: Existing two-word evidence for those positions.
        hidden: Positions concealed within the current numerical frame.
        capacity: Remaining physical copies of all 25 identities.

    Returns:
        Updated identity words and the evidence used by this count pass.
    """
    # All recipients read the same previous pass, so card order cannot matter.
    bits = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    donors = jnp.where(hidden & duplicates.singleton(support), support, 0)
    selected = (donors[:, None] & bits) != 0
    exhausted = selected.sum(0)[None, :] - selected >= capacity[None, :]
    remove = provenance.union(jnp.where(exhausted, bits, 0), -1)
    proposed = support & ~remove
    changed = jnp.where(hidden & (proposed != 0), support ^ proposed, 0)
    proof = proof_for_changes(changed, donors, dependencies)
    return support & ~changed, dependencies | proof


def strong_sweep(support, dependencies, strong, dead, bits):
    """Apply accepted useful-copy uniqueness without conflating dead copies.

    Args:
        support: Current identity words for the original card positions.
        dependencies: Existing two-word evidence for those positions.
        strong: Cards carrying mandatory useful-copy promises.
        dead: Publicly played or unreachable identity word.
        bits: Two-word original-card membership for each position.

    Returns:
        Updated words, including proved empty contradictions, and donor evidence.
    """
    # A dead alternative can still be the card's actual identity. Only an
    # independently certain live identity can spend another useful copy.
    live = support & ~dead
    donors = jnp.where(strong & duplicates.singleton(support), live, 0)
    identities = jnp.left_shift(jnp.uint32(1), jnp.arange(25, dtype=jnp.uint32))
    selected = (donors[:, None] & identities) != 0
    excludes = selected.sum(0)[None, :] - selected > 0
    remove = provenance.union(jnp.where(excludes, identities, 0), -1)
    proposed = support & ~remove
    # Two mandatory useful cards cannot both spend the same live copy. Keep
    # the empty result so the enclosing local scope reports that contradiction.
    changed = jnp.where(strong, support ^ proposed, 0)
    proof = proof_for_changes(changed, donors, dependencies | bits)
    return support & ~changed, dependencies | proof


def advance(support, dependencies, strong, hidden, capacity, dead, bits):
    """Apply one shared physical-count pass followed by useful-copy exclusion.

    Args:
        support: Current original-card identity words.
        dependencies: Existing two-word evidence for those cards.
        strong: Cards carrying mandatory useful-copy promises.
        hidden: Cards concealed within the current numerical frame.
        capacity: Remaining physical copies of all 25 identities.
        dead: Publicly played or unreachable identity word.
        bits: Two-word original-card membership for each position.

    Returns:
        Updated identity words and evidence after this fixed pair of passes.
    """
    # Local lane views and whole scopes use exactly the same propagation order.
    support, dependencies = count_sweep(support, dependencies, hidden, capacity)
    return strong_sweep(support, dependencies, strong, dead, bits)
