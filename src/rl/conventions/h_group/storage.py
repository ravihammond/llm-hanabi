"""Store every feasible five-player clue and every possible predecessor rank."""

from flax import struct
import jax
import jax.numpy as jnp

from . import hsm_types, workers

# Twenty cards are dealt. The remaining thirty draws and at most five final
# moves each replenish at most one token, including a successful rank five.
# Eight initial tokens give 43 as a conservative bound. Round up to a multiple of four.
GROUPS = 44


def packed(bank):
    """Identify the private five-player layout when tracing a training step."""
    # Public replays always have MAX_CLUES columns. No data-dependent branch
    # is needed to keep their representation separate from the GPU layout.
    return workers.parallel_tiles() and bank.accepted.shape[1:] == (5, GROUPS)


def below_suit(masks):
    """Locate the packed colours that precede each original required rank.

    Args:
        masks: A singleton original prerequisite per stage, or zero.

    Returns:
        A mask over four-bit colour fields before the named colour.
    """
    # A 25-bit identity also fits the signed leading-zero instruction shared
    # by ordinary JAX and Triton. Empty stages can use the first colour.
    identity = 31 - jax.lax.clz(jnp.maximum(masks.astype(jnp.int32), 1))
    shift = (4 * (identity // 5)).astype(jnp.uint32)
    return (jnp.uint32(1) << shift) - jnp.uint32(1)


def encode(masks, words):
    """Encode the twenty-five identity bits in exactly sixteen possible bits.

    Args:
        masks: Immutable prerequisite identities per stage.
        words: Retained predecessor words for its five original attempts.

    Returns:
        Four predecessor ranks for each of the four other colours.
    """
    # No fifth rank has a successor, and waiting on the required colour is
    # forbidden by the original Prompt admission. Drop exactly those positions.
    packed = jnp.zeros_like(words)
    for suit in range(5):
        packed |= ((words >> (5 * suit)) & 15) << (4 * suit)
    below = below_suit(masks)[..., None]
    return ((packed & below) | ((packed >> 4) & ~below)).astype(jnp.uint16)


def decode(masks, words):
    """Publish the complete original predecessor word for each attempt.

    Args:
        masks: Immutable prerequisite identities per stage.
        words: Packed sixteen-bit dependencies.

    Returns:
        All retained predecessor words in the canonical identity numbering.
    """
    # A live attempt reads one entry. Publication asks for every attempt in
    # the stage at once, so all those entries share the same omitted colour.
    words = words.astype(jnp.uint32)
    below = below_suit(masks)
    if words.ndim > masks.ndim:
        below = below[..., None]
    packed = (words & below) | ((words & ~below) << jnp.uint32(4))
    result = jnp.zeros_like(words)
    for suit in range(5):
        field = (packed >> jnp.uint32(4 * suit)) & jnp.uint32(15)
        result |= field << jnp.uint32(5 * suit)
    return result


@struct.dataclass
class WaitLedger:
    """Store five-player Prompt evidence without separate card and rank arrays.

    Attributes:
        source_proof: Fifty reader bits, six card bits and five identity bits.
        required_masks: Original ordered attempts in sixteen-bit rank words.
    """

    source_proof: jax.Array
    required_masks: jax.Array


def pack_waits(stages, waits):
    """Store a new Prompt ledger once when it enters the retained bank.

    Args:
        stages: Original singleton prerequisite for each retained stage.
        waits: Frozen suppliers, dependencies and ordered attempts.

    Returns:
        Compact original source records and predecessor words.
    """
    # A visible source has its physical face. A hidden supplier needs a
    # witnessed singleton. Both labels therefore fit above the 50 readers.
    card = (waits.card_ids + 1).astype(jnp.uint32)
    identity = jnp.uint32(32) - jax.lax.clz(waits.source_masks)
    tags = (card << jnp.uint32(18)) | (identity << jnp.uint32(24))
    low, high = waits.source_proof[..., 0], waits.source_proof[..., 1]
    proof = jnp.stack((low, high | tags), axis=-1)
    return WaitLedger(proof, encode(stages, waits.required_masks))


def read_source(high):
    """Read one original supplier from the upper half of its proof.

    Args:
        high: The upper 18 reader bits with the original supplier labels.

    Returns:
        Stable card IDs, singleton identity masks and unmodified reader bits.
    """
    # Label zero denotes an empty supplier. The final right shift restores
    # that zero without ever shifting by a negative or out-of-range amount.
    card = ((high >> jnp.uint32(18)) & jnp.uint32(63)).astype(jnp.int32) - 1
    identity = (jnp.uint32(1) << (high >> jnp.uint32(24))) >> jnp.uint32(1)
    return card, identity, high & jnp.uint32((1 << 18) - 1)


def unpack_waits(stages, waits):
    """Restore each uncompressed supplier field for a general reader.

    Args:
        stages: Original singleton prerequisites for the requested stages.
        waits: Native or compact original Prompt evidence.

    Returns:
        Original stable IDs, identities, proofs and predecessor masks.
    """
    # Normal CPU callers already have the full record. Inspection can also
    # request just one original group from the compact five-player ledger.
    if waits.required_masks.dtype != jnp.uint16:
        return waits
    words = decode(stages, waits.required_masks)
    if not isinstance(waits, WaitLedger):
        return waits.replace(required_masks=words)
    cards, masks, high = read_source(waits.source_proof[..., 1])
    proof = jnp.stack((waits.source_proof[..., 0], high), axis=-1)
    return hsm_types.PromptWaits(cards.astype(jnp.int8), masks, proof, words)


@jax.jit
def publish(tracker):
    """Reconstruct the full ordinary tracker without leaking the storage format.

    Args:
        tracker: The selected games and their retained internal ledgers.

    Returns:
        All original public fields including untouched canonical padding.
    """
    from . import records
    from .game_topology import Topology

    # Preserve the CPU and all other game layouts without transformation.
    bank = tracker.clues
    if bank.accepted.shape[-1] == hsm_types.MAX_CLUES:
        return tracker
    waits = unpack_waits(bank.play_routes.stage_identity_masks, bank.prompt_waits)
    bank = bank.replace(prompt_waits=waits)
    empty = records.empty(bank.count.shape[0], Topology.standard(5))

    def extend(value, padding):
        """Copy the canonical tail of original records along its group axis."""
        # Only the game's scalar public clue count lacks this axis.
        if value.ndim == 1:
            return value
        axis = 1 if value.shape[1] == GROUPS else 2
        tail = jax.lax.slice_in_dim(padding, GROUPS, hsm_types.MAX_CLUES, axis=axis)
        return jnp.concatenate((value, tail), axis=axis)

    return tracker.replace(clues=jax.tree.map(extend, bank, empty))


def trim(tracker):
    """Keep all possible records from a fresh five-player training deal."""
    # Discards and successful fives share the same single-token allowance.
    def live(value):
        """Leave scalar clue counts separate from the two kinds of rows."""
        # A group either belongs to every seat or follows the observer axis.
        if value.ndim == 1:
            return value
        axis = 1 if value.shape[1] == hsm_types.MAX_CLUES else 2
        return jax.lax.slice_in_dim(value, 0, GROUPS, axis=axis)

    bank = jax.tree.map(live, tracker.clues)
    waits = pack_waits(bank.play_routes.stage_identity_masks, bank.prompt_waits)
    bank = bank.replace(prompt_waits=waits)
    return tracker.replace(clues=bank)


@struct.dataclass
class History:
    """Preserve the original bank and remap candidates to their source games.

    Attributes:
        count: Number of original clues valid for each mapped candidate.
        rows: Original game index for that candidate.
        original: The retained ledger, shared by every candidate.
    """

    count: jax.Array
    rows: jax.Array
    original: hsm_types.ClueRecords
