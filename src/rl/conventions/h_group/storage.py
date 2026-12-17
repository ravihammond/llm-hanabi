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
    # An absent stage has no predecessor requirements and may use colour zero.
    identity = 31 - jax.lax.clz(jnp.maximum(masks, jnp.uint32(1)))
    return ((jnp.uint32(1) << (4 * (identity // 5))) - 1)[..., None]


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
    below = below_suit(masks)
    return ((packed & below) | ((packed >> 4) & ~below)).astype(jnp.uint16)


def decode(masks, words):
    """Publish the complete original predecessor word for each attempt.

    Args:
        masks: Immutable prerequisite identities per stage.
        words: Packed sixteen-bit dependencies.

    Returns:
        All retained predecessor words in the canonical identity numbering.
    """
    # Reinsert the omitted colour before restoring the fifth-rank gaps.
    words = words.astype(jnp.uint32)
    below = below_suit(masks)
    packed = (words & below) | ((words & ~below) << 4)
    result = jnp.zeros_like(words)
    for suit in range(5):
        result |= ((packed >> (4 * suit)) & 15) << (5 * suit)
    return result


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
    waits = bank.prompt_waits
    words = decode(bank.play_routes.stage_identity_masks, waits.required_masks)
    bank = bank.replace(prompt_waits=waits.replace(required_masks=words))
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
    waits = bank.prompt_waits
    packed = encode(bank.play_routes.stage_identity_masks, waits.required_masks)
    bank = bank.replace(prompt_waits=waits.replace(required_masks=packed))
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
