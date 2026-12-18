"""Store every feasible five-player clue and every possible predecessor rank."""

from flax import struct
import jax
import jax.numpy as jnp

from . import anchor_slots

from . import hsm_types, stage_words

# At most 8 + 29 tokens were available before the thirtieth draw.
# With d more removals during the final five moves, there can be at
# most min(37 + 5 - d, 8 + 30 + d) clues, which peaks at d = 2.
GROUPS = 40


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
    identity = 31 - jax.lax.clz(jnp.maximum(masks, jnp.uint32(1)))
    return expand(identity // 5, words)


def expand(suit, words):
    """Restore the omitted suit for precisely the requested attempts.

    Args:
        suit: Colour excluded from the original prerequisites.
        words: Four stored colour nibbles for each original position.

    Returns:
        Words with the omitted colour and fifth-rank gaps restored.
    """
    # Every lower colour stays in place and higher colours move up one.
    words = words.astype(jnp.uint32)
    below = ((jnp.uint32(1) << (4 * suit)) - 1)[..., None]
    packed = (words & below) | ((words & ~below) << 4)
    # Move each pair of four-bit colours to the start of a ten-bit pair.
    # Moving just the second colour of each pair then restores both gaps.
    pairs = (packed & 255) | ((packed & 0xff00) << 2) | ((packed & 0xf0000) << 4)
    second = jnp.uint32((15 << 4) | (15 << 14))
    return (pairs & ~second) | ((pairs & second) << 1)


@struct.dataclass
class WaitLedger:
    """Retain a supplier and its complete evidence in two words per slot.

    Attributes:
        source_proof: Fifty reader bits, six card bits and five identity bits.
        required_masks: Up to four ordered Prompt attempts in each stage.
    """

    source_proof: jax.Array
    required_masks: jax.Array


def pack_waits(stages, waits):
    """Store a newly admitted five-player Prompt without three parallel tables.

    Args:
        stages: Frozen singleton prerequisites for this clue.
        waits: Ordered attempts and independently certified outside helpers.

    Returns:
        Original source proof pairs with card and identity labels in spare bits.
    """
    # A visible card has its actual identity. A hidden helper needs a witnessed
    # singleton. Encoding both labels from one leaves zero for an empty slot.
    card = (waits.card_ids + 1).astype(jnp.uint32)
    identity = jnp.uint32(32) - jax.lax.clz(waits.source_masks)
    high = waits.source_proof[..., 1] | (card << 18) | (identity << 24)
    proof = jnp.stack((waits.source_proof[..., 0], high), axis=-1)

    # A Prompt's original candidates come from one four-card hand. Only a
    # Prompt can wait on another colour, so the fifth column is always zero.
    return WaitLedger(proof, encode(stages, waits.required_masks[..., :4]))


def read_sources(waits):
    """Recover the original labels while excluding them from reader evidence.

    Args:
        waits: Private five-player supplier ledger for one or more groups.

    Returns:
        Stable card IDs, witnessed identity words and original reader pairs.
    """
    # Empty labels produce a card ID of minus one and an empty identity word.
    high = waits.source_proof[..., 1]
    card = ((high >> 18) & 63).astype(jnp.int8) - 1
    identity = (jnp.uint32(1) << (high >> 24)) >> 1
    readers = jnp.stack((waits.source_proof[..., 0], high & ((1 << 18) - 1)), -1)
    return card, identity, readers


def unpack_waits(stages, waits):
    """Restore every public supplier field, including the unused fifth attempt."""
    # Readers outside the compact training bank see ordinary canonical arrays.
    required = decode(stages, waits.required_masks)
    required = jnp.concatenate((required, jnp.zeros_like(required[..., :1])), -1)
    return hsm_types.PromptWaits(*read_sources(waits), required)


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
    bank = bank.replace(play_routes=bank.play_routes.unpack())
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
        # The shared and observer-specific tables have different clue axes.
        if value.ndim == 1:
            return value
        return value[:, :GROUPS] if value.shape[1] == 64 else value[:, :, :GROUPS]

    bank = jax.tree.map(live, tracker.clues)
    waits = pack_waits(bank.play_routes.stage_identity_masks, bank.prompt_waits)
    routes = anchor_slots.locate(stage_words.pack(bank.play_routes), tracker)
    bank = bank.replace(play_routes=routes, prompt_waits=waits)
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
