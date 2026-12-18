"""Store every feasible five-player clue and every possible predecessor rank."""

from flax import struct
import jax
import jax.numpy as jnp

from . import hsm_types, provenance, workers

# Before the thirtieth draw at most 8 + 29 clues can have been given.
# If d of the final five moves remove cards, at most 5 - d further clues fit.
# At most 8 + 30 + d tokens ever exist. Both limits must hold, so
# clues <= min(42 - d, 38 + d) <= 40, attained at d = 2.
GROUPS = 40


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
    # Only Prompts can record a wait. Their candidates belong to a single
    # four-card hand. A fifth Finesse attempt can name the focus itself, but
    # it can never consume a Prompt wait.
    return WaitLedger(proof, encode(stages, waits.required_masks[..., :4]))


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
    # Public records retain all five candidate columns, including the
    # guaranteed-empty fifth attempt in the five-player training ledger.
    if words.shape[-1] == 4:
        words = jnp.concatenate((words, jnp.zeros_like(words[..., :1])), axis=-1)
    cards, masks, high = read_source(waits.source_proof[..., 1])
    proof = jnp.stack((waits.source_proof[..., 0], high), axis=-1)
    return hsm_types.PromptWaits(cards.astype(jnp.int8), masks, proof, words)


def pack_proofs(record):
    """Save the two independent proof pairs carried by each clue.

    Args:
        record: Original selected clue or full five-seat clue ledger.

    Returns:
        The same record with its focus proof and shared side proof.
    """
    # Each factual touch already identifies itself by its immutable ID.
    # Only the focus receives any additional Prompt dependencies.
    touched = record.touched_card_ids[:, None]
    focus = touched == record.focus_card_ids[..., None]
    selected = jnp.where(focus[..., None], record.touch_dependencies, 0)
    proof = provenance.union(selected, -2)

    # Every nonempty side reservation is justified by exactly the same
    # original focus and outside suppliers, regardless of the side identity.
    side = provenance.union(record.side_reserved_dependencies, -2)
    return record.replace(touch_dependencies=proof, side_reserved_dependencies=side)


def unpack_proofs(bank):
    """Restore the exact per-slot evidence of an original public ledger.

    Args:
        bank: Private five-seat records or native records.

    Returns:
        Every original touch and side reservation proof in its public shape.
    """
    # A touch always owns its own stable bit. Extra evidence belongs only
    # to the original focus and only when that focus contributed a touch.
    if bank.touch_dependencies.ndim == 5:
        return bank
    touched = bank.touched_card_ids[:, None]
    focus = touched == bank.focus_card_ids[..., None]
    proof = jnp.where(focus[..., None], bank.touch_dependencies[..., None, :], 0)
    proof |= provenance.card_bits(touched)
    proof = jnp.where(bank.touch_masks[..., None] != 0, proof, 0)
    side = jnp.where(bank.side_reserved_masks[..., None] != 0,
                     bank.side_reserved_dependencies[..., None, :], 0)
    return bank.replace(touch_dependencies=proof, side_reserved_dependencies=side)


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
    bank = unpack_proofs(bank).replace(play_routes=unpack_routes(bank.play_routes))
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

    bank = pack_proofs(jax.tree.map(live, tracker.clues))
    waits = pack_waits(bank.play_routes.stage_identity_masks, bank.prompt_waits)
    routes = pack_routes(bank.play_routes)
    return tracker.replace(clues=bank.replace(play_routes=routes, prompt_waits=waits))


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


_STAGE_FIELDS = ("stage_identity_masks", "stage_roles", "conditional", "candidate_enabled",
                 "done", "stage_retired", "fulfilled_by")


def progress(words, enabled, done, retired, answer):
    """Attach the original response fields to each immutable prerequisite.

    Args:
        words: Original retained identity, role and conditional flag.
        enabled: All candidate and withdrawal flags.
        done: Completed stage flags.
        retired: Retired stage flags.
        answer: Stable responding card or minus one.

    Returns:
        One retained word per stage with the same response progress.
    """
    # A hypothetical silence changes only the cursor, which remains separate.
    # Only the actual response rewrites this suffix of the immutable stage.
    code = words & jnp.uint32(0x3FFF)
    code |= enabled.astype(jnp.uint32) << jnp.uint32(14)
    code |= done.astype(jnp.uint32) << jnp.uint32(22)
    code |= retired.astype(jnp.uint32) << jnp.uint32(23)
    return code | ((answer.astype(jnp.int32) + 1).astype(jnp.uint32) << jnp.uint32(24))


def pack_routes(play):
    """Store each generated prerequisite without expanding its response fields.

    Args:
        play: Canonical original Play records in standard five-seat play.

    Returns:
        Private ledger with one stage word and one cursor per prerequisite.
    """
    # A generated rank names one identity. Its one-based bit index fits five
    # bits, and zero still means no requirement. Keep both original bytes in
    # full, including any existing evidence withdrawal flags.
    code = jnp.uint32(32) - jax.lax.clz(play.stage_identity_masks)
    code |= play.stage_roles.astype(jnp.uint32) << jnp.uint32(5)
    code |= play.conditional.astype(jnp.uint32) << jnp.uint32(13)
    words = progress(code, play.candidate_enabled, play.done,
                     play.stage_retired, play.fulfilled_by)
    # Five original candidates have stable IDs from zero through 49. One
    # six-bit field per position preserves every hole and all five attempts.
    labels = (play.candidate_ids.astype(jnp.int32) + 1).astype(jnp.uint32)
    shifts = jnp.arange(5, dtype=jnp.uint32) * jnp.uint32(6)
    candidates = jnp.sum(labels << shifts, axis=-1, dtype=jnp.uint32)
    return play.replace(stage_identity_masks=words, stage_roles=None, conditional=None,
                        candidate_ids=candidates,
                        candidate_enabled=None, done=None, stage_retired=None,
                        fulfilled_by=None)


def _decode(words):
    """Recover the exact original identity and response bytes for these rows."""
    # The cursor stays in its own array so prospective readers can share all
    # other fields with the physical owner even after a silent response.
    label = words & jnp.uint32(31)
    bit = jnp.maximum(label, jnp.uint32(1)) - jnp.uint32(1)
    mask = jnp.where(label != 0, jnp.uint32(1) << bit, 0)
    role = (words >> jnp.uint32(5)).astype(jnp.uint8)
    conditional = (words & (1 << 13)) != 0
    enabled = (words >> jnp.uint32(14)).astype(jnp.uint8)
    done = (words & (1 << 22)) != 0
    retired = (words & (1 << 23)) != 0
    answer = (words >> jnp.uint32(24)).astype(jnp.int32) - 1
    return mask, role, conditional, enabled, done, retired, answer.astype(jnp.int8)


def _candidate(words, slot):
    """Restore one signed original candidate, returning minus one for a hole."""
    # The full field is available before subtracting the one-based offset.
    label = (words >> (jnp.uint32(slot) * jnp.uint32(6))) & jnp.uint32(63)
    return (label.astype(jnp.int32) - 1).astype(jnp.int8)


class _Candidates:
    """Expose the original final attempt axis from a single per-stage word."""

    def __init__(self, words):
        """Retain a reference to the physical candidate records."""
        # The current cursor is an independent input, never an ID filter.
        self.words = words

    def __getitem__(self, key):
        """Read the requested attempt from its original stage."""
        # All current response decisions access a single attempt at a time.
        return _candidate(self.words[key[:-1]], key[-1])


def attempts(play):
    """Return just the physical attempt positions a response can consume."""
    # In five-player play a Prompt has four cards and a blind window has
    # three intervening seats plus the focus. Other layouts keep all slots.
    return range(4 if isinstance(play.candidate_ids, _Candidates) else hsm_types.MAX_CANDIDATES)


class _Field:
    """Read a retained stage field from only the rows used by this worker."""

    def __init__(self, words, index):
        """Choose one original field from the immutable packed record."""
        # Construction does not read or duplicate a single stage.
        self.words = words
        self.index = index

    def __getitem__(self, key):
        """Decode exactly the positions requested in this kernel."""
        # Select physical records first, before extracting their local bits.
        return _decode(self.words[key])[self.index]


def read_routes(play):
    """Expose original route indexing inside an existing Pallas program."""
    # Ordinary layouts retain the original array references unchanged.
    if play.stage_roles is not None:
        return play
    words = play.stage_identity_masks
    fields = {name: _Field(words, i) for i, name in enumerate(_STAGE_FIELDS)}
    return play.replace(candidate_ids=_Candidates(play.candidate_ids), **fields)


def unpack_routes(play):
    """Expose an ordinary route after selecting a group or observer.

    Args:
        play: Canonical or private stage storage at the requested coordinates.

    Returns:
        Standard routes with every original stage and attempt restored.
    """
    # Some compact scopes still call the ordinary lane interpreter. Decode
    # just those groups and keep the full physical ledger in its short form.
    if play.stage_roles is not None:
        return play
    fields = dict(zip(_STAGE_FIELDS, _decode(play.stage_identity_masks), strict=True))
    fields["candidate_ids"] = _candidate(play.candidate_ids[..., None], jnp.arange(5))
    return play.replace(**fields)
