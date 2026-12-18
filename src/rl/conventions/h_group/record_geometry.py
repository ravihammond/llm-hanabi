"""Prepare immutable original-card geometry shared by every temporary scope."""

from typing import NamedTuple

from flax import struct
import jax
import jax.numpy as jnp

from . import hsm_types, prompt_waits, provenance, record_program, storage, workers


FOCUS_FALLBACK_FLAG = 1 << 7

# Five six-bit schedules leave two flags for the original SELF response walk.
FINESSE_BLOCKER = 1 << 30
VISIBLE_FINESSE = 1 << 31


@struct.dataclass
class OriginalPositions:
    """Resolve a candidate position on demand within the same physical hand."""

    candidates: jax.Array
    lookup: jax.Array

    @property
    def shape(self):
        """Expose the four-card hand window to the existing reader selection."""
        # All five original IDs remain stored on the same physical record.
        return self.candidates.shape + (4,)

    def __getitem__(self, key):
        """Read one requested position or the complete original group."""
        # Generic scope readers select whole groups. The GPU only selects
        # single attempts from groups it has proved can still contribute.
        if len(key) == 6:
            label = storage._candidate(self.candidates[key[:-1]], key[-1])
        else:
            label = storage._candidate(self.candidates[key][..., None], jnp.arange(4))
        card = jnp.maximum(label.astype(jnp.int32), 0)
        position = self.lookup[key[0], card].astype(jnp.int32)
        return jnp.maximum(position - 1, 0).astype(jnp.int8)


@struct.dataclass
class OriginalSuppliers:
    """Resolve historical outside sources only for a pending Prompt."""

    evidence: jax.Array
    lookup: jax.Array
    focus: jax.Array

    def __getitem__(self, key):
        """Restore the original independent predecessor and current position."""
        from . import index_kernel

        # Each original belongs to its physical game and is still filtered
        # against that exact focus before the owner applies fresh evidence.
        if len(key) == 4:
            low = self.evidence[(*key, 0)]
            high = self.evidence[(*key, 1)]
            focus = self.focus[key[:3]]
        else:
            packet = self.evidence[key]
            low, high = packet[..., 0], packet[..., 1]
            focus = self.focus[key][..., None]
        card, masks, high = storage.read_source(high)
        dependent = (low & index_kernel._bits(focus, 0)) | (high & index_kernel._bits(focus, 1))
        position = self.lookup[key[0], jnp.maximum(card, 0)].astype(jnp.int32)
        return prompt_waits.pack_source(card, position, focus, dependent != 0, masks)


def original_field(value):
    """Keep original supplier addresses together during group selection."""
    # Each supplier consults a game-only lookup shared by every observer.
    return isinstance(value, (OriginalPositions, OriginalSuppliers))


@struct.dataclass
class OriginalProgram:
    """Expose one compact program word directly from a retained prerequisite."""

    labels: jax.Array
    cursor: jax.Array

    def __getitem__(self, key):
        """Pack the original label and flags where the owner needs them."""
        # Preserve the low fourteen role and identity bits unchanged. Move
        # only the answer flags and the enabled byte, then append the cursor.
        labels = self.labels[key]
        code = labels & jnp.uint32(16383)
        code |= (labels >> jnp.uint32(8)) & jnp.uint32(49152)
        code |= (labels << jnp.uint32(2)) & jnp.uint32(0x00ff0000)
        return code | (self.cursor[key].astype(jnp.uint32) << jnp.uint32(24))


class _StageField:
    """Read one field of the compact GPU stage at its original address."""

    def __init__(self, words, shift):
        """Remember a word array and the bit range this rule consumes."""
        # A field view does not read a stage before the rule requests it.
        self.words = words
        self.shift = shift

    @property
    def shape(self):
        """Expose the ordered four-attempt window of each five-seat hand."""
        # Membership and all other stage fields have just one value per stage.
        return self.words.shape + (4,) if self.shift == 8 else self.words.shape

    def __getitem__(self, key):
        """Share a word across matching loads of this stage's properties."""
        # The first word keeps the flag byte and all four five-bit positions.
        if self.shift == 8:
            position = self.words[key[:-1]] >> jnp.uint32(8 + 5 * key[-1])
            return (position & jnp.uint32(31)).astype(jnp.int8)
        word = self.words[key]
        if self.shift == 0:
            return word.astype(jnp.uint8)

        # The second word holds a five-bit label, eleven status bits and the
        # complete sixteen-bit window, including every unused upper flag.
        if self.shift == 5:
            status = (word >> jnp.uint32(5)) & jnp.uint32(2047)
            return status.astype(jnp.uint16)
        if self.shift == 16:
            return (word >> jnp.uint32(16)).astype(jnp.uint16)
        return storage._decode(word)[0]


class PackedRoutes(NamedTuple):
    """Share one position and membership word among all five owner readers."""

    words: jax.Array
    wait_masks: jax.Array | None = None
    wait_sources: jax.Array | None = None

    @property
    def positions(self):
        """Select the address of a requested attempt."""
        # All four positions came from the same original hand lookup.
        return _StageField(self.words, 8)

    @property
    def flags(self):
        """Select the complete membership and discharge byte."""
        # Every answer and original fallback survives a cursor advance.
        return _StageField(self.words, 0)


class PackedProgram(NamedTuple):
    """Share a single stage word between the ordered walks and projection."""

    lane_words: jax.Array
    words: jax.Array

    @property
    def stage_identity_masks(self):
        """Locate the required identity for this original prerequisite."""
        # A missing prerequisite has an empty mask.
        return _StageField(self.words, None)

    @property
    def stage_words(self):
        """Read the role, conditional flag and both completion bits."""
        # The eleven bits follow the five-bit identity.
        return _StageField(self.words, 5)

    @property
    def window_words(self):
        """Read the original enabled byte and cursor."""
        # Neither current membership nor a withdrawal changes the cursor.
        return _StageField(self.words, 16)


class RouteGeometry(NamedTuple):
    """Keep compact positions, original membership and stage policy flags.

    Attributes:
        positions: Int8 current positions for each original candidate.
        flags: Uint8 enabled, present original membership in bits 0 through 4,
            original-answer bit 5, combined discharge bit 6, and enabled focus
            fallback bit 7 for each stage.
        wait_masks: Optional original outside predecessors per Prompt attempt.
        wait_sources: Current eligible outside identity words per lane.
    """

    positions: jax.Array
    flags: jax.Array
    wait_masks: jax.Array | None = None
    wait_sources: jax.Array | None = None


def responders(groups):
    """Identify windows that can still supply a stage's original card.

    Args:
        groups: Prepared positions and complete original response policy.

    Returns:
        A flag per lane and stage with an eligible held original.
    """
    # Only the conditional lower focus fallback lets passed originals remain
    # identity readers. Consumption during the walk can only remove candidates.
    flags = groups.routes.flags
    retry = (flags & FOCUS_FALLBACK_FLAG) != 0
    cursor = jnp.where(retry, jnp.uint8(0), groups.program.cursor)
    return ((flags & hsm_types.CANDIDATE_MEMBERSHIP_MASK) >> cursor) != 0


def writer_lanes(groups, present, discharged, *, stage_any=jnp.any):
    """Locate lanes that can narrow a supplier before physical closure.

    Args:
        groups: Prepared geometry and original stage policy.
        present: Stages with a remaining original before consumption.
        discharged: Stages released by an answer or a proved correction.
        stage_any: Boolean reduction for the current execution backend.

    Returns:
        A flag per original Play lane that can change a supplier domain.
    """
    # A retired requirement can still identify a supplier. Only a live Prompt
    # can also narrow earlier attempts to their safe incidental replies.
    routes = groups.program
    force = (routes.stage_roles != 0) & ~routes.conditional & ~discharged
    prompt = (routes.stage_roles == 2) & ~routes.done & ~routes.stage_retired
    return stage_any(present & (force | prompt), -1)


class ReadingMasks(NamedTuple):
    """Keep reversible eligibility tests as one identity word per group."""

    possible: jax.Array
    direct: jax.Array
    writers: jax.Array
    sources: jax.Array
    duties: jax.Array
    simple: jax.Array


def reading_masks(groups, saves, *, stage_any=jnp.any, combine=provenance.union):
    """Collapse immutable alternative permissions before any owner reads them.

    Args:
        groups: Prepared positions and operands for every observer.
        saves: Alive Save identities in corresponding original group order.
        stage_any: Boolean reduction for the current execution backend.
        combine: Identity union for the current execution backend.

    Returns:
        Six words per observer and original clue, shared across owner rounds.
    """
    # The responder positions and cursor are fixed for the entire deduction.
    flags = groups.routes.flags
    routes = groups.program
    present = responders(groups)
    discharged = (flags & jnp.uint8(64)) != 0
    required = routes.stage_roles != 0
    answered = (flags & jnp.uint8(32)) != 0
    remaining = (routes.candidate_enabled & hsm_types.CANDIDATE_MEMBERSHIP_MASK)
    remaining >>= routes.cursor
    unresolved = routes.conditional & routes.stage_retired
    certifies = required & present & ~answered
    certifies &= ~unresolved | (jax.lax.population_count(remaining.astype(jnp.int32)) == 1)

    # Combine identities only for the eligibility test. Any group that passes
    # still uses each original lane and evidence in their original order.
    current = ~routes.done & ~routes.stage_retired
    writes = writer_lanes(groups, present, discharged, stage_any=stage_any)
    alive = jnp.where(routes.alive, routes.identity_masks, 0)
    allowed = jnp.where(routes.evidence_allowed, alive, 0)
    source = jnp.where(stage_any(certifies, -1), allowed, 0)
    active = ~routes.retired & stage_any(certifies & current, -1)
    # Every Save and every Play free of pending constraints can witness
    # its original focus without changing a connector before closure.
    simple = ~stage_any(required & ~discharged, -1)
    simple &= ~stage_any((routes.stage_roles == 2) & current, -1)
    return ReadingMasks(
        combine(alive, -1) | saves,
        combine(allowed, -1) | saves,
        combine(jnp.where(writes, allowed, 0), -1),
        combine(source, -1) & ~saves,
        combine(jnp.where(active, allowed, 0), -1) & ~saves,
        combine(jnp.where(simple, alive, 0), -1) | saves)


class ProjectionMasks(NamedTuple):
    """Keep focus eligibility independent of the owner's current support."""

    possible: jax.Array
    active: jax.Array
    linked: jax.Array
    writers: jax.Array


def projection_masks(groups, saves, active_saves, *, stage_any=jnp.any,
                     combine=provenance.union):
    """Share the factual Play conditions before reading each owner's focus.

    Args:
        groups: Immutable alternative and supplier records for these readers.
        saves: Alive Save identities.
        active_saves: Save identities whose original roles remain current.
        stage_any: Stage vote used by the ordinary or packed calculation.
        combine: Identity union in the same backend.

    Returns:
        Four identity sets covering the independent projection decisions.
    """
    # Each live requirement needs either an original answer or a remaining
    # responder. Failing this test excludes a reading from all five owners.
    routes = groups.program
    present = responders(groups)
    discharged = (groups.routes.flags & jnp.uint8(64)) != 0
    required = routes.stage_roles != 0
    missing = stage_any(required & ~discharged & ~present, -1)
    possible = jnp.where(routes.alive & ~missing, routes.identity_masks, 0)
    active = jnp.where(~routes.retired, possible, 0)

    # Unqualified readings can still explain a focus. A linked duty or a
    # narrowing in another hand must come from a qualified reading.
    qualified = jnp.where(routes.evidence_allowed, possible, 0)
    pending = (required | routes.conditional) & ~routes.done & ~routes.stage_retired
    linked = jnp.where(stage_any(pending, -1), qualified, 0)
    written = writer_lanes(groups, present, discharged, stage_any=stage_any)
    writers = jnp.where(written, qualified, 0)
    return ProjectionMasks(combine(possible, -1) | saves, combine(active, -1) | active_saves,
                           combine(linked, -1), combine(writers, -1))


class GroupGeometry(NamedTuple):
    """Keep one original group's public geometry without numerical domains.

    Attributes:
        routes: Prepared execution positions and original completion flags.
        focus_position: Int8 current position of the focus, or -1 if absent.
        focus_public: Uint32 revealed focus identity word after departure.
        reader_bits: Two uint32 words naming all enabled originals and the focus.
        supplier_bits: Two uint32 words naming enabled stage suppliers and focus.
        program: Optional read-only packed operands from the same original route.
        waits: Shared original outside suppliers at their current positions.
        readings: Immutable identity tests shared across owners and rounds.
        retained: Optional live supplier relation including every original slot.
        stage_plan: Play lengths, open Prompts and group Finesse eligibility.
        projections: Identity sets tested against the final owner focus.
    """

    routes: RouteGeometry
    focus_position: jax.Array
    focus_public: jax.Array
    reader_bits: jax.Array
    supplier_bits: jax.Array
    program: record_program.PlayProgram | None = None
    waits: object | None = None
    readings: ReadingMasks | None = None
    retained: jax.Array | None = None
    stage_plan: jax.Array | None = None
    projections: ProjectionMasks | None = None


def _permission(word, column):
    """Restore one exact focus mask from its original rank or colour line.

    Args:
        word: Five independent masks on parallel lines of the identity grid.
        column: Number of the original reading or projection permission.

    Returns:
        The original twenty-five-bit identity mask.
    """
    # Start at the requested parallel line, discard the other four, and
    # shift the surviving bits back onto the original clue's exact line.
    colour = (word & jnp.uint32(1 << 30)) != 0
    origin = (word >> jnp.uint32(25)) & jnp.uint32(31)
    first = jnp.where(colour, jnp.uint32(31), jnp.uint32(0x108421))
    offset = jnp.where(colour, jnp.uint32(5 * (column % 5)), jnp.uint32(column % 5))
    return ((word >> offset) & first) << origin


def _public_identity(words):
    """Read a departed focus without confusing its current duty words."""
    # Five bits identify every public face and the original absence sentinel.
    identity = (words >> jnp.uint32(25)) & jnp.uint32(31)
    return jnp.uint32(1) << identity


class _Column:
    """Read a group permission or either word of its provenance pair."""

    def __init__(self, table, column):
        """Identify one original field in a contiguous compact record."""
        # No read happens before the consumer supplies its actual group.
        self.table = table
        self.column = column

    def __getitem__(self, key):
        """Match the consumer's observer and stage to a compact field."""
        # A proof reader supplies a fourth coordinate for its selected half.
        column = self.column if len(key) == 3 else self.column + key[3]
        if self.column < 10:
            return _permission(self.table[(*key[:3], self.column // 5)], self.column)
        value = self.table[(*key[:3], column - 8)]
        if self.column == 15:
            return _public_identity(value)
        return value


class PackedGroups(NamedTuple):
    """Share one eight-word permission record across all numerical owners.

    Attributes:
        routes: Prepared four-position execution windows and wait requirements.
        focus_position: Location in the current hand or minus one.
        table: Six reading masks, four projection masks, four evidence words,
            stage plan and unretired marks beside public focus and retention.
        program: Complete original lane and prerequisite fields.
        waits: Original outside witnesses for pending Prompts.
    """

    routes: object
    focus_position: jax.Array
    table: jax.Array
    program: PackedProgram
    waits: object

    @property
    def readings(self):
        """Locate each reading gate without expanding the table."""
        # All six words precede the projection-only decisions.
        return ReadingMasks(*(_Column(self.table, i) for i in range(6)))

    @property
    def projections(self):
        """Expose the four original projection permissions."""
        # Owner eligibility uses each of the four masks independently.
        return ProjectionMasks(*(_Column(self.table, i) for i in range(6, 10)))

    @property
    def reader_bits(self):
        """Locate the entire historical membership pair."""
        # The first pair includes every reader and wait witness.
        return _Column(self.table, 10)

    @property
    def supplier_bits(self):
        """Locate only the membership behind a supply claim."""
        # This second pair cannot replace the full history in a join.
        return _Column(self.table, 12)

    @property
    def stage_plan(self):
        """Locate stage counts and the original conditional-role permissions."""
        # All owner and supplier walks share this exact schedule.
        return _Column(self.table, 14)

    @property
    def focus_public(self):
        """Read only the revealed identity of a departed focus."""
        # The high retention bit never contributes an identity.
        return _Column(self.table, 15)

    @property
    def retained(self):
        """Keep the original retention test beside the public focus mask."""
        # Ordinary JAX combines these flags before scheduling owner work.
        return (self.table[..., 7] & jnp.uint32(1 << 31)) != 0

    def expand(self):
        """Expose ordinary arrays only for a selected generic reader."""
        # Scalar readers still receive the original dense field definitions.
        words = self.table
        masks = tuple(_permission(words[..., i // 5], i) for i in range(10))
        public = _public_identity(words[..., 7])
        return GroupGeometry(self.routes, self.focus_position, public, words[..., 2:4],
                             words[..., 4:6], self.program, self.waits, ReadingMasks(*masks[:6]),
                             self.retained, words[..., 6], ProjectionMasks(*masks[6:]))


def stage_schedule(group, key):
    """Return the six-bit schedules of five Plays in one shared word.

    Args:
        group: Original group geometry shared by the numerical owners.
        key: Game, observer and chronological group coordinates.

    Returns:
        One word covering both stage limits and the open Prompts.
    """
    # A group without a GPU schedule visits all four stages and helpers.
    if group.stage_plan is None:
        full = 4 * 5 + 4 + 32
        return jnp.uint32(sum(full << (lane * 6) for lane in range(5)))
    return group.stage_plan[key]


def lane_schedule(group, key, lane):
    """Read the two prefix lengths and pending Prompt bit for one Play.

    Args:
        group: Shared geometry with optional precomputed stage limits.
        key: Physical coordinates of the original clue.
        lane: Original Play index or vector of indices within this clue.

    Returns:
        Historical length, current length and whether a Prompt is pending.
    """
    # Each length takes a value between zero and four. The low five bits
    # hold both lengths in base five, leaving the high bit for Prompts.
    shift = lane.astype(jnp.uint32) * jnp.uint32(6)
    word = stage_schedule(group, key) >> shift
    lengths = (word & jnp.uint32(31)).astype(jnp.int32)
    return lengths // 5, lengths % 5, (word & jnp.uint32(32)) != 0


def has_prompt(group, key):
    """Check whether any of the five Plays can still consult an outside card."""
    # One high bit per Play covers the entire chronological question.
    flags = sum(32 << (lane * 6) for lane in range(5))
    return (stage_schedule(group, key) & jnp.uint32(flags)) != 0


def current_positions(cards):
    """Index current positions by stable card ID, with zero denoting absence.

    Args:
        cards: Current stable card IDs [C], with -1 for empty hand slots.

    Returns:
        Int32 lookup [50], with position plus one or zero for an absent ID.
    """
    # Store position plus one so zero can represent an absent original card.
    indices = jnp.where(cards >= 0, cards, 50)
    return (
        jnp.zeros(50, jnp.int32)
        .at[indices]
        .set(jnp.arange(cards.shape[0]) + 1, mode="drop")
    )


def answered(routes):
    """Recognize only a recorded answer by an enabled original candidate.

    Args:
        routes: Original Play alternatives and their unchanged response
            progress.

    Returns:
        Flags for stages answered by an enabled original candidate.
    """
    # An external matching copy is not an answer by an original candidate.
    order = jnp.arange(routes.candidate_ids.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> order) & 1) != 0
    return (
        routes.done
        & (routes.fulfilled_by >= 0)
        & jnp.any(
            (routes.candidate_ids == routes.fulfilled_by[..., None]) & enabled,
            -1,
        )
    )


def has_enabled_focus_fallback(candidate_ids, candidate_enabled, stage_roles,
                               conditional, focus_id):
    """Recognize a conditional finesse with an enabled original focus fallback.

    Args:
        candidate_ids: Original stable IDs with a final candidate axis.
        candidate_enabled: Enabled membership bytes for those original stages.
        stage_roles: Original stage roles, with three denoting Finesse.
        conditional: Original conditional-response flags for those stages.
        focus_id: Original focus ID, broadcastable to the stage shape.

    Returns:
        Stage flags permitting passed originals to retain identity support.
    """
    # The original enabled focus distinguishes a lower fallback from a window
    # containing only other suppliers. Later literal clues do not rewrite it.
    focus_id = jnp.asarray(focus_id)
    order = jnp.arange(candidate_ids.shape[-1])
    enabled = ((candidate_enabled[..., None] >> order) & 1) != 0
    members = enabled & (candidate_ids >= 0)
    members &= candidate_ids == focus_id[..., None]
    return ((focus_id >= 0) & (stage_roles == 3) & conditional
            & jnp.any(members, axis=-1))


def stage_discharged(original, membership, done, responder, retired, required,
                     revealed):
    """Release an answered or explicitly corrected original supplier constraint.

    Args:
        original: Original stable candidate IDs, with a final candidate axis.
        membership: Original membership byte, including the withdrawal marker.
        done: Whether the required rank received successful public completion.
        responder: Stable ID of the actual answering card, or -1.
        retired: Whether the original stage's useful duty has ended.
        required: Original stage identity words.
        revealed: Public identity indices by stable card ID [50], or -1 if
            unknown.

    Returns:
        Discharge flags with the same leading shape as the stage fields.
    """
    # Read one stage or all stages through the same bounded candidate reduction.
    enabled = ((membership[..., None] >> jnp.arange(original.shape[-1])) & 1) != 0
    answered = (responder >= 0) & jnp.any(
        (original == responder[..., None]) & enabled, -1)
    identity = revealed[jnp.maximum(original, 0)]
    word = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
    matching = enabled & (original >= 0) & (identity >= 0)
    matching &= (word & required[..., None]) != 0

    # A proven correction releases the premise, without inventing an answer by
    # any original. Ordinary disabled membership has no correction marker.
    withdrawn = (membership & hsm_types.SUPPLIER_WITHDRAWN) != 0
    withdrawn &= responder >= 0
    return done & (answered | withdrawn | (retired & jnp.any(matching, -1)))


def discharged(routes, revealed):
    """Read original completion and explicit supplier corrections together.

    Args:
        routes: Original Play alternatives and their recorded response progress.
        revealed: Public identity indices by stable card ID [50], or -1.

    Returns:
        Stages whose original supplier constraints have been discharged.
    """
    # Prepared readers and scalar readers use the same completion classification.
    return stage_discharged(
        routes.candidate_ids, routes.candidate_enabled, routes.done,
        routes.fulfilled_by, routes.stage_retired, routes.stage_identity_masks,
        revealed)


def _original_readers(routes):
    """Keep complete original reader sets beside compact execution positions.

    Args:
        routes: Original route membership and named response stages.

    Returns:
        Two-word sets of all original readers and named supplier readers.
    """
    # A reduced execution width never drops the full original provenance.
    order = jnp.arange(routes.candidate_ids.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> order) & 1) != 0
    members = provenance.card_bits(routes.candidate_ids)
    readers = provenance.union(jnp.where(enabled[..., None], members, 0), (0, 1, 2))
    suppliers = enabled & (routes.stage_roles[..., None] != 0)
    suppliers = provenance.union(
        jnp.where(suppliers[..., None], members, 0), (0, 1, 2))
    return readers, suppliers


def _stage_geometry(routes, focus, revealed, lookup, candidate_limit):
    """Collect stage positions, progression flags and retained reader sets.

    Args:
        routes: Original Play routes and supplier records for this group.
        focus: Stable original focus ID.
        revealed: Public revealed identities by stable ID.
        lookup: Current position plus one by stable ID.
        candidate_limit: Number of response attempts in the execution frame.

    Returns:
        Original positions, stage flags, all readers and named supplier readers.
    """
    # Generic component calls retain the complete five-original grammar. The
    # production bank may supply a smaller proven static attempt bound below.
    original = routes.candidate_ids[..., :candidate_limit]
    indexed = lookup[jnp.maximum(original, 0)]
    positions = jnp.maximum(indexed - 1, 0).astype(jnp.int8)
    order = jnp.arange(original.shape[-1])
    enabled = ((routes.candidate_enabled[..., None] >> order) & 1) != 0
    # Passing an opportunity does not remove an original supplier. Execution
    # readers apply the cursor when they ask whose response comes next.
    valid = enabled & (original >= 0) & (indexed > 0)
    membership = jnp.sum(
        valid.astype(jnp.uint8) << order.astype(jnp.uint8), -1, dtype=jnp.uint8
    )
    # An original answer remains stronger than releasing a constraint after
    # an original reveal or an explicitly disproved supplier assumption.
    flags = membership | (answered(routes).astype(jnp.uint8) << jnp.uint8(5))
    flags |= discharged(routes, revealed).astype(jnp.uint8) << jnp.uint8(6)
    # Full original membership determines retries even with compact execution.
    retry = has_enabled_focus_fallback(
        routes.candidate_ids, routes.candidate_enabled, routes.stage_roles,
        routes.conditional, focus)
    flags |= retry.astype(jnp.uint8) * jnp.uint8(FOCUS_FALLBACK_FLAG)
    return positions, flags, *_original_readers(routes)


def _slot_geometry(routes, focus, revealed, lookup, candidate_limit):
    """Read each original slot once for every stage and retained relation.

    Args:
        routes: Original Play lanes and immutable candidate records.
        focus: Original stable focus ID.
        revealed: Public identity indices by stable ID.
        lookup: Current position plus one for each original stable ID.
        candidate_limit: Number of prepared positions used by the lane walk.

    Returns:
        Compact positions, original completion flags and both reader sets.
    """
    # All five immutable originals participate in provenance and discharge.
    # Only the original execution width contributes current slot positions.
    enabled = routes.candidate_enabled
    flags = jnp.zeros_like(enabled)
    readers = jnp.zeros(enabled.shape + (2,), jnp.uint32)
    positions = []
    for slot in range(routes.candidate_ids.shape[-1]):
        card = routes.candidate_ids[..., slot]
        safe = jnp.maximum(card, 0)
        member = (card >= 0) & ((enabled & jnp.uint8(1 << slot)) != 0)
        if slot < candidate_limit:
            here = lookup[safe]
            positions.append(jnp.maximum(here - 1, 0).astype(jnp.int8))
            flags |= jnp.where(member & (here > 0), jnp.uint8(1 << slot), 0)

        # An original answer implies discharge. A matching public correction
        # can discharge a retired premise without establishing that answer.
        readers |= jnp.where(member[..., None], provenance.card_bits(card), 0)
        identity = revealed[safe]
        word = jnp.uint32(1) << jnp.maximum(identity, 0).astype(jnp.uint32)
        matching = member & (identity >= 0) & ((word & routes.stage_identity_masks) != 0)
        answered = member & (card == routes.fulfilled_by)
        released = answered | (matching & routes.stage_retired)
        fallback = member & (card == focus) & (routes.stage_roles == 3) & routes.conditional
        flags |= jnp.where(answered & routes.done, jnp.uint8(32), 0)
        flags |= jnp.where(released & routes.done, jnp.uint8(64), 0)
        flags |= jnp.where(fallback, jnp.uint8(FOCUS_FALLBACK_FLAG), 0)

    withdrawn = (enabled & hsm_types.SUPPLIER_WITHDRAWN) != 0
    flags |= jnp.where(withdrawn & routes.done & (routes.fulfilled_by >= 0), jnp.uint8(64), 0)
    named = jnp.where((routes.stage_roles != 0)[..., None], readers, 0)
    return (jnp.stack(positions, -1), flags, provenance.union(readers, (0, 1)),
            provenance.union(named, (0, 1)))


def prepare_group(routes, focus, cards, revealed, lookup, candidate_limit=5,
                  waits=None):
    """Compile original membership and public facts without consulting domains.

    Args:
        routes: Original Play alternatives and their unchanged response
            progress.
        focus: Stable ID of the original focus, or -1 for an unused record.
        cards: Current stable card IDs [C], with -1 for empty hand slots.
        revealed: Public identity indices by stable card ID [50], or -1 if
            unknown.
        lookup: Stable-ID lookup storing current position plus one; zero means
            absent.
        candidate_limit: Static execution width; generic callers retain all
            five originals.
        waits: Original outside supplier ledger, or no outside waits.

    Returns:
        Compact positions, separate completion flags and full original reader
        sets.
    """
    # The GPU can fuse the five original slot reads and their bit operations.
    prepare = _slot_geometry if workers.parallel_tiles() else _stage_geometry
    positions, flags, readers, suppliers = prepare(
        routes, focus, revealed, lookup, candidate_limit)
    focus_position = jnp.where(
        focus >= 0, lookup[jnp.maximum(focus, 0)] - 1, -1
    ).astype(jnp.int8)
    public = revealed[jnp.maximum(focus, 0)]
    public_word = jnp.uint32(1) << jnp.where(public >= 0, public, 25).astype(
        jnp.uint32
    )
    # Reader provenance still names the full immutable original bank. Its fifth
    # slot is padding in standard five-player histories, never a new supplier.
    focus_bits = provenance.card_bits(focus)
    prepared_waits = None
    wait_masks = None
    if waits is not None:
        # A standalone CPU reader may inspect a compact training group.
        # Restore only that group. The GPU reads its source words directly.
        waits = storage.unpack_waits(routes.stage_identity_masks, waits)
        prepared_waits = prompt_waits.prepare(waits, cards, lookup)
        wait_masks = waits.required_masks[..., :candidate_limit]
        readers |= provenance.union(waits.source_proof, axis=0)
    return GroupGeometry(
        RouteGeometry(positions, flags, wait_masks,
                      None if waits is None else jnp.zeros(routes.alive.shape, jnp.uint32)),
        focus_position,
        public_word,
        readers | focus_bits,
        suppliers | focus_bits,
        waits=prepared_waits,
    )


def with_wait_sources(geometry, support, proof, focus, playable):
    """Validate a shared wait ledger once before its existing lane traversal.

    Args:
        geometry: Prepared original group, or None for a direct component call.
        support: Current original-card possibilities in this reader scope.
        proof: Current identity provenance for those same cards.
        focus: Original stable ID of the clue focus.
        playable: Actual public playable ranks before hypothetical responses.

    Returns:
        The same group with its current outside supplier word shared by lanes.
    """
    # The ledger is shared across alternatives. Validate it before mapping
    # lanes so no Prompt attempt repeats the original-card certificate read.
    if geometry is None or geometry.waits is None:
        return geometry
    sources = prompt_waits.allowed(
        geometry.waits, support, proof, focus, playable)
    sources = jnp.broadcast_to(sources, geometry.routes.flags.shape[:-1])
    return geometry._replace(routes=geometry.routes._replace(wait_sources=sources))


def candidates(route, stage, consumed):
    """Read prepared original membership before current-stage consumption.

    Args:
        route: Prepared positions and membership flags for one Play
            alternative.
        stage: Original ordered stage index.
        consumed: Current cards already used by an earlier original stage [C].

    Returns:
        Safe current positions and membership excluding already-consumed cards.
    """
    # Prepared membership is fixed; earlier stages can only consume its cards.
    positions = route.positions[stage].astype(jnp.int32)
    valid = ((route.flags[stage] >> jnp.arange(positions.shape[-1])) & 1) != 0
    return positions, valid & ~consumed[positions]


def response_membership(originals, cursor):
    """Filter original membership by the next response opportunity.

    Args:
        originals: Eligible original candidates with the candidate axis last.
        cursor: First original position whose response opportunity remains.

    Returns:
        Original candidates at or beyond their stage's response cursor.
    """
    # Identity readers can retain passed suppliers while duties keep their order.
    order = jnp.arange(originals.shape[-1])
    return originals & (order >= cursor[..., None])


def focus_mask(group, cards):
    """Select the original present focus without treating padding as a card.

    Args:
        group: Prepared focus position for one original clue group.
        cards: Current stable card IDs [C], with -1 for empty hand slots.

    Returns:
        Boolean current-card mask naming only the original held focus.
    """
    # An absent focus has position -1 and therefore matches no current slot.
    return jnp.arange(cards.shape[0]) == group.focus_position


def focus_domain(group, words):
    """Use current focus support or its immutable public identity after removal.

    Args:
        group: Prepared current position and public identity of the original
            focus.
        words: Current identity words supplied by this calculation's reader
            [C].

    Returns:
        The current reader word, or public identity word after focus departure.
    """
    # A held focus uses this reader's knowledge; a departed focus uses its
    # reveal.
    return jnp.where(
        group.focus_position >= 0,
        words[jnp.maximum(group.focus_position, 0)],
        group.focus_public,
    )


def unpack_geometry(geometry):
    """Resolve an ordinary JAX reader's selected stages and attempt positions."""
    # Most readers consume one address at a time. A generic reader can still
    # request the original tuple of dense arrays for a particular group.
    if isinstance(geometry, PackedGroups):
        geometry = geometry.expand()
    program = geometry.program
    if not isinstance(program, PackedProgram):
        return geometry
    routes = geometry.routes
    if isinstance(routes, PackedRoutes):
        shifts = jnp.arange(4, dtype=jnp.uint32) * jnp.uint32(5) + jnp.uint32(8)
        positions = ((routes.words[..., None] >> shifts) & jnp.uint32(31)).astype(jnp.int8)
        routes = RouteGeometry(positions, routes.words.astype(jnp.uint8),
                               routes.wait_masks, routes.wait_sources)
    expanded = routes._replace(wait_masks=routes.wait_masks[..., :4])
    stages = record_program.PlayProgram(program.lane_words, program.stage_identity_masks[...],
                                        program.stage_words[...], program.window_words[...])
    return geometry._replace(routes=expanded, program=stages)


def group_at(geometry, game, observer, index):
    """Gather one small record inside the worker, never a bank per owner.

    Args:
        geometry: Optional context metadata [B, O, G, ...], without an owner
            axis.
        game: Original game index in the captured batch.
        observer: Actual observer seat whose original records are being read.
        index: Original chronological clue-group index.

    Returns:
        One original group packet, or None when no metadata was supplied.
    """
    # Optional metadata leaves direct component callers on their original path.
    if geometry is None:
        return None
    # Supported observer profiles are canonical all-seat order or one actor.
    column = observer if geometry.focus_position.shape[1] > 1 else 0
    selected = jax.tree.map(lambda value: value[game, column, index], geometry,
                            is_leaf=original_field)
    return unpack_geometry(selected)


def prepare(state, observer_ids, history=None, changes=None):
    """Prepare each public group geometry once, shared across all owner scopes.

    Args:
        state: Current original tracker records and public stable-card
            registry.
        observer_ids: Actual observer seats for each requested context column
            [B, O].
        history: Optional previous training boundary with compact indexed stages.
        changes: Changed response permissions in a preview of that boundary.

    Returns:
        Context geometry by game, observer and clue, shared by all modeled owners.
    """
    # Every observer prepares its original records once for all modeled owners.
    batch, observers = observer_ids.shape
    players, hand = state.hand_card_ids.shape[1:]
    # Prompt/cohort windows belong to one hand. Shared established suppliers
    # contain at most three witnessed copies; blind windows contain at most
    # P-2 intervening seats plus the focus. For P5/H4 the largest window is4.
    candidate_limit = 4 if (players, hand) == (5, 4) else 5
    cards = state.hand_card_ids.reshape((batch, -1))
    if storage.packed(state.clues):
        from . import index_kernel
        return index_kernel.prepare(state, observer_ids, cards, history, changes)
    games = jnp.broadcast_to(jnp.arange(batch)[:, None], observer_ids.shape)

    def observer(game, seat):
        """Retain compact group packets without broadcasting the original bank.

        Args:
            game: Original game index in the captured batch.
            seat: Actual observer seat whose original records are being prepared.

        Returns:
            All 64 original group packets for this actual observer.
        """
        # The current stable-card lookup is shared by this observer's entire
        # bank.
        lookup = current_positions(cards[game])

        def group(index):
            """Prepare one original clue group and its read-only operands.

            Args:
                index: Original clue slot from zero through 63.

            Returns:
                One original group packet with its packed read-only Play operands.
            """
            # Positions and packed operands come from the same unchanged
            # original route.
            routes = jax.tree.map(
                lambda value: value[game, seat, index], state.clues.play_routes
            )
            focus = state.clues.focus_card_ids[game, seat, index]
            waits = (None if state.clues.prompt_waits is None else jax.tree.map(
                lambda value: value[game, seat, index], state.clues.prompt_waits))
            geometry = prepare_group(
                routes,
                focus,
                cards[game],
                state.revealed_identities[game],
                lookup,
                candidate_limit,
                waits,
            )
            return geometry._replace(program=record_program.prepare(routes))

        # Each group reads the same unchanged hand. A GPU prepares the entire
        # bank at once while the CPU reuses four temporary group slots.
        if workers.parallel_tiles():
            return jax.vmap(group)(jnp.arange(64))
        return jax.lax.map(group, jnp.arange(64), batch_size=4)

    # Four group bodies per observer stay within the shared 128-job budget.
    result = workers.map_batches(
        jax.vmap(observer),
        games.reshape(-1),
        observer_ids.reshape(-1),
        width=32,
    )
    result = jax.tree.map(
        lambda value: value.reshape((batch, observers) + value.shape[1:]),
        result,
    )

    if workers.parallel_tiles():
        # Original seats may already be the subset requested by the actor.
        masks = state.clues.save_routes.masks[jnp.arange(batch)[:, None], observer_ids]
        result = result._replace(readings=reading_masks(result, masks))
    return result
