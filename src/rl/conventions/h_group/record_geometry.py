"""Prepare immutable original-card geometry shared by every temporary scope."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, prompt_waits, provenance, record_program, storage, workers
from . import window_words


FOCUS_FALLBACK_FLAG = 1 << 7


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


def writer_lanes(groups, present, discharged):
    """Locate lanes that can narrow a supplier before physical closure.

    Args:
        groups: Prepared geometry and original stage policy.
        present: Stages with a remaining original before consumption.
        discharged: Stages released by an answer or a proved correction.

    Returns:
        A flag per original Play lane that can change a supplier domain.
    """
    # A retired requirement can still identify a supplier. Only a live Prompt
    # can also narrow earlier attempts to their safe incidental replies.
    routes = groups.program
    force = (routes.stage_roles != 0) & ~routes.conditional & ~discharged
    prompt = (routes.stage_roles == 2) & ~routes.done & ~routes.stage_retired
    return (present & (force | prompt)).any(-1)


class ReadingMasks(NamedTuple):
    """Keep reversible eligibility tests as one identity word per group."""

    possible: jax.Array
    direct: jax.Array
    writers: jax.Array
    sources: jax.Array
    duties: jax.Array
    simple: jax.Array


def reading_masks(groups, saves):
    """Collapse immutable alternative permissions before any owner reads them.

    Args:
        groups: Prepared positions and operands for every observer.
        saves: Alive Save identities in corresponding original group order.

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
    certifies &= ~unresolved | (jax.lax.population_count(remaining) == 1)

    # Combine identities only for the eligibility test. Any group that passes
    # still uses each original lane and evidence in their original order.
    current = ~routes.done & ~routes.stage_retired
    writes = writer_lanes(groups, present, discharged)
    alive = jnp.where(routes.alive, routes.identity_masks, 0)
    allowed = jnp.where(routes.evidence_allowed, alive, 0)
    source = jnp.where(certifies.any(-1), allowed, 0)
    active = ~routes.retired & (certifies & current).any(-1)
    # Every Save and every Play free of pending constraints can witness
    # its original focus without changing a connector before closure.
    simple = (~required | discharged).all(-1)
    simple &= ~((routes.stage_roles == 2) & current).any(-1)
    return ReadingMasks(
        provenance.union(alive, -1) | saves,
        provenance.union(allowed, -1) | saves,
        provenance.union(jnp.where(writes, allowed, 0), -1),
        provenance.union(source, -1) & ~saves,
        provenance.union(jnp.where(active, allowed, 0), -1) & ~saves,
        provenance.union(jnp.where(simple, alive, 0), -1) | saves)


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
    """

    routes: RouteGeometry | window_words.Windows
    focus_position: jax.Array
    focus_public: jax.Array
    reader_bits: jax.Array
    supplier_bits: jax.Array
    program: record_program.PlayProgram | None = None
    waits: object | None = None
    readings: ReadingMasks | None = None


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
                  waits=None, board=None):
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
        board: Shared position and reveal words for a packed five-player group.

    Returns:
        Compact positions, separate completion flags and full original reader
        sets.
    """
    # The GPU can fuse the five original slot reads and their bit operations.
    if board is not None:
        windows, readers, suppliers = window_words.prepare(routes, focus, board)
    else:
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
    if isinstance(waits, storage.WaitLedger):
        # Only live source identities enter later support checks. All original
        # dependencies remain available to chronology and reservation readers.
        prepared_waits, proof = prompt_waits.align_sources(waits, lookup, focus)
        if board is None:
            wait_masks = storage.decode(routes.stage_identity_masks, waits.required_masks)
        else:
            # Only selected readers need an expanded outside-rank word. Carry
            # the omitted suit beside its stage until an attempt asks for it.
            identity = jnp.maximum(routes.stages & 31, 1) - 1
            windows |= (identity // 5) << 28
            wait_masks = waits.required_masks
        readers |= proof
    elif waits is not None:
        prepared_waits = prompt_waits.prepare(waits, cards, lookup)
        wait_masks = waits.required_masks[..., :candidate_limit]
        readers |= provenance.union(waits.source_proof, axis=0)
    sources = None if waits is None else jnp.zeros(routes.alive.shape, jnp.uint32)
    if board is not None:
        prepared = window_words.Windows(windows, wait_masks, sources)
    else:
        prepared = RouteGeometry(positions, flags, wait_masks, sources)
    return GroupGeometry(
        prepared,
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
    return jax.tree.map(lambda value: value[game, column, index], geometry)


def prepare(state, observer_ids):
    """Prepare each public group geometry once, shared across all owner scopes.

    Args:
        state: Current original tracker records and public stable-card
            registry.
        observer_ids: Actual observer seats for each requested context column
            [B, O].

    Returns:
        Context geometry [B, O, 64, ...], shared by all modeled owners.
    """
    # Every observer prepares its original records once for all modeled owners.
    batch, observers = observer_ids.shape
    players, hand = state.hand_card_ids.shape[1:]
    # Prompt/cohort windows belong to one hand. Shared established suppliers
    # contain at most three witnessed copies; blind windows contain at most
    # P-2 intervening seats plus the focus. For P5/H4 the largest window is4.
    candidate_limit = 4 if (players, hand) == (5, 4) else 5
    cards = state.hand_card_ids.reshape((batch, -1))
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
        board = None
        if candidate_limit == 4 and hasattr(state.clues.play_routes, "originals"):
            board = window_words.board(lookup, state.revealed_identities[game])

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
                board,
            )
            return geometry._replace(program=record_program.prepare(routes))

        # Each group reads the same unchanged hand. A GPU prepares the entire
        # bank at once while the CPU reuses four temporary group slots.
        if workers.parallel_tiles():
            return jax.vmap(group)(jnp.arange(state.clues.accepted.shape[-1]))
        return jax.lax.map(group, jnp.arange(state.clues.accepted.shape[-1]), batch_size=4)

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

class SharedWindows(NamedTuple):
    """Keep positions and original evidence unchanged by a prospective pass."""

    words: jax.Array
    reader_bits: jax.Array
    supplier_bits: jax.Array
    focus_position: jax.Array
    focus_public: jax.Array
    sources: jax.Array


def empty_windows(state):
    """Allocate cold geometry only for packed five-player histories."""
    # The caller keeps one immutable row per original observer and group.
    bank = state.clues
    routes = bank.play_routes
    if not hasattr(routes, "frame") or not isinstance(bank.prompt_waits, storage.WaitLedger):
        return None
    shape = bank.accepted.shape
    bits = jnp.zeros(shape + (2,), jnp.uint32)
    cards = bank.prompt_waits.source_proof.shape[:-1]
    masks = jnp.zeros(cards, jnp.uint8)
    return SharedWindows(jnp.zeros_like(routes.stages), bits, bits,
                         jnp.zeros(shape, jnp.int8), jnp.zeros(shape, jnp.uint32), masks)


def share_windows(geometry):
    """Retain each immutable fact once for the next prospective pass."""
    # A prospective clue may change alive flags and cursors. Neither one
    # enters the original supplier words or the frozen physical positions.
    if (geometry is None or geometry.waits is None
            or not isinstance(geometry.routes, window_words.Windows)):
        return None
    # Each aligned original is empty or a singleton source. One plus its
    # identity preserves the empty word without carrying 25 bits of zeros.
    labels = (32 - jax.lax.clz(geometry.waits.masks)).astype(jnp.uint8)
    return SharedWindows(geometry.routes.words, geometry.reader_bits, geometry.supplier_bits,
                         geometry.focus_position, geometry.focus_public, labels)


def reuse(state, observer_ids, history, acting):
    """Rebuild only the permission masks that can change in a clue pass.

    Args:
        state: Tracker after possible silence, before any selected clue.
        observer_ids: The ordinary complete observer set or one chosen seat.
        history: Private preview paired to this original physical boundary.
        acting: One-hot physical actors before the real action.

    Returns:
        Prepared positions, permissions and original program for these seats.
    """
    # Standalone questions, cold games and stale actors use the normal reader.
    shared = getattr(history, "shared", None)
    if shared is None or observer_ids.shape[1] != state.hand_card_ids.shape[1]:
        return prepare(state, observer_ids)

    def refresh():
        """Restore physical facts while rechecking current permissions."""
        # Never borrow ordered progress from predicted or committed alternatives.
        # Actual alive and cursor values can differ independently by observer.
        bank = state.clues
        routes = bank.play_routes
        masks = bank.prompt_waits.required_masks
        windows = window_words.Windows(shared.words, masks, jnp.zeros(routes.alive.shape, jnp.uint32))
        labels = shared.sources.astype(jnp.uint32)
        waits = prompt_waits.CurrentSources((jnp.uint32(1) << labels) >> 1)
        result = GroupGeometry(
            windows, shared.focus_position, shared.focus_public, shared.reader_bits,
            shared.supplier_bits, record_program.prepare(routes), waits)
        if not workers.parallel_tiles():
            return result
        return result._replace(readings=reading_masks(result, bank.save_routes.masks))

    paired = history.valid & (history.giver == jnp.argmax(acting, -1))
    return jax.lax.cond(paired.all(), refresh, lambda: prepare(state, observer_ids))
