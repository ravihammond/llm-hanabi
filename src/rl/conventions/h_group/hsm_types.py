# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Define the arrays and records passed between H-Group calculations.

Keep convention memory between real actions in HSMState and temporary
calculation facts in the other records. Create state through HSM.initialize
and use replace to make updated Flax records. Logical candidate count/index
updates use candidate_storage.update to preserve their packed representation.
Identity masks use one uint32
bit per color and rank, ordered by color with five zero-based ranks each. A
stable card ID stays with a card when its hand slot moves; a seat ID
identifies a physical player. Views normally start with game and
interpretation dimensions; action checks combine game, action, and
interpretation into one row dimension.
"""

from __future__ import annotations

import enum
from typing import NamedTuple

from flax import struct
import jax
import jax.numpy as jnp

from rl.conventions.h_group import candidate_storage

MAX_CARDS = 50
NUM_IDENTITIES = 25
MAX_PREREQUISITES = 4
MAX_OBSERVER_VARIANTS = 32
MAX_GOOD_TOUCH_FACTS = 64
MAX_CONNECTION_LANES = 5
IDENTITY_INDEX = jnp.arange(NUM_IDENTITIES, dtype=jnp.int32)
IDENTITY_BITS = jnp.left_shift(
    jnp.uint32(1), IDENTITY_INDEX.astype(jnp.uint32)
)
IDENTITY_COLORS = IDENTITY_INDEX // 5
IDENTITY_RANKS = IDENTITY_INDEX % 5
IDENTITY_COPY_COUNTS = jnp.asarray([3, 2, 2, 2, 1] * 5, dtype=jnp.int8)
FULL_IDENTITY_MASK = jnp.bitwise_or.reduce(IDENTITY_BITS)


class ActionKind(enum.IntEnum):
    """Name the four kinds of Hanabi action checked by the HSM.

    Use these values after decoding an action ID to distinguish discard,
    play, color clue, and rank clue. NOOP has no separate kind here; the
    action's active flag keeps inactive entries out of the rule checks.
    """

    DISCARD = 0
    PLAY = 1
    REVEAL_COLOR = 2
    REVEAL_RANK = 3


class CardZone(enum.IntEnum):
    """Name a card's location according to the public game history.

    Label a stable card ID as not yet dealt, in a hand, discarded, or
    successfully played. These labels describe the card's location during a
    calculation and are not stored as guesses about its identity.
    """

    UNBORN = 0
    HAND = 1
    DISCARD = 2
    FIREWORK = 3


class EvidenceKind(enum.IntEnum):
    """Separate retained identity knowledge from positive useful-copy evidence."""

    IDENTITY_ONLY = 0
    WEAK_POSITIVE = 1
    STRONG_POSITIVE = 2


class RouteKind(enum.IntEnum):
    """Name the meaning attached to a saved H-Group Route.

    Describe a Route's focus-card meaning and any plays that must happen
    first. These values distinguish Save, Play, Prompt, and Finesse.
    Route kind bytes also store identity-only retirement flags; final kinds
    additionally hold Save reasons. Read the original kind through ROUTE_KIND_MASK.
    """

    NONE = 0
    SAVE = 1
    PLAY = 2
    PROMPT = 3
    FINESSE = 4
    CONDITIONAL_FINESSE = 5


class CardNoteKind(enum.IntEnum):
    """Define the order of card-note entries in arrays and reports.

    Use each value to index the last dimension of a card-note mask array.
    Each entry lists possible card identities as bits; it is not a
    probability or a single true-or-false note.
    """

    GROUNDED = 0
    GOOD_TOUCH = 1
    PLAY = 2
    PROMPT = 3
    FINESSE = 4
    FIVE_SAVE = 5
    TWO_SAVE = 6
    CRITICAL_SAVE = 7
    TRASH = 8
    DUPLICATED = 9


NUM_CARD_NOTES = len(CardNoteKind)
ROUTE_KIND_MASK = 0b00000111
ROUTE_IDENTITY_ONLY_FLAG = 0b01000000
SAVE_FIVE_FLAG = 0b00001000
SAVE_TWO_FLAG = 0b00010000
SAVE_CRITICAL_FLAG = 0b00100000
SAVE_REASON_MASK = SAVE_FIVE_FLAG | SAVE_TWO_FLAG | SAVE_CRITICAL_FLAG
assert max(RouteKind) <= ROUTE_KIND_MASK
assert (
    int(RouteKind.SAVE) | SAVE_REASON_MASK | ROUTE_IDENTITY_ONLY_FLAG
) <= jnp.iinfo(jnp.int8).max
ROUTE_PRIORITY_TABLE = jnp.asarray([0, 1, 2, 4, 3, 0], dtype=jnp.int8)
ROUTE_EXPECTS_PLAY_TABLE = jnp.asarray(
    [False, False, True, True, True, False], dtype=jnp.bool_
)
ROUTE_IS_SAVE_TABLE = jnp.asarray(
    [False, True, False, False, False, False], dtype=jnp.bool_
)


@struct.dataclass
class HSMState:
    """Store fixed-size H-Group memory between real actions.

    Keep current hands, possible observer interpretations, Good Touch facts,
    and Routes in an immutable Flax record that JAX can pass through
    compiled calls. Every array starts with a game dimension. Hands add
    player and slot dimensions; interpretations add MAX_OBSERVER_VARIANTS
    and Good Touch facts add MAX_GOOD_TOUCH_FACTS. Route arrays add the
    configured Route count, then MAX_PREREQUISITES for stages and hand size
    for candidate lists. Membership masks use one uint32 bit per saved
    interpretation; zero marks an unused fact or Route.

    Attributes:
        hand_card_ids: Card IDs by game, owner, and slot; -1 means no card.
        variant_outer: Observer seat by game and interpretation; -1 is
            unused.
        variant_guard_masks: Allowed identities for each observer-hand slot,
            by game and interpretation.
        early_game_active: Whether the public Early Game phase is still
            active. An accepted discard of a literally unclued card ends it.
        good_touch_card_id: Card ID for each stored Good Touch fact.
        good_touch_identity_mask: Retained identities, including identities
            whose useful roles have expired.
        good_touch_variant_bits: Interpretations that use each Good Touch
            fact, with one bit per interpretation.
        good_touch_evidence_kind: One-byte EvidenceKind separating identity
            restrictions, positive meanings, and strong useful-copy guarantees.
        relation_words: Compact identity clauses [B, 50 * (P - 1), 4], indexed
            by original physical removal and receiving observer. Clauses retain
            stable source cards independently of positive convention roles.
            Count bundles share one cohort across up to four unary requirements.
            Shared coverage preserves the original supplier cohort across hands,
            allowing later actor queries to condition their own visibility.
        route_variant_bits: Interpretations that use each Route, one bit
            each.
        route_focus_card_id: Focus-card ID for each Route.
        route_group_id: Shared clue-group ID; -1 means an independent record.
        route_identity_mask: Possible focus identities for each Route.
        route_final_kind: Final meaning with Save reasons and identity-only
            retirement in separate bits.
        route_candidate_card_ids: Ordered supplier card IDs by Route, stage,
            and candidate.
        route_candidate_bounds: Packed count and live index, using three bits
            each per Route stage. Read-only properties expose decoded values.
        route_candidate_counts: Decoded original candidate counts per stage.
        route_candidate_indices: Decoded first candidate still to try per stage.
        route_candidate_eligibility: Five candidate eligibility bits per stage,
            retaining original positions when another clue replaces a role.
        route_constraint_unavailable: Original public unavailable identities,
            original Prompt-stage flags, and the frozen-constraint marker.
        route_constraint_starts: Original three-bit stage starts followed by
            four established-stage membership bits.
        route_prerequisite_identity_masks: Identity needed at each Route
            stage.
        route_prerequisite_kinds: Original supplier meaning with an optional
            identity-only retirement flag in the same byte.
        route_prerequisite_owners: Player seat responsible for each stage.
        route_prerequisite_count: Number of plays needed before each focus.
        route_cursor: Current stage index. Reaching the stage count means
            the focus is ready.
        capacity_overflow: Whether storage ran out for this game. Once true,
            it stays true until reset.
    """

    hand_card_ids: jax.Array
    variant_outer: jax.Array
    variant_guard_masks: jax.Array
    early_game_active: jax.Array
    good_touch_card_id: jax.Array
    good_touch_identity_mask: jax.Array
    good_touch_variant_bits: jax.Array
    good_touch_evidence_kind: jax.Array
    relation_words: jax.Array
    route_variant_bits: jax.Array
    route_focus_card_id: jax.Array
    route_group_id: jax.Array
    route_identity_mask: jax.Array
    route_final_kind: jax.Array
    route_candidate_card_ids: jax.Array
    route_candidate_bounds: jax.Array
    route_candidate_eligibility: jax.Array
    route_constraint_unavailable: jax.Array
    route_constraint_starts: jax.Array
    route_prerequisite_identity_masks: jax.Array
    route_prerequisite_kinds: jax.Array
    route_prerequisite_owners: jax.Array
    route_prerequisite_count: jax.Array
    route_cursor: jax.Array
    capacity_overflow: jax.Array

    @property
    def route_candidate_counts(self):
        """Read original candidate counts without materializing persistent arrays.

        Returns:
            Int8 counts on the original game, Route, and prerequisite axes.
        """
        # The logical interface preserves every original candidate window.
        return candidate_storage.counts(self.route_candidate_bounds)

    @property
    def route_candidate_indices(self):
        """Read current candidate indices from the same compact stored bounds.

        Returns:
            Int8 indices on the original game, Route, and prerequisite axes.
        """
        # Live progress remains independent of the separately frozen prefix start.
        return candidate_storage.indices(self.route_candidate_bounds)


class OwnerGrounding(NamedTuple):
    """Store possible hidden-card assignments for each modeled owner.

    Index assignments by game, interpretation, and modeled owner first. Card
    arrays add one position per card in the hidden hands; copy-count arrays
    add 25 identity entries. Each matching gives one possible identity per
    present card while respecting copy limits. Its entries are identity
    numbers, with -1 for unmatched cards, rather than identity masks.

    Attributes:
        domains: Allowed identity bits for each card in the hidden hands.
        valid: Which hidden-card positions contain a card.
        capacities: Physical copies available for each identity.
        feasible: Whether all present cards can be assigned identities
            together.
        matching: One such assignment, with -1 for unmatched positions.
        promised: Cards that must also count as useful copies.
        promise_capacities: Maximum useful copies allowed for each identity.
        promise_minimums: Useful copies required by saved supplier groups.
        stable_promised: Useful-card flags on stable IDs in this joint frame.
    """

    domains: jax.Array
    valid: jax.Array
    capacities: jax.Array
    feasible: jax.Array
    matching: jax.Array
    promised: jax.Array
    promise_capacities: jax.Array
    promise_minimums: jax.Array
    stable_promised: jax.Array


@struct.dataclass
class GroundingProgram:
    """Share retained constraints across temporary matching queries.

    Attributes:
        state: Original game bank; queries select existing membership bits.
        physical: Exact hand masks, used only outside each query's hidden hands.
        unreachable: Publicly unusable identity masks, one per game.
    """

    state: HSMState
    physical: jax.Array
    unreachable: jax.Array


@struct.dataclass
class GroundingContext:
    """Keep the card assignments reused when checking possible actions.

    Keep separate assignment data for the subject, outer observer, and clue
    recipient. Each assignment covers the outer observer and the named
    player, using one hand when they are the same seat. Each stores identity
    masks, present-card flags, matching, and promise flags per hidden card,
    plus copy counts per identity. Feasibility has no card dimension. This
    immutable Flax record can pass through JAX calls. Original views start
    with game and interpretation dimensions and keep all modeled owners in
    owners; action checks flatten those dimensions with the action dimension
    and set owners to None.

    Attributes:
        subject_domains: Possible identity bits per card in the subject's
            assignment.
        subject_valid: Present-card flags for those positions.
        subject_capacities: Physical copies available per identity to the
            subject.
        subject_feasible: Whether the subject's cards can be assigned
            together.
        subject_matching: One possible identity per subject-card position.
        subject_promised: Subject cards that must count as useful copies.
        subject_promise_capacities: Maximum useful copies per identity for
            the subject's assignment.
        subject_promise_minimums: Required useful copies per identity for
            it.
        observer_domains: Possible identity bits per card in the observer's
            assignment.
        observer_valid: Present-card flags for those positions.
        observer_capacities: Physical copies available per identity to the
            observer.
        observer_feasible: Whether the observer's cards can be assigned
            together.
        observer_matching: One possible identity per observer-card position.
        observer_promised: Observer cards that must count as useful copies.
        observer_promise_capacities: Maximum useful copies per identity for
            the observer's assignment.
        observer_promise_minimums: Required useful copies per identity for
            it.
        recipient_domains: Possible identity bits per card in the
            recipient's assignment.
        recipient_valid: Present-card flags for those positions.
        recipient_capacities: Physical copies available per identity to the
            recipient.
        recipient_feasible: Whether the recipient's cards can be assigned
            together.
        recipient_matching: One possible identity per recipient-card
            position.
        recipient_promised: Recipient cards that must count as useful
            copies.
        recipient_promise_capacities: Maximum useful copies per identity for
            the recipient's assignment.
        recipient_promise_minimums: Required useful copies per identity for
            it.
        stable_promised: Useful-promise flags indexed by stable card ID for the
            selected recipient's joint frame.
        owners: All modeled-owner assignments before action expansion, or
            None after the needed assignments have been selected.
        program: Shared original constraints, never expanded across actions.
        query_coordinates: Original game/variant indices for each matching row.
    """

    subject_domains: jax.Array
    subject_valid: jax.Array
    subject_capacities: jax.Array
    subject_feasible: jax.Array
    subject_matching: jax.Array
    subject_promised: jax.Array
    subject_promise_capacities: jax.Array
    subject_promise_minimums: jax.Array
    observer_domains: jax.Array
    observer_valid: jax.Array
    observer_capacities: jax.Array
    observer_feasible: jax.Array
    observer_matching: jax.Array
    observer_promised: jax.Array
    observer_promise_capacities: jax.Array
    observer_promise_minimums: jax.Array
    recipient_domains: jax.Array
    recipient_valid: jax.Array
    recipient_capacities: jax.Array
    recipient_feasible: jax.Array
    recipient_matching: jax.Array
    recipient_promised: jax.Array
    recipient_promise_capacities: jax.Array
    recipient_promise_minimums: jax.Array
    stable_promised: jax.Array
    owners: OwnerGrounding | None
    program: GroundingProgram | None = None
    query_coordinates: jax.Array | None = None


class ClueMeaningValidity(NamedTuple):
    """Distinguish rejected meanings from incomplete conditional proof.

    Attributes:
        valid: Whether each queried observer retains a complete clue meaning.
        capacity_overflow: Whether that observer's proof exceeded its bound.
    """

    valid: jax.Array
    capacity_overflow: jax.Array


@struct.dataclass
class CluePromiseProjection:
    """Store possible hand restrictions and meanings after one clue.

    Keep the results of checking a clue before any new interpretation or
    Route is saved. This immutable Flax record starts with flattened action
    rows. Candidate restrictions add a meaning-group dimension; hand
    restrictions and recipient masks also add hand slots. The feasibility
    fields say which card assignments remain possible.

    Attributes:
        guards: Allowed identities for observer-hand slots in each candidate
            or kept child interpretation.
        valid: Meaning groups whose cards have a possible joint assignment.
        identity_filters: Allowed focus identities per meaning group.
            Unconditional alternatives share their union in every viewpoint.
        literal_guards: Observer-hand possibilities after applying the clue
            alone.
        literal_feasible: Whether those possibilities allow a complete
            assignment.
        observer_applies: Whether the clue recipient is the outer observer.
        recipient_masks: Recipient-hand possibilities after the literal
            clue.
        recipient_feasible: Whether those cards have a complete assignment.
        touch_identity_masks: Positive identities retained by new touches, by
            observer, meaning group, and hand slot.
        touch_requires_useful_copy: Useful-copy guarantees on those same touch
            coordinates, separate from positive identity information.
        good_touch_trusted: Whether every giver interpretation accepts Good
            Touch.
        good_touch_feasible: Whether Good Touch by itself allows an
            assignment.
        capacity_overflow: Whether a required conditional repair was incomplete.
        unconditional_masks: Accepted immediate Play and Save identities [N].
        connection_masks: Accepted identities for each connection plan [N, L].
    """

    guards: jax.Array
    valid: jax.Array
    identity_filters: jax.Array
    literal_guards: jax.Array
    literal_feasible: jax.Array
    observer_applies: jax.Array
    recipient_masks: jax.Array
    recipient_feasible: jax.Array
    touch_identity_masks: jax.Array
    touch_requires_useful_copy: jax.Array
    good_touch_trusted: jax.Array
    good_touch_feasible: jax.Array
    capacity_overflow: jax.Array
    unconditional_masks: jax.Array
    connection_masks: jax.Array


@struct.dataclass
class CardNoteProjection:
    """Store card notes and the supporting facts used by H-Group checks.

    Keep note masks, immediate Play/Prompt/Finesse readiness, and
    comparisons made without each card's own meaning. This immutable Flax
    record normally uses [games, variants, players, hand_size] card
    dimensions. Action views combine their leading dimensions into rows.
    Notes add a CardNoteKind dimension; readiness adds Play, Prompt, and
    Finesse in that order. The other card masks add no note dimension, and
    identity sets use uint32 bits.

    Attributes:
        lanes: Separate identity arrays in CardNoteKind order, allowing compiled
            consumers to retain only the working meanings they actually read.
        masks: Possible note identities by game, interpretation, owner,
            slot, and note kind.
        ready_masks: Identities ready for Play, Prompt, and Finesse, in that
            order.
        redundancy_possible_masks: Possible identities after removing each
            target card's own meanings.
        redundancy_useful_masks: Identities that could supply another useful
            copy in those same comparisons.
        supported_positive_masks: Positive support before per-variant category
            filtering; None is accepted for manually constructed views.
        established_live: Strong live roles proved in every compatible complete
            choice, on the card axes; None means no such certificate is supplied.
    """

    lanes: tuple[jax.Array, ...]
    ready_masks: jax.Array
    redundancy_possible_masks: jax.Array
    redundancy_useful_masks: jax.Array
    supported_positive_masks: jax.Array | None = None
    established_live: jax.Array | None = None

    @property
    def masks(self) -> jax.Array:
        """Return every meaning in the canonical card-note array.

        Returns:
            Complete identity masks with CardNoteKind on the final dimension.
        """
        # Reporting receives every lane in its original order from the same facts.
        return jnp.stack(self.lanes, axis=-1)


@struct.dataclass
class PromiseProjection:
    """Store card restrictions collected from saved H-Group meanings.

    Keep the raw promises before applying observer-hand restrictions. This
    immutable Flax record normally has [games, variants, owners, hand_slots]
    card dimensions; omitted-target batches can add leading dimensions.
    Identity sets are uint32 masks, promised is Boolean, and
    promise_minimums uses [games, variants, 25] copy counts. reason_masks
    adds a CardNoteKind dimension to the hand dimensions.

    Attributes:
        local_masks: Identities allowed by every saved meaning for each
            card.
        promised: Cards that must count as useful copies.
        prompt_eligible_masks: Identities each card may supply after
            applying the saved supplier-group restrictions.
        promise_minimums: Minimum useful-copy counts needed by those groups.
        reason_masks: Identity masks for each note kind, before checking
            current card possibilities.
        play_ready_masks: Final Play focus identities whose earlier steps
            are complete.
    """

    local_masks: jax.Array
    promised: jax.Array
    prompt_eligible_masks: jax.Array
    promise_minimums: jax.Array
    reason_masks: jax.Array
    play_ready_masks: jax.Array


@struct.dataclass
class ConditionalFinesseProjection:
    """Keep each possible response paired with the card it waits for.

    Attributes:
        card_ids: Responder Stable Card IDs [B, V, P, R], or -1 when absent.
        identity_masks: Conditional identities on the same axes, or zero.
        blocker_card_ids: Earlier responder Stable Card IDs on the same axes.
    """

    card_ids: jax.Array
    identity_masks: jax.Array
    blocker_card_ids: jax.Array


@struct.dataclass
class BeliefProjection:
    """Store card possibilities and notes for the current views.

    Keep literal card possibilities separate from possibilities that also
    rely on conventions. Literal results remain available if convention
    interpretations fail. This immutable Flax record also keeps current
    Route candidate indices and temporary card assignments for later action
    checks; it does not save those assignments in HSMState.

    Attributes:
        observer_identity_masks: Stable-card possibilities hiding only the
            outer observer's hand, for preparing other modeled viewpoints.
        subject_identity_masks: Possible identities from the actor's view,
            indexed by stable card ID.
        grounded_masks: Literal and physical-copy possibilities by
            interpretation, owner, and hand slot.
        semantic_identity_masks: Possibilities after applying trusted
            H-Group meanings, on the same hand positions.
        literal_grounded_masks: Literal possibilities kept even when
            convention interpretations fail.
        literal_trash_masks: Public or literal Trash kept independently of
            convention meanings.
        effective_route_indices: First supported candidate for each
            interpretation and saved Route.
        card_notes: Current meanings, ready responses, and duplicate-card
            checks.
        conditional_finesses: Paired conditional responders and blockers.
        variant_feasible: Whether each saved observer interpretation has a
            complete card assignment.
        grounding: Temporary assignments reused when checking actions.
        capacity_overflow: Conditional repair exhaustion per observer variant.
        observation_masks: Optional observer-established finesse masks [B,V,P,H].
    """

    observer_identity_masks: jax.Array
    subject_identity_masks: jax.Array
    grounded_masks: jax.Array
    semantic_identity_masks: jax.Array
    literal_grounded_masks: jax.Array
    literal_trash_masks: jax.Array
    effective_route_indices: jax.Array
    card_notes: CardNoteProjection
    conditional_finesses: ConditionalFinesseProjection
    variant_feasible: jax.Array
    grounding: GroundingContext
    capacity_overflow: jax.Array

    observation_masks: jax.Array | None = None


@struct.dataclass
class SafeProjection:
    """Keep the game facts an observer and modeled player may use.

    Keep visible cards, allowed hidden-card identities, public board facts,
    and H-Group notes together in an immutable Flax record. Original views
    start with game and interpretation dimensions; action checks combine
    game, action, and interpretation into rows. Hand arrays add player and
    slot dimensions, while stable-card arrays add MAX_CARDS. All fields must
    describe the same rows.

    Attributes:
        outer_observer: Seat whose hand possibilities this interpretation
            describes.
        subject_player: Acting seat modeled within that observer's view.
        variant_index: Saved interpretation index before adding action rows.
        variant_live: Whether the observer's cards still have a complete
            assignment.
        variant_active: Whether both observer and subject assignments remain
            possible.
        hand_card_ids: Current card IDs by game, owner, and slot; -1 is
            absent.
        chop_slots: Lowest occupied, literally unclued slot, or hand size
            when there is none.
        observer_identity_masks: Stable-card possibilities hiding only the
            outer observer's hand, before choosing a modeled player.
        subject_identity_masks: Possible identities from the actor's view,
            indexed by stable card ID.
        grounded_masks: Literal and physical-copy possibilities by
            interpretation, owner, and slot.
        semantic_identity_masks: Possibilities after trusted H-Group
            meanings, on the same hand positions.
        literal_grounded_masks: Literal possibilities kept independently of
            convention interpretations.
        literal_trash_masks: Public or literal Trash independent of
            conventions.
        effective_route_indices: First supported candidate for each
            interpretation and Route.
        gotten: Cards touched by literal clues or protected by saved Finesse
            meanings, indexed by stable card ID.
        card_notes: Current meanings, ready responses, and duplicate-card
            checks.
        conditional_finesses: Paired conditional responders and blockers.
        early_game: Public Early Game flag repeated across interpretation
            rows.
        route_slots_available: Unused Route entries in each game.
        good_touch_slots_available: Unused Good Touch entries in each game.
        capacity_overflow: Whether the HSM ran out of storage for a game's
            convention state.
        public_fireworks: Played height of each of the five colors.
        public_discards: Discarded-copy counts for each identity.
        public_tokens: Available clue tokens.
        grounding: Temporary card assignments reused by action checks.
        observation_masks: Optional observer certainty, separate from owner notes.
    """

    outer_observer: jax.Array
    subject_player: jax.Array
    variant_index: jax.Array
    variant_live: jax.Array
    variant_active: jax.Array
    hand_card_ids: jax.Array
    chop_slots: jax.Array
    observer_identity_masks: jax.Array
    subject_identity_masks: jax.Array
    grounded_masks: jax.Array
    semantic_identity_masks: jax.Array
    literal_grounded_masks: jax.Array
    literal_trash_masks: jax.Array
    effective_route_indices: jax.Array
    gotten: jax.Array
    card_notes: CardNoteProjection
    conditional_finesses: ConditionalFinesseProjection
    early_game: jax.Array
    route_slots_available: jax.Array
    good_touch_slots_available: jax.Array
    capacity_overflow: jax.Array
    public_fireworks: jax.Array
    public_discards: jax.Array
    public_tokens: jax.Array
    grounding: GroundingContext
    observation_masks: jax.Array | None = None


@struct.dataclass
class GoodTouchClueGeometry:
    """Store the recipient cards and literal touches for a clue.

    Keep the recipient's hand slots, touched cards, focus, and allowed
    identities together. Allow extra query axes so several clues can share the
    same leading rows. Use this immutable Flax JAX pytree to return changed
    fields as another value.

    Attributes:
        valid: Active legal clue flags shaped [T, ...], requiring an occupied
            touch.
        target_player: Recipient seats on the clue coordinates; -1 for
            non-clues.
        card_ids: Recipient Stable Card IDs shaped [T, ..., H], -1 for absent
            slots.
        source_identity_masks: Actor-frame masks after literal restrictions,
            with the same hand shape as card_ids.
        recipient_identity_masks: Modeled-recipient masks after those
            restrictions, with the same hand shape.
        touched: Occupied slots touched by the clue, shaped [T, ..., H].
        newly_touched: Touched slots lacking prior literal or Finesse
            protection, with the same hand shape.
        focus_slot: Focus slot on clue coordinates, -1 when absent.
        clue_identity_mask: Packed matching color/rank identities per clue.
    """

    valid: jax.Array
    target_player: jax.Array
    card_ids: jax.Array
    source_identity_masks: jax.Array
    recipient_identity_masks: jax.Array
    touched: jax.Array
    newly_touched: jax.Array
    focus_slot: jax.Array
    clue_identity_mask: jax.Array


@struct.dataclass
class ClueEvidence:
    """Store one clue's reusable literal geometry without solving another frame.

    Attributes:
        geometry: Recipient touches and original safe identity restrictions.
        literal_hand_restrictions: Allowed identities [rows, players, slots],
            unrestricted outside the active clue's occupied recipient hand.
    """

    geometry: GoodTouchClueGeometry
    literal_hand_restrictions: jax.Array


@struct.dataclass
class PreAction:
    """Keep the selected action and player-safe facts used by a rule check.

    Keep one flattened row per action interpretation in an immutable Flax
    record. Scalar action fields use [rows], touched_card_mask adds
    MAX_CARDS, and view uses the same rows. Decoded values can remain in
    inactive rows, so rule checks must honor active.

    Attributes:
        view: Player-safe facts for this action and interpretation.
        active: Whether the action is legal and its observer view is
            possible.
        actor: Acting seat for each row.
        action_kind: Discard, play, color clue, or rank clue.
        card_id: Selected stable card ID, or -1 for a clue.
        target_player: Recipient seat, or -1 for a non-clue action.
        clue_value: Zero-based color or rank, or -1 for a non-clue action.
        clue_is_color: Whether the action reveals a color.
        touched_card_mask: Cards touched by the clue, indexed by stable card
            ID.
        focus_card_id: Focus-card ID, or -1 when there is none.
        focus_visible_identity_mask: Focus identities possible in the
            actor's view and consistent with the literal clue.
        clue_evidence: Prepared literal facts, absent for card-only preparation.
    """

    view: SafeProjection
    active: jax.Array
    actor: jax.Array
    action_kind: jax.Array
    card_id: jax.Array
    target_player: jax.Array
    clue_value: jax.Array
    clue_is_color: jax.Array
    touched_card_mask: jax.Array
    focus_card_id: jax.Array
    focus_visible_identity_mask: jax.Array
    clue_evidence: ClueEvidence | None = None


@struct.dataclass
class PublicTransition:
    """Record the public changes made by one real game action.

    Keep one row per selected game transition in an immutable Flax record.
    Scalar facts use [games]; hands and literal identity masks add player
    and slot dimensions. The accepted flag tells H-Group updates whether to
    apply the action, while inactive rows may still contain values from the
    game engine's after-state.

    Attributes:
        accepted: Whether a real non-reset action updates this game.
        next_player: Seat acting after the game-engine step.
        next_hand_card_ids: Hands after removal, slot movement, and any
            draw.
        owner_identity_masks: Owners' literal card possibilities after the
            action.
        removed_card_id: Card ID revealed by a play or discard, or -1.
        removed_slot: The removed card's old hand slot, or -1 for a clue.
        public_fireworks: Played height of each of the five colors.
        public_discards: Discarded-copy counts for each identity.
        public_tokens: Available clue tokens.
        terminal: Whether the game finished after this action.
        revealed_identity: Normalized identity number of the revealed card,
            or -1 when no card was revealed.
        play_successful: Whether the selected play increased the firework
            score.
        drawn_card_id: ID of the real drawn card, or -1 when no card was
            drawn.
        discarded_unclued: Whether an accepted discard removed a card with
            no positive literal clue.
        prior_owner_identity_masks: Public literal card knowledge before the
            action, without copy grounding or another observer's hidden cards.
    """

    accepted: jax.Array
    next_player: jax.Array
    next_hand_card_ids: jax.Array
    owner_identity_masks: jax.Array
    removed_card_id: jax.Array
    removed_slot: jax.Array
    public_fireworks: jax.Array
    public_discards: jax.Array
    public_tokens: jax.Array
    terminal: jax.Array
    revealed_identity: jax.Array
    play_successful: jax.Array
    drawn_card_id: jax.Array
    discarded_unclued: jax.Array
    prior_owner_identity_masks: jax.Array


class HSMClassification(NamedTuple):
    """Store Follow, Violation, and overflow flags for an action list.

    Store all fields as Boolean arrays shaped [games, actions]. Follow and
    Violation report the rule decision; overflow separately reports that the
    HSM cannot store the required convention state and may leave the
    decision unset.

    Attributes:
        follows: Whether each legal action follows the final H-Group
            decision.
        violations: Whether each legal action violates that decision.
        capacity_overflow: Whether the HSM lacks space to represent a game's
            convention state.
    """

    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array


class HSMUpdate(NamedTuple):
    """Keep the selected actions' rule results and updated HSM state.

    Keep the complete next HSMState for the game batch with one Boolean
    Follow, Violation, and overflow value per game. Games selected by
    reset_mask are initialized again instead of receiving the ordinary
    action update.

    Attributes:
        next_state: HSM state after the real action updates or selected
            resets.
        follows: Whether each legal selected action follows H-Group.
        violations: Whether each legal selected action violates H-Group.
        capacity_overflow: Whether the HSM lacks space to represent a game's
            convention state.
    """

    next_state: HSMState
    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array
