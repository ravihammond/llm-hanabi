# Copyright (c) 2025 Ravi Hammond
# SPDX-License-Identifier: MIT

"""Declare immutable knowledge carried by the replacement H-Group tracker.

Identity possibilities occupy the low 25 bits of a uint32 word. Stable card
IDs identify the original 50 physical cards independently of changing hand
slots. Every retained array begins with the independent-game batch axis.
"""

import enum

from flax import struct
import jax
import jax.numpy as jnp

from . import provenance

MAX_CARDS = 50
NUM_IDENTITIES = 25
MAX_CLUES = 64
MAX_PLAY_ROUTES = 5
MAX_SAVE_ROUTES = 5
MAX_STAGES = 4
MAX_CANDIDATES = 5
CANDIDATE_MEMBERSHIP_MASK = (1 << MAX_CANDIDATES) - 1
SUPPLIER_WITHDRAWN = 1 << MAX_CANDIDATES
FULL_IDENTITY_MASK = (1 << NUM_IDENTITIES) - 1


class CardNoteKind(enum.IntEnum):
    """Keep the canonical display order of packed card identity categories."""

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


@struct.dataclass
class ConditionalFinesseProjection:
    """Pair each displayed response identity with its original blocking card.

    Attributes:
        card_ids: Stable responder IDs [B, P, H, P, H], otherwise -1.
        identity_masks: Identity words on the same target/blocker axes.
        blocker_card_ids: Stable blocking IDs on those same axes, otherwise -1.
    """

    card_ids: jax.Array
    identity_masks: jax.Array
    blocker_card_ids: jax.Array


@struct.dataclass
class InitialRecords:
    """Hold the public card registry created from a fresh authority state.

    Attributes:
        hand_card_ids: int32 IDs [B, P, H] in player-major deal order.
        literal_masks: uint32 literal identity possibilities [B, 50].
        literal_positive: Boolean positive literal clue flags [B, 50].
        revealed_identities: int32 public identities [B, 50], initially -1.
    """

    hand_card_ids: jax.Array
    literal_masks: jax.Array
    literal_positive: jax.Array
    revealed_identities: jax.Array


@struct.dataclass
class PublicClue:
    """Describe the public geometry of one selected clue per game.

    Attributes:
        giver: Original acting seats [B].
        target: Recipient seats [B].
        kind: Color (0) or rank (1) [B].
        value: Zero-based color or rank [B].
        identity_mask: uint32 identities described by the clue [B].
        recipient_card_ids: Original recipient hand IDs [B, H].
        touched: Boolean public positive touches [B, H].
        touched_card_ids: Original touched IDs [B, H], otherwise -1.
        active: Boolean actual legal clue flags [B].
    """

    giver: jax.Array
    target: jax.Array
    kind: jax.Array
    value: jax.Array
    identity_mask: jax.Array
    recipient_card_ids: jax.Array
    touched: jax.Array
    touched_card_ids: jax.Array
    active: jax.Array


@struct.dataclass
class PublicCardEvent:
    """Describe a revealed original card after the selected verdict is frozen.

    Attributes:
        actor: Acting seats [B].
        slot: Original selected slots [B], safely bounded for inactive lanes.
        card_id: Departing original stable IDs [B], or -1 for inactive lanes.
        identity: Publicly revealed identities [B], or -1 for inactive lanes.
        drawn_card_id: Fresh replacement IDs [B], or -1 without a real draw.
        active: Actual legal, nonterminal card removals [B].
        successful: Plays that advance the original public stack [B].
    """

    actor: jax.Array
    slot: jax.Array
    card_id: jax.Array
    identity: jax.Array
    drawn_card_id: jax.Array
    active: jax.Array
    successful: jax.Array


@struct.dataclass
class PlayRoutes:
    """Keep each original Play alternative and its ordered supplier stages.

    Prefix axes are [B, O] for an incoming plan and [B, O, G] for retained
    groups. L denotes five Play alternatives, S four stages, and C five original
    candidates. Save alternatives have no supplier stages and remain separate.

    Attributes:
        identities: Original focus identity [..., L], or -1 for an unused lane.
        alive: Original alternatives still compatible with public evidence.
        evidence_allowed: Frozen permission to establish connector evidence.
        retired: Focus-role retirement, separate from identity compatibility.
        record_ids: Stable original-geometry equivalence labels [..., L].
        stage_identity_masks: Required identity words [..., L, S].
        stage_roles: NONE/Play/Prompt/Finesse codes 0/1/2/3 [..., L, S].
        candidate_ids: Int8 original stable IDs [..., L, S, C], with -1 padding.
        candidate_enabled: Five membership bits and supplier-withdrawal bit 5
            [..., L, S]. Withdrawal clears the five membership bits.
        cursor: First remaining original response opportunity [..., L, S].
        done: Public fulfillment flags [..., L, S].
        conditional: Original response-window flags [..., L, S].
        stage_retired: Role retirement retaining identity relations [..., L, S].
        fulfilled_by: Int8 answering stable IDs [..., L, S], otherwise -1.
    """

    identities: jax.Array
    alive: jax.Array
    evidence_allowed: jax.Array
    retired: jax.Array
    record_ids: jax.Array
    stage_identity_masks: jax.Array
    stage_roles: jax.Array
    candidate_ids: jax.Array
    candidate_enabled: jax.Array
    cursor: jax.Array
    done: jax.Array
    conditional: jax.Array
    stage_retired: jax.Array
    fulfilled_by: jax.Array

    @property
    def supplier_withdrawn(self):
        """Read explicit correction separately from ordinary empty membership.

        Returns:
            Stages whose original supplier assumption has been withdrawn.
        """
        # A corrected response keeps its history without restricting old suppliers.
        return (self.candidate_enabled & SUPPLIER_WITHDRAWN) != 0

    @property
    def identity_masks(self):
        """Return one identity word per original route, with padding excluded.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Clamp before shifting so the unused -1 lane never becomes an identity.
        indices = jnp.maximum(self.identities, 0).astype(jnp.uint32)
        bits = jnp.left_shift(jnp.uint32(1), indices)
        return jnp.where(self.identities >= 0, bits, jnp.uint32(0))

    @property
    def masks(self):
        """Join retained identity alternatives without copying them into state.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Retirement changes duty; only incompatibility removes an identity.
        return provenance.union(jnp.where(self.alive, self.identity_masks, 0), -1)

    @property
    def active_masks(self):
        """Join unretired focus roles separately from retained identity evidence.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # A retired original route can still constrain its focus or suppliers.
        return provenance.union(
            jnp.where(self.alive & ~self.retired, self.identity_masks, 0), -1)


@struct.dataclass
class SaveRoutes:
    """Keep stage-free Save alternatives beside the same clue's Play routes.

    Prefix axes match PlayRoutes. A clue names at most five identities, and its
    Save classes are mutually exclusive for each identity. Record equivalence
    follows kind alone: every Save of one kind has the same empty prescription.

    Attributes:
        identities: Focus identities [..., 5], or -1 for unused alternatives.
        kinds: Named role indices Five Save (3), Two Save (4), Critical Save (5).
        alive: Original Save alternatives compatible with retained evidence.
        retired: Role retirement, independent of retained identity evidence.
    """

    identities: jax.Array
    kinds: jax.Array
    alive: jax.Array
    retired: jax.Array

    @property
    def identity_masks(self):
        """Return one identity word per original Save, excluding unused slots.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Unused alternatives carry no card identity and cannot enter a union.
        identities = jnp.maximum(self.identities, 0).astype(jnp.uint32)
        return jnp.where(self.identities >= 0,
                         jnp.left_shift(jnp.uint32(1), identities), jnp.uint32(0))

    @property
    def masks(self):
        """Join retained Save identities without combining their meanings.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Retirement ends the named duty while leaving the original restriction.
        return provenance.union(jnp.where(self.alive, self.identity_masks, 0), -1)

    @property
    def active_masks(self):
        """Join the identities whose original Save role is still active.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # This useful focus union grants no Play permission on its own.
        return provenance.union(
            jnp.where(self.alive & ~self.retired, self.identity_masks, 0), -1)


@struct.dataclass
class PromptWaits:
    """Retain independent outside plays used by original Prompt attempts.

    The supplier ledger is shared by every interpretation of one clue. Only
    required_masks has lane, stage and candidate axes; earlier delayed chains
    remain in their original records rather than being copied here.

    Attributes:
        card_ids: Original supplier IDs [..., C], with minus one for padding.
        source_masks: Independently guaranteed identity words [..., C].
        source_proof: Original identity and independence footprints [..., C, 2].
        required_masks: Outside predecessors per original attempt [..., L, S, K].
    """

    card_ids: jax.Array
    source_masks: jax.Array
    source_proof: jax.Array
    required_masks: jax.Array


@struct.dataclass
class ClueRecords:
    """Retain original clue geometry, receiver meanings, and trusted evidence.

    Attributes:
        count: Number of actual clues received [B], including rejected meanings.
        giver: Original acting seats [B, 64].
        target: Recipient seats [B, 64].
        kind: Color (0) or rank (1) [B, 64].
        value: Original clue values [B, 64].
        touched_card_ids: Original touched IDs [B, 64, H], otherwise -1.
        focus_card_ids: Observer-specific focus IDs [B, O, 64], otherwise -1.
        accepted: Original observer acceptance [B, O, 64].
        interpreted: Original receiver interpretation admission [B, O, 64].
        unresolved_focus_masks: Unrepresented receiver identities [B, O, 64].
        belief_retired: Superseded receiver focus meanings [B, O, 64].
        play_routes: Original Play alternatives and bounded supplier stages.
        save_routes: Original stage-free Five, Two and Critical Save alternatives.
        touch_masks: Retained touched-card identity restrictions [B, O, 64, H].
        touch_belief_masks: Modeled recipient touch interpretations [B, O, 64, H].
        touch_strength: Identity-only (0), weak (1), or strong (2) touch evidence.
        touch_dependencies: Original source cards in two uint32 words per touch.
        side_reserved_masks: Original completed-stack reservations [B, O, 64, H].
        side_reserved_dependencies: Original reservation sources [..., H, 2].
        prompt_waits: Original outside-play evidence shared within each clue.
    """

    count: jax.Array
    giver: jax.Array
    target: jax.Array
    kind: jax.Array
    value: jax.Array
    touched_card_ids: jax.Array
    focus_card_ids: jax.Array
    accepted: jax.Array
    interpreted: jax.Array
    unresolved_focus_masks: jax.Array
    belief_retired: jax.Array
    play_routes: PlayRoutes
    save_routes: SaveRoutes
    touch_masks: jax.Array
    touch_belief_masks: jax.Array
    touch_strength: jax.Array
    touch_dependencies: jax.Array
    side_reserved_masks: jax.Array
    side_reserved_dependencies: jax.Array
    prompt_waits: PromptWaits | None = None

    @property
    def play_masks(self):
        """Read the retained focus union from its original Play alternatives.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Existing compact readers consume a projection, not duplicate storage.
        return self.play_routes.masks

    @property
    def play_active_masks(self):
        """Read the live focus-role union without erasing retired evidence.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Keep role lifetime independent of the original identity restrictions.
        return self.play_routes.active_masks

    @property
    def focus_masks(self):
        """Join all original focus identities while retaining separate meanings.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Same-identity Play and Save remain distinct alternatives in their banks.
        return self.play_routes.masks | self.save_routes.masks

    @property
    def active_focus_masks(self):
        """Join useful focus identities without manufacturing Play readiness.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Both role families protect a useful copy until their own retirement.
        return self.play_routes.active_masks | self.save_routes.active_masks


@struct.dataclass
class FocusPlayFacts:
    """Retain one focus meaning's readiness without choosing its identity.

    Attributes:
        ready_masks: Focus identities permitted by their original ready readings.
        blocked_masks: Counterexamples from other waiting readings or Saves.
        waiting_masks: Optional Prompt or paired conditional Finesse readings.
    """

    ready_masks: jax.Array
    blocked_masks: jax.Array
    waiting_masks: jax.Array

    def restrict(self, identities):
        """Remove excluded identities from every part of the same meaning.

        Args:
            identities: Surviving identity words, broadcast to the card axes.

        Returns:
            The same packet restricted to the surviving possibilities.
        """
        # Keep blockers beside ready readings, so a later literal correction
        # can remove one without rebuilding any of the original inference.
        return jax.tree.map(lambda masks: masks & identities, self)


@struct.dataclass
class ReceiverOverlay:
    """Keep bounded receiver meanings separate from factual calculation inputs.

    Attributes:
        focus_domains: Currently supported receiver focus words [B, O, P, H].
        focus_roles: Play, Five, Two, and Critical Save words [B, O, P, H, 4].
        side_beliefs: Independently retained side positivity [B, O, P, H].
        withdrawn: Contradictory focus assumptions withdrawn locally [B, O, P, H].
        focus_plays: Ready, blocking, and optional waiting receiver interpretations.
        side_exclusions: Reversible current side reservations [B, O, P, H].
    """

    focus_domains: jax.Array
    focus_roles: jax.Array
    side_beliefs: jax.Array
    withdrawn: jax.Array
    focus_plays: FocusPlayFacts
    side_exclusions: jax.Array


@struct.dataclass
class ReadyFacts:
    """Cache the current boundary's observer-safe card deductions.

    Attributes:
        grounded_masks: uint32 possibilities [B, O, P, H], with both observer
            O and modeled owner P concealed from physical copy counting.
        support_masks: Identity possibilities after accepted convention evidence.
        good_touch_masks: Current useful interpretations in the owner's support.
        duplicated_masks: Identities with an independently supported useful copy.
        role_masks: Named Play, Prompt, Finesse, Five/Two/Critical Save masks.
        ready_masks: Currently ready Play, Prompt, and Finesse identity masks.
        condition_flags: Actual deferred-response conditions [B, O, P, H].
        useful_copy_guaranteed: Independent useful-copy promises [B, O, P, H].
        required_masks: Owner's guaranteed useful cohort identities [B, O, P].
        simplified: Scopes using physical knowledge at this boundary [B, O, P].
        focus_plays: Accepted focus interpretation words [B, O, P, H].
        receiver: Shared receiver overlay, or None for native component inputs.
    """

    grounded_masks: jax.Array
    support_masks: jax.Array
    good_touch_masks: jax.Array
    duplicated_masks: jax.Array
    role_masks: jax.Array
    ready_masks: jax.Array
    condition_flags: jax.Array
    useful_copy_guaranteed: jax.Array
    required_masks: jax.Array
    simplified: jax.Array
    focus_plays: FocusPlayFacts
    receiver: ReceiverOverlay | None = None


@struct.dataclass
class HSMState:
    """Retain knowledge between real authority transitions.

    Attributes:
        hand_card_ids: int32 original card IDs [B, P, H]; -1 marks empty slots.
        literal_masks: uint32 literal identity possibilities [B, 50].
        literal_positive: Boolean positive literal clue flags [B, 50].
        revealed_identities: int32 publicly revealed identities [B, 50], or -1.
        clues: Original public clue groups with separate observer meanings.
        ready: Deductions already prepared for the current public boundary.
        early_game: Observer-specific original Early Game flags [B, O].
        capacity_overflow: Boolean [B] storage failure, separate from inference.
        unresolved: Boolean [B] physical calculation failure. Contradictory
            convention scopes simplify without setting this operational flag.
    """

    hand_card_ids: jax.Array
    literal_masks: jax.Array
    literal_positive: jax.Array
    revealed_identities: jax.Array
    clues: ClueRecords
    ready: ReadyFacts
    early_game: jax.Array
    capacity_overflow: jax.Array
    unresolved: jax.Array


@struct.dataclass
class HSMClassification:
    """Return exactly the requested action verdicts to a caller.

    Attributes:
        follows: Trusted convention-following permission for each requested action.
        violations: Boolean established convention violation.
        capacity_overflow: Boolean failure to retain required records.
        unresolved: Boolean operational inability to establish a verdict.
    """

    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array
    unresolved: jax.Array


@struct.dataclass
class CluePlan:
    """Carry one selected clue's original verdict and observer interpretations.

    Attributes:
        giver: Original acting seats [B].
        target: Recipient seats [B].
        kind: Color (0) or rank (1) [B].
        value: Zero-based clue values [B].
        touched_card_ids: Public touched original IDs [B, H], otherwise -1.
        focus_card_ids: Observer-specific focus IDs [B, O], otherwise -1.
        accepted: Observer-specific accepted meaning flags [B, O].
        play_routes: Original Play alternatives with ordered supplier stages.
        save_routes: Original stage-free Save alternatives for the same clue.
        touch_masks: Accepted identity restrictions [B, O, H].
        touch_belief_masks: Modeled recipient touch interpretations [B, O, H].
        touch_strength: Evidence strength per touched card [B, O, H].
        touch_dependencies: Two original-card words per touch [B, O, H, 2].
        side_reserved_masks: Original completed-stack reservations [B, O, H].
        side_reserved_dependencies: Original reservation sources [B, O, H, 2].
        classification: Frozen actual giver classification, with fields [B].
        trusted_touch: Frozen giver clean-touch trust [B].
        interpreted: Receiver admission [B, O], or None to inherit accepted.
        unresolved_focus_masks: Unrepresented receiver identities [B, O], or
            None when native inputs declare no unresolved reading.
        prompt_waits: Original outside-play evidence for this selected clue.
    """

    giver: jax.Array
    target: jax.Array
    kind: jax.Array
    value: jax.Array
    touched_card_ids: jax.Array
    focus_card_ids: jax.Array
    accepted: jax.Array
    play_routes: PlayRoutes
    save_routes: SaveRoutes
    touch_masks: jax.Array
    touch_belief_masks: jax.Array
    touch_strength: jax.Array
    touch_dependencies: jax.Array
    side_reserved_masks: jax.Array
    side_reserved_dependencies: jax.Array
    classification: HSMClassification
    trusted_touch: jax.Array
    interpreted: jax.Array | None = None
    unresolved_focus_masks: jax.Array | None = None
    prompt_waits: PromptWaits | None = None

    @property
    def play_masks(self):
        """Read the selected plan's compatible Play identity union.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # The original routes remain the only stored source of this mask.
        return self.play_routes.masks

    @property
    def focus_masks(self):
        """Join accepted focus identities without merging Play and Save roles.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # Clue acceptance can rest on either meaning or their retained local OR.
        return self.play_routes.masks | self.save_routes.masks

    @property
    def active_focus_masks(self):
        """Expose the newly active useful focus union for shared touch readers.

        Returns:
            Projected identity words retaining the original leading record axes.
        """
        # The classifier still reads Play-only masks for actual play permission.
        return self.play_routes.active_masks | self.save_routes.active_masks


@struct.dataclass
class HSMUpdate:
    """Return the next ready boundary and the original selected verdict.

    Attributes:
        next_state: Immutable knowledge after the real public transition.
        follows: Boolean [B] original trusted convention-following permission.
        violations: Boolean [B] original established violation.
        capacity_overflow: Boolean [B] failure to retain required records.
        unresolved: Boolean [B] operational inability to establish a verdict.
    """

    next_state: HSMState
    follows: jax.Array
    violations: jax.Array
    capacity_overflow: jax.Array
    unresolved: jax.Array
