"""Deterministic physical replay spine for one HSM Archive Generation."""

from __future__ import annotations

from enum import IntEnum

import jax.numpy as jnp
from flax import struct

from .contract import (
    MAX_BOUNDARIES,
    MAX_CARDS,
    MAX_HAND_SIZE,
    MAX_PLAYERS,
    BoundaryZeroGame,
    CanonicalTransition,
    GroundedRepair,
    HSMEvaluationRequest,
    HSMResult,
    NULL_CARD_ID,
    NULL_PLAYER_ID,
    ActionKind,
)


class CardZone(IntEnum):
    """Physical locations occupied by born Stable Cards."""

    UNBORN = 0
    HAND = 1
    DISCARD = 2
    FIREWORK = 3


@struct.dataclass
class ReplayBoundaryRef:
    """Generation-scoped address of one persisted Replay Boundary."""

    generation_id: jnp.ndarray
    boundary: jnp.ndarray


@struct.dataclass
class ReplayBoundaryState:
    """Complete deterministic physical state at one Replay Boundary."""

    generation_id: jnp.ndarray
    boundary: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    terminal_life_exhausted: jnp.ndarray
    terminal_fireworks_complete: jnp.ndarray
    terminal_deck_exhausted: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_valid: jnp.ndarray
    card_identity: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner: jnp.ndarray
    card_slot: jnp.ndarray
    card_destination: jnp.ndarray


@struct.dataclass
class HSMArchiveState:
    """Fixed-shape physical history for one Archive Generation."""

    generation_id: jnp.ndarray
    num_players: jnp.ndarray
    hand_size: jnp.ndarray
    transition_count: jnp.ndarray
    card_count: jnp.ndarray
    boundary_valid: jnp.ndarray
    current_player: jnp.ndarray
    information_tokens: jnp.ndarray
    life_tokens: jnp.ndarray
    hand_card_ids: jnp.ndarray
    card_zone: jnp.ndarray
    card_owner: jnp.ndarray
    card_slot: jnp.ndarray
    card_destination: jnp.ndarray
    card_birth_boundary: jnp.ndarray
    card_birth_player: jnp.ndarray
    card_birth_slot: jnp.ndarray
    card_identity: jnp.ndarray
    draw_pile_identity: jnp.ndarray
    draw_count: jnp.ndarray
    draw_cursor: jnp.ndarray
    fireworks: jnp.ndarray
    discard_counts: jnp.ndarray
    terminal: jnp.ndarray
    final_turns_remaining: jnp.ndarray
    terminal_life_exhausted: jnp.ndarray
    terminal_fireworks_complete: jnp.ndarray
    terminal_deck_exhausted: jnp.ndarray
    transition_action_kind: jnp.ndarray
    transition_card_id: jnp.ndarray
    transition_target_player: jnp.ndarray
    transition_clue_value: jnp.ndarray
    transition_clue_is_color: jnp.ndarray
    transition_actor: jnp.ndarray
    revealed_identity: jnp.ndarray
    play_successful: jnp.ndarray
    drawn_card_id: jnp.ndarray
    touched_card_mask: jnp.ndarray
    focus_card_id: jnp.ndarray
    grounded_repair_valid: jnp.ndarray
    grounded_allowed_identity_mask: jnp.ndarray
    grounded_excluded_identity_mask: jnp.ndarray


class ArchiveReplaySpine:
    """Authority-neutral implementation of physical archive operations."""

    def initialize_archive(
        self,
        generation_id: jnp.ndarray,
        boundary_zero_game: BoundaryZeroGame,
    ) -> HSMArchiveState:
        """Validate and initialize Replay Boundary zero."""

        generation = int(generation_id)
        if generation == 0:
            raise ValueError("Archive Generation ID must be nonzero")

        num_players = int(boundary_zero_game.num_players)
        hand_size = int(boundary_zero_game.hand_size)
        expected_hand_size = 5 if num_players in (2, 3) else 4
        if num_players < 2 or num_players > MAX_PLAYERS:
            raise ValueError("standard Hanabi requires two to five players")
        if hand_size != expected_hand_size:
            raise ValueError(
                f"{num_players}-player standard Hanabi requires hand size "
                f"{expected_hand_size}"
            )
        first_player = int(boundary_zero_game.first_player)
        if first_player < 0 or first_player >= num_players:
            raise ValueError("first player must name a live seat")

        hand_valid = boundary_zero_game.initial_hand_valid
        hand_identity = boundary_zero_game.initial_hand_identity
        draw_valid = boundary_zero_game.draw_pile_valid
        draw_identity = boundary_zero_game.draw_pile_identity
        if hand_valid.shape != (MAX_PLAYERS, MAX_HAND_SIZE):
            raise ValueError("initial hand validity has the wrong fixed shape")
        if hand_identity.shape != (MAX_PLAYERS, MAX_HAND_SIZE):
            raise ValueError("initial hand identity has the wrong fixed shape")
        if draw_valid.shape != (MAX_CARDS,) or draw_identity.shape != (MAX_CARDS,):
            raise ValueError("draw pile has the wrong fixed shape")

        expected_hand_valid = jnp.zeros_like(hand_valid).at[
            :num_players, :hand_size
        ].set(True)
        if not bool(jnp.array_equal(hand_valid, expected_hand_valid)):
            raise ValueError("initial hands must be complete with canonical padding")
        draw_count = MAX_CARDS - num_players * hand_size
        expected_draw_valid = jnp.arange(MAX_CARDS) < draw_count
        if not bool(jnp.array_equal(draw_valid, expected_draw_valid)):
            raise ValueError("draw pile must be complete and canonically padded")
        if bool(jnp.any(jnp.logical_and(~hand_valid, hand_identity != 0))):
            raise ValueError("padded initial-hand identities must be zero")
        if bool(jnp.any(jnp.logical_and(~draw_valid, draw_identity != 0))):
            raise ValueError("padded draw-pile identities must be zero")

        all_identities = jnp.concatenate(
            (hand_identity[hand_valid], draw_identity[draw_valid])
        ).astype(jnp.int32)
        if bool(jnp.any((all_identities < 0) | (all_identities >= 25))):
            raise ValueError("physical card identity is outside standard Hanabi")
        expected_copies = jnp.tile(jnp.asarray((3, 2, 2, 2, 1)), 5)
        if not bool(
            jnp.array_equal(jnp.bincount(all_identities, length=25), expected_copies)
        ):
            raise ValueError("cards must form one complete standard-Hanabi deck")

        initial_card_count = num_players * hand_size
        initial_ids = jnp.arange(initial_card_count, dtype=jnp.int8).reshape(
            num_players, hand_size
        )
        hands = jnp.full(
            (MAX_BOUNDARIES, MAX_PLAYERS, MAX_HAND_SIZE),
            NULL_CARD_ID,
            dtype=jnp.int8,
        ).at[0, :num_players, :hand_size].set(initial_ids)
        zones = jnp.zeros((MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint8).at[
            0, :initial_card_count
        ].set(int(CardZone.HAND))
        owners = jnp.full(
            (MAX_BOUNDARIES, MAX_CARDS), NULL_PLAYER_ID, dtype=jnp.int8
        )
        slots = jnp.full(
            (MAX_BOUNDARIES, MAX_CARDS), -1, dtype=jnp.int8
        )
        birth_players = jnp.full((MAX_CARDS,), NULL_PLAYER_ID, dtype=jnp.int8)
        birth_slots = jnp.full((MAX_CARDS,), -1, dtype=jnp.int8)
        for player in range(num_players):
            start = player * hand_size
            stop = start + hand_size
            owners = owners.at[0, start:stop].set(player)
            slots = slots.at[0, start:stop].set(
                jnp.arange(hand_size, dtype=jnp.int8)
            )
            birth_players = birth_players.at[start:stop].set(player)
            birth_slots = birth_slots.at[start:stop].set(
                jnp.arange(hand_size, dtype=jnp.int8)
            )
        birth_boundary = jnp.full((MAX_CARDS,), -1, dtype=jnp.int16).at[
            :initial_card_count
        ].set(0)
        identities = jnp.zeros((MAX_CARDS,), dtype=jnp.uint8).at[
            :initial_card_count
        ].set(hand_identity[:num_players, :hand_size].reshape(-1))

        return HSMArchiveState(
            generation_id=jnp.asarray(generation, dtype=jnp.uint32),
            num_players=jnp.asarray(num_players, dtype=jnp.int8),
            hand_size=jnp.asarray(hand_size, dtype=jnp.int8),
            transition_count=jnp.asarray(0, dtype=jnp.int16),
            card_count=jnp.asarray(initial_card_count, dtype=jnp.int8),
            boundary_valid=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_).at[0].set(
                True
            ),
            current_player=jnp.full(
                (MAX_BOUNDARIES,), NULL_PLAYER_ID, dtype=jnp.int8
            ).at[0].set(first_player),
            information_tokens=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.int8).at[
                0
            ].set(8),
            life_tokens=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.int8).at[0].set(3),
            hand_card_ids=hands,
            card_zone=zones,
            card_owner=owners,
            card_slot=slots,
            card_destination=jnp.full(
                (MAX_BOUNDARIES, MAX_CARDS), -1, dtype=jnp.int8
            ),
            card_birth_boundary=birth_boundary,
            card_birth_player=birth_players,
            card_birth_slot=birth_slots,
            card_identity=identities,
            draw_pile_identity=draw_identity,
            draw_count=jnp.asarray(draw_count, dtype=jnp.int8),
            draw_cursor=jnp.asarray(0, dtype=jnp.int8),
            fireworks=jnp.zeros((MAX_BOUNDARIES, 5), dtype=jnp.int8),
            discard_counts=jnp.zeros(
                (MAX_BOUNDARIES, 25), dtype=jnp.int8
            ),
            terminal=jnp.zeros((MAX_BOUNDARIES,), dtype=jnp.bool_),
            final_turns_remaining=jnp.full(
                (MAX_BOUNDARIES,), -1, dtype=jnp.int8
            ),
            terminal_life_exhausted=jnp.zeros(
                (MAX_BOUNDARIES,), dtype=jnp.bool_
            ),
            terminal_fireworks_complete=jnp.zeros(
                (MAX_BOUNDARIES,), dtype=jnp.bool_
            ),
            terminal_deck_exhausted=jnp.zeros(
                (MAX_BOUNDARIES,), dtype=jnp.bool_
            ),
            transition_action_kind=jnp.zeros((MAX_BOUNDARIES - 1,), dtype=jnp.uint8),
            transition_card_id=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8
            ),
            transition_target_player=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_PLAYER_ID, dtype=jnp.int8
            ),
            transition_clue_value=jnp.full(
                (MAX_BOUNDARIES - 1,), -1, dtype=jnp.int8
            ),
            transition_clue_is_color=jnp.zeros(
                (MAX_BOUNDARIES - 1,), dtype=jnp.bool_
            ),
            transition_actor=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_PLAYER_ID, dtype=jnp.int8
            ),
            revealed_identity=jnp.full(
                (MAX_BOUNDARIES - 1,), -1, dtype=jnp.int8
            ),
            play_successful=jnp.zeros(
                (MAX_BOUNDARIES - 1,), dtype=jnp.bool_
            ),
            drawn_card_id=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8
            ),
            touched_card_mask=jnp.zeros(
                (MAX_BOUNDARIES - 1, MAX_CARDS), dtype=jnp.bool_
            ),
            focus_card_id=jnp.full(
                (MAX_BOUNDARIES - 1,), NULL_CARD_ID, dtype=jnp.int8
            ),
            grounded_repair_valid=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.bool_
            ),
            grounded_allowed_identity_mask=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint32
            ),
            grounded_excluded_identity_mask=jnp.zeros(
                (MAX_BOUNDARIES, MAX_CARDS), dtype=jnp.uint32
            ),
        )

    def replay_boundary(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
    ) -> ReplayBoundaryState:
        """Resolve one exact generation-scoped boundary without clamping."""

        if int(reference.generation_id) != int(archive.generation_id):
            raise ValueError("Archive Generation ID does not match the archive")
        boundary = int(reference.boundary)
        if boundary < 0 or boundary > int(archive.transition_count):
            raise ValueError("Replay Boundary is outside the recorded prefix")
        card_valid = (archive.card_birth_boundary >= 0) & (
            archive.card_birth_boundary <= boundary
        )
        return ReplayBoundaryState(
            generation_id=archive.generation_id,
            boundary=jnp.asarray(boundary, dtype=jnp.int16),
            current_player=archive.current_player[boundary],
            information_tokens=archive.information_tokens[boundary],
            life_tokens=archive.life_tokens[boundary],
            fireworks=archive.fireworks[boundary],
            discard_counts=archive.discard_counts[boundary],
            terminal=archive.terminal[boundary],
            final_turns_remaining=archive.final_turns_remaining[boundary],
            terminal_life_exhausted=archive.terminal_life_exhausted[boundary],
            terminal_fireworks_complete=archive.terminal_fireworks_complete[boundary],
            terminal_deck_exhausted=archive.terminal_deck_exhausted[boundary],
            hand_card_ids=archive.hand_card_ids[boundary],
            card_valid=card_valid,
            card_identity=jnp.where(card_valid, archive.card_identity, 0),
            card_zone=archive.card_zone[boundary],
            card_owner=archive.card_owner[boundary],
            card_slot=archive.card_slot[boundary],
            card_destination=archive.card_destination[boundary],
        )

    def record_transition(
        self, archive: HSMArchiveState, transition: CanonicalTransition
    ) -> HSMArchiveState:
        """Record one accepted transition."""

        index = int(archive.transition_count)
        if index >= MAX_BOUNDARIES - 1:
            raise ValueError("Canonical Transition capacity exhausted")
        if bool(archive.terminal[index]):
            raise ValueError("cannot append after a terminal Replay Boundary")

        kind = int(transition.action_kind)
        if kind in (int(ActionKind.REVEAL_COLOR), int(ActionKind.REVEAL_RANK)):
            return self._record_clue(archive, transition, index)
        if kind not in (int(ActionKind.DISCARD), int(ActionKind.PLAY)):
            raise ValueError("unsupported Canonical Transition action kind")
        if (
            int(transition.target_player) != NULL_PLAYER_ID
            or int(transition.clue_value) != -1
            or bool(transition.clue_is_color)
        ):
            raise ValueError("card transition contains noncanonical guarded fields")

        post = index + 1
        actor = int(archive.current_player[index])
        card_id = int(transition.card_id)
        if card_id < 0 or card_id >= int(archive.card_count):
            raise ValueError("action Stable Card ID has not been born")
        if int(archive.card_owner[index, card_id]) != actor:
            raise ValueError("action card is not in the acting seat")
        slot = int(archive.card_slot[index, card_id])
        if slot < 0:
            raise ValueError("action card is not in a live HSM Hand Slot")

        hands = archive.hand_card_ids.at[post].set(archive.hand_card_ids[index])
        row = archive.hand_card_ids[index, actor]
        compacted = jnp.concatenate(
            (row[:slot], row[slot + 1 :], jnp.asarray([NULL_CARD_ID], dtype=jnp.int8))
        )
        zones = archive.card_zone.at[post].set(archive.card_zone[index])
        owners = archive.card_owner.at[post].set(archive.card_owner[index])
        slots = archive.card_slot.at[post].set(archive.card_slot[index])
        destinations = archive.card_destination.at[post].set(
            archive.card_destination[index]
        )
        fireworks = archive.fireworks.at[post].set(archive.fireworks[index])
        discards = archive.discard_counts.at[post].set(archive.discard_counts[index])

        revealed = int(archive.card_identity[card_id])
        color, rank = divmod(revealed, 5)
        play_successful = kind == int(ActionKind.PLAY) and int(
            archive.fireworks[index, color]
        ) == rank
        destination = (
            rank if play_successful else int(jnp.sum(archive.discard_counts[index]))
        )
        destination_zone = CardZone.FIREWORK if play_successful else CardZone.DISCARD
        zones = zones.at[post, card_id].set(int(destination_zone))
        owners = owners.at[post, card_id].set(NULL_PLAYER_ID)
        slots = slots.at[post, card_id].set(-1)
        destinations = destinations.at[post, card_id].set(destination)
        if play_successful:
            fireworks = fireworks.at[post, color].add(1)
        else:
            discards = discards.at[post, revealed].add(1)

        draw_cursor = int(archive.draw_cursor)
        card_count = int(archive.card_count)
        drawn_card_id = NULL_CARD_ID
        identities = archive.card_identity
        birth_boundary = archive.card_birth_boundary
        birth_players = archive.card_birth_player
        birth_slots = archive.card_birth_slot
        if draw_cursor < int(archive.draw_count):
            drawn_card_id = card_count
            draw_slot = int(archive.hand_size) - 1
            compacted = compacted.at[draw_slot].set(drawn_card_id)
            identity = archive.draw_pile_identity[draw_cursor]
            identities = identities.at[drawn_card_id].set(identity)
            birth_boundary = birth_boundary.at[drawn_card_id].set(post)
            birth_players = birth_players.at[drawn_card_id].set(actor)
            birth_slots = birth_slots.at[drawn_card_id].set(draw_slot)
            zones = zones.at[post, drawn_card_id].set(int(CardZone.HAND))
            owners = owners.at[post, drawn_card_id].set(actor)
            slots = slots.at[post, drawn_card_id].set(draw_slot)
            card_count += 1
            draw_cursor += 1
        hands = hands.at[post, actor].set(compacted)

        for current_slot in range(int(archive.hand_size)):
            occupant = int(compacted[current_slot])
            if occupant != NULL_CARD_ID:
                owners = owners.at[post, occupant].set(actor)
                slots = slots.at[post, occupant].set(current_slot)

        information_tokens = int(archive.information_tokens[index])
        life_tokens = int(archive.life_tokens[index])
        if kind == int(ActionKind.DISCARD) or (play_successful and rank == 4):
            information_tokens = min(8, information_tokens + 1)
        if kind == int(ActionKind.PLAY) and not play_successful:
            life_tokens -= 1
        prior_final_turns = int(archive.final_turns_remaining[index])
        if drawn_card_id != NULL_CARD_ID and draw_cursor == int(archive.draw_count):
            final_turns = int(archive.num_players)
        elif prior_final_turns > 0:
            final_turns = prior_final_turns - 1
        else:
            final_turns = prior_final_turns
        life_exhausted = life_tokens == 0
        fireworks_complete = bool(jnp.all(fireworks[post] == 5))
        deck_exhausted = final_turns == 0
        terminal = life_exhausted or fireworks_complete or deck_exhausted

        return archive.replace(
            transition_count=jnp.asarray(post, dtype=jnp.int16),
            card_count=jnp.asarray(card_count, dtype=jnp.int8),
            boundary_valid=archive.boundary_valid.at[post].set(True),
            current_player=archive.current_player.at[post].set(
                (actor + 1) % int(archive.num_players)
            ),
            information_tokens=archive.information_tokens.at[post].set(
                information_tokens
            ),
            life_tokens=archive.life_tokens.at[post].set(life_tokens),
            hand_card_ids=hands,
            card_zone=zones,
            card_owner=owners,
            card_slot=slots,
            card_destination=destinations,
            card_birth_boundary=birth_boundary,
            card_birth_player=birth_players,
            card_birth_slot=birth_slots,
            card_identity=identities,
            draw_cursor=jnp.asarray(draw_cursor, dtype=jnp.int8),
            fireworks=fireworks,
            discard_counts=discards,
            terminal=archive.terminal.at[post].set(terminal),
            final_turns_remaining=archive.final_turns_remaining.at[post].set(
                final_turns
            ),
            terminal_life_exhausted=archive.terminal_life_exhausted.at[post].set(
                life_exhausted
            ),
            terminal_fireworks_complete=archive.terminal_fireworks_complete.at[
                post
            ].set(fireworks_complete),
            terminal_deck_exhausted=archive.terminal_deck_exhausted.at[post].set(
                deck_exhausted
            ),
            transition_action_kind=archive.transition_action_kind.at[index].set(kind),
            transition_card_id=archive.transition_card_id.at[index].set(card_id),
            transition_target_player=archive.transition_target_player.at[index].set(
                transition.target_player
            ),
            transition_clue_value=archive.transition_clue_value.at[index].set(
                transition.clue_value
            ),
            transition_clue_is_color=archive.transition_clue_is_color.at[index].set(
                transition.clue_is_color
            ),
            transition_actor=archive.transition_actor.at[index].set(actor),
            revealed_identity=archive.revealed_identity.at[index].set(revealed),
            play_successful=archive.play_successful.at[index].set(play_successful),
            drawn_card_id=archive.drawn_card_id.at[index].set(drawn_card_id),
        )

    def _record_clue(
        self,
        archive: HSMArchiveState,
        transition: CanonicalTransition,
        index: int,
    ) -> HSMArchiveState:
        """Derive one clue's complete physical consequences."""

        kind = int(transition.action_kind)
        actor = int(archive.current_player[index])
        target = int(transition.target_player)
        clue_value = int(transition.clue_value)
        is_color = bool(transition.clue_is_color)
        if int(transition.card_id) != NULL_CARD_ID:
            raise ValueError("clue transition must guard its Stable Card ID")
        if target < 0 or target >= int(archive.num_players) or target == actor:
            raise ValueError("clue target must be a different live seat")
        if clue_value < 0 or clue_value >= 5:
            raise ValueError("clue value is outside standard Hanabi")
        if is_color != (kind == int(ActionKind.REVEAL_COLOR)):
            raise ValueError("clue kind and clue-is-color guard disagree")
        if int(archive.information_tokens[index]) <= 0:
            raise ValueError("cannot record a clue without an information token")

        target_cards = archive.hand_card_ids[index, target]
        touched = jnp.zeros((MAX_CARDS,), dtype=jnp.bool_)
        focus = NULL_CARD_ID
        for slot in range(int(archive.hand_size)):
            card_id = int(target_cards[slot])
            if card_id == NULL_CARD_ID:
                continue
            identity = int(archive.card_identity[card_id])
            attribute = identity // 5 if is_color else identity % 5
            if attribute == clue_value:
                touched = touched.at[card_id].set(True)
                # Increasing HSM Hand Slots run from oldest to newest.
                focus = card_id
        if focus == NULL_CARD_ID:
            raise ValueError("a standard-Hanabi clue must touch at least one card")

        post = index + 1
        prior_final_turns = int(archive.final_turns_remaining[index])
        final_turns = prior_final_turns - 1 if prior_final_turns > 0 else -1
        deck_exhausted = final_turns == 0
        return archive.replace(
            transition_count=jnp.asarray(post, dtype=jnp.int16),
            boundary_valid=archive.boundary_valid.at[post].set(True),
            current_player=archive.current_player.at[post].set(
                (actor + 1) % int(archive.num_players)
            ),
            information_tokens=archive.information_tokens.at[post].set(
                int(archive.information_tokens[index]) - 1
            ),
            life_tokens=archive.life_tokens.at[post].set(archive.life_tokens[index]),
            hand_card_ids=archive.hand_card_ids.at[post].set(
                archive.hand_card_ids[index]
            ),
            card_zone=archive.card_zone.at[post].set(archive.card_zone[index]),
            card_owner=archive.card_owner.at[post].set(archive.card_owner[index]),
            card_slot=archive.card_slot.at[post].set(archive.card_slot[index]),
            card_destination=archive.card_destination.at[post].set(
                archive.card_destination[index]
            ),
            fireworks=archive.fireworks.at[post].set(archive.fireworks[index]),
            discard_counts=archive.discard_counts.at[post].set(
                archive.discard_counts[index]
            ),
            terminal=archive.terminal.at[post].set(deck_exhausted),
            final_turns_remaining=archive.final_turns_remaining.at[post].set(
                final_turns
            ),
            terminal_deck_exhausted=archive.terminal_deck_exhausted.at[post].set(
                deck_exhausted
            ),
            transition_action_kind=archive.transition_action_kind.at[index].set(kind),
            transition_card_id=archive.transition_card_id.at[index].set(
                transition.card_id
            ),
            transition_target_player=archive.transition_target_player.at[index].set(
                target
            ),
            transition_clue_value=archive.transition_clue_value.at[index].set(
                clue_value
            ),
            transition_clue_is_color=archive.transition_clue_is_color.at[index].set(
                is_color
            ),
            transition_actor=archive.transition_actor.at[index].set(actor),
            touched_card_mask=archive.touched_card_mask.at[index].set(touched),
            focus_card_id=archive.focus_card_id.at[index].set(focus),
        )

    def admit_grounded_repair(
        self, archive: HSMArchiveState, repair: GroundedRepair
    ) -> HSMArchiveState:
        """Admit one grounded repair."""

        if int(repair.generation_id) != int(archive.generation_id):
            raise ValueError("Grounded Repair Archive Generation ID does not match")
        boundary = int(repair.available_from_boundary)
        if boundary < 0 or boundary > int(archive.transition_count):
            raise ValueError("Grounded Repair boundary is outside the recorded prefix")
        card_id = int(repair.card_id)
        if card_id < 0 or card_id >= MAX_CARDS:
            raise ValueError("Grounded Repair Stable Card ID is invalid")
        birth_boundary = int(archive.card_birth_boundary[card_id])
        if birth_boundary < 0 or boundary < birth_boundary:
            raise ValueError("Grounded Repair cannot precede Stable Card birth")

        full_domain = (1 << 25) - 1
        allowed = int(repair.allowed_identity_mask)
        excluded = int(repair.excluded_identity_mask)
        if allowed == 0 or allowed & ~full_domain or excluded & ~full_domain:
            raise ValueError("Grounded Repair contains an invalid identity mask")

        if bool(archive.grounded_repair_valid[boundary, card_id]):
            allowed &= int(
                archive.grounded_allowed_identity_mask[boundary, card_id]
            )
            excluded |= int(
                archive.grounded_excluded_identity_mask[boundary, card_id]
            )

        accumulated = allowed & ~excluded & full_domain
        for earlier_boundary in range(boundary):
            if bool(archive.grounded_repair_valid[earlier_boundary, card_id]):
                accumulated &= int(
                    archive.grounded_allowed_identity_mask[earlier_boundary, card_id]
                )
                accumulated &= ~int(
                    archive.grounded_excluded_identity_mask[earlier_boundary, card_id]
                )
        physical_identity_bit = 1 << int(archive.card_identity[card_id])
        if accumulated == 0 or not accumulated & physical_identity_bit:
            raise ValueError("Grounded Repair creates an inconsistent empty domain")

        return archive.replace(
            grounded_repair_valid=archive.grounded_repair_valid.at[
                boundary, card_id
            ].set(True),
            grounded_allowed_identity_mask=archive.grounded_allowed_identity_mask.at[
                boundary, card_id
            ].set(allowed),
            grounded_excluded_identity_mask=archive.grounded_excluded_identity_mask.at[
                boundary, card_id
            ].set(excluded),
        )

    def grounded_identity_domain(
        self,
        archive: HSMArchiveState,
        reference: ReplayBoundaryRef,
        *,
        card_id: int,
    ) -> jnp.ndarray:
        """Return the accumulated grounded domain at one evidence boundary."""

        boundary_state = self.replay_boundary(archive, reference)
        if card_id < 0 or card_id >= MAX_CARDS or not bool(
            boundary_state.card_valid[card_id]
        ):
            raise ValueError("Stable Card does not exist at the evidence boundary")
        domain = (1 << 25) - 1
        for boundary in range(int(reference.boundary) + 1):
            if bool(archive.grounded_repair_valid[boundary, card_id]):
                domain &= int(
                    archive.grounded_allowed_identity_mask[boundary, card_id]
                )
                domain &= ~int(
                    archive.grounded_excluded_identity_mask[boundary, card_id]
                )
        return jnp.asarray(domain, dtype=jnp.uint32)

    def evaluate_hsm(
        self, archive: HSMArchiveState, request: HSMEvaluationRequest
    ) -> HSMResult:
        """Semantic evaluation is implemented by a later HSM layer."""

        raise NotImplementedError
