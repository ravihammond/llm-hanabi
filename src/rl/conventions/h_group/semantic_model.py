"""Prepare and advance shared convention knowledge for a batch of games."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from . import authority, card_rules, discard_rules, hsm_types, jobs, knowledge, lifecycle, records
from . import literal, receiver_projection, storage, workers, work_counts
from .game_topology import Topology


def _initial_ground(authority_state, hand_card_ids, literal_masks):
    """Prepare only fresh physical possibilities inside a bounded game tile.

    Args:
        authority_state: Real reset authorities for this tile.
        hand_card_ids: Corresponding stable card IDs [B, P, H].
        literal_masks: Shared public literal masks [B, 50].

    Returns:
        Owner-hand possibilities and one physical failure flag per game.
    """
    # No clue records exist yet, so neither convention scopes nor supplier
    # certificates need constructing. Temporary frame capacities remain private.
    physical = literal.prepare(authority_state, hand_card_ids, literal_masks)
    return physical.grounded_masks, jnp.any(~physical.feasible, axis=-1)


def _card_inputs(state, authority_state, action_ids, legal, topology):
    """Read every acting card once for selected plays and discard alternatives.

    Args:
        state: Original prepared tracker state.
        authority_state: Original public authority.
        action_ids: Canonical requested actions [B, A].
        legal: Authority legality for each request.
        topology: Static game dimensions.

    Returns:
        Verdicts for all plays, discard observations and requested discards.
    """
    # A legal play that counts as a discard alternative has the same judgement
    # when the player actually chooses it. Keep one answer for each occupied slot.
    hand = card_rules.acting_hand(state, authority_state)
    size = topology.hand_size
    actions = jnp.broadcast_to(jnp.arange(size, 2 * size), hand.cards.shape)
    play_facts = card_rules.prepare_plays(
        state, authority_state, actions, jnp.ones_like(actions, bool), topology, hand=hand)
    plays = card_rules.classify_prepared_plays(state, play_facts)
    original = discard_rules.actor_facts(state, authority_state, hand=hand)
    discards = discard_rules.prepare_discards(
        state, authority_state, action_ids, legal, topology, facts=original)
    return plays, original, discards


def _card_judgements(state, plays, discards, action_ids, legal, available, incomplete):
    """Apply authority legality to the corresponding original hand answers.

    Args:
        state: Original prepared tracker state.
        plays: Play verdicts in physical hand order.
        discards: Original discard facts in requested action order.
        action_ids: Requested canonical actions [B, A].
        legal: Authority legality for each request.
        available: Games with a proved permitted alternative [B].
        incomplete: Games whose alternative question remains unresolved [B].

    Returns:
        Requested card classifications without allocating diagnostic reports.
    """
    # Play lookups share the same hand even when requests repeat or arrive
    # out of order. The clipped slot stays invisible for every other action.
    size = plays.follows.shape[1]
    games = jnp.arange(action_ids.shape[0])[:, None]
    slots = jnp.clip(action_ids - size, 0, size - 1)
    active = legal.astype(bool) & (action_ids >= size) & (action_ids < 2 * size)
    discarded = discard_rules.classify_prepared_discards(state, discards, available, incomplete)
    return jax.tree.map(lambda play, discard: (active & play[games, slots]) | discard,
                        plays, discarded)


def _publish_move(learned, projection, before, after, actions, legal, reset_mask, topology):
    """Apply the committed physical action and any new deal before reading donors."""
    # Only the packed ledger already knows the complete public event.
    if projection is not None:
        from . import public_kernel

        return public_kernel.publish(learned, projection, reset_mask, topology), projection.active
    advanced = authority.advance_public(learned, before, after, actions, legal, topology)
    advanced = authority.reset_public(advanced, after, reset_mask, topology)
    active = legal & ~before.terminal
    active &= (actions >= 0) & (actions < topology.noop_action_id)
    return advanced, active


def _prepare_response(state, before, after, actions, legal, resets, history, plays):
    """Read the frozen public hand once for candidate and actual responses."""
    # Only a full ledger keeps the original reader ordering in both places.
    # After-state facts stay outside of the authority used to judge the move.
    if not storage.packed(state.clues) or getattr(history, "indexed", None) is None:
        return history, None
    from . import public_kernel, response_lookup, response_kernel
    projection = public_kernel.project(state, before, after, actions, legal, resets)
    tables = response_lookup.shared(
        state, before, projection.event.actor, after, projection.active, history.physical)
    lookup = lifecycle.ResponseLookup(*tables[:6])
    event = projection.event
    playing = event.active & (actions >= 4)
    flags = lifecycle.ResponseEvent(event.actor, event.card_id, event.identity,
                                    event.successful, playing, projection.active)
    # A real play is settled by its own four slots. No hypothetical discard
    # verdict or selected clue can alter the original play classification.
    slot = jnp.clip(actions - 4, 0, 3)
    trust = playing & plays.follows[jnp.arange(actions.size), slot]
    votes = response_kernel.attribute(state, tables[6:], lookup, flags, trust, forecast=True)
    # An observer considering a clue may see only the hypothetical response.
    proposed = jnp.where(playing[:, None, None, None], 0, votes & jnp.uint16(504))
    agenda = history.indexed.program.lane_words
    return history._replace(response=proposed), (projection, (*tables, votes, agenda))


def _advance_selected(state, before, after, action_ids, legal, reset_mask,
                      plan, verdict, topology, *, early_game, history=None, defer=False, prepared=None):
    """Apply the frozen verdict before preparing the next boundary once.

    Args:
        state: Original prepared tracker state.
        before: Authority before the actual selected action.
        after: Authority after that action or an explicit reset.
        action_ids: Actual selected canonical action IDs.
        legal: Original authority legality for those actions.
        reset_mask: Games whose authority explicitly restarted.
        plan: Incoming clue records prepared before public learning.
        verdict: Frozen original action classification.
        topology: Fixed standard game dimensions.
        early_game: Phase flags after accounting for the selected discard.
        prepared: Optional frozen response and public event facts.
        history: Optional training evidence to replace at this boundary.
        defer: Keep the physical inputs until the next selected action or inspection.

    Returns:
        Public update, paired with fresh donor inputs when requested.
    """
    # Only the completed original judgement authorizes new retained evidence.
    projection, tables = prepared or (None, None)
    if projection is not None:
        actual_clue = projection.clue
    elif storage.packed(state.clues):
        from . import public_kernel
        projection = public_kernel.project(state, before, after, action_ids, legal, reset_mask)
        actual_clue = projection.clue
    else:
        actual_clue = authority.decode_clue(state, before, action_ids, legal, topology).active
    track = getattr(history, "progress", None)
    result = lifecycle.advance_public_duties(
        state, before, after, action_ids, legal, topology, trusted_follow=verdict.follows,
        response_complete=~(verdict.capacity_overflow | verdict.unresolved),
        track=track, projection=projection, tables=tables)
    retired, progress = result if track else (result, None)
    learned = records.insert(retired.replace(early_game=early_game), plan, actual_clue)
    advanced, active = _publish_move(
        learned, projection, before, after, action_ids, legal, reset_mask, topology)
    previous = index = None
    if storage.packed(state.clues):
        from . import index_kernel
        index = index_kernel.transition(history, state, progress)
        reusable = active & ~state.unresolved & ~reset_mask
        previous = state.hand_card_ids, state.ready.grounded_masks, reusable, actual_clue
    if defer:
        # Only the compact five-player boundary can resolve decisions on demand.
        assert index is not None
        next_state = advanced.replace(ready=None, unresolved=None)
        update = hsm_types.HSMUpdate(next_state, verdict.follows, verdict.violations,
                                     verdict.capacity_overflow, verdict.unresolved)
        return update, (previous, index)
    result = knowledge.prepare_ready(
        advanced, after, topology, capture=history is not None, previous=previous, index=index)
    if history is not None:
        result, history = result
    next_state = advanced.replace(ready=result.ready, unresolved=result.unresolved)
    # Inactive lanes retain their original records; explicit resets still apply.
    committed = active | reset_mask
    # Every original clue write is already gated by a legal clue, response,
    # departure, or reset. Keep the ledger produced by those writes directly.
    if storage.packed(state.clues):
        ledger = next_state.clues
        updated = workers.select_lanes(
            committed, next_state.replace(clues=None), state.replace(clues=None))
        next_state = updated.replace(clues=ledger)
    else:
        next_state = workers.select_lanes(committed, next_state, state)
    update = hsm_types.HSMUpdate(next_state, verdict.follows, verdict.violations,
                                 verdict.capacity_overflow, verdict.unresolved)
    if history is not None:
        # Inactive games may have been supplied an unrelated after-state.
        return update, history._replace(valid=history.valid & committed)
    return update


def _step_selected(state, before, after, action_ids, legal, reset_mask,
                   topology, *, record_work=False, history=None, defer=False):
    """Share the selected operation between training and explicit profiling.

    Args:
        state: Original prepared tracker state.
        before: Actual authority before the selected action.
        after: Actual authority after the selected action or reset.
        action_ids: Canonical selected IDs [B].
        legal: Original authority legality [B].
        reset_mask: Explicit fresh-game replacement flags [B].
        topology: Static standard game geometry.
        record_work: Static profiler switch, absent from training results.
        history: Optional donor inputs paired with this real training batch.
        defer: Keep the physical inputs until the next selected action or inspection.

    Returns:
        The public update, optionally paired with training donors or work counts.
    """
    # The original verdict is frozen before any revealed identity is learned.
    actions, legality = action_ids[:, None], legal[:, None]
    if storage.packed(state.clues) and state.ready.receiver is not None:
        from . import actor_kernel
        plays, early_game, discards = actor_kernel.selected(state, before, action_ids, legal)
    else:
        plays, original, discards = _card_inputs(state, before, actions, legality, topology)
        early_game = discard_rules.end_early_game(
            state, before, action_ids, legal, topology, facts=original)
    needed = jnp.any(discards.active & discards.early, -1)
    history, prepared = _prepare_response(
        state, before, after, action_ids, legal, reset_mask, history, plays)
    plan, available, incomplete, work, history = jobs.selected_questions(
        state, before, action_ids, legal, needed, topology,
        record_work=record_work, history=history, permitted=plays)
    cards = _card_judgements(state, plays, discards, actions, legality, available, incomplete)
    verdict = jax.tree.map(lambda card, clue: card[:, 0] | clue,
                           cards, plan.classification)
    updated = _advance_selected(state, before, after, action_ids, legal,
                                 reset_mask, plan, verdict, topology,
                                 early_game=early_game, history=history, defer=defer, prepared=prepared)
    if record_work:
        boundary = work_counts.boundary(action_ids.shape[0], topology.num_players)
        work = work_counts.combine(work, boundary)
        return work_counts.ProfiledUpdate(updated, work)
    return updated


@dataclass(frozen=True)
class HSM:
    """Configure shared convention calculations for one game geometry.

    Attributes:
        topology: Fixed player, hand, and action dimensions shared by the batch.
    """

    topology: Topology

    def initialize(self, authority_state):
        """Prepare every observer's initial knowledge from a reset authority.

        Args:
            authority_state: Reset JAXMARL state with a leading game axis.

        Returns:
            Immutable tracker state with exact ordinary card possibilities.
        """
        # Public literal clues seed the ledger. One shared matching frame hides
        # each pair of hands, so observers never borrow a concealed identity.
        registry = authority.initialize_records(authority_state, self.topology)
        batch, players, hand = registry.hand_card_ids.shape
        masks = jnp.zeros((batch, players, players, hand), jnp.uint32)
        ready = hsm_types.ReadyFacts(
            masks, masks, masks, masks, jnp.zeros(masks.shape + (6,), jnp.uint32),
            jnp.zeros(masks.shape + (3,), jnp.uint32),
            jnp.zeros(masks.shape, jnp.bool_),
            jnp.zeros(masks.shape, jnp.bool_),
            jnp.zeros(masks.shape[:-1], jnp.uint32),
            jnp.zeros(masks.shape[:-1], jnp.bool_),
            hsm_types.FocusPlayFacts(masks, masks, masks),
            receiver_projection.empty(masks.shape))
        # A fresh game has no accepted clues, duties or positive sources. Only
        # physical matching is needed; convention passes begin after real moves.
        pairs = players * (players + 1) // 2
        grounded, failed = workers.map_batches(
            _initial_ground, authority_state, registry.hand_card_ids,
            registry.literal_masks, width=max(1, 128 // pairs))
        ready = ready.replace(grounded_masks=grounded, support_masks=grounded)
        return hsm_types.HSMState(
            hand_card_ids=registry.hand_card_ids,
            literal_masks=registry.literal_masks,
            literal_positive=registry.literal_positive,
            revealed_identities=registry.revealed_identities,
            clues=records.empty(batch, self.topology), ready=ready,
            early_game=jnp.ones((batch, players), jnp.bool_),
            capacity_overflow=jnp.zeros(batch, bool),
            unresolved=failed)

    def evaluate_actions(self, state, authority_state, action_ids, legal_mask):
        """Judge requested actions using the original ready boundary.

        Args:
            state: Immutable tracker state aligned with the authority.
            authority_state: Current batched JAXMARL state.
            action_ids: Canonical action IDs [B, A], in the caller's order.
            legal_mask: Authority legality [B, A] for the requested actions.

        Returns:
            Narrow classification arrays preserving the requested order.
        """
        # Requested clues and Early Game alternatives borrow one actor context.
        # Duplicate requests share their calculation, preserving caller order.
        plays, _, discards = _card_inputs(
            state, authority_state, action_ids, legal_mask, self.topology)
        needed = jnp.any(discards.active & discards.early, -1)
        answers = jobs.actor_questions(
            state, authority_state, action_ids, legal_mask, needed, self.topology, permitted=plays)
        cards = _card_judgements(
            state, plays, discards, action_ids, legal_mask, answers.available, answers.incomplete)
        return jax.tree.map(jnp.logical_or, cards, answers.clues)

    def step_selected(self, state, authority_before, authority_after,
                      selected_action_ids, selected_legal, reset_mask):
        """Freeze a selected verdict and advance its public card knowledge.

        Args:
            state: Original ready tracker state for B games.
            authority_before: Authority before the selected actions.
            authority_after: Authority after the selected actions.
            selected_action_ids: Canonical selected IDs [B].
            selected_legal: Authority legality of the selected actions [B].
            reset_mask: Games whose after-state is a fresh reset [B].

        Returns:
            The original verdict together with newly prepared boundary facts.
        """
        # A standard five-player game fits the private ledger. Use the same
        # selected-action transition on a laptop, publishing full public fields.
        if (state.hand_card_ids.shape == (1, 5, 4)
                and authority_before.info_tokens.shape[-1] <= 8
                and jax.default_backend() == "cpu"):
            from .training import _PackedTrainingState

            with workers.interpret_game():
                current = _PackedTrainingState.from_tracker(authority_before, state, self.topology)
                _, result = current.advance(
                    self, authority_after, selected_action_ids, selected_legal, reset_mask)
                return result

        # The private shared operation keeps counters absent from this result.
        return _step_selected(state, authority_before, authority_after,
            selected_action_ids, selected_legal, reset_mask, self.topology)
