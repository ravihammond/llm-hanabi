"""Expose only the completed card and action fields consumed by inspection."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import hsm_types, jobs
from .action_diagnostics import ACTION_FACT_NAMES
from .inspection_boundary import BoundaryCompleteness, collect_boundary


def profile_selected(state, authority_before, authority_after, action_ids,
                      legal, reset_mask, *, topology):
    """Advance the real selected operation while recording its scheduled work.

    Args:
        state: Original prepared tracker state.
        authority_before: Actual original authority.
        authority_after: Actual resulting authority or explicit reset state.
        action_ids: Selected canonical actions [B].
        legal: Original authority legality [B].
        reset_mask: Explicit new-game replacement flags [B].
        topology: Static standard game geometry.

    Returns:
        ProfiledUpdate containing the ordinary HSMUpdate and scheduler counts.
    """
    from .semantic_model import _step_selected

    # This static branch uses the same numerical operation as training. It does
    # not replay inference or reconstruct work from a later diagnostic report.
    return _step_selected(state, authority_before, authority_after, action_ids,
                           legal, reset_mask, topology, record_work=True)


class ProfileCompleteness(NamedTuple):
    """Describe calculation status beside each consumed diagnostic field.

    Attributes:
        rule_follows: Completed raw Follow reasons [B, A, 8].
        rule_violations: Completed raw Violation reasons [B, A, 8].
        facts: Completed action facts [B, A, 18].
        meaning_identities: Completed clue identity categories [B, A, 5].
        references: Completed focus and bad-touch references [B, A, 3].
        boundary: Completion of the requested card and response fields.
        actions_available: Completion of the shared existence answer [B].
    """

    rule_follows: jax.Array
    rule_violations: jax.Array
    facts: jax.Array
    meaning_identities: jax.Array
    references: jax.Array
    boundary: BoundaryCompleteness
    actions_available: jax.Array


class ClueMeaningMasks(NamedTuple):
    """Retain each independently admitted clue meaning as an identity word.

    Attributes:
        immediate_play: Play identities without prerequisites [B, A].
        delayed_play: Play identities with original suppliers [B, A].
        five_save: Admitted Five Save identities [B, A].
        two_save: Admitted Two Save identities [B, A].
        critical_save: Admitted Critical Save identities [B, A].
    """

    immediate_play: jax.Array
    delayed_play: jax.Array
    five_save: jax.Array
    two_save: jax.Array
    critical_save: jax.Array


class ProfilerEvidence(NamedTuple):
    """Keep the exact fields consumed by the canonical snapshot and report.

    Action fields use [B, A] unless stated otherwise. Card fields use [B, P, H].
    These arrays are temporary inspection outputs and never enter tracker state.

    Attributes:
        rule_follows: Independent raw Follow reasons with eight rule columns.
        rule_violations: Independent raw Violation reasons in the same order.
        known_trash: Whether a discard targets an established expendable card.
        chop: Whether a discard targets positional Chop.
        focus_card_ids: Original clue focus, with a final singleton axis.
        direct_route: Clues containing an established-only Play connection.
        prompt_route: Clues containing an original Prompt prerequisite.
        finesse_route: Clues containing an original Finesse prerequisite.
        good_touch: Independent Good Touch agreement for a clue.
        good_touch_playable: A following play with wholly playable Good Touch.
        save_principle: Clues satisfying the protective Save Principle.
        play_meaning: Clues with any admitted Play interpretation.
        five_save_meaning: Clues with an admitted Five Save interpretation.
        two_save_meaning: Clues with an admitted Two Save interpretation.
        critical_save_meaning: Clues with an admitted Critical Save interpretation.
        card_note_masks: Card categories with ten final CardNoteKind columns.
        ready_masks: Diagnostic Play, Prompt and Finesse identity columns.
        capacity_overflow: Explicit operational storage failures by action.
        minimum_value: Clues with a newly useful card or active Finesse.
        known_trash_by_card: Expendability from current supported identities.
        trash_before_chop: Independent duplicate or ordinary discard priority.
        early_game_active: The acting observer's original phase [B].
        actions_available: A permitted play or valuable clue exists [B].
        conditional_finesses: Original target/blocker identity pairs.
        required_finesse_card_ids: Semantic acting-hand duties [B, H].
        prioritized_finesse_card_id: The next original response [B], otherwise -1.
        known_playable: Whole-support or Good Touch playability before priority.
        focus_good_touch: Independent Good Touch acceptance of the focus.
        focus_bad_touch: A bad original focus touch.
        focus_bad_touch_card_ids: Bad focus references with a singleton axis.
        side_bad_touch_card_ids: Bad original side-card references [B, A, H].
        necessary_save_exception: Permission to excuse a protective side touch.
        meaning_identities: The five admitted clue identity categories.
        observed_finesse_masks: Original SELF observation identity words by card.
        note_identities: Supported preferred compact card notes.
        predicted_note_masks: Selected nonbinding owner-note identity words.
        predicted_note_kinds: Useful, duplicated or trash prediction categories.
        observer_sees_trash: Visible foreign cards that are publicly dead.
        completeness: Calculation status for every consumed field.
    """

    rule_follows: jax.Array
    rule_violations: jax.Array
    known_trash: jax.Array
    chop: jax.Array
    focus_card_ids: jax.Array
    direct_route: jax.Array
    prompt_route: jax.Array
    finesse_route: jax.Array
    good_touch: jax.Array
    good_touch_playable: jax.Array
    save_principle: jax.Array
    play_meaning: jax.Array
    five_save_meaning: jax.Array
    two_save_meaning: jax.Array
    critical_save_meaning: jax.Array
    card_note_masks: jax.Array
    ready_masks: jax.Array
    capacity_overflow: jax.Array
    minimum_value: jax.Array
    known_trash_by_card: jax.Array
    trash_before_chop: jax.Array
    early_game_active: jax.Array
    actions_available: jax.Array
    conditional_finesses: hsm_types.ConditionalFinesseProjection
    required_finesse_card_ids: jax.Array
    prioritized_finesse_card_id: jax.Array
    known_playable: jax.Array
    focus_good_touch: jax.Array
    focus_bad_touch: jax.Array
    focus_bad_touch_card_ids: jax.Array
    side_bad_touch_card_ids: jax.Array
    necessary_save_exception: jax.Array
    meaning_identities: ClueMeaningMasks
    observed_finesse_masks: jax.Array
    note_identities: jax.Array
    predicted_note_masks: jax.Array
    predicted_note_kinds: jax.Array
    observer_sees_trash: jax.Array
    completeness: ProfileCompleteness


class ProfiledClassification(NamedTuple):
    """Return final requested verdicts beside the facts used to display them.

    Attributes:
        result: Canonical requested classifications [B, A].
        evidence: Completed action and boundary diagnostics from this call.
    """

    result: hsm_types.HSMClassification
    evidence: ProfilerEvidence


def _field_complete(complete, width):
    """Expand shared calculation status over the fields that consumed it.

    Args:
        complete: Whether each requested calculation finished [B, A].
        width: Number of related fields consumed by the report.

    Returns:
        Explicit completion flags [B, A, width].
    """
    # Failed calculations cannot turn empty diagnostics into proved negatives.
    return jnp.broadcast_to(complete[..., None], complete.shape + (width,))


def assemble_profile(answers, boundary):
    """Join shared action and boundary projections without another query.

    Args:
        answers: Complete requested catalogue with shared availability status.
        boundary: Original-boundary card and response projections.

    Returns:
        The canonical inspection payload and its original action verdicts.
    """
    # Each consumer receives named compact arrays. All numerical workspace has
    # already served its last consumer and stays out of this result contract.
    diagnostics = answers.diagnostics
    facts = {name: diagnostics.facts[..., index]
             for index, name in enumerate(ACTION_FACT_NAMES)}
    meanings = ClueMeaningMasks(*(diagnostics.meaning_identities[..., index]
                                 for index in range(5)))
    complete = ProfileCompleteness(
        _field_complete(diagnostics.complete, 8),
        _field_complete(diagnostics.complete, 8),
        _field_complete(diagnostics.complete, len(ACTION_FACT_NAMES)),
        _field_complete(diagnostics.complete, 5),
        _field_complete(diagnostics.complete, 3),
        boundary.complete, ~answers.incomplete)
    evidence = ProfilerEvidence(
        **facts, rule_follows=diagnostics.rule_follows,
        rule_violations=diagnostics.rule_violations,
        focus_card_ids=diagnostics.focus_card_ids,
        focus_bad_touch_card_ids=diagnostics.focus_bad_touch_card_ids,
        side_bad_touch_card_ids=diagnostics.side_bad_touch_card_ids,
        meaning_identities=meanings, card_note_masks=boundary.card_note_masks,
        ready_masks=boundary.ready_masks,
        capacity_overflow=answers.classification.capacity_overflow,
        known_trash_by_card=boundary.known_trash_by_card,
        early_game_active=boundary.early_game_active,
        actions_available=answers.actions_available,
        conditional_finesses=boundary.conditional_finesses,
        required_finesse_card_ids=boundary.required_finesse_card_ids,
        prioritized_finesse_card_id=boundary.prioritized_finesse_card_id,
        observed_finesse_masks=boundary.observed_finesse_masks,
        predicted_note_masks=boundary.predicted_note_masks,
        predicted_note_kinds=boundary.predicted_note_kinds,
        observer_sees_trash=boundary.observer_sees_trash,
        note_identities=boundary.note_identities, completeness=complete)
    return ProfiledClassification(answers.classification, evidence)


def evaluate_catalogue_profiled(state, authority, legal_mask, *, topology):
    """Compute a complete requested report through the shared tracker rules.

    Args:
        state: Immutable tracker state at the original boundary.
        authority: Matching batched public game authorities.
        legal_mask: Authority legality in canonical action order [B, A].
        topology: Static player, hand and action dimensions.

    Returns:
        Final action verdicts and exactly the canonical inspection fields.
    """
    # Original card diagnostics precede any hypothetical passed response. Clue
    # questions share their own prospective actor context within the job queue.
    boundary = collect_boundary(state, authority, topology)
    answers = jobs.evaluate_catalogue(state, authority, legal_mask, topology)
    return assemble_profile(answers, boundary)
