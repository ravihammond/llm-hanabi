"""Selected reductions over decoder outputs from real and sampled hands."""

import distrax
import optax


def sample_metrics(names, valid, count_logits, legal_logits):
    """Measure requested properties of the current batch of sampled hands.

    Args:
        names: Training diagnostics selected for this experiment.
        valid: Decoder success flag for each sampled hand.
        count_logits: Card probabilities from the remaining physical counts.
        legal_logits: Model card logits after masking impossible identities.

    Returns:
        Selected means over the same number of environments on every turn.
    """
    # Each statistic consumes the sample already drawn for the fictitious rollout.
    values = {}
    if "valid_percentage_hands" in names:
        values["valid_percentage_hands"] = valid.mean()
    if "entropy_legal" in names:
        values["entropy_legal"] = distrax.Categorical(legal_logits).entropy().mean()
    if "entropy_count" in names:
        values["entropy_count"] = distrax.Categorical(count_logits).entropy().mean()
    return values


def training_totals(names, loss, hand, count_logits, legal_logits):
    """Summarize the selected belief predictions from one optimizer step.

    Args:
        names: Static training selection.
        loss: The legal-card loss already used for the gradient.
        hand: True card identities used for teacher forcing.
        count_logits: Baseline predictions from remaining physical counts.
        legal_logits: Model predictions over the remaining legal cards.

    Returns:
        Requested values and the shared number of equal-sized minibatches.
    """
    # Reuse the objective and only compare the baseline when it was requested.
    totals = {}
    if "belief_loss" in names:
        totals["belief_loss"] = loss
    if "belief_entropy" in names:
        totals["belief_entropy"] = distrax.Categorical(legal_logits).entropy().mean()
    if "count_loss" in names:
        totals["count_loss"] = optax.losses.softmax_cross_entropy(
            count_logits, hand
        ).mean()
    if totals:
        totals["minibatches"] = 1
    return totals
