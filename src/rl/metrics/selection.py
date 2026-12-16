"""Resolve metric names before importing any accelerator or plotting code."""

from collections.abc import Sequence

from rl.game.game_seed_contract import MAX_GAME_SEED

POLICY_METRICS = {
    "policy_entropy",
    "policy_loss",
    "value_loss",
    "total_loss",
    "clip_fraction",
    "ratio",
    "approx_kl",
}
EPISODE_METRICS = {"env_reward", "episode_return_mean", "episodes_completed"}
BELIEF_METRICS = {"belief_loss", "belief_entropy", "count_loss"}
OBL_METRICS = {"valid_percentage_hands", "entropy_legal", "entropy_count"}
HSM_FEEDBACK = {
    "hsm_follow",
    "hsm_violation",
    "hsm_unresolved",
    "hsm_capacity_overflow",
}
DECISION_COUNTS = {"constraint_T", "constraint_O", "constraint_V"}
FEEDBACK = {
    "controller_method",
    "constraint_objective",
    "constraint_multiplier",
    "constraint_objective_error",
    "constraint_global_rate",
    "constraint_conditional_rate",
    "constraint_balanced_max",
    "lambda_before_update",
    "lambda_raw_after_update",
    "lambda_clamped_after_update",
}
PID = {"pid_integral", "pid_derivative", "has_prev_j", "previous_selected_objective"}
CONTROLLER = FEEDBACK | PID | {"rcpo_lr"}
SCORES = {
    "self_play_score",
    "score_min",
    "score_median",
    "score_max",
    "perfect_games",
    "zero_score_games",
    "perfect_game_rate",
    "bomb_out_rate",
    "score_std",
    "games_completed",
}
CROSS_PLAY = {"cross_play_score", "cross_play_matrix", "cross_play_by_pair"}
PARTNER_METRICS = CROSS_PLAY | {"held_out_score"}
POLICY_SCORES = {"policy_score_min", "policy_score_max", "policy_score_std"}
KNOWLEDGE = (
    "played_card_neither_known",
    "played_card_colour_known",
    "played_card_rank_known",
    "played_card_fully_known",
)
BEHAVIOUR = {"action_matrix", *KNOWLEDGE} | {f"{name}_by_policy" for name in KNOWLEDGE}
EVALUATION = (
    SCORES | PARTNER_METRICS | BEHAVIOUR | POLICY_SCORES | {"self_play_by_policy"}
)
SYSTEM = {"steps_per_second", "evaluation_seconds", "remaining_hours"}


def is_cloning(config):
    """Identify supervised runs before the network or dataset is loaded.

    Args:
        config: Settings for a policy or cloning experiment.

    Returns:
        Whether the run uses the cloning trainer's datasets and schedule.
    """
    # Older runs used separate paths for training and validation data.
    return any(
        key in config
        for key in ("DATASET_PATH", "DATASET_PATH_TRAIN", "EVAL_SELF_PLAY_INTERVAL")
    )


def policy_evaluation_names(config, num_policies):
    """Resolve the measurements available within the chosen roster budget.

    Args:
        config: Policy experiment with optional pairwise multiplayer games.
        num_policies: Number of independent actors available to this evaluator.

    Returns:
        Requested game measurements that have a real roster.
    """
    # A two-player game is already pairwise. Repeating one partner in every
    # other seat at a larger table requires a deliberate experiment choice.
    names = frozenset(config["METRICS"].get("eval", ()))
    multiplayer = config.get("ENV_KWARGS", {}).get("num_agents", 2) > 2
    if num_policies < 2:
        return names - CROSS_PLAY - POLICY_SCORES
    if multiplayer and not config.get("TRAIN_PAIRWISE_XP"):
        return names - CROSS_PLAY
    return names


def cloning_self_play_scheduled(config):
    """Check whether a cloning trial reaches its first self-play epoch.

    Args:
        config: Trial length and self-play interval.

    Returns:
        Whether a completed epoch can trigger a game.

    Raises:
        ValueError: The interval is not a nonnegative integer.
    """
    # Short trials can end before the first scheduled evaluation.
    interval = config.get("EVAL_SELF_PLAY_INTERVAL", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("EVAL_SELF_PLAY_INTERVAL must be a nonnegative epoch count.")
    return 0 < interval <= config.get("NUM_EPOCHS", interval)


def legacy_metrics(config):
    """Translate the evaluation budget of a saved pre-selection experiment.

    Args:
        config: Frozen settings without a METRICS section.

    Returns:
        The measurements supported by the original workload.
    """
    # Cloning inherited XP_LOGGING but has always evaluated a single policy.
    names = []
    if is_cloning(config):
        if cloning_self_play_scheduled(config):
            names.append("self_play_score")
        if config.get("HP_TUNE"):
            names.append(config.get("SWEEP_FITNESS", "best_sp_mean"))
    elif config.get("XP_LOGGING") and config.get("TRAIN_POLICY"):
        names.append("self_play_score")
        if config.get("ENV_KWARGS", {}).get("num_agents", 2) == 2 or config.get(
            "TRAIN_PAIRWISE_XP"
        ):
            names.append("cross_play_score")
    return {"eval": names} if names else {}


def evaluation_game_count(config):
    """Return the existing per-roster budget for each kind of experiment.

    Args:
        config: Settings for policy, cloning or recurrent evaluation.

    Returns:
        The number of games to play on each scheduled assessment.
    """
    # Recurrent checkpoints have always used their own fixed validation batch.
    if "num_test_envs" in config:
        return config["num_test_envs"]
    if config.get("DEBUG_EVAL"):
        return config.get("DEBUG_EVAL_NUM_ROLLOUTS", 10)
    return config.get("EVAL_NUM_GAMES", 5000)


def evaluation_range(config):
    """Choose a repeatable set of deals independent of training and roster count.

    Args:
        config: Experiment settings with optional evaluation seed coordinates.

    Returns:
        First public Game Seed and number of games.

    Raises:
        ValueError: An evaluation deal overlaps initial training or is invalid.
    """
    # Resolve the real budget before comparing either boundary of the range.
    start = config.get("EVAL_GAME_SEED", 1_000_000)
    offset = config.get("EVAL_GAME_INDEX", 0)
    count = evaluation_game_count(config)
    if any(type(value) is not int for value in (start, offset, count)):
        raise ValueError(
            "EVAL_GAME_SEED, EVAL_GAME_INDEX and EVAL_NUM_GAMES must be integers."
        )
    if (
        min(start, offset) < 0
        or count < 1
        or start + offset + count - 1 > MAX_GAME_SEED
    ):
        raise ValueError(
            "EVAL_NUM_GAMES must specify a nonempty valid Game Seed range."
        )

    # Cloning learns from recorded games, so its seed reserves no training deals.
    seed = config.get("SEED", config.get("seed"))
    games = (
        0 if is_cloning(config) else config.get("NUM_ENVS", config.get("num_envs", 0))
    )
    first = start + offset
    if type(seed) is int and games and seed < first + count and first < seed + games:
        raise ValueError("EVAL_GAME_SEED range overlaps initial training deals.")
    return first, count


def final_evaluation_config(config):
    """Reserve separate deals for the standalone checkpoint assessment.

    Args:
        config: Original experiment including the validation coordinates.

    Returns:
        Settings for an independent test, or None if no games are selected.

    Raises:
        ValueError: The final test would include a validation game.
    """
    # Older training files specify their game budget through XP_LOGGING.
    if "METRICS" not in config:
        config = dict(config, METRICS=legacy_metrics(config))

    # A cloning run can include label accuracies and checkpoint records that
    # cannot be computed by playing games with one exported model.
    validate_metrics(config, training=False)
    names = [name for name in config["METRICS"].get("eval", ()) if name in EVALUATION]
    if not names:
        return None

    # Keep the validation range intact when evaluating a selected checkpoint.
    validation, count = evaluation_range(config)
    test = dict(
        config,
        METRICS={"eval": names},
        EVAL_GAME_SEED=config.get("FINAL_EVAL_GAME_SEED", 2_000_000),
    )
    start, _ = evaluation_range(test)
    if abs(start - validation) < count:
        raise ValueError(
            "FINAL_EVAL_GAME_SEED overlaps the periodic EVAL_GAME_SEED range."
        )
    return test


def validate_names(metrics, *, train, evaluation, system):
    """Check the configured sections against the trainer's available values.

    Args:
        metrics: User selections grouped by phase.
        train: Supported training diagnostics.
        evaluation: Available evaluation results.
        system: Operational measurements for this trainer.

    Raises:
        ValueError: A selection is malformed, duplicated or unavailable.
    """
    # Use the same name and type checks regardless of how the run was configured.
    available = {"train": train, "eval": evaluation, "system": system}
    if not hasattr(metrics, "items"):
        raise ValueError("METRICS must contain lists under train, eval or system.")
    for phase, names in metrics.items():
        if phase not in available:
            raise ValueError(f"Unknown METRICS section {phase!r}.")
        if isinstance(names, str) or not isinstance(names, Sequence):
            raise ValueError(f"METRICS.{phase} must be a list of names.")
        seen = set()
        for name in names:
            if not isinstance(name, str) or name not in available[phase]:
                raise ValueError(f"METRICS.{phase} cannot report {name!r}.")
            if name in seen:
                raise ValueError(f"Duplicate METRICS.{phase} entry {name!r}.")
            seen.add(name)


def validate_evaluation(config):
    """Check the common deployment-game settings for a scheduled evaluation.

    Args:
        config: Experiment settings after validating the selected metric names.

    Returns:
        The first Game Seed and number of games for each roster.

    Raises:
        ValueError: The policy, roster, deal range or action layout is invalid.
    """
    # A quoted "false" is truthy in Python and could silently add partner games.
    for flag in ("GREEDY_EVAL", "TRAIN_PAIRWISE_XP"):
        if flag in config and not isinstance(config[flag], bool):
            raise ValueError(f"METRICS.eval requires a boolean for {flag}.")
    if "num_test_envs" in config and not config.get("GREEDY_EVAL", True):
        raise ValueError(
            "Recurrent HDR requires GREEDY_EVAL=true for checkpoint selection and METRICS.eval."
        )

    # The heatmap labels refer to fixed action indices in standard two-player games.
    names = config.get("METRICS", {}).get("eval", ())
    options = config.get("ENV_KWARGS", {})
    if "action_matrix" in names and (
        config.get("num_players", options.get("num_agents", 2)) != 2
        or options.get("hand_size") not in (None, 5)
        or options.get("num_colors", 5) != 5
        or options.get("num_ranks", 5) != 5
        or options.get("num_moves") not in (None, 21)
    ):
        raise ValueError(
            "METRICS.eval action_matrix requires two players, five cards per "
            "hand, five colours and five ranks (21 actions)."
        )
    if "held_out_score" in names:
        paths = config.get("EVAL_PARTNERS")
        if (
            not isinstance(paths, Sequence)
            or isinstance(paths, str)
            or not paths
            or any(not isinstance(path, str) or not path.strip() for path in paths)
        ):
            raise ValueError(
                "held_out_score requires EVAL_PARTNERS with checkpoint paths."
            )
    return evaluation_range(config)


def validate_metrics(config, *, training=True):
    """Check experiment selections while pipeline settings are still editable.

    Args:
        config: Resolved experiment settings.
        training: Whether the trainer will run its periodic evaluation schedule.

    Raises:
        ValueError: A request names an unavailable measurement.
    """
    # The frozen configuration and direct callers share the same vocabulary.
    if is_cloning(config):
        from rl.metrics.cloning import validate_cloning

        validate_cloning(config, training=training)
        return

    belief = config.get("TRAIN_BELIEF_MODEL", False)
    train = EPISODE_METRICS | (BELIEF_METRICS if belief else POLICY_METRICS)
    if config.get("OBL") and not belief:
        train.update(OBL_METRICS)
    if config.get("VERIFIER_TYPE") == "h-group":
        train.update(HSM_FEEDBACK)
    if config.get("REWARD_SHAPING_MODE") == "adaptive_constraint":
        train.update(
            DECISION_COUNTS
            | FEEDBACK
            | {"violation_rate", "constraint_opportunity_rate"}
        )
        method = config.get("CONSTRAINT_CONTROLLER")
        if method in ("pi", "pid"):
            train.update(PID)
        if method == "rcpo":
            train.add("rcpo_lr")
    recurrent = "num_test_envs" in config
    if recurrent or (
        config.get("BEHAVIORAL_CLONING_FOLDER") and "KL_COEF" in config and not belief
    ):
        train.add("bc_kl_loss")
    evaluation = EVALUATION
    if recurrent:
        train.add("ratio_0")
        evaluation = (EVALUATION - PARTNER_METRICS - POLICY_SCORES) | {
            "evaluated_update"
        }
    metrics = config.get("METRICS", {})
    validate_names(
        metrics, train=train, evaluation=set() if belief else evaluation, system=SYSTEM
    )
    if recurrent or metrics.get("eval"):
        validate_evaluation(config)
    elif "evaluation_seconds" in metrics.get("system", ()):
        raise ValueError(
            "METRICS.system evaluation_seconds requires a policy evaluation."
        )
