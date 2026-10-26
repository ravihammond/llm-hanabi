"""Retain the original subprocess programs and parametrized workflow cases."""

from tests.src.rl.conventions.h_group.hsm_workflow_test_support import HSM_SOURCE_ROOT

RUNTIME_EDGE_CASES = (
        ("direct", "import rl.conventions.h_group"),
        ("direct-alias", "import conventions.h_group"),
        (
            "lazy",
            """
            def load_hsm():
                import rl.conventions.h_group

            load_hsm()
            """,
        ),
        (
            "optional",
            """
            try:
                import rl.conventions.h_group
            except ModuleNotFoundError:
                pass
            """,
        ),
        (
            "reflective",
            """
            import importlib

            importlib.import_module("rl.conventions.h_group")
            """,
        ),
        (
            "reflective-source",
            f"""
            import importlib.util
            import sys

            spec = importlib.util.spec_from_file_location(
                "renamed_semantics",
                {str(HSM_SOURCE_ROOT / 'game_topology.py')!r},
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            """,
        ),
        (
            "callback",
            """
            def callback():
                import rl.conventions.h_group

            callback()
            """,
        ),
        (
            "subprocess",
            """
            import subprocess
            import sys

            subprocess.run(
                [sys.executable, "-c", "import rl.conventions.h_group"],
                check=False,
            )
            """,
        ),
        (
            "fallback",
            """
            try:
                import unavailable_primary
            except ModuleNotFoundError:
                try:
                    import rl.conventions.h_group
                except ModuleNotFoundError:
                    pass
            """,
        ),
    )

TRAINING_TRIGGERED_PROXY_EVALUATION_RUNS_WITHOUT_HSM_SOURCE = """
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from rl.pipelines import pipeline_train

train = importlib.import_module("rl.training.train")
real_run = subprocess.run


def import_training_entry(command, *, env):
    '''Check the training module command and import its entry point in a child.

    Args:
        command: Training command assembled by the pipeline.
        env: Child environment carrying the inherited HSM blocker.

    Returns:
        Completed import-only child process.
    '''

    # Inspect the module launch arguments, then import the same entry point without training.
    assert command[1:3] == ["-m", "rl.training.train"]
    return real_run(
        [
            sys.executable,
            "-c",
            "import rl.training.train",
        ],
        env=env,
        check=False,
    )

with tempfile.TemporaryDirectory() as directory:
    training_dir = Path(directory) / "training"
    with patch.object(pipeline_train.subprocess, "run", import_training_entry):
        pipeline_train.run_step(
            {
                "name": "IPPO",
                "config_file": "legacy.yaml",
                "save_path": str(training_dir),
            },
            gpu=None,
            dry_run=False,
        )
    assert training_dir.is_dir()

    checkpoint_dir = Path(directory) / "policy"
    checkpoint_dir.mkdir()
    pipeline_train.run_proxy_eval(
        {"name": "OBL_L1", "save_path": str(checkpoint_dir)},
        gpu=None,
        dry_run=False,
        num_rollouts=1,
    )
    assert (checkpoint_dir / "proxy_eval").is_dir()

assert train.make_train.__name__ == "make_train"
"""

WORKFLOW_CASES = (
        (
            "folder",
            (
                "tests/src/rl/evaluation/test_eval_folder_execution.py::"
                "test_run_folder_eval_calls_cross_play_once_for_folder",
            ),
        ),
        (
            "self-play-and-cross-play",
            (
                "tests/src/rl/evaluation/test_eval_folder_execution.py::"
                "test_run_folder_eval_all_models_runs_sp_and_xp",
                "tests/src/rl/evaluation/test_eval_folder_execution.py::"
                "test_get_cross_play_scores_uses_num_games_with_explicit_game_seed",
            ),
        ),
        (
            "rendering",
            (
                "tests/src/rl/evaluation/test_eval_folder_execution.py::"
                "test_run_folder_eval_render_uses_single_game_renderer",
                "tests/src/rl/evaluation/test_game_render.py::"
                "test_compact_game_state_renders_complete_authority_snapshot",
            ),
        ),
        (
            "replay",
            (
                "tests/src/hanabi_live/test_cli_replay.py::"
                "test_replay_open_imports_saved_replay_and_prints_local_url",
            ),
        ),
        (
            "proxy",
            (
                "tests/src/rl/proxy_eval/test_h_group_integration_boundaries.py::"
                "test_proxy_evaluation_uses_raw_authority_inside_log_wrapper",
            ),
        ),
        (
            "normal-live",
            (
                "tests/src/hanabi_live/test_cli_random_bot.py::"
                "test_play_runs_random_bot_and_writes_replay_without_hsm_modules",
            ),
        ),
        (
            "external-willflame",
            (
                "tests/src/willflame_interface/test_eval_driver_results.py::"
                "test_run_eval_uses_external_bot_url_without_spawning_adapter",
            ),
        ),
    )

BELIEF_EVALUATION_SCHEDULE_RUNS_WITHOUT_HSM_SOURCE = """
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp

from rl.evaluation import eval as evaluation
from rl.evaluation import belief_evaluation


class FakeEnvironment:
    agents = ("agent_0", "agent_1")
    num_agents = 2
    num_colors = 5
    num_ranks = 5
    hand_size = 5

    def observation_space(self, _agent):
        '''Expose the fixed observation dimensions used by this fixture.

        Args:
            _agent: Agent identifier accepted by the environment interface.

        Returns:
            The fixture observation shape.
        '''

        # Return the original eight-component observation shape.
        return SimpleNamespace(shape=(8,))

    def action_space(self, _agent):
        '''Expose the fixed action count used by this fixture.

        Args:
            _agent: Agent identifier accepted by the environment interface.

        Returns:
            The fixture action-space size.
        '''

        # Return the original twenty-one-action space.
        return SimpleNamespace(n=21)


class FakeAgent:
    def __init__(self, _config, _environment):
        '''Accept the actor constructor inputs without creating a policy.

        Args:
            _config: Evaluation configuration accepted by the fake actor.
            _environment: Environment accepted by the fake actor.
        '''

        # Keep construction inert so this scenario exercises only callback scheduling.
        pass

    def initialize_params(self, *_args):
        '''Return the fixed actor parameters needed by evaluation setup.

        Args:
            *_args: Initialization inputs accepted by the fake actor.

        Returns:
            The original one-element zero weight mapping.
        '''

        # Supply fixed weights without running a neural-network initializer.
        return {"weights": jnp.zeros((1,))}


base_config = {
    "ENV_NAME": "hanabi",
    "ENV_KWARGS": {"num_agents": 2},
    "OBL": False,
    "ACTING_PLAYER_ONLY": False,
    "PUBLIC_RNN": False,
    "NUM_ENVS": 1,
    "SEED": 0,
    "LAYER_WIDTH": 8,
    "NUM_RNN_LAYERS": 1,
    "NUM_FF_LAYERS_ENCODER": 1,
    "NUM_FF_LAYERS_DECODER": 0,
    "BELIEF_MODEL_FOLDER": False,
    "BM_LR": 0.001,
    "ACTOR_CRITIC_FOLDER": False,
    "RNN": False,
    "EVAL_POLICY": False,
    "EVAL_BELIEF_MODEL": True,
}
belief_calls = []


def evaluate_beliefs(_state, _params, conv_idx, config):
    '''Record the scheduled belief callback and return its fixed metrics.

    Args:
        _state: Belief state accepted by the callback.
        _params: Actor parameters accepted by the callback.
        conv_idx: Convention index selected by evaluation.
        config: Evaluation configuration selecting the verifier route.

    Returns:
        The original accuracy and convention-following arrays.
    '''

    # Record the convention route before returning the unchanged callback results.
    belief_calls.append((conv_idx, config["VERIFIER_TYPE"]))
    return jnp.asarray([0.75]), jnp.asarray([0.5])


with (
    patch.object(evaluation.jaxmarl, "make", return_value=FakeEnvironment()),
    patch.object(
        belief_evaluation,
        "BeliefModel",
        return_value=SimpleNamespace(apply=lambda *_args, **_kwargs: None),
    ),
    patch.object(
        belief_evaluation.TrainState,
        "create",
        side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
    ),
    patch.object(evaluation, "Agent", FakeAgent),
    patch.object(
        evaluation.ActorCritic,
        "initialize_hidden_state",
        return_value=jnp.zeros((1, 1, 8)),
    ),
    patch.object(
        evaluation,
        "get_verifier",
        return_value=(object(), ["Legacy"]),
    ),
    patch.object(evaluation, "evaluate_belief_models", evaluate_beliefs),
):
    hsm_config = dict(
        base_config,
        VERIFIER_TYPE="h-group",
        HSM_ENABLE_MCVP=False,
    )
    evaluation.evaluate(hsm_config)
    assert belief_calls == []

    legacy_config = dict(
        base_config,
        VERIFIER_TYPE="unit",
        CONVENTIONS=[["C", 0, "R", 1]],
    )
    evaluation.evaluate(legacy_config)

assert belief_calls == [(0, "unit")]
"""

EVALUATION_SUBPROCESS_AND_FALLBACK_BOUNDARIES_RUN_WITHOUT_HSM_SOURCE = """
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


from rl.evaluation import eval_folder
from rl.proxy_eval import run_pipeline_eval

assert eval_folder._run_streaming(
    [sys.executable, "-c", "print('folder-child-ok')"],
    repo_root=Path.cwd(),
) == 0

with tempfile.TemporaryDirectory() as directory:
    pipeline_root = Path(directory) / "pipeline"
    checkpoint_dir = pipeline_root / "OBL_L1"
    checkpoint_dir.mkdir(parents=True)
    (checkpoint_dir / "seed_0.safetensors").write_bytes(b"")
    (checkpoint_dir / "pipeline_config.yaml").write_text(
        "{}\\n",
        encoding="utf-8",
    )
    results_root = Path(directory) / "results"
    run_pipeline_eval._eval_pipeline_run(
        pipeline_root,
        results_root,
        num_rollouts=1,
        gpu=None,
        dry_run=True,
        resume=False,
        use_vmap=False,
    )
    assert (results_root / "OBL_L1" / "summary.json").is_file()

real_run = subprocess.run


def run_proxy_child(_command, **_kwargs):
    '''Run the fixed child process used to test proxy result parsing.

    Args:
        _command: Proxy command accepted by the substituted runner.
        **_kwargs: Subprocess options accepted by the substituted runner.

    Returns:
        Completed process containing the fixed cross-play score.
    '''

    # Launch the same controlled score-producing child and retain its captured output.
    return real_run(
        [sys.executable, "-c", "print('Cross-play result: 17.0')"],
        check=False,
        capture_output=True,
        text=True,
    )


with patch.object(run_pipeline_eval.subprocess, "run", run_proxy_child):
    output = run_pipeline_eval._run_crossplay(
        "policy-one.yaml",
        "policy-two.yaml",
        num_rollouts=1,
        gpu=None,
        dry_run=False,
    )

assert run_pipeline_eval.parse_score(output) == 17.0
"""
