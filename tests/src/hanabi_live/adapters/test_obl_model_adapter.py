"""Live adapter contracts against the shared evaluation policy."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest

from tests.src.rl.models.checkpoint_test_support import (
    FIXTURE_CHECKPOINT_DIR,
    _agent_with_live_legal_actions,
    _write_rcpo_checkpoint_folder,
)


def test_live_obl_adapter_matches_eval_action_with_committed_fixture() -> None:
    """Check live obl adapter matches eval action with committed fixture."""

    # Compare the adapter action against direct greedy inference from the committed checkpoint.
    from hanabi_live.adapters.obl_model import load_model_adapter
    from rl.evaluation.eval_inference import load_eval_inference_policy

    adapter = load_model_adapter(str(FIXTURE_CHECKPOINT_DIR))
    adapter.start_game(_start_game_payload())

    inference = load_eval_inference_policy(FIXTURE_CHECKPOINT_DIR)
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)

    hidden_state = inference.initial_hidden_state(batch_size=1)
    result = inference.greedy_action(
        observation=obs[agent_id],
        legal_actions=legal_moves[agent_id],
        hidden_state=hidden_state,
    )
    legal_indices = np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist()
    legal_labels = [inference.canonical_action_label(index) for index in legal_indices]

    action = adapter.choose_action(
        {
            "observation": np.asarray(obs[agent_id]).tolist(),
            "legal_action_mask": np.asarray(legal_moves[agent_id]).tolist(),
            "legal_actions": legal_labels,
        }
    )

    assert action == inference.canonical_action_label(result.action_index)



def test_model_folder_defaults_to_seed_zero_checkpoint(
    monkeypatch, tmp_path: Path
) -> None:
    """Check model folder defaults to seed zero checkpoint.

    Args:
        monkeypatch: Pytest fixture that restores patched objects and environment variables.
        tmp_path: Isolated directory supplied by pytest.
    """

    # Record policy loading and check that the default folder selection chooses seed zero.
    checkpoint_dir = tmp_path / "rcpo-checkpoint"
    checkpoint_dir.mkdir()
    config_path = checkpoint_dir / "config.yaml"
    config_path.write_text("{}\n")
    (checkpoint_dir / "AAA_seed_1.safetensors").write_bytes(b"")
    seed_zero_checkpoint = checkpoint_dir / "IPPO_2P_seed_0.safetensors"
    seed_zero_checkpoint.write_bytes(b"")
    captured: dict[str, Path | None] = {}

    import rl.evaluation.eval_inference as eval_inference

    def fake_load_eval_inference_policy(
        checkpoint_dir_arg,
        *,
        config_path=None,
        checkpoint_path=None,
    ):
        """Capture policy loading arguments and return the test policy.

        Args:
            checkpoint_dir_arg: Checkpoint directory passed to the policy loader.
            config_path: Optional sidecar configuration file.
            checkpoint_path: Selected checkpoint file.

        Returns:
            A fixture policy object after recording the requested paths.
        """

        # Normalize the received paths before exposing them to the checkpoint-selection assertions.
        captured["checkpoint_dir"] = Path(checkpoint_dir_arg)
        captured["config_path"] = Path(config_path) if config_path is not None else None
        captured["checkpoint_path"] = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        return object()

    monkeypatch.setattr(
        eval_inference,
        "load_eval_inference_policy",
        fake_load_eval_inference_policy,
    )

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir))

    assert adapter.checkpoint_path == seed_zero_checkpoint
    assert captured == {
        "checkpoint_dir": checkpoint_dir,
        "config_path": config_path,
        "checkpoint_path": seed_zero_checkpoint,
    }



def test_live_obl_adapter_translates_eval_slot_to_hanabi_live_action() -> None:
    """Check live obl adapter translates eval slot to hanabi live action."""

    # Return a fixed policy slot and check its translation to the Hanabi.live card position.
    from hanabi_live.adapters.obl_model import OblModelPathAdapter
    from rl.evaluation.eval_inference import GreedyAction

    hidden_state = object()

    class FakeInference:
        def greedy_action(self, **_kwargs):
            """Return the test policy’s predetermined action and carry.

            Args:
                **_kwargs: Unused keyword arguments accepted by the test double.

            Returns:
                The predetermined policy action and recurrent carry.
            """

            # Use the case’s fixed response so the adapter’s translation or carry handling can be checked.
            return GreedyAction(
                action_index=6,
                action_label="P1",
                hidden_state=hidden_state,
            )

        def canonical_action_label(self, action_index: int) -> str:
            """Translate the test action into its canonical Live label.

            Args:
                action_index: Environment action ID to translate.

            Returns:
                The canonical Live label for the fixture action.
            """

            # Return the case’s protocol label independently of the adapter under test.
            assert action_index == 6
            return "play_slot_1"

    adapter = OblModelPathAdapter(
        model_path=Path("/models/rcpo"),
        checkpoint_path=Path("/models/rcpo/seed_0.safetensors"),
        config_path=Path("/models/rcpo/config.yaml"),
        inference=FakeInference(),
        hidden_state=hidden_state,
    )

    action = adapter.choose_action(
        {
            "observation": [0.0],
            "legal_action_mask": [1],
            "legal_actions": [
                '{"type":0,"target":40,"value":0}',
                '{"type":0,"target":41,"value":0}',
            ],
        }
    )

    assert action == '{"type":0,"target":41,"value":0}'



def test_live_obl_adapter_uses_cached_policy_observation_for_action() -> None:
    """Check live obl adapter uses cached policy observation for action."""

    # Supply a cached policy observation and check that inference receives that exact observation.
    from hanabi_live.adapters.obl_model import OblModelPathAdapter
    from rl.evaluation.eval_inference import GreedyAction

    hidden_state = object()
    calls: list[dict] = []

    class FakeInference:
        def greedy_action(self, **kwargs):
            """Return the test policy’s predetermined action and carry.

            Args:
                **kwargs: Keyword arguments recorded or accepted by the test double.

            Returns:
                The predetermined policy action and recurrent carry.
            """

            # Use the case’s fixed response so the adapter’s translation or carry handling can be checked.
            calls.append(kwargs)
            return GreedyAction(
                action_index=6,
                action_label="P1",
                hidden_state=hidden_state,
            )

        def canonical_action_label(self, action_index: int) -> str:
            """Translate the test action into its canonical Live label.

            Args:
                action_index: Environment action ID to translate.

            Returns:
                The canonical Live label for the fixture action.
            """

            # Return the case’s protocol label independently of the adapter under test.
            assert action_index == 6
            return "play_slot_1"

    adapter = OblModelPathAdapter(
        model_path=Path("/models/rcpo"),
        checkpoint_path=Path("/models/rcpo/seed_0.safetensors"),
        config_path=Path("/models/rcpo/config.yaml"),
        inference=FakeInference(),
        hidden_state=hidden_state,
    )

    adapter.observe_policy_state(
        {
            "observation": [0.0, 1.0],
            "legal_action_mask": [1, 0],
        }
    )
    action = adapter.choose_action(
        {
            "observation": [0.0, 1.0],
            "legal_action_mask": [1, 0],
            "legal_actions": ["play_slot_1"],
        }
    )

    assert action == "play_slot_1"
    assert len(calls) == 1



def test_live_obl_adapter_translates_eval_rank_clue_to_hanabi_live_value() -> None:
    """Check live obl adapter translates eval rank clue to hanabi live value."""

    # Return a fixed rank-clue action and check the Hanabi.live clue value.
    from hanabi_live.adapters.obl_model import OblModelPathAdapter
    from rl.evaluation.eval_inference import GreedyAction

    hidden_state = object()

    class FakeInference:
        def greedy_action(self, **_kwargs):
            """Return the test policy’s predetermined action and carry.

            Args:
                **_kwargs: Unused keyword arguments accepted by the test double.

            Returns:
                The predetermined policy action and recurrent carry.
            """

            # Use the case’s fixed response so the adapter’s translation or carry handling can be checked.
            return GreedyAction(
                action_index=19,
                action_label="H5 to P1 relative",
                hidden_state=hidden_state,
            )

        def canonical_action_label(self, action_index: int) -> str:
            """Translate the test action into its canonical Live label.

            Args:
                action_index: Environment action ID to translate.

            Returns:
                The canonical Live label for the fixture action.
            """

            # Return the case’s protocol label independently of the adapter under test.
            assert action_index == 19
            return "clue_rank_4"

    adapter = OblModelPathAdapter(
        model_path=Path("/models/rcpo"),
        checkpoint_path=Path("/models/rcpo/seed_0.safetensors"),
        config_path=Path("/models/rcpo/config.yaml"),
        inference=FakeInference(),
        hidden_state=hidden_state,
    )

    action = adapter.choose_action(
        {
            "observation": [0.0],
            "legal_action_mask": [1],
            "legal_actions": [
                '{"type":3,"target":1,"value":4}',
                '{"type":3,"target":1,"value":5}',
            ],
        }
    )

    assert action == '{"type":3,"target":1,"value":5}'



@pytest.mark.parametrize(
    ("canonical_action", "legal_actions", "expected_action"),
    [
        (
            "clue_color_4",
            ['{"type":2,"target":1,"value":4}', '{"type":2,"target":1,"value":3}'],
            '{"type":2,"target":1,"value":3}',
        ),
        (
            "clue_color_3",
            ['{"type":2,"target":1,"value":3}', '{"type":2,"target":1,"value":4}'],
            '{"type":2,"target":1,"value":4}',
        ),
    ],
)
def test_live_obl_adapter_translates_eval_color_clue_to_hanabi_live_suit(
    canonical_action: str,
    legal_actions: list[str],
    expected_action: str,
) -> None:
    """Check live obl adapter translates eval color clue to hanabi live suit.

    Args:
        canonical_action: Canonical Live action label expected for the fixture.
        legal_actions: Live action labels supplied to the adapter.
        expected_action: Expected protocol action for this parameterized case.
    """

    # Return a fixed color-clue action and check the corresponding Hanabi.live suit.
    from hanabi_live.adapters.obl_model import OblModelPathAdapter
    from rl.evaluation.eval_inference import GreedyAction

    hidden_state = object()

    class FakeInference:
        def greedy_action(self, **_kwargs):
            """Return the test policy’s predetermined action and carry.

            Args:
                **_kwargs: Unused keyword arguments accepted by the test double.

            Returns:
                The predetermined policy action and recurrent carry.
            """

            # Use the case’s fixed response so the adapter’s translation or carry handling can be checked.
            return GreedyAction(
                action_index=18,
                action_label=canonical_action,
                hidden_state=hidden_state,
            )

        def canonical_action_label(self, action_index: int) -> str:
            """Translate the test action into its canonical Live label.

            Args:
                action_index: Environment action ID to translate.

            Returns:
                The canonical Live label for the fixture action.
            """

            # Return the case’s protocol label independently of the adapter under test.
            assert action_index == 18
            return canonical_action

    adapter = OblModelPathAdapter(
        model_path=Path("/models/rcpo"),
        checkpoint_path=Path("/models/rcpo/seed_0.safetensors"),
        config_path=Path("/models/rcpo/config.yaml"),
        inference=FakeInference(),
        hidden_state=hidden_state,
    )

    action = adapter.choose_action(
        {
            "observation": [0.0],
            "legal_action_mask": [1],
            "legal_actions": legal_actions,
        }
    )

    assert action == expected_action



def test_live_obl_adapter_reuses_eval_inference_seam(tmp_path: Path) -> None:
    """Check live obl adapter reuses eval inference seam.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Load the fixture through the adapter and inspect its shared evaluation-inference policy.
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir))
    start_game = {
        "game_seed": 400,
        "game_index": 0,
        "deck_order": [{"color": 0, "rank": 0}],
        "seat_order": [0, 1],
        "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
        "roster_player_id": "roster_player_0",
        "current_seat_id": "seat_0",
    }
    adapter.start_game(start_game)

    inference = adapter.inference
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)
    legal_labels = [
        inference.encode_action(index)
        for index in np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist()
    ]

    action = adapter.choose_action(
        {
            "observation": np.asarray(obs[agent_id]).tolist(),
            "legal_action_mask": np.asarray(legal_moves[agent_id]).tolist(),
            "legal_actions": legal_labels,
        }
    )

    assert action in legal_labels



def test_live_obl_adapter_returns_canonical_live_action_label(tmp_path: Path) -> None:
    """Check live obl adapter returns canonical live action label.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Compare the adapter label with the policy action translated to canonical Live notation.
    checkpoint_dir = _write_rcpo_checkpoint_folder(tmp_path)

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir))
    adapter.start_game(_start_game_payload())

    inference = adapter.inference
    obs, state = inference.env.reset(jax.random.PRNGKey(0))
    legal_moves = inference.env.get_legal_moves(state)
    agent_id = _agent_with_live_legal_actions(inference, legal_moves)
    hidden_state = inference.initial_hidden_state(batch_size=1)
    result = inference.greedy_action(
        observation=obs[agent_id],
        legal_actions=legal_moves[agent_id],
        hidden_state=hidden_state,
    )
    legal_labels = [
        _canonical_action_label(inference, index)
        for index in np.where(np.asarray(legal_moves[agent_id]) == 1)[0].tolist()
    ]

    action = adapter.choose_action(
        {
            "observation": np.asarray(obs[agent_id]).tolist(),
            "legal_action_mask": np.asarray(legal_moves[agent_id]).tolist(),
            "legal_actions": legal_labels,
        }
    )

    assert action == _canonical_action_label(inference, result.action_index)



def test_live_obl_adapter_loads_file_model_path_with_sidecar_config(
    tmp_path: Path,
) -> None:
    """Check live obl adapter loads file model path with sidecar config.

    Args:
        tmp_path: Isolated directory supplied by pytest.
    """

    # Resolve a direct checkpoint file using the configuration saved beside it.
    checkpoint_dir = _write_rcpo_checkpoint_folder(
        tmp_path,
        config_filename="seed0.yaml",
    )

    from hanabi_live.adapters.obl_model import load_model_adapter

    adapter = load_model_adapter(str(checkpoint_dir / "seed0.safetensors"))

    assert adapter.config_path == checkpoint_dir / "seed0.yaml"
    assert adapter.inference.checkpoint_path == checkpoint_dir / "seed0.safetensors"



def _start_game_payload() -> dict:
    """Return the original Live game-start message.

    Returns:
        The original seeded Live game-start payload.
    """

    # Supply fixed seed, seating, and roster fields for adapter initialization.
    return {
        "game_seed": 400,
        "game_index": 0,
        "deck_order": [{"color": 0, "rank": 0}],
        "seat_order": [0, 1],
        "roster_player_to_seat_id": {"0": "seat_0", "1": "seat_1"},
        "roster_player_id": "roster_player_0",
        "current_seat_id": "seat_0",
    }



def _canonical_action_label(inference, action_index: int) -> str:
    """Describe an environment action using the Live protocol vocabulary.

    Args:
        inference: Loaded policy and environment used for the check.
        action_index: Environment action ID to translate.

    Returns:
        The canonical Live label for the environment action.
    """

    # Separate noop, card slots, and clues using the environment’s existing action ranges.
    hand_size = inference.env.hand_size
    if action_index == inference.env.action_space(inference.env.agents[0]).n - 1:
        return "noop"
    if action_index < hand_size:
        return f"discard_slot_{action_index}"
    if action_index < 2 * hand_size:
        return f"play_slot_{action_index - hand_size}"
    color_count = inference.env.num_colors
    clue_index = action_index - (2 * hand_size)
    if clue_index < color_count:
        return f"clue_color_{clue_index}"
    return f"clue_rank_{clue_index - color_count}"

