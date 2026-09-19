"""Adapt convention-trained checkpoints to proxy evaluation."""
import os
from typing import Optional
import jax.numpy as jnp
from flax.core import freeze, unfreeze
from flax.traverse_util import unflatten_dict
from rl.proxy_eval.policy_config import (
    load_yaml_dict_resolved, unwrap_state,
)


class RLConvPolicy:
    """
    Wrapper around `rl.models.agent.Agent` + convention verifier masking.

    Requires:
    - a full ActorCritic params tree from a `.safetensors` file (not actor-only)
    - a config yaml that includes at least the keys needed by ActorCritic + convention verifier
    """

    def __init__(
        self,
        config_yaml_path: Optional[str],
        env,
        eval_mode: str,
        params_path: Optional[str] = None,
        config_dict: Optional[dict] = None,
    ):
        """Initialize the policy and its checkpoint-compatible state.

        Args:
            config_yaml_path: Optional training configuration YAML path.
            env: Raw or wrapped Hanabi environment.
            eval_mode: Greedy or sampled policy execution mode.
            params_path: Optional checkpoint file path.
            config_dict: Optional in-memory training configuration.

        Returns:
            None.
        """


        from rl.models.agent import Agent as TrainAgent  # noqa: WPS433 (initialize policy dependencies lazily)
        from safetensors.flax import load_file as st_load_flax  # noqa: WPS433

        if config_dict is None and config_yaml_path is None:
            raise ValueError(
                "rl_conv requires either a config dict (from --pol*_cfg) "
                "or --pol*_config_yaml pointing to the training config yaml."
            )

        config = dict(config_dict) if isinstance(config_dict, dict) else load_yaml_dict_resolved(config_yaml_path)
        # Use the CLI eval_mode to drive greedy vs sampling.
        config["GREEDY_EVAL"] = bool(eval_mode == "greedy")

        # Match the derived-config behavior used in `rl.evaluation.eval` and `rl.training.train`.
        # These flags affect how observations are sliced/combined inside ActorCritic.
        self._apply_derived_flags(config, env)

        self._validate_config(config, config_yaml_path)

        params_path = self._resolve_checkpoint(config, params_path, config_yaml_path)

        self._validate_environment(config, env)

        # Canonical HSM never changes policy availability. Legacy checkpoints
        # retain only their explicitly configured reproduction masking.
        if config.get("VERIFIER_TYPE") == "h-group":
            self.verifier = None
            self.mask_type = None
        else:
            from rl.conventions.utils import get_verifier  # noqa: WPS433

            self.verifier, _ = get_verifier(config)
            self.mask_type = config.get("CONV_PI_INJECTION", None)

        # Load full ActorCritic params (eval.py style).
        flat = st_load_flax(params_path)
        params = unflatten_dict(flat, sep=",")
        # Some checkpoints may already be nested under "params"; we keep as-is.
        self.params = freeze(params) if isinstance(params, dict) else params

        self._configure_observations(config, env)

        # Now build the training Agent with the possibly-updated config.
        self.agent = TrainAgent(config, env)

    @staticmethod
    def _apply_derived_flags(config: dict, env) -> None:
        """Apply the same config post-processing as `rl.evaluation.eval` / `rl.training.train`.

        This ensures we evaluate the policy with the same forward-path toggles it was trained with.

        Args:
            config: Training configuration, including derived policy flags.
            env: Raw or wrapped Hanabi environment.

        Returns:
            None.
        """
        if config.get("OBL", False):
            config["PUBLIC_RNN"] = True
            # For OBL_APO, discounting/GAE are set to 1.0 in training/eval; not needed for action selection.
        else:
            # Without OBL, training forces this to False.
            config["ACTING_PLAYER_ONLY"] = False

        if config.get("PUBLIC_RNN", False):
            config["ACTOR_FF_STREAM"] = True
            config["CRITIC_FF_STREAM"] = True

    @staticmethod
    def _infer_obs_input_dim_from_params(params_tree, layer_width: int) -> Optional[int]:
        """Try to infer the observation input dimension from a checkpoint's Dense kernels.

        We look for 2D arrays shaped (in_dim, layer_width) where in_dim != layer_width.
        The largest such in_dim is typically the raw observation dim (or critic input dim).

        Args:
            params_tree: Checkpoint parameter tree to inspect.
            layer_width: Configured recurrent feature width.

        Returns:
            Largest candidate observation input width, or None.
        """
        leaves = []

        def rec(x):
            """Collect checkpoint leaves for the subsequent shape heuristic.

            Args:
                x: Nested checkpoint mapping, sequence, or parameter array.

            Returns:
                None.
            """

            # Walk dictionaries and sequences to collect parameter leaves for the shape heuristic.

            if isinstance(x, dict):
                for v in x.values():
                    rec(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    rec(v)
            else:
                leaves.append(x)

        # `freeze` may wrap a dict-like; unfreeze handles both.
        try:
            rec(unfreeze(params_tree))
        except Exception:
            rec(params_tree)

        candidates = []
        for arr in leaves:
            shape = getattr(arr, "shape", None)
            if not shape or len(shape) != 2:
                continue
            if int(shape[1]) != int(layer_width):
                continue
            in_dim = int(shape[0])
            if in_dim != int(layer_width):
                candidates.append(in_dim)
        return max(candidates) if candidates else None

    @staticmethod
    def _find_dense_kernel_in_dim(params_tree, dense_name: str) -> Optional[int]:
        """Find the input dim of a specific Dense module kernel in a Flax params tree.

        Returns kernel.shape[0] if found, else None.

        Args:
            params_tree: Checkpoint parameter tree to inspect.
            dense_name: Flax Dense module name to locate.

        Returns:
            Matching kernel input width, or None when unavailable.
        """
        try:
            tree = unfreeze(params_tree)
        except Exception:
            tree = params_tree

        # Common case: {'params': {'Dense_0': {'kernel': ...}}}
        try:
            kernel = tree["params"][dense_name]["kernel"]
            shape = getattr(kernel, "shape", None)
            if shape and len(shape) == 2:
                return int(shape[0])
        except Exception:
            pass

        found = None

        def rec(x):
            """Record the first matching Dense kernel width in traversal order.

            Args:
                x: Nested checkpoint mapping, sequence, or parameter array.

            Returns:
                None.
            """

            # Stop after the first matching kernel to preserve traversal precedence.
            nonlocal found
            if found is not None:
                return
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == dense_name and isinstance(v, dict) and "kernel" in v:
                        ker = v.get("kernel", None)
                        shp = getattr(ker, "shape", None)
                        if shp and len(shp) == 2:
                            found = int(shp[0])
                            return
                    rec(v)
            elif isinstance(x, (list, tuple)):
                for v in x:
                    rec(v)

        rec(tree)
        return found

    def initialize_hidden_state(self, num_agents: int):
        """Initialize policy carry for the environment agents.

        Args:
            num_agents: Number of environment agents.

        Returns:
            Initialized policy recurrent state.
        """

        # Agent.initialize_hidden_state expects (rnn, num_rnn_layers, batch_size, hidden_size)
        cfg = self.agent.model.config
        return self.agent.initialize_hidden_state(
            cfg["RNN"],
            cfg["NUM_RNN_LAYERS"],
            num_agents,
            cfg["LAYER_WIDTH"],
        )

    def mask_legal_moves(self, env, env_state, legal_moves_dict):
        """Apply only the checkpoint configured legacy convention masks.

        Args:
            env: Raw or wrapped Hanabi environment.
            env_state: Current raw or wrapped environment state.
            legal_moves_dict: Legal-action masks indexed by environment agent.

        Returns:
            Original or convention-masked legal-action dictionaries.
        """

        if self.mask_type in (None, False, "", "none", "None"):
            return legal_moves_dict
        raw_state = unwrap_state(env_state)
        masks = self.mask_type
        # Normalize mask list length to match this policy's verifier (eval may use different convention_cfg).
        # If trained with fewer conventions than the eval verifier has, pad with False (no masking).
        num_v = getattr(self.verifier, "num_verifiers", None)
        if num_v is not None and isinstance(masks, (list, tuple)):
            if len(masks) > num_v:
                masks = list(masks)[:num_v]
            elif len(masks) < num_v:
                masks = list(masks) + [False] * (num_v - len(masks))
        return self.verifier.get_available_actions(env.agents, raw_state, legal_moves_dict, masks)

    def _act_impl(self, params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        """Run policy inference and return selected actions with updated carry.

        Args:
            params: Explicit policy parameter tree.
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            env_state: Current raw or wrapped environment state.
            eval_mode: Compatibility argument; the mode selected at construction is used.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        agents = list(obs_dict.keys())
        B = len(agents)

        obs_batch = jnp.stack([obs_dict[a] for a in agents])  # (B,O)
        avail_batch = jnp.stack([legal_moves_dict[a] for a in agents])  # (B,A)
        done_batch = jnp.repeat(jnp.array(done_scalar)[None], B, axis=0)  # (B,)

        if self._strip_other_hands:
            obs_batch = obs_batch[:, self._private_size:]

        if self._prepend_other_hands:
            # Reconstruct (P-1)*H*C*R other-hands vector per player and prepend.
            if env_state is None:
                raise ValueError(
                    "This checkpoint expects observations with other-hands features prepended, "
                    "but RLConvPolicy.act was called without env_state."
                )
            raw_state = unwrap_state(env_state)
            if raw_state is None or not hasattr(raw_state, "player_hands"):
                raise ValueError(
                    "Need env_state with `player_hands` to reconstruct other-hands obs. "
                    "Make sure env_state passed to RLConvPolicy.act is the wrapped env state."
                )
            hands_PHCR = raw_state.player_hands  # (P,H,C,R)
            P = hands_PHCR.shape[0]
            other_list = []
            for i in range(P):
                vecs = []
                for j in range(P):
                    if j == i:
                        continue
                    vecs.append(hands_PHCR[j].reshape(-1))
                other_i = jnp.concatenate(vecs, axis=0) if len(vecs) > 1 else vecs[0]
                other_list.append(other_i)
            other_PZ = jnp.stack(other_list, axis=0)  # (P,Z)
            obs_batch = jnp.concatenate([other_PZ, obs_batch], axis=-1)

        hidden_state, action_B = self.agent.act(
            params, obs_batch, done_batch, avail_batch, hidden_state, rng
        )
        return action_B.astype(jnp.int32), hidden_state

    def act(self, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        """Select actions using the policy stored parameters.

        Args:
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            env_state: Current raw or wrapped environment state.
            eval_mode: Compatibility argument; the mode selected at construction is used.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        # Apply the policy with its stored parameters and return the action with its next carry.

        return self._act_impl(self.params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state, eval_mode)

    def act_with_params(self, params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state=None, eval_mode: str = "greedy"):
        """Same as act() but with explicit params (for vmap over params).

        Args:
            params: Explicit policy parameter tree.
            obs_dict: Current observations indexed by environment agent.
            done_scalar: Scalar completion flag used to reset recurrent carries.
            legal_moves_dict: Legal-action masks indexed by environment agent.
            rng: JAX random key for this operation.
            hidden_state: Current recurrent policy state.
            env_state: Current raw or wrapped environment state.
            eval_mode: Compatibility argument; the mode selected at construction is used.

        Returns:
            Integer action vector and updated recurrent carry.
        """

        # Pass the supplied parameters through the same action-selection path.
        return self._act_impl(params, obs_dict, done_scalar, legal_moves_dict, rng, hidden_state, env_state, eval_mode)


    def _validate_config(self, config, config_yaml_path):
        """Require the architecture keys needed by ActorCritic.

        Args:
            config: Training configuration, including derived policy flags.
            config_yaml_path: Optional training configuration YAML path.

        Returns:
            None.
        """

        # Validate config has the keys ActorCritic expects (give a friendly error early).
        required_keys = [
            "ENV_KWARGS",
            "RNN",
            "NUM_RNN_LAYERS",
            "NUM_FF_LAYERS",
            "LAYER_WIDTH",
            "TRAIN_BELIEF_MODEL",
            "ACTOR_CRITIC_FOLDER",
            "PUBLIC_RNN",
            "CRITIC_CENTRALIZED",
            "ACTOR_FF_STREAM",
            "CRITIC_FF_STREAM",
            "MULTIPLY_PUBLIC_PRIVATE",
        ]
        missing = [k for k in required_keys if k not in config]
        if missing:
            raise ValueError(
                "rl_conv config yaml is missing required keys for ActorCritic: "
                + ", ".join(missing)
                + f"\nPath: {config_yaml_path}"
            )


    def _resolve_checkpoint(self, config, params_path, config_yaml_path):
        """Select the explicit checkpoint or the first sorted checkpoint.

        Args:
            config: Training configuration, including derived policy flags.
            params_path: Optional checkpoint file path.
            config_yaml_path: Optional training configuration YAML path.

        Returns:
            Selected checkpoint path.
        """

        # Determine which checkpoint to load.
        # - If an explicit params path is given, use it.
        # - Else, load from ACTOR_CRITIC_FOLDER the same way `eval.py` does (sorted, first file).
        if params_path is None:
            actor_critic_folder = config.get("ACTOR_CRITIC_FOLDER", None)
            if not actor_critic_folder:
                raise ValueError(
                    "rl_conv requires either --pol*_params OR a config yaml with ACTOR_CRITIC_FOLDER set.\n"
                    f"Config path: {config_yaml_path}"
                )
            if not os.path.isdir(actor_critic_folder):
                raise ValueError(f"ACTOR_CRITIC_FOLDER is not a directory: {actor_critic_folder}")
            ckpts = sorted([f for f in os.listdir(actor_critic_folder) if f.endswith(".safetensors")])
            if not ckpts:
                raise ValueError(f"No .safetensors checkpoints found in ACTOR_CRITIC_FOLDER={actor_critic_folder}")
            params_path = os.path.join(actor_critic_folder, ckpts[0])
        return params_path


    def _validate_environment(self, config, env):
        """Reject checkpoint and environment topology mismatches.

        Args:
            config: Training configuration, including derived policy flags.
            env: Raw or wrapped Hanabi environment.

        Returns:
            None.
        """

        # Validate env settings match (avoids silent shape mismatches).
        env_kwargs = config.get("ENV_KWARGS", {})
        cfg_num_agents = int(env_kwargs.get("num_agents", env.num_agents))
        cfg_num_colors = int(env_kwargs.get("num_colors", env.num_colors))
        cfg_num_ranks = int(env_kwargs.get("num_ranks", env.num_ranks))
        cfg_hand_size = 5 if cfg_num_agents <= 3 else 4
        if (cfg_num_agents != env.num_agents) or (cfg_num_colors != env.num_colors) or (cfg_num_ranks != env.num_ranks) or (cfg_hand_size != env.hand_size):
            raise ValueError(
                "rl_conv config/env mismatch.\n"
                f"Config expects num_agents={cfg_num_agents}, num_colors={cfg_num_colors}, num_ranks={cfg_num_ranks}, hand_size={cfg_hand_size}\n"
                f"Env has      num_agents={env.num_agents}, num_colors={env.num_colors}, num_ranks={env.num_ranks}, hand_size={env.hand_size}\n"
                "Fix by passing matching --num_players or using a config from the same environment."
            )


    def _configure_observations(self, config, env):
        """Infer checkpoint observation widths and required hand features.

        Args:
            config: Training configuration, including derived policy flags.
            env: Raw or wrapped Hanabi environment.

        Returns:
            None.
        """

        # ---------
        # Observation + PUBLIC_RNN compatibility
        # ---------
        # The ActorCritic creates Dense modules in a fixed order; shape errors often mention
        # e.g. "/Dense_6". We use those kernels to infer what the checkpoint expects.
        #
        # - Dense_0 is applied to obs_actor_TBO (the *full* observation vector).
        # - Dense_6 is applied to obs_rnn_TB_ (either full obs or public slice depending on PUBLIC_RNN).
        self._layer_width = int(config["LAYER_WIDTH"])
        obs_shape = env.observation_space(env.agents[0]).shape
        self._env_obs_dim = int(obs_shape[0] if isinstance(obs_shape, tuple) else obs_shape)
        self._private_size = int((env.num_agents - 1) * env.hand_size * env.num_colors * env.num_ranks)

        dense0_in = self._find_dense_kernel_in_dim(self.params, dense_name="Dense_0")

        # Decide expected full obs dim from checkpoint (fall back to heuristic if missing).
        expected_full_obs_dim = dense0_in or self._infer_obs_input_dim_from_params(self.params, self._layer_width)

        # PUBLIC_RNN is read directly from the config (already correctly set by the caller,
        # e.g. make_model_cfg applies the same OBL→PUBLIC_RNN transform as train.py).
        # Determine whether we need to adapt other-hands features to match expected_full_obs_dim.
        self._expected_full_obs_dim = expected_full_obs_dim
        self._prepend_other_hands = bool(expected_full_obs_dim is not None and expected_full_obs_dim > self._env_obs_dim)
        self._strip_other_hands = bool(
            expected_full_obs_dim is not None
            and expected_full_obs_dim < self._env_obs_dim
            and (self._env_obs_dim - expected_full_obs_dim) == self._private_size
        )

