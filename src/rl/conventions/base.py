import jax
import jaxmarl
import jax.numpy as jnp
from typing import Tuple
from abc import ABC, abstractmethod
from jaxmarl.wrappers.baselines import JaxMARLWrapper
from functools import partial
import chex
from typing import Any, List, Union, Optional, Sequence
from flax import struct

N_ACTIONS = 21


class BaseConventionVerifier(ABC):

    @abstractmethod
    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Report whether the configured convention applies to this state.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.
        """

        # Use the provider contract to determine convention availability.
        raise NotImplementedError

    @abstractmethod
    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the configured convention action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.
        """

        # Keep convention masks under their existing provider ownership.
        raise NotImplementedError

    # @abstractmethod
    # def check_own_hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs) -> bool:
    #     raise NotImplementedError

    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> bool:
        """Report whether the acting action belongs to the convention domain.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether the acting action belongs to the convention domain.
        """

        # Select the acting action before recording the provider’s result.
        cur_player_idx = jnp.nonzero(state.cur_player_idx, size=1)[0][0]
        conv_action_mask = self.get_conv_action_idxs(state, **kwargs)
        return conv_action_mask[actions[cur_player_idx]]

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> Tuple[bool, bool, bool, bool]:
        # check if convention applies
        """Return convention applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Preserve provider order and the established diagnostic fields.
        convention_applies = self.check_convention_applies(state, **kwargs)

        # check if convention action is taken
        convention_action_taken = self.convention_action_taken(state, actions, **kwargs)

        # calculate convention stats
        convention_broken = jnp.logical_and(
            jnp.logical_not(convention_applies), convention_action_taken
        )
        convention_played = jnp.logical_and(convention_applies, convention_action_taken)

        return (
            convention_applies,
            convention_played,
            convention_broken,
            convention_action_taken,
            {},
        )

    def get_available_actions(
        self,
        agents: List[str],
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        avail_actions: dict,
        mask_type: str,
        **kwargs,
    ) -> dict:
        """Apply the configured convention masks to legal agent actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_type: Legacy IF, FI, combined, or IN mask selection.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent legal-action masks after configured convention restrictions.
        """

        # Preserve mask ordering before retaining legal, nonempty action support.
        convention_applies = self.check_convention_applies(state, **kwargs)
        if "IF" in mask_type:
            # avail_actions = self._set_hint_action_if_conv_applies(agents, state, avail_actions, **kwargs)
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: avail_actions,
                lambda: self._unset_conv_action(agents, state, avail_actions, **kwargs),
            )
        if "FI" in mask_type:
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_hint_action_only_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )
        if mask_type == "IN":
            avail_actions = jax.lax.cond(
                convention_applies,
                lambda: self._set_hint_action_if_conv_applies(
                    agents, state, avail_actions, **kwargs
                ),
                lambda: avail_actions,
            )

        return avail_actions

    def _unset_conv_action(self, agents, state, avail_actions, **kwargs):
        """Remove convention actions from each current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Keep other actions while clearing the provider’s convention IDs.
        conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_and(
                avail_actions[agent], jnp.logical_not(conv_action_idxs)
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_hint_action_only_if_conv_applies(
        self, agents, state, avail_actions, **kwargs
    ):
        """Restrict each agent to the provider’s convention actions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Start with an empty mask before enabling convention action IDs.
        conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.zeros_like(
                avail_actions[agent], dtype=jnp.float32
            )  # set all actions to False
            new_avail_actions[agent] = jnp.logical_or(
                new_avail_actions[agent], conv_action_idxs
            ).astype(jnp.float32)
        return new_avail_actions

    def _set_hint_action_if_conv_applies(self, agents, state, avail_actions, **kwargs):
        """Add convention actions to each current action mask.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Updated per-agent available-action masks after this convention operation.
        """

        # Preserve existing actions while enabling the provider’s convention IDs.
        conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
        new_avail_actions = {}
        for agent in agents:
            new_avail_actions[agent] = jnp.logical_or(
                avail_actions[agent].astype(jnp.bool_),
                conv_action_idxs,
            ).astype(jnp.float32)
        return new_avail_actions

    def get_conv_action_idxs_for_loss(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return convention action IDs used by the existing loss mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Convention action IDs used by the existing loss mask.
        """

        # Retain only the configured provider masks under their established apply checks.
        actions_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        convention_applies = self.check_convention_applies(state, **kwargs)
        conv_action_idxs = self.get_conv_action_idxs(state, **kwargs)
        actions_idxs = jax.lax.cond(
            convention_applies, lambda: conv_action_idxs, lambda: actions_idxs
        )
        return actions_idxs

    # def hand_sampled_correctly(self, state: jaxmarl.environments.hanabi.hanabi_game.State, actions: jnp.ndarray, **kwargs) -> bool:
    #     return self.check_own_hand_sampled_correctly(state, **kwargs)


class UnionConventionVerifier:
    def __init__(self, verifiers: List[BaseConventionVerifier]):
        """Retain the configured providers and reward dependencies.

        Args:
            verifiers: Ordered convention providers combined by this union.
        """

        # Store the existing configuration before later verification and rollout calls.
        self.verifiers = tuple(verifiers)
        self.num_verifiers = len(self.verifiers)

    def verify(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions_array: jnp.ndarray,
        **kwargs,
    ) -> Tuple[bool, bool, bool, bool]:
        """Return convention applicability, follow, and violation diagnostics.

        Args:
            state: Pre-action Hanabi state.
            actions_array: Per-seat action IDs passed to each convention provider.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability, follow, violation, and convention-action flags, together with
            diagnostic info.
        """

        # Preserve provider order and the established diagnostic fields.
        convention_applies = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_played = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_broken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        convention_action_taken = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            ca, cp, cb, cat, _ = verifier.verify(state, actions_array, **kwargs)
            convention_applies = convention_applies.at[i].set(ca)
            convention_played = convention_played.at[i].set(cp)
            convention_broken = convention_broken.at[i].set(cb)
            convention_action_taken = convention_action_taken.at[i].set(cat)
        convention_applies_any = jnp.any(convention_applies, axis=0)
        convention_played_any = jnp.any(convention_played, axis=0)
        convention_broken_any = jnp.any(convention_broken, axis=0)
        convention_action_taken_any = jnp.any(convention_action_taken, axis=0)
        all_info = {
            "convention_applies": convention_applies,
            "convention_played": convention_played,
            "convention_broken": convention_broken,
            "convention_action_taken": convention_action_taken,
        }
        return (
            convention_applies_any,
            convention_played_any,
            convention_broken_any,
            convention_action_taken_any,
            all_info,
        )

    # return the action indexes of conventions that apply
    def get_conv_action_idxs_for_loss(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return convention action IDs used by the existing loss mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Convention action IDs used by the existing loss mask.
        """

        # Retain only the configured provider masks under their established apply checks.
        action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        for verifier in self.verifiers:
            action_idxs = jnp.logical_or(
                action_idxs, verifier.get_conv_action_idxs_for_loss(state, **kwargs)
            )
        return action_idxs

    def get_conv_action_idxs(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return the configured convention action mask.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            The configured convention action mask.
        """

        # Keep convention masks under their existing provider ownership.
        action_idxs = jnp.zeros(N_ACTIONS, dtype=jnp.bool_)
        for verifier in self.verifiers:
            action_idxs = jnp.logical_or(
                action_idxs, verifier.get_conv_action_idxs(state, **kwargs)
            )
        return action_idxs

    def check_convention_applies(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> bool:
        """Report whether the configured convention applies to this state.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Whether any configured verifier applies to the state.
        """

        # Use the provider contract to determine convention availability.
        convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_applies_i = verifier.check_convention_applies(state, **kwargs)
            convention_applies_all = convention_applies_all.at[i].set(
                convention_applies_i
            )
        return jnp.any(convention_applies_all, axis=0)

    def check_convention_applies_all(
        self, state: jaxmarl.environments.hanabi.hanabi_game.State, **kwargs
    ) -> jnp.ndarray:
        """Return applicability flags in verifier configuration order.

        Args:
            state: Pre-action Hanabi state.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Applicability flags in verifier configuration order.
        """

        # Collect each provider’s result in its original vector position.
        convention_applies_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_applies_i = verifier.check_convention_applies(state, **kwargs)
            convention_applies_all = convention_applies_all.at[i].set(
                convention_applies_i
            )
        return convention_applies_all

    # not applicable? -- and not used in training
    def convention_action_taken(
        self,
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        actions: jnp.ndarray,
        **kwargs,
    ) -> jnp.ndarray:
        """Report whether the acting action belongs to the convention domain.

        Args:
            state: Pre-action Hanabi state.
            actions: Per-player action IDs in environment seat order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-verifier flags indicating whether the acting action is in each convention
            domain.
        """

        # Select the acting action before recording the provider’s result.
        convention_action_taken_all = jnp.zeros(self.num_verifiers, dtype=jnp.bool_)
        for i, verifier in enumerate(self.verifiers):
            convention_action_taken_i = verifier.convention_action_taken(
                state, actions, **kwargs
            )
            convention_action_taken_all = convention_action_taken_all.at[i].set(
                convention_action_taken_i
            )
        return convention_action_taken_all

    def get_available_actions(
        self,
        agents: List[str],
        state: jaxmarl.environments.hanabi.hanabi_game.State,
        avail_actions: dict,
        masks: Optional[Union[str, Sequence[str]]] = None,
        **kwargs,
    ) -> dict:
        """Apply ordered legacy union masks while retaining legal action support.

        A shared string applies to every verifier; a list or tuple supplies one
        string per verifier. None or an empty string leaves masks unchanged.
        IF passes run sequentially. FI unions only enabled, applying providers.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current environment-legal action masks.
            masks: Shared mask string or one mask string per verifier.
            **kwargs: Additional context passed through to each provider.

        Returns:
            Legal, nonempty action masks with the existing fallback behavior.
        """

        # Preserve mask ordering before retaining legal, nonempty action support.
        if masks is None or masks == "":
            return avail_actions

        mask_types = self._mask_types(masks)
        original_avail_actions = avail_actions
        avail_actions = self._apply_if_masks(
            agents, state, avail_actions, mask_types, **kwargs
        )
        if any("FI" in (m or "") for m in mask_types):
            avail_actions = self._apply_fi_masks(
                agents, state, avail_actions, mask_types, **kwargs
            )

        return self.valid_avail_actions(agents, avail_actions, original_avail_actions)

    def _mask_types(self, masks):
        """Normalize the shared or per-verifier mask specification.

        Args:
            masks: Shared mask string or one mask string per verifier.

        Returns:
            Normalized mask-type specifications.
        """

        # Validate sequence length before retaining per-verifier mask order.
        if isinstance(masks, str):
            mask_types = [masks] * self.num_verifiers
        elif isinstance(masks, (list, tuple)):
            if len(masks) != self.num_verifiers:
                raise ValueError(
                    f"Expected masks length {self.num_verifiers}, got {len(masks)}: {masks!r}"
                )
            mask_types = list(masks)
        else:
            raise TypeError(f"Unsupported masks type: {type(masks)} (value={masks!r})")

        return mask_types

    def _apply_if_masks(self, agents, state, avail_actions, mask_types, **kwargs):
        # -----------------------------
        # IF pass: sequential per verifier
        # -----------------------------
        # mask out actions
        """Apply sequential IF removals, additions, and strict IFF restrictions.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_types: Normalized per-verifier mask strings in configuration order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after the ordered IF and IFF operations.
        """

        # Finish each ordered pass before beginning the next masking pass.
        for verifier, m in zip(self.verifiers, mask_types):
            if m == "IF":
                avail_actions = verifier.get_available_actions(
                    agents, state, avail_actions, mask_type="IF", **kwargs
                )
        # re-add actions that some other verifier masked out if convention applies
        for verifier, m in zip(self.verifiers, mask_types):
            if m == "IF":
                avail_actions = verifier.get_available_actions(
                    agents,
                    state,
                    avail_actions,
                    mask_type="IN",
                    **kwargs,  # re-add masked out action by other verifiers if convention applies
                )

        # if some convention can't be broken then ensure it's mask applies
        for verifier, m in zip(self.verifiers, mask_types):
            if m == "IFF":
                avail_actions = verifier.get_available_actions(
                    agents, state, avail_actions, mask_type="IF", **kwargs
                )

        return avail_actions

    def _apply_fi_masks(self, agents, state, avail_actions, mask_types, **kwargs):
        """Intersect available actions with the union of applying FI masks.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            avail_actions: Current action mask for each agent.
            mask_types: Normalized per-verifier mask strings in configuration order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Per-agent available-action masks after the applicable FI union.
        """

        # Build the applicable union before selecting it or the unmodified base mask.
        conv_applies_all = self.check_convention_applies_all(
            state, **kwargs
        )  # (num_verifiers,)
        base_avail = avail_actions  # already IF-masked (if any)

        # union_mask[agent] is bool[N_ACTIONS]
        union_mask, any_applies = self._fi_union_mask(
            agents, state, base_avail, mask_types, conv_applies_all, **kwargs
        )

        out = {}
        for agent in agents:
            base_bool = base_avail[agent].astype(jnp.bool_)
            masked_bool = jnp.logical_and(base_bool, union_mask[agent])
            out_bool = jax.lax.cond(
                any_applies,
                lambda _: masked_bool,
                lambda _: base_bool,
                operand=None,
            )
            out[agent] = out_bool.astype(jnp.float32)
        return out

    def _fi_union_mask(
        self, agents, state, base_avail, mask_types, conv_applies_all, **kwargs
    ):
        """Collect FI action masks only from enabled, applying verifiers.

        Args:
            agents: Agent names whose action masks are updated.
            state: Pre-action Hanabi state.
            base_avail: Action masks after the sequential IF passes.
            mask_types: Normalized per-verifier mask strings in configuration order.
            conv_applies_all: Per-verifier applicability flags in configuration order.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Union of applicable FI actions and a flag indicating whether any verifier
            applies.
        """

        # Visit providers in order and union each mask under its original condition.
        union_mask = {
            agent: jnp.zeros((N_ACTIONS,), dtype=jnp.bool_) for agent in agents
        }
        any_applies = jnp.array(False, dtype=jnp.bool_)

        for i, (verifier, m) in enumerate(zip(self.verifiers, mask_types)):
            fi_enabled = jnp.array(("FI" in (m or "")), dtype=jnp.bool_)
            applies_i = conv_applies_all[i]
            do_i = jnp.logical_and(fi_enabled, applies_i)
            any_applies = jnp.logical_or(any_applies, do_i)

            fi_out = verifier.get_available_actions(
                agents, state, base_avail, mask_type="FI", **kwargs
            )

            for agent in agents:
                fi_mask_i = fi_out[agent].astype(jnp.bool_)
                union_mask[agent] = jax.lax.cond(
                    do_i,
                    lambda um: jnp.logical_or(um, fi_mask_i),
                    lambda um: um,
                    union_mask[agent],
                )

        return union_mask, any_applies

    def valid_avail_actions(
        self,
        agents: List[str],
        avail_actions: dict,
        original_avail_actions: dict,
        **kwargs,
    ) -> dict:
        """Ensure masked available-actions remain legal and non-empty.

        For each agent:
        - intersect `avail_actions[agent]` with `original_avail_actions[agent]`
        - if the intersection is empty, fall back to `original_avail_actions[agent]`

        Args:
            agents: Agent names whose action masks are updated.
            avail_actions: Current action mask for each agent.
            original_avail_actions: Original environment-legal action masks used for fallback.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Legal, non-empty per-agent action masks.
        """

        # Intersect with original legality before selecting a nonempty result.
        valid_actions = {}
        for agent in agents:
            masked = avail_actions[agent].astype(jnp.float32)
            original = original_avail_actions[agent].astype(jnp.float32)

            masked_legal = jnp.logical_and(masked, original).astype(jnp.float32)
            any_action = jnp.any(masked_legal).astype(jnp.bool_)

            valid_actions[agent] = jax.lax.cond(
                any_action,
                lambda: masked_legal,
                lambda: original,
            )

        return valid_actions


@struct.dataclass
class BaseConventionEnvState:
    env_state: jaxmarl.environments.hanabi.hanabi_game.State


def _normalize_r_mix(r_mix: Any, n_verifiers: int) -> Any:
    """Return reward-mix coefficients as one triplet per verifier.

    Legacy configs use either ``False`` or a flat ``[applies, played, broken]``
    triplet to mean disabled reward mixing. The wrapper runtime expects a list
    of triplets, so normalize those forms before the JIT-compiled step path.

    Args:
        r_mix: Disabled reward mixing or the existing per-verifier coefficients.
        n_verifiers: Number of configured convention providers.

    Returns:
        Reward-mix coefficients as one triplet per verifier.
    """

    # Expand disabled and flat forms before the compiled wrapper consumes them.

    if r_mix is False or r_mix is None:
        return [(0.0, 0.0, 0.0)] * n_verifiers
    if (
        isinstance(r_mix, Sequence)
        and not isinstance(r_mix, str)
        and len(r_mix) == 3
        and all(
            not isinstance(item, Sequence) or isinstance(item, str) for item in r_mix
        )
    ):
        return [tuple(float(value) for value in r_mix)] * n_verifiers
    return r_mix


def _seat_order_for_state(state, num_agents: int):
    """Read authority seat order with the established identity fallback.

    Args:
        state: Pre-action Hanabi state.
        num_agents: Number of agents used for the default seat order.

    Returns:
        Authority seat order, or the identity order when it is absent.
    """

    # Use the state’s seat mapping when it is present.
    return getattr(state, "seat_order", jnp.arange(num_agents))


class BaseConventionRewardWrapper(JaxMARLWrapper):
    def __init__(
        self,
        env: jaxmarl.environments.hanabi.hanabi.HanabiEnv,
        r_mix: Tuple[Tuple[float, float, float]] = None,
        verifier: UnionConventionVerifier = None,
        reward_shaping_mode: str = "r_mix",
        resolved_classifier: Any | None = None,
        **kwargs,
    ):
        """Retain the configured providers and reward dependencies.

        Args:
            env: Wrapped Hanabi environment.
            r_mix: Disabled reward mixing or the existing per-verifier coefficients.
            verifier: Union verifier supplying ordered convention diagnostics.
            reward_shaping_mode: Existing r_mix, adaptive_constraint, or none reward mode.
            resolved_classifier: Optional legacy classifier required for adaptive constraints.
            **kwargs: Additional context accepted by the verifier interface.
        """

        # Store the existing configuration before later verification and rollout calls.
        super().__init__(env)
        if reward_shaping_mode not in ("r_mix", "adaptive_constraint", "none"):
            raise ValueError(f"Invalid reward shaping mode: {reward_shaping_mode}")
        self.r_mix = r_mix
        self.verifier = verifier
        self.n_verifiers = len(verifier.verifiers)
        self.reward_shaping_mode = reward_shaping_mode
        self.resolved_classifier = resolved_classifier
        if reward_shaping_mode == "adaptive_constraint" and resolved_classifier is None:
            raise ValueError(
                "adaptive_constraint reward shaping requires a resolved classifier"
            )
        self.r_mix = _normalize_r_mix(r_mix, self.n_verifiers)

    @partial(jax.jit, static_argnums=0)
    def reset(
        self, key: chex.PRNGKey, **kwargs
    ) -> Tuple[chex.Array, BaseConventionEnvState]:
        """Reset the wrapped environment and retain its authority state.

        Args:
            key: Random key passed to the underlying environment operation.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Initial observations and wrapped authority state.
        """

        # Pass the existing reset key through before wrapping the returned state.
        obs, env_state = self._env.reset(key)
        state = BaseConventionEnvState(env_state)
        return obs, state

    @partial(jax.jit, static_argnums=0)
    def step(
        self,
        key: chex.PRNGKey,
        state: BaseConventionEnvState,
        action: jnp.ndarray,
        adaptive_constraint_lambda: jnp.ndarray = jnp.array(0.0),
        **kwargs,
    ) -> Tuple[chex.Array, BaseConventionEnvState, float, bool, dict]:
        """Advance authority once and apply the configured convention reward path.

        Args:
            key: Random key passed to the underlying environment operation.
            state: Pre-action Hanabi state.
            action: Environment action mapping keyed by agent name.
            adaptive_constraint_lambda: Current multiplier used for fixed rollout cost shaping.
            **kwargs: Additional context accepted by the verifier interface.

        Returns:
            Next observations, wrapped state, shaped rewards, done flags, and info.
        """

        # Classify the pre-action state before advancing authority and recording rewards.
        actions_array = jnp.array([action[agent] for agent in self._env.agents])
        seat_order = _seat_order_for_state(state.env_state, self._env.num_agents)
        seat_actions_array = actions_array[seat_order]

        verification = self.verifier.verify(
            state.env_state, seat_actions_array, **kwargs
        )
        convention_reward_all = self._convention_rewards(verification[-1])
        resolved_classification = self._resolved_classification(
            state.env_state, seat_order, seat_actions_array
        )

        obs, env_state, reward, done, info = self._env.step(
            key, state.env_state, action
        )

        self._record_convention_metrics(
            info, reward, convention_reward_all, verification
        )
        shaped_reward = self._shape_rewards(
            reward,
            info,
            convention_reward_all,
            resolved_classification,
            adaptive_constraint_lambda,
        )

        cur_player_idx = jnp.nonzero(state.env_state.cur_player_idx, size=1)[0][0]
        acting_agent_idx = seat_order.at[cur_player_idx].get()
        info["is_acting_player"] = jnp.arange(self._env.num_agents) == acting_agent_idx

        state = state.replace(env_state=env_state)

        return obs, state, shaped_reward, done, info

    def _convention_rewards(self, all_info):
        # Reward Calculation
        """Calculate each verifier’s existing reward-mix contribution.

        Args:
            all_info: Per-verifier applicability, follow, and violation arrays.

        Returns:
            Per-verifier convention reward contributions.
        """

        # Combine applicability, follow, and violation coefficients in their original order.
        convention_reward_all = jnp.zeros(self.n_verifiers, dtype=jnp.float32)
        for i in range(self.n_verifiers):
            applies_i = all_info["convention_applies"][i]
            played_i = all_info["convention_played"][i]
            broken_i = all_info["convention_broken"][i]
            convention_reward_all = convention_reward_all.at[i].set(
                self.r_mix[i][0] * applies_i
                + self.r_mix[i][1] * played_i
                + self.r_mix[i][2] * broken_i
            )

        return convention_reward_all

    def _resolved_classification(self, env_state, seat_order, seat_actions_array):
        """Classify the acting legal actions when adaptive shaping is enabled.

        Args:
            env_state: Unwrapped pre-action Hanabi authority state.
            seat_order: Mapping from physical seats to environment agent indices.
            seat_actions_array: Per-player actions reordered into physical seat order.

        Returns:
            Resolved action classification, or None when adaptive shaping is disabled.
        """

        # Resolve physical seat order before selecting the acting agent’s legal mask.
        resolved_classification = None
        if self.reward_shaping_mode == "adaptive_constraint":
            legal_moves = self._env.get_legal_moves(env_state)
            cur_player_idx = jnp.nonzero(env_state.cur_player_idx, size=1)[0][0]
            acting_agent_idx = seat_order.at[cur_player_idx].get()
            legal_action_mask = jnp.array(
                [legal_moves[agent] for agent in self._env.agents]
            )[acting_agent_idx]
            resolved_classification = self.resolved_classifier.classify(
                env_state,
                legal_action_mask,
                actions=seat_actions_array,
            )

        return resolved_classification

    def _record_convention_metrics(
        self, info, reward, convention_reward_all, verification
    ):
        """Record raw rewards and reduced and per-verifier convention metrics.

        Args:
            info: Environment diagnostics extended in place with convention metrics.
            reward: Underlying environment reward mapping.
            convention_reward_all: One reward-mix contribution per convention verifier.
            verification: Original five-field union-verifier result.
        """

        # Repeat acting-player diagnostics across agents without replacing their original fields.
        (
            convention_applies_all,
            convention_played_all,
            convention_broken_all,
            convention_action_taken_all,
            all_info,
        ) = verification
        info["env_reward"] = self._batchify_floats(reward)
        info["convention_reward"] = convention_reward_all.sum(axis=0).repeat(
            self._env.num_agents
        )
        info["convention_applies"] = convention_applies_all.repeat(
            self._env.num_agents
        )  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_played"] = convention_played_all.repeat(
            self._env.num_agents
        )  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_broken"] = convention_broken_all.repeat(
            self._env.num_agents
        )  # NOTE: playing agent's convention info is repeated for all agents
        info["convention_action_taken"] = convention_action_taken_all.repeat(
            self._env.num_agents
        )  # NOTE: playing agent's convention info is repeated for all agents
        # Expose per-verifier (unreduced) convention stats without overwriting the reduced scalars above.
        # Shape note: if `value` is (num_verifiers,), repeating for `num_agents` yields (num_verifiers * num_agents,).
        info["all_info"] = {
            k: v[jnp.newaxis, ...].repeat(self._env.num_agents, axis=0)
            for k, v in all_info.items()
        }
        info["all_info"]["convention_reward"] = convention_reward_all[
            jnp.newaxis, ...
        ].repeat(self._env.num_agents, axis=0)

    def _shape_rewards(
        self,
        reward,
        info,
        convention_reward_all,
        resolved_classification,
        adaptive_constraint_lambda,
    ):
        """Apply the existing adaptive, disabled, or reward-mix shaping branch.

        Args:
            reward: Underlying environment reward mapping.
            info: Environment diagnostics extended in place with convention metrics.
            convention_reward_all: One reward-mix contribution per convention verifier.
            resolved_classification: Pre-action resolved masks, cost, flags, and diagnostics.
            adaptive_constraint_lambda: Current multiplier used for fixed rollout cost shaping.

        Returns:
            Per-agent rewards after the configured shaping branch.
        """

        # Record cost diagnostics before combining the same scalar with every agent reward.
        if self.reward_shaping_mode == "adaptive_constraint":
            raw_cost = resolved_classification.raw_explicit_violation_cost
            adaptive_penalty = adaptive_constraint_lambda * raw_cost
            info["convention_reward"] = (-adaptive_penalty).repeat(self._env.num_agents)
            info["raw_explicit_violation_cost"] = raw_cost.repeat(self._env.num_agents)
            self._record_resolved_scalars(info, resolved_classification)
            self._record_resolved_masks(info, resolved_classification)
            shaped_reward = {
                agent: reward[agent] - adaptive_penalty for agent in self._env.agents
            }
            shaped_reward["__all__"] = reward["__all__"] - adaptive_penalty
        elif self.reward_shaping_mode == "none":
            shaped_reward = {agent: reward[agent] for agent in self._env.agents}
            shaped_reward["__all__"] = reward["__all__"]
        else:
            convention_reward = convention_reward_all.sum(axis=0)
            shaped_reward = {
                agent: reward[agent] + convention_reward for agent in self._env.agents
            }
            shaped_reward["__all__"] = convention_reward + reward["__all__"]

        return shaped_reward

    def _record_resolved_scalars(self, info, resolved_classification):
        """Repeat resolved scalar flags across the cooperative agent rows.

        Args:
            info: Environment diagnostics extended in place with convention metrics.
            resolved_classification: Pre-action resolved masks, cost, flags, and diagnostics.
        """

        # Write each established flag in its original diagnostic order.
        info["resolved_followed"] = resolved_classification.followed.repeat(
            self._env.num_agents
        )
        info["resolved_not_followed"] = resolved_classification.not_followed.repeat(
            self._env.num_agents
        )
        info["resolved_explicit_violation"] = (
            resolved_classification.explicit_violation.repeat(self._env.num_agents)
        )
        info["resolved_convention_available"] = (
            resolved_classification.convention_available.repeat(self._env.num_agents)
        )
        info["resolved_explicit_violation_available"] = (
            resolved_classification.explicit_violation_available.repeat(
                self._env.num_agents
            )
        )
        info["resolved_opportunity"] = resolved_classification.opportunity.repeat(
            self._env.num_agents
        )
        info["resolved_main_clue_available"] = (
            resolved_classification.main_clue_available.repeat(self._env.num_agents)
        )
        info["resolved_gtp_configured"] = resolved_classification.gtp_configured.repeat(
            self._env.num_agents
        )
        info["resolved_chop_configured"] = (
            resolved_classification.chop_configured.repeat(self._env.num_agents)
        )
        info["resolved_known_trash_available"] = (
            resolved_classification.known_trash_available.repeat(self._env.num_agents)
        )

    def _record_resolved_masks(self, info, resolved_classification):
        """Repeat resolved action masks and provider diagnostics across agents.

        Args:
            info: Environment diagnostics extended in place with convention metrics.
            resolved_classification: Pre-action resolved masks, cost, flags, and diagnostics.
        """

        # Preserve action axes while adding the existing leading agent axis.
        info["resolved_compatible_actions"] = (
            resolved_classification.compatible_actions[jnp.newaxis, ...].repeat(
                self._env.num_agents, axis=0
            )
        )
        info["resolved_violating_actions"] = resolved_classification.violating_actions[
            jnp.newaxis, ...
        ].repeat(self._env.num_agents, axis=0)
        info["resolved_diagnostics"] = {
            key: jnp.asarray(value)[jnp.newaxis, ...].repeat(
                self._env.num_agents, axis=0
            )
            for key, value in resolved_classification.diagnostics.items()
        }
