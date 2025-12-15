from networks import ActorCritic
import jax.numpy as jnp
import distrax

class Agent:
    def __init__(self, config, env):
        self.model = ActorCritic(env.action_space(env.agents[0]).n, config=config)
        self.env = env
        self.greedy_eval = config["GREEDY_EVAL"]

    def act(self, params, obs_1O, done_1, avail_actions_1A, hidden_state_L1W_, rng):
        # Ensure batch dimension exists (vmap may pass (O,) instead of (1, O))
        # Use jnp.atleast_2d/1d which work in traced contexts - they add dimensions if needed
        obs_1O = jnp.atleast_2d(obs_1O)  # (O,) -> (1, O) or keep (1, O)
        done_1 = jnp.atleast_1d(done_1)  # () -> (1,) or keep (1,)
        avail_actions_1A = jnp.atleast_2d(avail_actions_1A)  # (A,) -> (1, A) or keep (1, A)
        
        hand_1Y = jnp.zeros((obs_1O.shape[0], self.env.hand_size * self.env.num_colors * self.env.num_ranks))

        input = (obs_1O[None], hand_1Y[None], done_1[None], avail_actions_1A[None])

        # Add time dimension: (B, ...) -> (T=1, B, ...)
        hidden_state_L1W_, action_logits_11A, _ = self.model.apply(params, hidden_state_L1W_, input)
        if self.greedy_eval: 
            action_1 = jnp.argmax(action_logits_11A, axis=-1).squeeze(axis=0)
        else:
            action_1 = distrax.Categorical(action_logits_11A).sample(seed=rng).squeeze(axis=-1)
        return hidden_state_L1W_, action_1
    
    def initialize_params(self, rng, init_hidden_state_L1W_, init_x):
        return self.model.init(rng, init_hidden_state_L1W_, init_x)
    
    @staticmethod
    def initialize_hidden_state(rnn, num_rnn_layers, batch_size, hidden_size):
        return ActorCritic.initialize_hidden_state(rnn, num_rnn_layers, batch_size, hidden_size)

    