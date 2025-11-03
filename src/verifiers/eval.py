import jax
from jax import numpy as jnp
from jaxmarl import make
from jaxmarl.wrappers.baselines import LogWrapper
from typing import NamedTuple
from jaxmarl.environments.hanabi.eval_utils import IPPOAgent, OBLAgentR2D2Agent, batchify, unbatchify, generate_action_plots
from jaxmarl.environments.hanabi.verifiers import UnitConventionRewardWrapper

num_agents = 2           # 2 players for now
convention = ("C", 0, "P", 0)
r_mix = [0.0, 0.0, -1.0]
env = LogWrapper(UnitConventionRewardWrapper(make('hanabi'), convention, r_mix))
# env = LogWrapper(make('hanabi'))

class EvalTransition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray

def make_eval_fn(config, agents):

    def evaluate(rng):

        # reset envs
        rng, _rng = jax.random.split(rng, 2)
        rng_reset = jax.random.split(_rng, config["NUM_ENVS"])
        init_obs, env_state = jax.vmap(env.reset, in_axes=(0))(rng_reset)

        # initialize carries
        agent_carries = {}
        for agent_name in agents:
            agent_carries[agent_name] = agents[agent_name].initialize_carry()

        def _env_step(carry, _):
            rng, env_state, last_obs, last_done_batch, agent_carries = carry

            rng, rng_actions = jax.random.split(rng, 2)
            avail_actions = jax.vmap(env.get_legal_moves)(env_state.env_state)
            avail_actions_batch = jax.lax.stop_gradient(
                batchify(avail_actions, env.agents, config["NUM_ACTORS"])
            )
            obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])

            def get_actions(obs_batch, dones_batch, legal_moves_batch, rng):
                actions = {}
                rngs = jax.random.split(rng, num_agents)
                for i, a in enumerate(env.agents):
                    _carries, _actions = agents[a].act(agent_carries[a], obs_batch, dones_batch, legal_moves_batch, rngs[i])
                    actions[a] = unbatchify(_actions, env.agents, config["NUM_ENVS"], num_agents)[a]
                    agent_carries[a] = _carries
                actions = jax.tree.map(lambda x: x.squeeze(), actions)  # {agent_i: (NUM_ENVS,)}
                return actions, agent_carries
        
            actions, agent_carries = get_actions(obs_batch, last_done_batch, avail_actions_batch, rng_actions)
            
            rng, rng_step = jax.random.split(rng)
            rng_step = jax.random.split(rng_step, config["NUM_ENVS"])
            obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                rng_step, env_state, actions
            )
            info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
            done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
            
            transition = EvalTransition(
                done['__all__'], actions, reward['__all__'], last_obs, info, avail_actions)
            return (rng, env_state, obsv, done_batch, agent_carries), transition
            

        (rng, env_state, obsv, dones, agent_carries), eval_transition_batch = jax.lax.scan(_env_step, (rng, env_state, init_obs, jnp.zeros((config["NUM_ACTORS"],),dtype=jnp.bool_), agent_carries), None, config["TIME_LIMIT"])        
             

        returns = eval_transition_batch.info['returned_episode_returns'][eval_transition_batch.info['returned_episode']]

        return returns, eval_transition_batch

    return evaluate

def main():

    config = {
        'SEED': 42,
        'NUM_ENVS': 2,
        'TIME_LIMIT': 80,
        # 'AGENT_TYPES': ['ippo_rnn', 'ippo_rnn'],
        # 'MODEL_DIRS': ['/home/myuser/baselines/IPPO/models/ippo_rnn_hanabi/30', '/home/myuser/baselines/IPPO/models/ippo_rnn_hanabi/30'],
        'AGENT_TYPES': ['obl_l1', 'obl_l1'],
        'MODEL_DIRS': ['/home/myuser/jaxmarl/environments/hanabi/pretrained/obl-r2d2-flax/icml_OBL1/OFF_BELIEF1_SHUFFLE_COLOR0_BZA0_BELIEF_a.safetensors', '/home/myuser/jaxmarl/environments/hanabi/pretrained/obl-r2d2-flax/icml_OBL1/OFF_BELIEF1_SHUFFLE_COLOR0_BZA0_BELIEF_a.safetensors'],
    }
    ippo_config = {
        "FC_DIM_SIZE": 128,
        "GRU_HIDDEN_DIM": 128,
    }

    config['NUM_ACTORS'] = num_agents*config['NUM_ENVS']

    # load agents
    agents = {}
    for agent_type, i in zip(config['AGENT_TYPES'], range(num_agents)):
        if 'ippo' in agent_type:
            merged_config = {**config, **ippo_config}
            agents[f"agent_{i}"] = IPPOAgent(config['MODEL_DIRS'][i], env.action_space(f"agent_{i}").n, merged_config)
        
        elif 'obl' in agent_type:
            agents[f"agent_{i}"] = OBLAgentR2D2Agent(config['MODEL_DIRS'][i], config)
        else:
            raise ValueError(f'Agent type {agent_type} not supported')

    rng = jax.random.PRNGKey(config['SEED'])
    evaluate = make_eval_fn(config, agents)
    
    returns, eval_transition_batch = evaluate(rng)

    print('Mean Return:', returns.mean())
    print('Return Std:', returns.std())
    print('Info: ', eval_transition_batch.info)
    print('Reward: ', eval_transition_batch.reward)
    # print('Convention applies: ', eval_transition_batch.info['convention_applies'])
    # print('Convention played: ', eval_transition_batch.info['convention_played'])
    # print('Convention broken: ', eval_transition_batch.info['convention_broken'])

    # actions = eval_transition_batch.action
    # generate_action_plots(actions, eval_transition_batch.done, name='_'.join(config['AGENT_TYPES']))

if __name__ == '__main__':
    main()
