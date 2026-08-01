# JAX game-seed semantics

## Conclusion

JAX does not define a universal game layout called "seed 0." It defines how an
integer creates a PRNG key; the application defines which key is passed to an
environment reset. For this repository's existing Game Seed contract, Game
Seed 0 should mean the Seeded Initial Layout returned by passing the key for
integer 0 directly to the pinned JAXMARL Hanabi environment:

```python
game_key = jax.random.key(0, impl="threefry2x32")
observations, state = env.reset(game_key)
```

The repository currently pins JAX 0.4.33, where the `impl` parameter is the
supported way to select Threefry explicitly. A future JAX upgrade may use its
newer key-dtype spelling instead. The semantic requirement is an explicitly
selected PRNG implementation, not a particular temporary API spelling.

No caller-side `split` or `fold_in` belongs between the public Game Seed and
`env.reset()` under this version of the contract. Either operation derives a
different key and therefore defines a different Game Seed contract.

## Evidence

- JAX recommends typed `jax.random.key()` keys over legacy `PRNGKey()` keys.
  Typed keys carry their PRNG implementation and prevent unsafe numeric key
  manipulation. [JAX random documentation](https://docs.jax.dev/en/latest/jax.random.html)
- `jax.random.split()` returns new derived keys. Even
  `split(key, 1)[0]` is not the input key.
  [JAX split documentation](https://docs.jax.dev/en/latest/_autosummary/jax.random.split.html)
- `jax.random.fold_in()` also returns a new key that is a deterministic
  function of the input key and integer. It is appropriate for indexed or
  namespaced substreams, but adopting it before reset would deliberately
  change Seed 0's layout.
  [JAX fold-in documentation](https://docs.jax.dev/en/latest/_autosummary/jax.random.fold_in.html)
- JAXMARL's quick start splits an experiment root key into reset, action, and
  step keys. That is valid experiment-RNG management, but the resulting reset
  child is not a public environment seed with a library-defined layout.
  [JAXMARL quick start](https://github.com/FLAIROx/JaxMARL#basic-jaxmarl-api-usage)
- The repository's pinned JAXMARL Hanabi reset internally splits the supplied
  reset key, using one child for Deck Order and another for Seat Order. Callers
  should pass the contract key to this boundary and let the environment own
  those internal derivations.
  [Pinned JAXMARL Hanabi reset](https://github.com/ravihammond/JaxMARL/blob/4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc/jaxmarl/environments/hanabi/hanabi_game.py#L158-L175)
- JAX does not guarantee identical pseudorandom values across releases, even
  for a fixed input key. Exact replay therefore additionally requires pinned
  JAX/JAXLIB and environment code, a fixed PRNG implementation and environment
  configuration, and retention of the resolved layout.
  [JAX compatibility policy](https://docs.jax.dev/en/latest/api_compatibility.html#numerics-and-randomness)

## Professional contract

A durable Game Seed contract should specify:

1. a contract version;
2. the accepted integer range;
3. the key constructor and PRNG implementation;
4. the exact environment implementation and configuration;
5. that the constructed Game Seed key is passed directly to `env.reset()`;
6. that batched games construct one key per public Game Seed rather than
   splitting one seed according to batch size; and
7. that the resulting Deck Order and Seat Order are stored with replays.

For the pinned configuration, seeds alias modulo 2^32, so validating public
Game Seeds as unsigned 32-bit integers avoids different displayed integers
mapping to the same key.

For a batch of consecutive public games, construct each public key explicitly:

```python
game_seeds = first_game_seed + jnp.arange(num_games)
reset_keys = jax.vmap(
    lambda seed: jax.random.key(seed, impl="threefry2x32")
)(game_seeds)
observations, states = jax.vmap(env.reset)(reset_keys)
```

This keeps Game Seed 0 invariant when batch size, compilation, or unrelated RNG
consumers change.

## Current Seed 0

Under JAX/JAXLIB 0.4.33, Threefry2x32, pinned JAXMARL commit
`4ac5fbd76f74420341c49ead2fb3ed35e2fde0bc`, standard five-player Hanabi, and
player-order shuffling enabled, both typed `jax.random.key(0)` and legacy
`jax.random.PRNGKey(0)` produce Seat Order `[2, 3, 1, 0, 4]` and the same Deck
Order. That complete resolved layout is this repository's current Game Seed 0.
