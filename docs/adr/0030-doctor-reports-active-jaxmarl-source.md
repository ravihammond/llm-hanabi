# Doctor Reports Active JAXMARL Source

`hanabi-live doctor` must report whether JAXMARL is being loaded from `third_party/jaxmarl`, an installed package, or another path, and must fail if the active Hanabi environment state does not expose `seat_order`. This makes seed-parity work fail fast when the environment accidentally resolves to PyPI `jaxmarl==0.1.0` or another source that lacks the Seeded Initial Layout contract.
