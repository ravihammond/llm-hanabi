# Direct chronological Knowledge prototype

Status: `CONCEPTUAL` until differential tests and isolated timings complete.
This is isolated research code, not a production change.

## Exact specialization

For the literal plan returned by `compile_action_local_plan`, every
`CURRENT_ACTOR` Knowledge Frame contains exactly one unguarded, Source-free
Identity Restriction per card born by that frame boundary. Its allowed mask is
the prepared historical actor domain. Copy Cardinality rows are owned only by
`ONTIC` frames, and every convention relationship table is still empty.
Therefore the generic frame preparation and Cardinality passes are identities:
the exact input to copy feasibility is
`boundary.actors.identity_domains[root_boundary]`, masked to cards born by that
boundary. The prototype applies the same reviewed adaptive exact copy solver to
those domains and returns the protected `ChronologicalKnowledgeCompilation`
shape.

Two static schedules are retained for falsification: a valid-prefix
`lax.map`, and a full-capacity `vmap`. Neither uses Python control on the timed
path, host callbacks, hashes, sampling, or approximation.

## Modeled semantics

- observer-relative and historical-actor information boundaries;
- literal, remembered, and Grounded Repair domains already represented in the
  prepared actor projection;
- exact standard deck-copy feasibility and supported domains;
- all `B+1` current/historical actor-hand projections;
- the complete downstream integrated selected-action prototype path.

Not yet established: repair-driven retained-state invalidation, MCVP-enabled
end-to-end parity, broad scenario parity, batch behavior, and a universal
sub-second result.

## Reproduction

```bash
uv run pytest \
  prototypes/hsm-realtime/candidates/chronology-direct/test_chronology_direct.py \
  -q
```

Run one schedule per fresh process so compilation and warmed samples remain
independently attributable:

```bash
uv run python \
  prototypes/hsm-realtime/candidates/chronology-direct/benchmark.py \
  --variant lax \
  --output prototypes/hsm-realtime/candidates/chronology-direct/results/lax.json
```

Replace `lax` with `vmap` for the full-capacity SIMD schedule. Raw results will
be cited only after an isolated synchronized run and independent review.
