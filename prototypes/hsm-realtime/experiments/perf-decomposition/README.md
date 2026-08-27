# Integrated dense-engine performance decomposition

Status: throwaway diagnostic experiment; not production and not a semantic
replacement.

Question: on the current seed-0 five-player boundary-18, boundary-33, and
boundary-51 lanes, which independently compiled fixed-shape stages dominate the
integrated dense selected-action candidate, and does a deliberately non-semantic
no-Mistaken path localize that cost?

The harness compiles every stage once from the boundary-18 shape, synchronizes
every call, reuses device-resident intermediates, and records first/warmed
execution, XLA memory/cost summaries, root pruning, and historical rectangle
buckets. Separately compiled stages materialize their outputs, so their times
must not be summed and called fused end-to-end latency. `full_selected_path` is
the authoritative fused candidate measurement in this experiment.

Run from the repository root:

```bash
uv run python \
  prototypes/hsm-realtime/experiments/perf-decomposition/benchmark.py \
  --warmups 2 --repetitions 7
```

The default output is `raw-results.json` beside the harness. The
`full_no_mistaken_diagnostic` route still performs the structural certificate
but forces the disabled-Source set empty and omits Mistaken root resolution. It
is a causal diagnostic shortcut only; output agreement is recorded but never
treated as a semantic proof.
