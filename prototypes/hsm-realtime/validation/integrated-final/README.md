# Integrated finalist validation

This directory contains research-only validation harnesses for the five-player
retained/factorized selected-action candidate. It never edits protected HSM
source or test files.

`oracle_capture.py` runs the read-only protected selected-action implementation
and the candidate on the same authority-certified lane before each accepted
transition. It synchronizes both results, records every completed turn to a
progress JSONL file, and writes a compact final JSON payload only after the
requested workload completes. Oracle time is diagnostic and is never mixed
with candidate benchmark time.

Example bounded capture:

```bash
uv run python \
  prototypes/hsm-realtime/validation/integrated-final/oracle_capture.py \
  --workload preset --seed 0 --turn-limit 2 \
  --output prototypes/hsm-realtime/validation/integrated-final/capture.json
```

The complete finalist gate is defined in
`prototypes/hsm-realtime/evidence/validation/integrated-adversarial-plan.md`.
This harness is only one part of that gate; repairs, forks, deep intermediates,
alternative actions, batch execution, and final performance evidence are
separate required artifacts.

`scan_legal_action_envelope.py` covers the alternative-action part of that
boundary without pretending to be a timing or semantic-parity run. For every
sampled authority state it enumerates all authority-legal non-NOOP actions,
reuses one exact prepared historical state, and records current-plan capacity,
rectangle, scan-cost, and backend-routing facts. Only the trusted corpus action
advances the authority and replay. Each retained row also carries the complete
49-bit authority mask, the protected validator-equivalent action set, actor /
roster / archive coordinates, immutable archive and retained-state digests,
and accepted-transition evidence. Consumed corpora and the conservative
transitive candidate/protected/JAXMARL source closure are hashed before and
after the scan; any source or Git-coordinate change produces a failed
provenance record without maxima. A small smoke scan is:

```bash
uv run python \
  prototypes/hsm-realtime/validation/integrated-final/scan_legal_action_envelope.py \
  --preset-seeds 0 --turn-limit 2 \
  --output prototypes/hsm-realtime/validation/integrated-final/legal-envelope-smoke.json
```

Any coordinate found by this scan still requires a complete synchronized
selected-action benchmark and, where feasible, protected-oracle comparison.
The output is explicitly a finite corpus-boundary work sample, not a universal
legal-state maximum. Invalid semantic rows use backend `-1` and expose the
individual protocol/context/capacity/program premises that failed.

## Preserved incomplete oracle run

`capture-preset0-mcvp-off.json.progress.jsonl` preserves twelve completed,
exact public-output comparisons at boundaries 0 through 11. Every completed
row was authority-legal, archive-consistent, candidate-valid, and exactly equal
on Follow/Violation. The protected oracle took 550.351 seconds at boundary 11;
boundary 12 exceeded the declared 600-second per-turn ceiling and the process
was terminated with exit code 143. The compact
`capture-preset0-mcvp-off-timeout.json` records that negative evidence and its
hashes. It makes no parity claim for boundary 12 or any later turn.
