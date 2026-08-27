# Integrated batch benchmark contract review

Status: **PASS for the source-level diagnostic benchmark contract at the exact
snapshot below.** This is not a benchmark result, semantic approval,
production approval, `FINALIST` finding, qualifying-evidence finding, or
sub-second claim.

Review date: 2026-08-27 (Europe/London).

## 1. Scope and non-execution statement

I independently reviewed the launcher, fixture construction, timing,
supervision, result schema, arithmetic, provenance, memory labels, and
post-timing comparison paths as source. I also read the frozen batch entry
point and the relevant integrated-batch design/review context.

I did **not** run or import JAX, run pytest or any other test, lower or compile
an executable, build a fixture, invoke a worker, run a benchmark, or inspect an
observed benchmark JSON result. No protected or candidate source was edited by
this review. The only authored artifact is this review.

## 2. Exact review point

The PASS applies only to these bytes:

| Role | Artifact | SHA-256 | Lines |
| --- | --- | --- | ---: |
| current benchmark | `integrated-retained-factorized/benchmark_batch.py` | `52ede5f82ddaee4f1ae0c0aacdfb6dc3bc7b1dd60763250fd4f7d7e0f97fdf31` | 999 |
| current benchmark helper | `integrated-retained-factorized/benchmark_batch_common.py` | `15d88d2d14a50f72f7dddd27a361a0d118f308dc0ce251be6f2946c078688ed8` | 739 |
| current fixture helper | `integrated-retained-factorized/benchmark_batch_fixtures.py` | `982690937793b5571ed0149e177cfc17fd13d9397aebe70b8dc0869bc3e95c9d` | 297 |
| frozen batch candidate | `integrated-retained-factorized/batch.py` | `7ffd4572ee978d279b713eab261c1af4ec904252fd967fe4d45bc6d9740c00e0` | 453 |
| frozen authored batch tests, read-only coordinate | `integrated-retained-factorized/test_batch.py` | `1c01c9982b9793c4baac9320fe7b8723377196e761ef1231e59edddae8f5bc90` | not executed |
| frozen scalar integration | `integrated-retained-factorized/integrated.py` | `a2b8fc188887797b4e67177cf86826e6512e07cc7ca9316b877cfa7bb57dc465` | read-only dependency |
| frozen retained chronology | `chronology-retained/chronology_retained.py` | `30ea51a3ebcf0e754040284c0e27184b58710f1b3d74529a8e71245e817c540d` | read-only dependency |

Relevant fixed inputs observed during the review were the maximum-history
corpus `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1`,
`src/llm_hanabi/game_seed.py`
`c109caa1fa9fc1f9c493c0e18b040028bbe6eb566fbc8a84610ca579142e3d58`,
and the runtime audit
`ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c`.

The author reported source-only formatting, lint, AST, stale-label, line-size,
and callable-size gates green at this point. I independently rechecked the
listed file hashes and physical file lengths, but did not execute those gates.

## 3. Contract verdict

| Contract area | Verdict | Basis |
| --- | --- | --- |
| process isolation and order | **PASS** | One disposable fixture worker is followed by one fresh timing worker per coordinate. Every candidate timing worker completes before any full-`vmap` baseline or scalar-parity worker begins. Persistent compilation caching is disabled, a unique cache directory is used per child, and bytecode writes are disabled. |
| required widths and core scenarios | **PASS** | Ordinary B0 is scheduled at widths 1, 2, 4, and 8. Mixed no-history B0/positive-history B1 is scheduled at widths 2, 4, and 8; width 1 is rejected/omitted. The canonical sweep additionally includes late B71 and mixed repair/ordinary B71 at width 8, for nine coordinates total. |
| scenario validity | **PASS, scoped** | B1 is formed by a valid complete B0 scalar evaluation followed by `replay.advance`; archive boundary and retained cursor are checked after deserialization. Late state is replayed/adopted through B70 from the authority-validated corpus. The repair lane is a same-generation q=0 repair checked to take the full-rebuild route. Timed outputs must match exact expected boundaries, cursors, pass/root counts, rebuild flags, all completion bits, zero failure bits, and unchanged lane carry. |
| timing boundary and contamination inside a worker | **PASS** | Lowering, compilation, fixture/input construction, transfers, and output validation are outside the timed call. Each timed result is synchronized and its reference deleted before the next call. The same pre-turn carry is intentionally reused. Two validation executions and their device-to-host transfers occur only after all timed calls. |
| latency and throughput arithmetic | **PASS** | Samples are synchronized whole-batch makespans and are never divided by width. Throughput alone is `width / whole_batch_seconds`. Warming samples and measured samples are named separately. Measured p50/p95/p99/max, mean, variance, raw samples, and the interpolation rule are emitted. |
| lowering, compilation, first, and warm evidence | **PASS** | Each fresh timing/baseline child records lowering and compilation separately, a synchronized first post-compile call, configured warmups, and warmed measured samples. Partial successful samples and elapsed failed attempts survive later failure. |
| deadline and hard timeout | **PASS** | Completed-call deadline exceedances are counted separately for candidate and baseline calls. Failed first-call attempts distinguish attempted from completed deadline status. A launcher-owned wall timeout covers the whole process group and records timeout, wall duration, command, return code where available, and bounded stdout/stderr tails. Per-call hard timeout is explicitly absent. |
| failures and child schema | **PASS** | The supervisor binds role, width, scenario, fixture digest, and static MCVP profile; restricts exact role-specific statuses; validates SHA fields and successful nested measurement/parity/baseline objects; and preserves launcher, timeout, output, schema, exit, and worker-side failures. Aggregate fixture, timing, baseline, parity, and timeout counts are distinct. |
| parity and comparator exclusion | **PASS, scoped** | Post-timing workers reload the same hashed host fixture. Full-output repeat digests detect nondeterministic unprojected output, while semantic digests cover named common outputs and every retained-state leaf. Scalar parity additionally uses exact array/tree equality. The full-`vmap` scalar baseline is isolated and starts only after candidate timing. None of these calls enters candidate timing. |
| memory evidence and labels | **PASS for honest diagnostic labels** | XLA `memory_analysis` is identified as compiler buffer assignment, not an observed peak. `ru_maxrss` is normalized and labeled as a process-lifetime high-water value, not a phase delta. Backend allocator statistics are explicitly labeled “not device RSS,” and the absence of a simultaneous process/device peak is explicit. |
| aggregate and provenance | **PASS** | The launcher writes one compact JSON object on one physical line via atomic replacement, requires its aggregate output to resolve outside the repository, and rejects duplicate/empty/nonmeaningful sweeps. Full per-file SHA maps and manifest digests are captured before/after at launcher scope; every child is bound to the launcher manifest and checks its own before/after digest. The declared graph includes candidate/sibling Python, protected H-group Python/JSON, corpus, `game_seed.py`, governing docs, project metadata, and the lockfile. |

## 4. Contamination analysis

The design removes the material in-process contaminators:

- Fixture scalar evaluation, replay, and pickle creation occur in a process
  that exits before timing starts.
- A coordinate cannot reuse another coordinate's Python module, JAX trace,
  compiled executable, live device buffers, allocator state, or retained timed
  output.
- All candidate coordinates run before the deliberately expensive full-`vmap`
  comparator and scalar parity work.
- Within a timing worker, first-call, warmup, and measured outputs are fully
  synchronized and released. Only excluded validation repeats retain outputs.

“Fresh process” must not be read as “cold machine.” The fixture builder and
earlier coordinates can still affect OS page caches, a process-external driver
cache, device/CPU thermal and frequency state, and shared-system load. Widths
and scenarios also run in a deterministic order, so order and thermal effects
are not counterbalanced. Persistent JAX compilation-cache controls cannot
reset those machine-level effects. This is acceptable for the named
diagnostic, but any cold-start, cross-width speedup, or hardware-general claim
needs repeated/counterbalanced runs and environmental control beyond this
harness.

## 5. Scenario and oracle scope

The ordinary and mixed coordinates are paired rather than fabricated: the B0
lane uses an initialized no-history state; the B1 lane carries the state
returned by a valid B0 evaluation and the archive returned by the corresponding
authority replay advance. Mixed lanes therefore differ together in archive
boundary and retained cursor. Width-one mixed is correctly excluded because
it cannot contain both roles.

The late and repair fixtures are useful additional routing stress, but their
expected pass/root counts are learned from the same frozen scalar candidate
during fixture construction and then enforced against the batch result. The
post-timing scalar path and full-`vmap` baseline are also candidate-internal
comparators. They prove batch/scalar consistency at this frozen integration
coordinate; they do not independently prove equivalence to the protected HSM,
raw authority legality, lifecycle correctness, or semantic theorem coverage.
The temporary pickle is self-produced, SHA-bound, and private to the launcher;
the design is not an interface for untrusted pickle input.

## 6. Three previously outstanding notes

All three source-level notes raised before the freeze are resolved at the
listed hashes:

1. **Child result types/statuses:** role-specific statuses, identity fields,
   SHA forms, successful nested structures, and nonempty failure evidence are
   now checked before a child result is trusted.
2. **Validation naming and timing exclusion:** digest fields are now named
   `post_timing_validation...`; the two validation executions and transfers are
   explicitly excluded, and timing outputs are not retained between calls.
3. **Negative timing evidence:** an excluded-validation failure retains its
   execution duration; a first-call failure distinguishes attempted from
   completed deadline evidence; and successful measured samples preceding a
   later failure are retained as partial samples.

Regression of any of these three points crosses the REVISE boundary.

## 7. Interpretation limits

- `MEASURED_DIAGNOSTIC_PENDING_INDEPENDENT_REVIEW` means collection completed;
  it does not mean the configured deadline was met. Deadline counts and raw
  samples must be inspected separately.
- Default p95/p99 values from seven repetitions are descriptive interpolated
  order statistics, not tail guarantees or confidence bounds.
- `ru_maxrss` is a lifetime high-water observation. The aggregate
  `RUSAGE_CHILDREN` value is neither a sum of child RSS nor a simultaneous
  total, and it can include short-lived provenance children.
- Backend `memory_stats()` values are allocator counters, not device-process
  RSS. If a gate requires actual numeric device RSS or a simultaneous
  host/device peak, this harness does not satisfy that gate merely by emitting
  an unavailable/labeled field.
- Compiler memory analysis and the approximately 8.21 MB/lane literal-plan
  envelope are not observed resident peaks.
- The canonical sweep covers one static MCVP profile per invocation. Claims
  about both profiles require separate exact-snapshot invocations.

## 8. Exact PASS/REVISE boundary

### Source-contract PASS

The three benchmark files at the hashes in section 2 are fit to collect
diagnostic timing evidence for the frozen batch coordinate. This PASS survives
a slow or failed future run: such a run is valid negative evidence if its
failure schema is intact.

### Result usable as complete positive diagnostic evidence

A future result is complete positive diagnostic evidence only if, at minimum:

- its benchmark/source hashes and full before/after manifests bind to the
  intended frozen coordinate and are unchanged;
- the aggregate and fixture are successful, the requested canonical sweep is
  true and complete, and all nine timing, nine baseline, and nine parity
  processes are present and successful;
- each coordinate's fixture hash/profile/width/scenario identity matches;
- post-timing output repeats are stable, workload validation passes, and
  candidate/scalar semantic and exact state parity passes; and
- no worker failure or hard timeout occurred.

Zero deadline exceedances are additionally required for a claim that all
observed calls met that deadline. They are not required merely to preserve a
well-formed negative diagnostic.

### REVISE

Re-review or revise before relying on evidence if any reviewed hash changes;
if fixture construction, candidate timing, baseline, or parity share a process
or run out of order; if a timed output remains live into the next call; if a
transfer, validation, scalar, or comparator call enters the candidate timing
boundary; if whole-batch latency is divided by width; if mixed B0/B1 pairing
or archive/cursor checks weaken; if child identity/schema/provenance checks
weaken; or if memory/`MEASURED` labels are promoted beyond the limits above.

This review does not lift the component's `CONCEPTUAL` funnel status and does
not substitute for running, inspecting, and independently reviewing the raw
benchmark evidence.
