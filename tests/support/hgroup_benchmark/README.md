# Public H-Group performance measurements

This package measures the canonical `rl.conventions.h_group` tracker. Production
does not import this test support. Run one numerical process at a time under
the repository resource guardrail. The command configures the shared profiler
compiler policy before importing JAX and disables persistent compilation caching.

## Commands

Measure cold single-game compilation in a fresh process:

```sh
uv run python -m tests.support.hgroup_benchmark cold \
  --output /private/tmp/hgroup-cold.json
```

Initialization, selected update and complete inspection are traced, lowered and
compiled separately with the canonical HSM compiler options. Their combined
trace/lower/backend duration must be below 40 seconds. Backend initialization,
real environment/input setup and first synchronous execution are reported
separately. Partial JSON is saved after each operation.

Measure one complete-game run in a fresh process:

```sh
uv run python -m tests.support.hgroup_benchmark complete \
  --output /private/tmp/hgroup-complete.json
```

Only public seeds 0, 1 and 2 and their selected action histories enter the
tracker, followed by fixed terminal extensions 4, 4 and 0. The environment
creates the physical deals. The command warms all 154 moves, then measures all
154 moves through actual terminal boundaries. Each timed turn includes its
selected verdict, every observer update, actual JAXMARL advancement and
preparation of the next boundary. Reset/initialization, inspection, reporting,
comparisons and memory traversal stay outside those intervals. The report
retains every raw turn, terminal counters, source fingerprints, host/compiler
settings and separate memory measurements.

For a performance comparison, collect five fresh reports from the accepted
heuristic revision and five from the proposed revision on the same host and
with the same settings. Alternate which revision runs first in each pair.
Compare those existing reports without running numerical work:

```sh
uv run python -m tests.support.hgroup_benchmark paired \
  --before before-1.json before-2.json before-3.json before-4.json before-5.json \
  --after after-1.json after-2.json after-3.json after-4.json after-5.json \
  --output /private/tmp/hgroup-comparison.json
```

Each side uses the canonical package in its own source revision. Reports must
represent distinct fresh processes, with matching host, compiler policy,
histories, selected verdicts and terminal counters. The comparator recalculates
latency from raw rows. Acceptance requires the median paired mean-time ratio
`after / before` to be at most 1.05 and the median paired maximum-time ratio to
be at most 1.10. Keep raw maxima and outliers. These ratios supplement the cold
gate and preservation of accepted state and memory measurements; they do not
authorize regression toward a slower historical implementation.
The 40-second ceiling likewise does not authorize material regression from
accepted cold compilation. Compare raw cold phases and current memory usage;
an increase needs explanation and redesign rather than a weaker baseline.

Measure the mixed 1,000-game transition:

```sh
uv run python -m tests.support.hgroup_benchmark batch \
  --batch-size 1000 --repeats 0 --output /private/tmp/hgroup-batch.json
```

Nine independently advanced boundaries from seeds 0, 1 and 2 include plays,
clues, Early Game discards, retained Saves and conditional responses. Only
those nine states are prepared and repeated into 1,000 independent lanes.
Every authority advances through a real batched environment call. All public
HSMUpdate leaves must equal their independent singleton results and remain
equal after permuting complete inputs; authority, PRNG and seat-to-roster
routing are checked separately. Approved semantic snapshots never supply the
answers.

Reports separate singleton preparation, environment compilation, HSM
compilation, first execution, persistent arrays and executable buffer estimates.
By default the required permutation check contributes one warmed complete-batch
sample. Input gathering completes before timing; authority and HSM comparisons
follow timing. `--repeats N` adds N HSM-only and N complete-turn samples in the
original order. `--batch-size 9` is a smaller diagnostic with the same checks,
without satisfying the 1,000-game gate. This measures one transition per lane,
not 1,000 complete games. Report synchronized whole-batch latency directly;
dividing by the batch width does not establish single-game latency.

Memory measurements distinguish actual persistent array payloads, executable
argument/output/temporary/alias buffers, sampled process RSS during compilation
and process-lifetime peak RSS. RSS includes resident libraries and earlier
executables. A sampled RSS increase is not an exact isolated native compiler
allocation. Preserve the measurement scope and units in every comparison.

## Accepted CPU baseline

These are recorded observations of the accepted heuristic, not measurements of
this documentation or benchmark cleanup. The host was Apple M3, macOS 26.3.1,
arm64 CPU, eight logical/physical cores and 16 GiB RAM, with Python 3.11.15,
JAX/jaxlib 0.4.33 and NumPy 1.26.4. Persistent compilation caching was disabled,
`PJRT_NPROC=1`, `NPROC` was unset, and HSM compilations used the thunk runtime.
The accepted implementation used these explicit flags:

```text
--xla_disable_hlo_passes=while-loop-invariant-code-motion
--xla_cpu_parallel_codegen_split_count=64
--xla_backend_extra_options=--enable-misched=false
--xla_backend_optimization_level=1
```

Five alternating before/after pairs ran in ten serial fresh processes. Each
source contributed 770 warmup and 770 timed complete turns. The historical
before source used 16 code-generation partitions and the accepted after source
used 64; this compiler-policy difference belongs to that recorded comparison.
Both used the same host and thunk runtime. Future comparisons use the matching
settings described above.

| Measurement | Accepted observation | Comparison or scope |
| --- | ---: | --- |
| Pooled mean complete turn | 157.627 ms | Before 158.892 ms; median paired ratio 0.987582 |
| Raw maximum timed turn | 422.880 ms | Before 506.171 ms; median paired maximum ratio 0.980440 |
| Median cold initialization/update/inspection | 28.704221 s | Before 29.475833 s |
| Largest cold total | 29.601163 s | All five accepted runs below 40 s |
| Persistent logical/unique state arrays | 271605 bytes/game | Identical initial/final schemas |
| Selected-update temporary buffers | 1582808 bytes | Original ceiling 1761912 bytes |
| Inspection temporary buffers | 569536 bytes | Original ceiling 678104 bytes |
| Largest sampled compiler/process peak | 2858958848 bytes | Original ceiling 3367206912 bytes |
| Largest sampled selected-backend RSS increase | 1609367552 bytes | Original ceiling 2522005504 bytes |

The current accepted values are the preservation baseline. Original ceilings
record the earlier acceptance bounds, not permission to increase current usage.

The five accepted cold totals were 28.480022, 28.954484, 28.704221, 29.601163
and 28.388913 seconds. All 154 timed moves followed conventions without a
violation. Seeds 0/1/2 ended at turns 52/51/51, scores 24/25/24, three lives,
and clue-token counts 4/5/5. Required unchanged verification passed all 151
protected selected actions and 154 snapshots for seeds 0/1/2 with zero
differences. Seed 3 retained 20 informational differences, with no replay errors;
the installed verifier exits 1 because it also discovers that informational case.

The training check ran two real five-player games, two physical turns each and
one actor optimizer step, carrying HSM state and RCPO feedback. Parameters and
all four convention metrics were finite, with zero unresolved/capacity rates.
External logging and checkpoint writes were intercepted; rollout and numerical
optimization were real. A completed optimizer step does not claim nonzero
parameter change or policy improvement.

| Training diagnostic | Accepted source | Before source with matching 64 partitions |
| --- | ---: | ---: |
| Main trace/lower/backend compilation | 24.967460393 s | 24.901613235 s |
| Lifetime Python-process peak RSS | 2507210752 bytes | 2489794560 bytes |

This is one diagnostic pair, not a statistical gate or training-throughput
measurement. The main compilation phases were 7.070231199 s tracing,
2.747491121 s lowering and 15.149738073 s backend compilation; initialization
was a separate 0.847360134 s. RSS uses `RUSAGE_SELF` through completed pytest
execution, excluding the uv launcher; it is neither compiler-only memory nor
executable workspace. An earlier current cold observation was 26.251780271 s;
its external timing wrapper failed after the numerical test passed, leaving no
RSS reading. The older 24.377860 s observation used earlier compiler defaults
and is not relabelled as a same-settings comparison.

The 1,000-game workload repeated the first of nine boundaries 112 times and
each remaining boundary 111 times. All 49 update leaves, physical transitions,
PRNG keys and roster mappings matched singletons and a reverse-and-rotate
permutation.

| Large-batch measurement | Accepted observation | Scope |
| --- | ---: | --- |
| Cold batch-selected compilation | 24.009640 s | Trace/lower/backend for this operation only |
| First batch-selected execution | 292.887666 s | First execution, not warmed |
| Warmed complete batch | 287.193688 s | One environment-plus-HSM permutation sample |
| Persistent arrays before/after | 271605000 bytes | 1,000 games, logical and unique buffers |
| Selected executable temporary buffers | 396953832 bytes | Backend allocation estimate |
| Whole-process lifetime peak | 2729607168 bytes | Includes libraries and singleton preparation |

The four recorded compilation operations together took 45.270762 s, and
singleton history preparation separately took 15.739509 s. The 24.009640 s
batch-selected figure is not total setup or the three-operation single-game
cold gate. These batch timings are individual observations, not a distribution
or a statistical speedup claim. The accepted heuristic does not reach the
later 30 ms turn goal; no GPU latency or worst-case latency distribution has
been measured.

## Measurement provenance

The accepted 41-file production/compiler/benchmark manifest was
`/private/tmp/hgroup-checkpoint6-public-focus-retirement-source-freeze.json`,
SHA256 `363a5dcb1c47e96e9ad83f288981998ba488b8b2e9760577caff8c7dfabbb5a8`.
It identifies the source at measurement time, including the earlier benchmark
harness. It is not a fingerprint of the later harness cleanup. The recorded
`lifecycle.py` SHA256 was
`c9681a78e168fa08ff5294e3c2e25d21360acf2248a6ae8f3e2ebb22bf3d9b7e`.
The earlier 212-file comparison manifest had file SHA256
`26840c4df692b6bbffae03bd28b96fbb1336c350472642f479998c4320138216`
and aggregate source SHA256
`5990427d63f5bad1d428bf611c7ee700dffabf195fb3b0f095d770b9737bde7e`.

The raw paired reports and `five-pair-comparison.json` were recorded under
`/private/tmp/hgroup-test-migration-measurements/checkpoint-six-public-focus-retirement-five-pairs/`.
The raw files use `pair-0` through `pair-4` and `-baseline.json`/`-current.json`
suffixes. Their source identities, raw timings and artifact hashes were checked
by `/private/tmp/hgroup-checkpoint6-public-focus-retirement-check-five-pairs.py`.

| Pair | Before report SHA256 | Accepted report SHA256 |
| --- | --- | --- |
| 0 | `446a6e3a732095ae2ee11232688699a2db7866e41ebcc580db76bcc07c493f58` | `0e24a320c3f021d80160757adc0da384b2e744c7c631a8c1c332c405df813101` |
| 1 | `407295dd66d06b7ac1865a4ebe974973a801457cd55e8075dfad304fe7513fbd` | `c65f2e2887609774eb85504c8b991e2f8f34024ab74ad551860a97fac27797c8` |
| 2 | `883cf95419c51094e12aa882d0d080e2ad0cd78d55d9d404de92466a4982f253` | `00f6b4cd2ffec001909b241f316ed29d7c8223cb4c625582ff1f70432bdf10c4` |
| 3 | `1964534244d977f600d91009dd61d6ab40953bca0458a75555a6965ce0c55fb7` | `12fa4e1ee06914d662441d0f3cdea514fd0c26555ddfc4f078b49d0f2aa79f03` |
| 4 | `d3e7d33d50b196eea025587fff928d3cf05e2ec28ee544fe321ec466515e57d5` | `95f1c44d0eb3af6f8d3eaf504de886c9d210c571a8b362b5b0a2bdfa13dba219` |

Training details were recorded in
`/private/tmp/hgroup-checkpoint7-training-cold-diagnostic-summary.json`.
The accepted report `/private/tmp/hgroup-checkpoint7-training-current64.json`
has SHA256 `d690e97a1e2bca38981b963d57298160f3637e0600eceee25fb98bbf8f16bb7b`;
the matching before report has SHA256
`bd0e544c9e1eaa30546d08445275a11433154fed0b211e9183ea8c21b06d4627`.
The exercised node was
`tests/src/rl/training/test_adaptive_constraint_smoke_config.py::test_tiny_h_group_training_completes_one_update[5]`.

The large-batch artifact `/private/tmp/hgroup-checkpoint8-batch-1000.json` has
SHA256 `74dfd4a0597875914175f56313198a6af7bb086a22aeec13e4bc7e6c23aeccff`.
These external temporary artifacts are provenance identifiers, not committed
runtime inputs or a promise of continued availability. This README retains the
accepted measurements and their scopes independently of those temporary files.
