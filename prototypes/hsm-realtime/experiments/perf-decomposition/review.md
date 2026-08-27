# Integrated dense-engine performance decomposition review

Date: 2026-08-26

Verdict: **REVISE — the integrated candidate does not meet the warmed
sub-second gate on this corpus.** The clean boundary-51 run had a 1.669762 s
p50, 1.739828 s interpolated p99, and 1.743004 s maximum. All seven warmed
boundary-51 samples exceeded 1.0 s. This experiment is diagnostic evidence,
not semantic or end-to-end qualification.

Artifacts:

- [harness](benchmark.py)
- [machine-readable raw samples and XLA metadata](raw-results.json)
- [reproduction instructions](README.md)

## 1. Question and measurement boundary

The experiment asks which fixed-shape compiled stages dominate the current
integrated dense selected-action candidate on seed-0 five-player boundaries
18, 33, and 51. It measures:

1. replay/request preparation;
2. fast chronological Knowledge compilation;
3. accepted-history emission;
4. the structural specialization certificate;
5. shared dense physical context construction;
6. complete Mistaken Action resolution and its individual root passes;
7. current-action preparation/emission/compaction and all current capacity
   certificates;
8. the final selected Follow/Violation classifier;
9. the fused candidate path; and
10. a deliberately non-semantic fused route that omits Mistaken resolution.

Every executable was lowered and compiled once using the fixed B18 input
shapes, then reused for all three boundaries. Every first call, warmup, and
sample was synchronized with `jax.block_until_ready`. Each timing has one
post-compilation first execution, two warmups, and seven recorded repetitions.
Process startup, lowering, and compilation are recorded separately.

**Method caveat:** independently compiled stages force their returned pytrees
to materialize. XLA may fuse and allocate differently in the complete path.
Consequently stage latencies are diagnostic and must not be summed as an
end-to-end estimate. `full_selected_path` is the only authoritative complete
candidate timing here.

## 2. Frozen snapshot and environment

The successful process began and ended with identical candidate hashes:

| Candidate file | SHA-256 |
|---|---|
| `accepted_history.py` | `7f1827d5ba806dd68489dbb8ab38279232ca7206af3ae783d7ce1bea88ea6a06` |
| `chronological.py` | `26fcbe4fb0f9fe32b5968214ce5360c06bc03cea01b0939e925322b1dd163ef5` |
| `current_action.py` | `3e6fcc359d47b63759578f4ebe17c4b69af56f6b37fdcb22edf624cf2b0bdf62` |
| `frame_solver.py` | `567289b1fd619741073f509276d65b70a73d1ef86fdc4959b760248352556db5` |
| `historical_classifier.py` | `7e24512e5aea3f98043738c6d3dee1b8df4771e7d5e0a2aa81598e26d03a9c91` |
| `historical_dense.py` | `c15021c894135d3f9d8978f027792b35a2895c20d16d274236ec12db5d013d68` |
| `normalizer.py` | `b35b5d8771acc0b62abd701a0b18dc9cb853ec34c318e3e27ce3ce6472c2a340` |
| `selected_classifier.py` | `d93c6399ad892059bbf5dd999a586b92ebfcb89b328543bd6fe351ca3d5d0df9` |
| `selected_path.py` | `ee9901136ef54142f8aa1120c909e5579c2841dcbdab82b0c042865ea8d3ceff` |

Reference host: MacBook Pro `Mac15,3`, Apple M3 (8 CPU cores: 4 performance
and 4 efficiency), 16 GB RAM, macOS 26.3.1 arm64. Runtime: Python 3.11.15,
JAX/jaxlib 0.4.33, CPU backend, one `TFRT_CPU_0` device, x64 disabled, default
matmul precision, and no recorded XLA or thread environment overrides.

The clean run was isolated. An earlier run overlapped another prototype
benchmark, was interrupted during compilation, and produced no result file.
Only the subsequent uncontaminated process is reported.

## 3. Semantic-control checks

**MEASURED:** At B18, B33, and B51, the decomposed Mistaken result exactly
equaled the candidate resolver result, leaf for leaf. The decomposed final
classifier result also exactly equaled the complete candidate result at all
three boundaries.

**MEASURED, NOT A PROOF:** The no-Mistaken route happened to return the same
final observable output on these three actions. The route forces an empty
disabled-Source set and is not semantically valid in general. Neither this
agreement nor its timing supports removing Mistaken Action behavior.

No protected H-Group tests were run. These controls establish that the timing
seams reproduced this candidate on three inputs; they do not establish full
HSM semantic parity.

## 4. Synchronized execution results

Times are seconds. `p99` is linearly interpolated from only seven warmed
samples and is included for reproducibility, not as a population tail estimate.

| Compiled stage | B18 p50 | B33 p50 | B51 p50 | B51 p99 | B51 max |
|---|---:|---:|---:|---:|---:|
| Replay prepare | 0.000155 | 0.000159 | 0.000169 | 0.000180 | 0.000180 |
| Fast chronology | 0.212716 | 0.515788 | **1.060248** | 1.078183 | 1.079252 |
| Accepted-history emission | 0.041904 | 0.076501 | 0.118578 | 0.119789 | 0.119847 |
| Structural certificate | 0.000686 | 0.000677 | 0.000669 | 0.000682 | 0.000682 |
| Dense context | 0.009747 | 0.015937 | 0.023906 | 0.024018 | 0.024022 |
| Mistaken resolution, certificate precomputed | 0.101721 | 0.150773 | 0.224936 | 0.226354 | 0.226371 |
| Unchanged candidate Mistaken resolver | 0.102413 | 0.151224 | 0.223779 | 0.226212 | 0.226261 |
| Historical stage-zero pass | 0.098696 | 0.148503 | 0.214641 | 0.216363 | 0.216426 |
| Historical source-sensitive stage-one pass | 0.000775 | 0.000774 | 0.007982 | 0.008073 | 0.008077 |
| Current compile/compact/certify | 0.007304 | 0.008949 | 0.011131 | 0.011405 | 0.011417 |
| Final classifier | 0.067857 | 0.067969 | 0.067127 | 0.070276 | 0.070336 |
| **Complete selected path** | **0.452589** | **0.887360** | **1.669762** | **1.739828** | **1.743004** |
| Non-semantic no-Mistaken path | 0.330803 | 0.668042 | 1.257352 | 1.286406 | 1.287531 |

**MEASURED:** Fast chronology is the largest isolated stage at every sampled
boundary. At B51 it alone exceeded 1.0 s in all seven samples. The complete
path stayed below 1.0 s at B18 and B33 but exceeded it in all seven B51
samples. The first post-compilation complete executions were 0.483938 s,
0.888283 s, and 1.663188 s respectively; compilation is not hidden in those
figures.

**MEASURED DIAGNOSTIC:** Removing Mistaken work from the fused route reduced
p50 by 0.121786 s at B18, 0.219319 s at B33, and 0.412411 s at B51. Yet the
non-semantic B51 shortcut still exceeded 1.0 s in all seven samples. This is
strong evidence that eliminating Mistaken work alone cannot meet the gate on
this lane. The fused delta is not interchangeable with the separately measured
Mistaken latency because fusion and allocation differ.

## 5. Historical-root and rectangle evidence

The positive-Violation necessary-condition prune and source-sensitive second
pass were counted using the same normalized license logic as the candidate.

| Boundary | Geometric stage-0 roots | Stage-0 solves | Positive-row prunes | Stage-1 source-sensitive solves | Total solves | Largest actual rectangle rank |
|---:|---:|---:|---:|---:|---:|---:|
| 18 | 18 | 12 | 6 | 0 | 12 | 8 |
| 33 | 33 | 16 | 17 | 0 | 16 | 2 |
| 51 | 51 | 22 | 29 | 1 | 23 | 2 |

**MEASURED:** All solved roots used the `<=16` historical-classifier bucket.
There were no rank overflows, root-fit failures, or rectangle-input failures.
At B18 and B33 the fixed point selected two passes but the source-sensitive
second pass solved no roots; its ~0.000775 s cost was loop/control overhead. At
B51 it solved only root 42 with two rectangles and took 0.007982 s p50.

The growing stage-zero solve count explains why Mistaken remains a secondary
history-dependent cost. It does not explain the larger chronology cost. On
this corpus, optimizing the 42/90/180 historical rectangle buckets would have
no effect because none was selected.

## 6. XLA cost and memory diagnostics

These are compiler estimates and logical executable-buffer analyses, not
measured peak resident memory or device profiler traces.

| Executable | Estimated FLOPs | Estimated bytes accessed | Temp bytes | Output bytes | HLO `while` tokens | Optimized HLO text |
|---|---:|---:|---:|---:|---:|---:|
| Fast chronology | 12,411,574 | 23,185,682 | 3,328 | 8,214,634 | 41 | 1,222,024 B |
| Accepted history | 3,281,784 | 20,860,642 | 106,488 | 9,103,001 | 335 | 23,021,911 B |
| Mistaken resolution | 5,139,563,008 | 204,388,288 | 44,431,232 | 1,406 | 32 | 3,175,668 B |
| Historical stage zero | 2,569,597,952 | 101,890,288 | 44,374,720 | 834 | 9 | 1,353,638 B |
| Historical stage one | 2,569,737,216 | 102,190,192 | 44,394,528 | 834 | 9 | 1,367,461 B |
| Final classifier | 25,629,741,056 | 451,457,920 | 219,168,576 | 27 | 5 | 479,821 B |
| Complete selected path | 30,870,630,400 | 770,678,272 | 221,505,064 | 27 | 582 | 38,670,899 B |
| No-Mistaken diagnostic | 25,730,250,752 | 573,935,552 | 222,419,864 | 27 | 546 | 33,666,041 B |

**INFERENCE:** Chronology's poor latency despite a modest static FLOP estimate,
41 loop tokens, and an 8.2 MB materialized result points to sequential
data-dependent work rather than dense arithmetic throughput. Conversely, the
final classifier's one large dense contraction has a 25.6-billion-FLOP cost
estimate but a nearly history-flat ~0.067 s p50 on this CPU. XLA cost estimates
are not measured operations, so these observations localize investigation but
do not prove instruction-level attribution.

**MEMORY WARNING:** The final classifier and complete path report ~219 MB and
~222 MB logical temporary buffers respectively. This is acceptable for this
width-one 16 GB host but is a material unresolved batch-width risk. The
no-Mistaken executable reporting slightly *more* temporary memory demonstrates
why this analysis cannot be treated as observed peak memory saved by a source
change.

Lowering and compilation for the complete path were 3.601282 s and 15.371769 s.
Across all diagnostic executables, which would not all be needed in a deployed
path, lowering totaled 11.934523 s and compilation 40.803132 s.

## 7. Concrete next optimization target

### Target: remove irrelevant global cardinality scans from chronological CURRENT_ACTOR frames

**SOURCE FACT:** `chronological.compile_chronological_knowledge_fast` first
solves the current `CURRENT_ACTOR` frame, then uses `_map_valid_prefix` to
recompute one actor projection for every represented historical boundary (the
current row reuses the first result). Thus B51 invokes 52 physical frame solves.

**SOURCE FACT:** The literal plan's copy-cardinality compiler assigns every
cardinality row an `ONTIC` frame ID. The chronological adapter asks only for
`CURRENT_ACTOR` frame IDs. Nevertheless `solve_knowledge_frame_fast`
unconditionally calls protected `propagate_cardinalities`. That reducer scans
all `table.count` rows and, for each row, scans all 50 member slots before its
frame-ID `applies` gate can make the row inert.

**PROVED WORK COUNT FOR THIS SPECIALIZATION:** At target boundary `B`, the
literal table contains `(B+1)*25` copy rows and chronology performs `B+1`
physical solves. Because no row's ONTIC frame ID matches a CURRENT_ACTOR frame,
the fixed point performs one unchanged pass. The resulting inner member-loop
visits are:

| Boundary | Frame solves | Cardinality rows | Row-member visits |
|---:|---:|---:|---:|
| 18 | 19 | 475 | 451,250 |
| 33 | 34 | 850 | 1,445,000 |
| 51 | 52 | 1,300 | 3,380,000 |

This quadratic-in-boundary inert scan is an especially strong explanation for
the observed chronology growth (0.212716, 0.515788, 1.060248 s p50), although
this experiment did not separately time the protected propagation function and
therefore does not claim sole causation.

The exact optimization experiment should implement one of these equivalent
specializations in a new isolated prototype:

1. certify that no valid cardinality row has the requested frame ID and bypass
   cardinality propagation only under that certificate; or
2. retain a frame-indexed contiguous row segment/work queue and visit only rows
   that can apply to the requested frame.

The generic solver must not drop cardinalities. The proof obligation is that
the specialized CURRENT_ACTOR route is entered only for the literal plan whose
compiled cardinality rows are all ONTIC (or after an exact no-matching-row
check). Copy feasibility/support must remain enforced by the exact physical
solver. Malformed prefixes, later convention-emitted cardinalities, and any
future non-ONTIC cardinality writer require rejection or the generic fallback.

After isolating that change, rerun the same decomposition and complete fused
path. If B51 remains above 1.0 s, the next architectural target is exact
persistent or batched maintenance of historical actor projections, because the
current call recomputes every prior frame rather than retaining validated
prefix results across turns.

## 8. Limitations and promotion decision

- Only one game seed, three boundaries, and one selected action per boundary
  were measured.
- This is CPU width one. It does not establish `vmap` scaling, batch makespan,
  throughput, or accelerator behavior.
- Seven samples are insufficient for a robust tail distribution.
- XLA token counts are textual approximations; memory/cost analyses are
  compiler reports, not profiler measurements.
- Stage seams materialize large pytrees and cannot be added together.
- The no-Mistaken route is not a candidate algorithm.
- No semantic corpus, adversarial game set, or protected differential suite was
  run as part of this performance-only task.

**Funnel decision:** retain the integrated engine as a research candidate that
needs revision. The measured B51 maximum of 1.743004 s fails the hard latency
gate, and even the non-semantic no-Mistaken diagnostic reaches 1.287531 s. The
next performance work should attack chronological frame propagation before
spending effort on larger historical rectangle buckets or the already-small
source-sensitive second pass.
