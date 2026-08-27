# Independent compiler review: parallel batch v2 N=16/off B0

Date: 2026-08-27 (Europe/London)

## Decision

**COMPILER/MEMORY PASS AT THIS COORDINATE; OPTIMIZED-HLO STRUCTURE PARTIAL
PASS / COMPACT RECAPTURE REQUIRED.**

The corrected, single authorized process constructed the exact authored N=16
B0 fixture, lowered and compiled the public factory entrypoint, queried XLA
compiler memory, and inspected optimized executable HLO without calling the
compiled candidate. It exited successfully.

The retained evidence establishes:

- the rolled outer while in the executable entry over `[2,8,...]` chunked
  values rather than one heavy N=16 semantic kernel;
- 21 optimized `conditional` operations, including the history bucket,
  positive-history, Source-assembly, and current scalar/axis/pair guards;
- no `N=16` form of the two explicitly checked heavy history tensors;
- no `S=2` replication of either checked historical/current dense pair join;
- width-two axis/Source storage and scalar-width pair joins, consistent with
  the declared `S=2`, `Ka=2`, and `Kp=Kcp=1` profile; and
- a 157.11 MiB XLA temporary-buffer assignment on the CPU executable.

This does **not** yet close the whole requested HLO gate. The optimized HLO was
697,409,662 characters, and the diagnostic mistakenly emitted detailed
records for every optimized while. The console retained only the beginning
and end of that 254,257-token summary. Exact while/select/site counts, the HLO
digest, the full leading-shape census, and several marker checks were computed
inside the successful process but were not preserved in the truncated tool
record. No raw HLO was written, as required, so those missing summary fields
cannot be recovered without a new authorization.

The candidate is not rejected by this capture defect. The appropriate
disposition is to retain the measured compiler facts below and repeat only a
small aggregate HLO summary before making an unqualified physical-schedule
claim.

## Superseded first attempt

The first authorized process failed before candidate import because the
root-level stdin harness omitted the candidate directory from `sys.path`. Its
complete, unchanged record remains in
`integrated-streaming-finalist-parallel-batch-v2-hlo-attempt-review.md` at
SHA-256
`9597c1eb730d8de9845bf1664c787f900b6aec831c1962ad89a3ebb5bf6c9c91`.

The coordinator then explicitly authorized one corrected process. This review
supersedes the first attempt's **HLO GATE UNRUN** disposition while preserving
that procedural failure. The only harness correction was inserting the
absolute candidate directory into `sys.path` before importing
`parallel_batch_v2_test_support`.

## Exact execution boundary

Exactly one corrected command was started:

```text
uv run python -
```

It ran in a fresh process, used no pytest or benchmark, and exited 0. The
script:

1. hashed the assigned source graph;
2. imported the hash-verifying test support;
3. built B0 seeds 0 through 7 and repeated them once;
4. formed `active=(True x9, False x7)`;
5. constructed `support.program(16, False)`;
6. called `lower(...)`, then `compile()`;
7. called `memory_analysis()` and `compiled.as_text()`; and
8. hashed the source graph again.

It never called `program(...)` or the compiled executable. The recorded
`candidate_public_execution_calls` value was zero. Fixture construction may
perform ordinary eager JAX array operations, but no selected-action candidate
evaluation was synchronized or timed.

The process emitted the trusted-fixture notice that submoduled environments
were not present and skipped that optional import. It then completed normally.

## Coordinate and environment

| Field | Value |
| --- | --- |
| outer games `N` | 16 |
| lane chunk `C` | 8 |
| semantic width `S` | 2 |
| repair root width `Kr` | 8 |
| historical axis/pair `Ka/Kp` | 2 / 1 |
| current axis/pair `Kca/Kcp` | 2 / 1 |
| profile | MCVP off |
| fixture | B0 seeds 0--7 repeated |
| execution-active lanes | 9 of 16 |
| JAX / jaxlib | 0.4.33 / 0.4.33 |
| backend/device | CPU / `TFRT_CPU_0` |
| host architecture | Darwin arm64, declared Apple M3 |
| input leaves | 71 |
| input logical bytes | 6,380,896 |

The input and abstract output both retained only archive/state/result-shaped
N=16 leaves. The input/output shapes included the expected persistent
`[16,90,...]`, `[16,73,...]`, and `[16,5,73,...]` payloads. Their presence is
permitted: persistent authority and retained state scale with outer games;
the architectural prohibition concerns plan/factor/Source/current heavy
compiler temporaries acquiring that leading axis.

## Walls and compiler memory

| Diagnostic | Value |
| --- | ---: |
| fixture construction, outside executable | 5.423136 s |
| lower wall | 10.177016 s |
| compile wall | 56.702720 s |
| XLA argument bytes | 6,380,896 |
| XLA output bytes | 6,382,668 |
| XLA alias bytes | 0 |
| XLA temporary bytes | 164,737,376 (157.11 MiB) |
| XLA generated-code bytes | 19,407,584 (18.51 MiB) |
| process-lifetime high-water RSS | 4,610,588,672 (4,397 MiB) |

Lower and compile walls are diagnostic only. They are not first-call or
warmed selected-action latency. `memory_analysis()` is XLA buffer assignment,
not an observed process/device peak. The RSS is a process-lifetime high water
including imports, fixture construction, compilation, compiler state, the
665.10-MiB HLO string, and its Python-side parsing; it is not executable peak.

The zero alias report means this non-donating diagnostic did not assign input
and output alias bytes. It is not evidence that later workflow donation cannot
be added.

## Optimized outer rolling

`compiled.as_text()` returned an optimized executable module of exactly
697,409,662 characters. The retained tail of the summary shows the executable
entry at HLO line 413,448 with the outer rolled:

```text
%while.20513
```

Its body is the large `%...region_0...` computation and its condition is the
matching `%...region_5097...` computation. The body's argument tuple contains
chunked leaves such as `pred[2,8]`: two scan iterations by eight lanes. This is
the expected optimized lowering of the one outer `lax.scan` for `N/C=2`.

Inside that body, the retained summary also exposes distinct dynamic loops:

- ordinary chronology compaction at
  `parallel_batch_v2_chronology.py:131`, followed by a separate while;
- full chronology compaction at
  `parallel_batch_v2_chronology.py:211`, followed by a separate while;
- exact chronology refresh at
  `parallel_batch_v2_chronology.py:255`;
- semantic-lane compaction at
  `parallel_batch_v2_semantics.py:188`; and
- a separate large semantic-group while before returning to the outer scan.

This is strong optimized-HLO evidence that XLA did not flatten all 16 games
into one direct heavy semantic vmap. The detailed records for the nested Kr,
factor/live-assembly, history-axis/pair, Source-second-pass, and current-route
loops were in the truncated middle of the summary. Their individual optimized
counts remain unrecorded and must not be inferred from source alone.

## Conditional placement

The optimized executable contains 21 `conditional` operations. Relevant
retained source locations are:

| Guard | Optimized conditionals |
| --- | ---: |
| historical axis bucket, history line 193 | 1 |
| four historical pair-capacity buckets, history line 204 | 4 |
| factor-valid Source assembly, history line 302 | 2 |
| any-positive history branch, history line 530 | 1 |
| current scalar route, current line 244 | 1 |
| current axis route, current line 250 | 1 |
| current pair route, current line 258 | 1 |

The remaining conditionals are four Source-graph guards, four early-game
guards, and two accepted-history guards. The two assembly conditionals occur
inside the live assembly loop's branch computation; they are not one
heterogeneous outer-game vmap conditional.

This directly rules out the failure mode in which every relevant scalar
conditional is transformed away into `select` by an outer polymorphic vmap.
It does not prove that no unrelated select expansion exists: the exact select
count and source-location census were among the truncated fields.

## Retained tensor signatures

The following are textual occurrence counts in optimized HLO, not allocation
counts or simultaneous-live buffer counts:

| Signature | Occurrences | Interpretation |
| --- | ---: | --- |
| `pred[16,72,42,4]` | 0 | no N-wide historical descriptor masks |
| `u32[16,72,12208]` | 0 | no N-wide historical Source-word tensor |
| `pred[2,72,42,4]` | 10 | expected S-wide descriptor-mask storage |
| `u32[2,72,12208]` | 1,729 | expected S-wide history/Source storage and loop tuples |
| `u32[2,5,12208]` | 91 | width-two homogeneous historical result storage |
| `u32[2,36,128]` | 85 | width-two homogeneous axis tiles |
| `s32[2,5,625,625]` | 0 | no S-wide historical dense pair join |
| `s32[5,625,625]` | 28 | scalar-width historical pair branch retained |
| `s32[2,36,625,625]` | 0 | no S-wide current dense pair join |
| `s32[36,625,625]` | 7 | scalar-width current pair branch retained |
| `u32[2,72,5,12208]` | 0 | no S-wide full-family-by-Source tensor |
| `u32[72,12208]` | 769 | scalar Source response/assembly values retained |

The current pair operand spellings checked as `s8[36,180,625]` and
`s8[2,36,180,625]` both had zero exact occurrences; optimization may have
transposed, fused, or changed those operand spellings, while the scalar
`s32[36,625,625]` joined result proves that the current pair branch remains in
the executable.

These observations support the intended split: persistent outer values scale
with N, S-wide axis/Source storage scales with `S=2`, and the declared
historical/current pair widths of one do not acquire S or N. They do not prove
that every possible N-leading heavy shape is absent, because the complete
leading-shape census was truncated.

## Padded factor and Source qualification

The optimized executable does retain S-shaped descriptor and Source arrays.
That is compatible with the reviewed source design: fixed S storage exists,
while dynamic live-count loops are intended to avoid invoking the factor and
72-transition assembly compilers for padding.

The positive-history conditional at line 530 and the two scalar assembly
conditionals at line 302 survived optimization. Thus a B0 runtime can skip the
positive branch, but both branches and their potential buffers remain present
in this generic executable. This compiler capture alone does not show actual
runtime iteration counts or prove that XLA reserves no inactive-branch
workspace. Schedule counters and measured peaks remain necessary.

Because the detailed factor-live-loop and Source-scan records were truncated,
this review does not upgrade the no-padded-factor/no-padded-72-scan claim from
source plus correctness counters to a complete optimized-HLO proof.

## Legacy and backend-polymorphic path qualification

The retained summary's scan of optimized `op_name` metadata found no names
containing `Batch` or `batch`. The prior frozen source rereview independently
proved that v2 does not call
`compile_chronological_knowledge_retained_batch` or the rejected retained
batch implementation.

However, the exact optimized marker-count table for legacy symbols was in the
truncated region. Therefore the HLO-specific legacy-path check is only
supporting evidence, not a closed gate. Likewise, the 21 surviving
conditionals refute wholesale cond-to-select conversion, but the missing
select census prevents a universal statement about every backend-polymorphic
subgraph.

## Frozen coordinate

SHA-256 checks before, inside, and after the successful process agreed:

| Artifact | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |
| `parallel_batch_v2_test_support.py` | `0a052dfcf5063939f7131fa5a834580be3aea6c316943f17c8035e2ee6d1c369` |
| `test_parallel_batch_v2_core.py` | `1fbedcef7ef21a1edefaae77149e5eb77831d5eb97c61914587ef17ed3638257` |

No assigned candidate, test, authority, or protected file changed. No raw HLO
artifact was written.

## Required follow-up

One fresh process, if separately authorized, should repeat the same compile
and write only a compact summary artifact containing:

- the optimized-HLO SHA-256 and character/line counts;
- aggregate while/conditional/select counts by source file and line;
- the expected-loop site table, without individual records;
- exact legacy-symbol counts;
- all non-I/O leading-N shapes above a declared byte threshold; and
- selected heavy shape counts.

That summary would be small and would not retain raw HLO. Until then, the
measured compiler memory and retained structural findings are valid at
N=16/off/B0, but useful concurrency, runtime peak memory, other profiles and
turn roles, warmed latency, and the complete optimized-HLO schedule remain
unproved.
