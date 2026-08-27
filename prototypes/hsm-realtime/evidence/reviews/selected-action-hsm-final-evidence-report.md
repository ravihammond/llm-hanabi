# Five-player selected-action HSM: stopped-objective evidence report

Date: 2026-08-27 (Europe/London)

Status: **WORK STOPPED AT USER DIRECTION / REPORT-ONLY CLOSURE / NO
SUB-SECOND QUALIFICATION CLAIM**

## 1. Executive verdict

The optimization/search loop is stopped. The user explicitly withdrew the
requirement to keep searching until every supported turn was below one second
and asked for the current work to be wrapped up as a report. Completion of this
report therefore does **not** mean the former latency objective was achieved.
No new candidate family, design, benchmark campaign, or implementation is
scheduled by this report.

The evidence at the stop boundary supports these conclusions:

1. **No implementation is `QUALIFYING` or production-ready.** There is no
   reviewed result covering every supported five-player turn, both MCVP
   profiles, repairs/lifecycle, all legal selected actions, maximum history,
   meaningful simultaneous-game execution, and bounded memory.
2. **It is not true that every prototype took more than one second per turn.**
   Several isolated components were much faster, three incomplete scalar
   complete-call diagnostics stayed below 0.44 seconds, and the best
   independently reviewed finalist B0/off smoke observed warmed maxima of
   0.077852292 seconds scalar and 0.083497625 seconds for the serial width-one
   batch interface. Those results cover too little to establish a universal
   bound.
3. **There is decisive negative evidence for important shapes.** An older
   complete dense path reached 1.743004 seconds at B51; isolated 72-root tiled
   rectangle paths reached 1.278365 and 2.827093 seconds; frontier DP at
   width-eight/batch-1,024 reached 1.054347 seconds; and a correct width-two
   historical derived-streaming `vmap` reached 0.893909 seconds for that
   component alone.
4. **The attempted real common-caller parallel workflow is much too slow in its
   current form.** The G=10/N=16 MCVP-off rollout had not returned after about
   47.5 minutes and was manually terminated. A native sample showed one XLA
   `WhileThunk` worker and approximately one CPU core in use. This is a negative
   workflow wall, not a per-turn latency sample.
5. **The leading explanation is serial work hidden inside a nominal batch.**
   The current v2 schedule rolls N=16 through two serial C=8 chunks, then up to
   five serial S=2 semantic groups per turn, with additional serial
   materialization, current compilation, scalar-route, pair-route, callback,
   and large-carry work. It also reconstructs and certifies substantial exact
   state on every selected call. The observed one-core native execution matches
   that source topology.
6. **The final v3 schedule exists only as a reviewed design.** Its final hash is
   ready to implement as an isolated prototype, but it is unimplemented and
   unmeasured. The implementation assignment was stopped before any v3 source
   file was created, exactly as requested.

The original candidate/performance synthesis remains the broad numerical
anchor: [candidate-comparison-matrix.md](../design/candidate-comparison-matrix.md),
especially its result boundary and performance matrix (lines 1-299). This
report adds the later finalist, scanner, parallel-v2, common-caller,
tiny-triage, and v3 evidence.

## 2. What the recorded times do and do not mean

The repository contains several different clocks. Treating them as one latency
series would produce false conclusions.

| Evidence class | What was timed | Valid interpretation |
| --- | --- | --- |
| Synchronized warmed whole-call | One compiled candidate interface call, every result synchronized | The closest available candidate-call latency evidence. Only the named coordinate and finite samples are covered. |
| Synchronized component | One internal physical, historical, chronology, or classifier seam | Useful for locating cost; never a complete selected turn. |
| First postcompile | First synchronized executable call after compile | Cold executable-call observation, excluding compilation; not a tail estimate. |
| Lower/compile wall | JAX lowering or compilation | Tool/compiler cost only. It is not warmed turn latency. |
| Pytest/tool wall | Imports, fixture construction, compilation, candidate calls, protected/scalar oracles, synchronization, assertions, and tool overhead | Correctness-workflow duration only. It cannot be divided into per-turn latency without an authored timing boundary. |
| Common-caller abort wall | One compiled whole-rollout candidate invocation had not returned | Strong negative workflow evidence. It does not identify the slow turn or a per-turn distribution. |
| Tiny-triage progress timestamps | Monotonic phase completions from a child whose final payload failed validation | Workflow diagnostics only. The untrusted sample payload was discarded and supplies no accepted latency samples. |

The reviewed B0 smoke explicitly excludes lowering, compilation, transfer,
validation, parity, and protected comparison from candidate latency
([BENCHMARK.md](../../candidates/integrated-streaming-finalist/BENCHMARK.md),
lines 107-125 and 167-181). Conversely, the 406-second and 380-second G=1
common-caller walls include compilation, callbacks, synchronization, and oracle
work and are explicitly not turn latency
([PARALLEL_V2_COMMON_CALLER.md](../../candidates/integrated-streaming-finalist/PARALLEL_V2_COMMON_CALLER.md),
lines 174-199).

## 3. Chronology and catalogue of work tried

### 3.1 Source audit and formulation screen

The work began by freezing the canonical runtime semantics and enumerating
algorithm families. The 29-row
[candidate ledger](../candidate-ledger.jsonl) records their funnel status. The
canonical audit is the unchanged, user-owned
[hsm-runtime-complexity-audit.md](../../../../docs/reference/hsm-runtime-complexity-audit.md),
SHA-256
`ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c`.

The source-level portfolio was handled as follows:

| Family | What was examined | Stop-boundary status |
| --- | --- | --- |
| WillFlame replacement | Procedural pruning, rewind, incremental identity and route state | Replacement `SCREENED OUT`: it does not preserve complete selected-action explanation correlations or prove exact invalidation. Stable-card bitsets, route cursors, and dirty-repair ledgers remained conceptual transfer patterns only. |
| A1 causal epochs / A1b two-pass Mistaken | Lower-triangular Source/Mistaken scheduling and a source-antitone two-stage specialization | Proof-reviewed under narrow current-writer premises. A1b logic was exercised through later historical factorization, but no general standalone incremental scheduler was built. |
| A2 observer belief | Persistent observer-keyed exact epistemic replay state | `CONCEPTUAL`; no algorithm or invalidation bound implemented. |
| A3 formula truth maintenance | Exact formula-labelled support/provenance | `CONCEPTUAL`; no bounded formula arena or runnable deletion engine. |
| A4 differential views | Differential maintenance of the synchronous nonmonotone operational query | `CONCEPTUAL`; no bounded arrangements or runnable engine. |
| A5 rule transducers | Stable canonical clue payloads and persistent convention routes | Narrow clue-root/source-prefix stability passed source review; broad resolved Play/Discard retention was refuted. No runnable transducer engine. |
| B1 counterexample CSP plus B1c quotient | Exact shared sat/bad-Follow/Violation queries after all-false Decision reduction | Quotient/projection proofs passed conditionally and informed dense prototypes. No complete standalone CSP engine. |
| B2 variable elimination | Exact factor elimination/tensor contraction | `CONCEPTUAL`; no induced-width bound or full prototype. C3 tensor contraction was merged into this family rather than double-counted. |
| B3 exact BDD/MDD | Persistent canonical exact relation | `CONCEPTUAL`; no safe arena bound or prototype. |
| B4 frontier subset DP | Exact residual-copy feasibility and supported-edge recovery | Runnable component; detailed below. |
| B5 capacitated flow | General physical matching/support fallback | `CONCEPTUAL`; no complete residual-support prototype. |
| B6 watched propagation | Sound pruning plus complete terminal search | `CONCEPTUAL`; no bounded complete engine. |
| C1 bit-model relation | Bit-sliced full correlated worlds | `CONCEPTUAL`; no small universe bound. |
| C2 symmetry quotient | Exact stable-card/copy orbit reduction | `CONCEPTUAL`; no bisimulation/canonicalizer prototype. |
| C4 dynamic transposition | Exact normalized-residual memoization | `CONCEPTUAL`; no bounded table implementation. |
| C5 cross-game queues | Static dirty queues and segmented scheduling | General proposal remained conceptual; later parallel prototypes implemented narrower fixed worklists, not the full persistent dirty-queue architecture. |
| C6 exact specialization/fallback | Precompiled exact fast paths with a universal exact fallback | `CONCEPTUAL`; no universal sub-second fallback was found. |
| C7 meet-in-the-middle | Exact separator join | `SCREENED OUT`: no complete small separator preserving all physical, Source, route, observer, and output correlations was found. |

These entries document what was considered; they are not pending tasks or
recommendations.

### 3.2 Runnable physical and query components

#### Frontier residual-copy subset DP

The [frontier prototype](../../candidates/frontier-subset-dp/README.md) implements
exact `O(I*3^W)` support recovery for the reviewed standard-copy seam. Width
four and eight scalar component maxima were about 0.224 ms and 24.782 ms.
Width-eight whole-batch maxima were 86.664 ms at batch 64, 362.329 ms at 512,
and 1.054347 seconds at 1,024. XLA temporary assignments were 6,754,384 bytes at
64 and 108,061,168 bytes at 1,024; the sweep process RSS was 608,256,000 bytes.
It remained a viable physical component, not a complete classifier, and its
source-shaped invalid-card seam required correction before review approval.
Raw SHA-256:
`abd32ed4f11f806aa2e8e1acbcb618d24b44d4fa29504cdf789017aab11b8671`.

#### Dense physical mask and rectangle normal form

The [dense mask prototype](../../candidates/dense-physical-mask/README.md)
enumerates the exact `25^4 = 390,625` four-card physical universe. Its base
constructor measured a 4.151 ms scalar maximum and 99.911 ms whole-batch
maximum at width 32. A naive 905-rectangle six-group loop reached
275.945/276.099 ms p99/max; the like-for-like grouped pair join reached
14.454/14.456 ms. These were component results only. Replay, complete
historical fixed point, Follow, retained state, general capacity validation,
and end-to-end integration were absent (README lines 37-44 and 90-128).

#### Sparse rectangle backend

The [sparse backend](../../candidates/sparse-rectangle-backend/README.md)
compared exact axis-bitset, grouped-pair, and tiled-stream rectangle evaluation.
For 72 roots, typical rank-42 axis max was 139.007 ms; balanced axis and pair
maxima were 794.426 and 448.413 ms. The tiled rank-42 paths reached 2.827093
seconds under `lax.map` and 1.278365 seconds under `vmap`. A naive full pair
envelope was 2.025 GB, the 72-root result itself 63,286,656 bytes, and the
benchmark process peak was 2,121,154,560 bytes. The retained conclusion was a
hybrid route, not one universal backend; the tiled route was screened out.

#### Historical five-family factorization

The [factorized historical prototype](../../candidates/historical-factorized/README.md)
implemented the reviewed Violation/Source/Mistaken reduction. Its pre-adapter
component measured scalar p99/max 146.920/147.015 ms and width-four whole-batch
p99/max 557.958/558.805 ms. The first adapter exposed a
1,714,647,216-byte temporary; an ordered rewrite later lowered a B51
compile-only diagnostic to 124,408,952 temporary bytes and a 1,406-byte output,
but that corrected retained integration did not receive a warmed runtime
measurement. It remained a conditional component, not current Follow or a
complete turn.

#### Historical derived-relation streaming

The [derived streaming prototype](../../candidates/historical-derived-streaming/README.md)
reduced history to three exact relations: focus, good, and Source. Across
B0/B3/B18/B51/B71, scalar p99/max were 10.306/10.431 ms. The heterogeneous
B0+B71 width-two `vmap` reached first/p99/max
860.060/892.996/893.909 ms—about 91 times the scalar B71 p50—despite only two
lanes. Retained derived rows were 10,547,712 bytes per lane, the Source carry
2,441,600 bytes, and width-two XLA temporary assignment 34,525,816 bytes. This
was the first direct evidence that naive scalar-to-`vmap` batching was the wrong
execution topology.

### 3.3 Chronology prototypes and decomposition

The original direct chronology candidate remained conceptual until its
differentials/timings were separated. The
[chronology decomposition](../../experiments/chronology-plan-decomposition/README.md)
showed at B51 that complete literal-plan construction was only
7.781/7.862 ms p50/max, while actor projections without the plan were
625.228/626.454 ms and their composition was 634.594/638.836 ms. The plan
output itself was 8,208,713 bytes. The best-supported inference is that late
direct chronology was dominated by repeated actor-frame solving, not plan
construction (lines 17-34). Raw SHA-256:
`c4f6c151ec6c360146e38d9ec189b5e8ef9f7a3f6df32cd0fe9cd9cd48e5f89c`.

The [retained chronology design](../../candidates/chronology-retained/README.md)
therefore cached exact observer-keyed literal projections. Its logical retained
state was 144,304 bytes/lane, versus an approximately 8.21 MB call-local plan.
It specified ordinary five-root work and a bounded 73-root repair rebuild, but
never produced a citable end-to-end retained latency result. Its accumulated
runner wait of 291.589 seconds was not candidate latency; authentication,
lifecycle, late/max-history differentials, optimized HLO, and physical peak
memory remained open. Status stayed `CONCEPTUAL / REVISE`.

### 3.4 Current classifier and context components

The standalone final streaming classifier implemented an exact 36-group
positive-minus-negative current fold. Its public producer/certificate surface
was screened out because caller-supplied fit, Source cut, and physical context
were not sufficient provenance. The fold algebra was retained only behind a
compiler-owned atomic selected-action seam. The source boundary is summarized
in the [candidate comparison](../design/candidate-comparison-matrix.md), lines
122-190 and 235-249.

The direct current ONTIC context then reconstructed all eight exact context
fields at the immediate compiler seam. Across B0/B3/B18/B51/B71 its first calls
were 5.853-6.174 ms, p99 4.193-4.272 ms, and largest max 4.279 ms. At B71 it
measured 4.194 ms versus 41.753 ms for the generic constructor. Its logical
payload was 49,108 bytes and XLA temporary assignment 8,205,744 bytes. It was a
viable component under trusted-writer/capacity premises, not a public API or a
complete selected turn.

### 3.5 Integrated dense and retained/factorized candidates

The incomplete `integrated-dense-engine` prototype combined the adaptive
physical frontend and dense classifier pieces. Its Turn-0 frame component
measured p99/max 0.708/0.712 ms, but the prototype did not implement the full
historical fixed point and selected hierarchy fold. It never became a complete
candidate.

A separate older complete dense selected path was negative end-to-end evidence:
B51 first/p99/max were 1.663188/1.739828/1.743004 seconds. A deliberately
inexact no-Mistaken path still maxed at 1.287531 seconds, and the chronology
stage alone maxed at 1.079252 seconds. XLA assigned 221,505,064 temporary bytes
to the complete path and 219,168,576 bytes to the final classifier. This result
motivated retained/direct chronology and source-exact current context; it was
screened out on latency. Raw SHA-256:
`87fc603d363baa791f2072f2fa0991b0f25761f25b2d100e4f8262117383c427`.

The later integrated retained/factorized scalar snapshot was the strongest
complete research call before the finalist. Three MCVP-off diagnostics recorded:

| Fixture | Initial first | All-turn p99 | All-turn max | Raw SHA-256 |
| --- | ---: | ---: | ---: | --- |
| seed 0 | 84.186 ms | 428.007 ms | 433.492 ms | `7ec1b828bacbaa883d6c2fb0cc0c937b2298cc8c615a64145723dc93a3fc64c0` |
| seed 2 | 87.171 ms | 429.027 ms | 432.577 ms | `9e052dc40e8a947b5c14ca65a65091e5ed68bf2169d34b05e360cfca23cd8e59` |
| seed 3 | 84.133 ms | 437.759 ms | 439.045 ms | `4b775da037465aed657b933b4ab2310cdc4081ee706f2b182f99766cf5ee58a5` |

The compiler assigned 91,614,856 temporary bytes and 21,412,320 generated-code
bytes; whole-process RSS was 2.353-2.664 GB. These complete-call diagnostics
omitted protected parity, MCVP-on, maximum-history coverage, repair, complete
transitive provenance, and all meaningful batch widths. They were therefore
`VIABLE / REVISE`, not evidence for every supported turn.

### 3.6 Integrated streaming finalist: scalar evidence

The finalist combined retained chronology, fresh accepted history, direct
current context, derived historical streaming, the private current fold, and
atomic state adoption. Its top-level status remains `DEBUGGING INTEGRATION
CANDIDATE; overall REVISE`
([README.md](../../candidates/integrated-streaming-finalist/README.md), lines
1-20).

The strongest accepted whole-call record is B0/off smoke `a2`:

| Coordinate | First postcompile | Warmed samples | Compile wall | XLA temporary | Timing-worker lifetime RSS |
| --- | ---: | --- | ---: | ---: | ---: |
| scalar B0 | 0.082939334 s | 0.077852292, 0.077262167 s | 16.195143416 s | 127,853,800 B | 3,077,029,888 B |
| serial homogeneous B0, width 1 | 0.088847542 s | 0.083139792, 0.083497625 s | 16.888114292 s | 129,312,808 B | 3,295,395,840 B |

All six observed calls had zero failures/deadline exceedances. The aggregate
child-process lifetime high-water RSS was 4,545,036,288 bytes, from the
protected batch worker. Neither RSS figure is an executable-only or
simultaneous host/device peak. Only two warmed samples were taken, so there is
no tail estimate. The coordinate was B0, MCVP off, scalar plus serial width one;
it says nothing about late turns or real parallel games. The raw artifact is
[finalist-smoke-off-protected-a2.json](../raw-results/finalist-smoke-off-protected-a2.json),
SHA-256
`44c39541d8d249be8ac1bc8fa48b1ed2a74918baa1f18cb80447208d6288c89b`;
the [independent review](integrated-streaming-finalist-benchmark-smoke-a2-independent-review.md)
is SHA-256
`3c327c3ad24bc6e97e6644f6a245bdfc92a589d708660034730a34f77cf4610b`.
Its review disposition is PASS only as nonqualifying B0/off smoke
([BENCHMARK.md](../../candidates/integrated-streaming-finalist/BENCHMARK.md),
lines 81-165).

Targeted correctness nodes subsequently covered B0 in both profiles, B1
positive history, B3 activation-normalized fit, B51 two-pass history, B71
preterminal maximum history, q0/qmid/B46 repair components, downstream-invalid
non-adoption, unpaired/rollback/reset protocol cases, and synthetic backend
rank/threshold edges. Their recorded walls range from seconds to several
minutes because they include fixture/oracle/compile/test work. They emitted no
raw timing artifacts and are not latency measurements
([finalist README](../../candidates/integrated-streaming-finalist/README.md),
lines 22-214).

Two untimed legal-action scanner records provide a narrow additional semantic
sample. At B0/seed 0, each MCVP profile inspected all 27 legal selected actions;
all 27 were valid, alternative retained states matched, and all used backend 0.
The artifacts explicitly say `NOT_LATENCY_OR_PROTECTED_PARITY`:

| Profile | Raw SHA-256 | Independent-review SHA-256 |
| --- | --- | --- |
| off | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` | `da31ddb478487df35fd2612ac02602ef4d46fee7893d5e2bf204dc878ac7e8df` |
| on | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` | `fc7f873f74e93294f699527af466a6d0714d134f32bcafffe158879c049abb6d` |

No later-boundary, repair, maximum-history, or protected-parity legal-action
scanner campaign was completed.

### 3.7 Serial batch reference and parallel batch v2

The first explicit batch topology remained a serial/memory reference and did
not demonstrate parallel games. Parallel batch v2 then replaced the rejected
outer scalar-`vmap` route with rolled C chunks, compact semantic groups,
chronology worklists, history axis/pair buckets, Source passes, and current
route buckets. Its frozen runtime hashes are:

| Module | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |

Isolated correctness nodes passed width-one B0 under both profiles; B1
protected parity; width-two B0 scalar and protected parity; N=4/N=8 B0; repair
route separation and q0/q25/q46 suffix counts; B51/B71 both profiles; two-lane
four-turn fixed-seed campaigns; current/history route edges; invalid
non-adoption; and N=16 outer-scan counts. Their aggregate walls ranged from
about 5.5 seconds to roughly 377 seconds, and are explicitly correctness/test
walls, not warmed latency. The complete status and individual records are in
[PARALLEL_BATCH_V2.md](../../candidates/integrated-streaming-finalist/PARALLEL_BATCH_V2.md),
lines 1-208 and 421-525.

The N=16/C=8/S=2 MCVP-off B0 compile-only capture is strong structural but zero-
execution evidence:

| Fact | Value |
| --- | ---: |
| Logical input | 6,380,896 B |
| XLA argument/output/temp/code | 6,380,896 / 6,382,668 / 164,737,376 / 19,407,584 B |
| Lower/compile walls | 9.927973 / 56.043220 s |
| Process-lifetime RSS | 4,416,471,040 B |
| Optimized HLO size | 697,409,662 UTF-8 B; 413,678 lines; 372,597 instructions |
| Optimized opcodes | 1,300 `while`; 21 `conditional`; 23,196 `select` |
| Candidate executions | 0 |

The optimized-HLO SHA-256 is
`76bc30d7248ce2e57f6eb1c229dc8831601df229137bae27f1ba1345df18a2d4`.
The compact raw artifact is
[parallel-v2-n16-c8-s2-b0-off-hlo-compact.json](../raw-results/parallel-v2-n16-c8-s2-b0-off-hlo-compact.json),
SHA-256
`8a6c7906368acb1f633a16e654e2fb4d13ce0c8df8b0ef1762a39be8cf3a282c`;
the [mechanical review](integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md)
is SHA-256
`b01fd4a95cb43c9ccde9ce7c85c05e8f1823ddd96fd430fba4e763811137b4d6`
(review lines 23-42, 82-110, and 199-238). It proves rolled structure at this
one compile coordinate, not runtime parallelism or latency.

### 3.8 Common-caller integration and negative workflow result

The common-caller prototype placed one v2 call per global Timed Turn inside the
genuine compiled rollout lifecycle. It passed its import-light source gate,
fake-v2 workflow mechanics, exact HSM-off G10 workflow, and complete G=1 scalar
Follow/Violation/retained-state parity over 53 turns under both profiles. The
G=1 aggregate walls were about 406 seconds off and 380 seconds on, but those
include compile, callbacks, synchronization, and oracle work and are not
latency samples.

The authentic heterogeneous G=10/N=16 MCVP-off node did not return a result:

- it was manually terminated after about 47.5 minutes, exit 143;
- there was no pytest verdict or raw result;
- the main thread was blocked in `BatchedBlockUntilReady`;
- a native sample found one XLA `WhileThunk` worker and the general pool idle;
- sampled footprint was about 2.9 GB and process peak about 6.5 GB;
- the candidate occurs before the HSM-off floor and 537-call scalar oracle, so
  those later stages did not cause the observed interval; and
- the test used a fake 13 ns callback clock, so it could not have produced real
  latency evidence even if it completed.

This is documented in
[PARALLEL_V2_COMMON_CALLER.md](../../candidates/integrated-streaming-finalist/PARALLEL_V2_COMMON_CALLER.md),
lines 223-268, SHA-256
`dd5924b705b3d1f339a3fd83f8ad7197045d16cff3c45d9b694bc376df06b868`,
and the
[performance diagnosis](../../candidates/integrated-streaming-finalist/PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md),
SHA-256
`e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`.

### 3.9 Tiny direct-turn triage: stopped after invalid G1 evidence

One fixed tiny-triage attempt was started to separate direct-turn execution
from the full common caller. Its immutable raw artifact is
[parallel-v2-tiny-triage-a1.json](../raw-results/parallel-v2-tiny-triage-a1.json),
66,363 bytes, SHA-256
`a36c60c585e920326aa3dddb95c48a33e62e5ae6ebc7859aa37efa3db8f85ddf`.

The G1 child exited zero and reported progress through `worker_complete`:

| Phase | Elapsed from worker start |
| --- | ---: |
| fixture ready | 4.575889959 s |
| lower complete | 14.624073209 s |
| compile complete | 143.554367542 s |
| first postcompile complete | 143.764584250 s |
| discarded warmup complete | 143.937309542 s |
| sample 0 complete | 144.097127334 s |
| sample 1 complete | 144.254689792 s |
| worker complete | 144.454245167 s |

The launcher rejected the completed worker record as `InvalidWorkerEvidence`
and, by contract, stopped before G10. The exact verifier defect was an impossible
B0 requirement that both `chronology_ready_lanes == G` and
`chronology_ordinary_lanes == G`, even though producer masks are disjoint and
clean B0 is ordinary (`ready=0`, `ordinary=G`). The worker's result payload was
discarded, so the phase gaps above must not be relabelled as accepted first,
warmup, or sample durations.

A contract fix was authored, but work was interrupted before its current hashes
received a new import-light run and independent review. Current partial hashes
are:

| File | SHA-256 | Stop status |
| --- | --- | --- |
| `parallel_v2_tiny_triage_contract.py` | `d08e00ebf46c109ad8230ca6d697f7b22dc8fd4659a10b746725f40ef2d4191f` | authored, unvalidated |
| `parallel_v2_tiny_triage_worker.py` | `846cca1cf475771d433d6d6e2a81fce0e001559a8fe211e1a3f214bd842a4bc6` | unchanged |
| `parallel_v2_tiny_triage.py` | `b31aa489d781f740e5250b4acdbfcf4a11fb09144b05208adbb66349eeff4a76` | authored, unvalidated |
| `parallel_v2_tiny_triage_fakes.py` | `499786e3a40de23fc7ee744392bc34c9f1f845ae2a60b13c6cf2657defad442c` | authored, unvalidated |
| `test_parallel_v2_tiny_triage_contract_static.py` | `cbec875f1f70225bb4146d5c628e3652f737e91cb2e1c9f46a16fbdec427fd5f` | authored, unrun at this hash |
| `PARALLEL_V2_TINY_TRIAGE.md` | `903572d695b4eafcbd67ce981d06d555cb71574b2544a947a658d9bcd8f8a9e8` | diagnosis ledger |

There was no fixed retry and no G10/N16 direct-turn observation.

### 3.10 Parallel-v3 schedule: design only

The final
[parallel-v3 schedule](../../candidates/integrated-streaming-finalist/PARALLEL_V3_SCHEDULE_DESIGN.md)
specifies mixed-radix `8/4/2/1` route consumption, exact arbitrary-count
identities, separate semantic arenas, one-time plan/atomic/current-program
materialization, bounded history/current route caps, root-major maps, explicit
ready-lane semantics, both-profile G10 compile gates, and a 20-program lifecycle.
Its SHA-256 is
`6087c44b27b68d4011ce8eb45946555a5aa69c911d0aeffb57078f6c250981ba`.

The final appended
[static review](../../candidates/integrated-streaming-finalist/PARALLEL_V3_SCHEDULE_DESIGN_REVIEW.md)
superseded earlier `REVISE` findings and marked that exact design **READY TO
IMPLEMENT AS AN ISOLATED PROTOTYPE** (review lines 565-618), SHA-256
`cb3e67543aeeb22603bfe1a0c739ef12c13cd4ea0de75f7932d3628091942ecf`.
The same verdict explicitly says it is unimplemented and unmeasured and makes
no claim about compilation, memory/RSS, one-core execution, latency, or
protected equivalence. At user direction, the implementation agent was
interrupted before creating any v3 source file.

## 4. Best-guess explanation for the slow results

This section distinguishes evidence from inference. It does not claim that one
cause explains every prototype.

### 4.1 Older scalar complete path: repeated exact physical solving

**Measured evidence:** at B51, literal-plan construction was only about 7.9 ms,
while actor projections were about 626 ms; the older complete dense path then
reached 1.743 seconds. Removing Mistaken still left 1.288 seconds, and chronology
alone reached 1.079 seconds.

**Best inference:** the main late-turn cost was repeated actor-frame physical
solving and broad chronology scans, including work over irrelevant/static
Cardinality structure, rather than literal plan emission or Source pass one.
The direct-current and retained/factorized prototypes improved precisely those
seams and were correspondingly faster on their narrow diagnostics.

### 4.2 Rectangle and pair kernels: exact correlation has a large finite tensor

**Measured evidence:** the exact four-card world has 390,625 assignments;
per-root outputs are 878,976 bytes; balanced 72-root axis/pair calls reached
794/448 ms; tiled versions exceeded one second; naive pair materialization has
a 2.025 GB logical envelope.

**Best inference:** exact correlation is not expensive because the problem is
unbounded—it is expensive because the fixed bound is still large, and naive
root-by-root or lane-by-lane materialization repeatedly touches it. Pair routes
can dominate later turns even when scalar/no-positive cases are fast.

### 4.3 Naive batching: `vmap` widens work, not CPU concurrency

**Measured evidence:** derived history rose from about 10 ms scalar to 894 ms
at width two. The common caller used approximately one core. JAX/XLA retained
many selects and nested loops in a 697 MB optimized module.

**Best inference:** batched `lax.cond` predicates often become selection under
`vmap`, so both heavy branches or large lane-shaped intermediates can be
materialized. On one CPU device, vectorization does not imply replica execution
across cores. Large fixed arrays and branch predication can therefore make two
lanes far slower than one without providing parallel throughput.

### 4.4 Parallel v2/common caller: nested serial scheduling

**Source fact:** G=10 maps to N=16. Each global turn scans two C=8 chunks. Ten
live games then occupy four S=2 groups in the first chunk and one in the second.
Within each group, plan/atomic materialization, current preparation, the common
scalar current route, and compact pair chunks are also serial. The workflow can
run 56 global turns and repeatedly certifies retained state and rebuilds
call-local plans.

**Best inference:** whole-rollout time is close to accumulated lane work plus
large-carry/callback overhead rather than the maximum of concurrently executed
games. Six N-G donor pads and later completed-lane donors repeat upstream work.
The one-core `WhileThunk` sample is exactly what this topology predicts.

### 4.5 Compilation/tool walls versus warmed calls

The v2 compile-only coordinate needed about 66 seconds for lower plus compile
and produced a 697 MB HLO string, but it executed zero candidate calls. The tiny
G1 attempt reached compile completion at 143.554 seconds, then finished all call
phases within the next second, but its payload was rejected. Correctness nodes
often took 90-377 seconds because they combined imports, compile, fixtures,
candidate and oracle calls.

**Best inference:** some alarming walls are primarily graph construction,
compilation, protected-oracle, and harness cost rather than warmed candidate
latency. They still matter operationally, but they cannot be used to claim that
a turn itself took that long. The 47.5-minute G10 workflow is different: a
native sample proved compiled execution was still active, so compilation alone
cannot explain it.

## 5. Work stopped or partial at the user boundary

The following items were in progress or prepared when the stop instruction
arrived. They remain partial; none is being continued by this report.

1. **Tiny triage:** G1 `a1` finished in the child but failed evidence
   validation; G10 never started. A verifier fix exists at new hashes but is
   untested/unreviewed at those hashes. There is no `a2`.
2. **Parallel-v3:** the static design/review cycle finished with implementation
   readiness, but no source implementation, test, JAX import, lower, compile,
   HLO, memory, or timing work began.
3. **Broad parallel-v2 evidence harness:** its corrected import-light
   fake/mutation suite passed (13/13 contract and 14/14 supervision at the
   recorded corrected freeze), but `run`, screen, qualification, and every JAX
   campaign remained `NO-GO`. The screen would ask a G10 worker for 64 direct
   calls plus audit/memory work under a 3,600-second timeout despite the negative
   common-caller signal
   ([PARALLEL_V2_EVIDENCE.md](../../candidates/integrated-streaming-finalist/PARALLEL_V2_EVIDENCE.md),
   lines 1-8 and 318-362).
4. **Common-caller:** all broader real-v2 nodes were paused after the G10 abort;
   no MCVP-on G10, B71 peer stress, common-caller HLO topology, or real-clock
   per-turn ledger was run.
5. **Canonical finalist campaign:** only the B0/off two-sample smoke completed.
   The selected/canonical both-profile, late/repair/backend campaigns were not
   run through the durable benchmark harness.
6. **Changed-size closure:** JSONL classification was fixed and verified, but
   one protected documentation blocker remains, as detailed below.

## 6. Exact inventory of work not tried or not completed

**This is a historical gap list only. It is not a recommendation, roadmap,
queue, or authorization to resume work.**

### 6.1 Direct performance evidence not collected

- No accepted tiny-triage G1 sample after the verifier correction.
- No direct authentic G10/N16 real-clock selected-action sample.
- No warmed B1/B3/B18/B51/B71/repair finalist distribution from the durable
  harness under both MCVP profiles.
- No synchronized runtime peak covering host, allocator, and device together.
- No accepted process/device peak for parallel v2 execution; compiler buffer
  assignments and lifetime RSS are not that measurement.
- No useful simultaneous-game speedup result at G/N 2, 4, 8, or 10/16.
- No production Selected Rollout Timing result with a real clock.
- No tail guarantee or confidence-bound methodology; the accepted B0 record has
  only two warmed samples.
- No other-profile or later-turn v2 optimized-HLO/compiler-memory capture.
- No run of the large `parallel_v2_evidence` screen or qualification campaigns.

### 6.2 Semantic and lifecycle coverage not completed

- No all-supported-turn protected parity campaign on one frozen integrated
  candidate.
- No all-legal-action scanner beyond B0/seed 0; no later, B71, repair, or
  backend-diverse legal envelope.
- No complete protected selected repair differential: the protected evaluator
  previously timed out at B12 under a 600-second supervisor.
- No same-generation fork and restore-mismatch lifecycle coverage on the final
  candidate.
- No workflow-owned terminal/archive/reset integration proof.
- No production two-player/five-card compatibility; the candidate specialization
  is five-player/four-card while the checked-in production topology remains
  two-player/five-card.
- No independent production oracle for the candidate-only retained-state owner;
  common-caller parity therefore used layered scalar/candidate evidence.
- No broad randomized campaign distribution beyond fixed finite seeds/turns.
- No full convention/priority/capacity-malformation campaign composed with the
  final integrated executable.

### 6.3 Implementations not built

- The reviewed parallel-v3 mixed-radix/arena schedule was not implemented.
- General A2 observer-state, A3 formula-TMS, A4 differential-view, A5
  transducer, B2 elimination, B3 decision-diagram, B5 flow, B6 watched-search,
  C1 bit-model, C2 symmetry, C4 transposition, C5 general dirty-queue, and C6
  universal-fallback engines were never built.
- The narrow stable clue IR plus dynamic Play/Discard writer/relinker was not
  built.
- A complete bounded accepted-history retained writer log was not built; the
  earlier broad accepted-history persistence proposal was screened out.
- A production integration into the one canonical ADR-0024 HSM engine was not
  attempted.

### 6.4 Approaches deliberately screened out rather than tried further

- WillFlame as a complete HSM replacement.
- Tensor contraction as a distinct family from variable elimination.
- Meet-in-the-middle as a complete exact architecture without a separator
  theorem.
- Public caller-certified final-streaming classifier inputs.
- Naive scalar-wrapper `vmap` for heavy selected-action batching.
- Tiled rank-42 72-root rectangle streaming as a universal path.
- Broad accepted-history persistence without a capacity-independent writer log.
- The current common-caller v2 schedule as evidence for useful parallel
  execution.

## 7. Semantic, provenance, and coverage limits

### 7.1 Semantic limits

The strongest source reviews establish exactness only under named premises:
five players, four-card hands, static H=72/C=50/I=25 capacities, authority-legal
selected actions, canonical writers, capacity-fit accepted packages, standard
copy rows, reviewed all-false Decision/positive Source fragments, and separate
static MCVP profiles. Unsupported Decision/Guard/Formula writers, generalized
Cardinality, fifth ambiguous ONTIC card, malformed capacity/orphan references,
or noncanonical caller provenance require fail-closed behavior or another exact
route. Component proof composition is not itself a complete integrated parity
result.

The legal scanner proves candidate self-consistency and alternative-action state
equality at one B0 fixture; its status explicitly excludes protected parity and
latency. The B0 `a2` protected workers compare public Follow/Violation, while
retained-state evidence comes from candidate timing/parity roles. The G=1
common-caller tests add 53-turn scalar parity under both profiles but no raw
latency record or independent retained-state production oracle.

### 7.2 Provenance limits

The frozen Git coordinate is branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The prototype tree and canonical
audit are untracked relative to that commit, so the commit is not a sufficient
evidence identity. Important raw artifacts bind their own source manifests and
hashes. The candidate comparison matrix froze the earlier component evidence;
later records have the hashes listed in this report.

The frozen scalar/finalist sources at the parallel-v2 boundary include
`integrated.py` SHA-256
`4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088`
and `batch.py` SHA-256
`5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b`.
The tiny-triage current fix intentionally differs from its prior static-review
hashes and is therefore recorded as unvalidated.

No protected H-Group source or test was modified during this research wave.
The experiments are isolated research code and cannot coexist as a second
production HSM engine under ADR 0024 without being absorbed into the canonical
engine and revalidated through its existing operation.

### 7.3 Memory limits

Logical tensor sizes, XLA `memory_analysis()`, process-lifetime `ru_maxrss`, and
native sampled footprint answer different questions. None is a synchronized
combined host/device execution peak. The largest later facts are a roughly
6.5 GB common-caller process peak during the aborted workflow, a 4.545 GB
aggregate child high-water in the B0 smoke's protected worker, and a 4.416 GB
compile/HLO-inspection high-water. These do not establish a safe universal
16-GB execution envelope, especially for late pair routes or simultaneous
games.

## 8. Changed-size gate

The JSONL policy gap was closed by adding `.jsonl` to both nominal and
structured-data suffix sets. The focused valid/malicious JSONL node passed and
the complete checker test file passed 7/7. The final complete-tree command then
exited 1 with exactly one diagnostic:

```text
docs/reference/hsm-runtime-complexity-audit.md: file has 4595 lines (limit 1000)
```

The document is unchanged, protected, user-owned, and already present at the
initial snapshot; its SHA remains
`ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c`.
The gate therefore remains failed until the repository owner supplies a genuine
baseline containing it or explicitly authorizes a content-preserving split.
There are no other over-limit final-tree files and no changed Python callable
above 100 lines. See
[final-changed-size-blocker-audit.md](final-changed-size-blocker-audit.md),
lines 209-241, SHA-256
`920763410984f6fb5a2c059e97c5f0c6b5b075dc9c1119daee02415152b2bedf`.

## 9. Artifact index

| Role | Artifact | SHA-256 |
| --- | --- | --- |
| Broad earlier synthesis | [candidate-comparison-matrix.md](../design/candidate-comparison-matrix.md) | `f49a464b27f2431079b9ec33327b5cbc8baf8aa1cab3111c0448720d8d87bddd` |
| Candidate ledger | [candidate-ledger.jsonl](../candidate-ledger.jsonl) | `1a961e6705d2b36bc52edf61a95fee75b3eca9523ad3043638afc057fad83e78` (29 rows) |
| Canonical runtime audit | [hsm-runtime-complexity-audit.md](../../../../docs/reference/hsm-runtime-complexity-audit.md) | `ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c` |
| Frontier raw | [raw-results.json](../../candidates/frontier-subset-dp/raw-results.json) | `abd32ed4f11f806aa2e8e1acbcb618d24b44d4fa29504cdf789017aab11b8671` |
| Chronology decomposition raw | [raw-results.json](../../experiments/chronology-plan-decomposition/raw-results.json) | `c4f6c151ec6c360146e38d9ec189b5e8ef9f7a3f6df32cd0fe9cd9cd48e5f89c` |
| Older complete-path decomposition | [raw-results.json](../../experiments/perf-decomposition/raw-results.json) | `87fc603d363baa791f2072f2fa0991b0f25761f25b2d100e4f8262117383c427` |
| Retained scalar seed 0 | [raw-diagnostic-seed0-streaming-final.json](../../candidates/integrated-retained-factorized/raw-diagnostic-seed0-streaming-final.json) | `7ec1b828bacbaa883d6c2fb0cc0c937b2298cc8c615a64145723dc93a3fc64c0` |
| Retained scalar seed 2 | [raw-diagnostic-seed2-streaming-final.json](../../candidates/integrated-retained-factorized/raw-diagnostic-seed2-streaming-final.json) | `9e052dc40e8a947b5c14ca65a65091e5ed68bf2169d34b05e360cfca23cd8e59` |
| Retained scalar seed 3 | [raw-diagnostic-seed3-streaming-final.json](../../candidates/integrated-retained-factorized/raw-diagnostic-seed3-streaming-final.json) | `4b775da037465aed657b933b4ab2310cdc4081ee706f2b182f99766cf5ee58a5` |
| Finalist B0 smoke raw | [finalist-smoke-off-protected-a2.json](../raw-results/finalist-smoke-off-protected-a2.json) | `44c39541d8d249be8ac1bc8fa48b1ed2a74918baa1f18cb80447208d6288c89b` |
| Finalist B0 smoke review | [integrated-streaming-finalist-benchmark-smoke-a2-independent-review.md](integrated-streaming-finalist-benchmark-smoke-a2-independent-review.md) | `3c327c3ad24bc6e97e6644f6a245bdfc92a589d708660034730a34f77cf4610b` |
| B0/off legal scan | [finalist-scanner-b0-off-a3.json](../raw-results/finalist-scanner-b0-off-a3.json) | `e14d2f491046f3e2b322ae68804846de487475926fad61e8b39b15bf9308291e` |
| B0/on legal scan | [finalist-scanner-b0-on-a4.json](../raw-results/finalist-scanner-b0-on-a4.json) | `170468ffed32600202e1d897ebf6c1be1457e688fa91d7558a327d97dd0c7242` |
| Parallel-v2 ledger | [PARALLEL_BATCH_V2.md](../../candidates/integrated-streaming-finalist/PARALLEL_BATCH_V2.md) | `f10a69e23fb0ba3c83125e4bb94315c28babd4a29e760a493b91e261fa3f761c` |
| Parallel-v2 compact HLO raw | [parallel-v2-n16-c8-s2-b0-off-hlo-compact.json](../raw-results/parallel-v2-n16-c8-s2-b0-off-hlo-compact.json) | `8a6c7906368acb1f633a16e654e2fb4d13ce0c8df8b0ef1762a39be8cf3a282c` |
| Parallel-v2 compact HLO review | [integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md](integrated-streaming-finalist-parallel-batch-v2-hlo-compact-review.md) | `b01fd4a95cb43c9ccde9ce7c85c05e8f1823ddd96fd430fba4e763811137b4d6` |
| Common-caller ledger | [PARALLEL_V2_COMMON_CALLER.md](../../candidates/integrated-streaming-finalist/PARALLEL_V2_COMMON_CALLER.md) | `dd5924b705b3d1f339a3fd83f8ad7197045d16cff3c45d9b694bc376df06b868` |
| Common-caller diagnosis | [PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md](../../candidates/integrated-streaming-finalist/PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md) | `e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252` |
| Tiny-triage invalid raw | [parallel-v2-tiny-triage-a1.json](../raw-results/parallel-v2-tiny-triage-a1.json) | `a36c60c585e920326aa3dddb95c48a33e62e5ae6ebc7859aa37efa3db8f85ddf` |
| Final v3 design | [PARALLEL_V3_SCHEDULE_DESIGN.md](../../candidates/integrated-streaming-finalist/PARALLEL_V3_SCHEDULE_DESIGN.md) | `6087c44b27b68d4011ce8eb45946555a5aa69c911d0aeffb57078f6c250981ba` |
| Final v3 design review | [PARALLEL_V3_SCHEDULE_DESIGN_REVIEW.md](../../candidates/integrated-streaming-finalist/PARALLEL_V3_SCHEDULE_DESIGN_REVIEW.md) | `cb3e67543aeeb22603bfe1a0c739ef12c13cd4ea0de75f7932d3628091942ecf` |
| Changed-size audit | [final-changed-size-blocker-audit.md](final-changed-size-blocker-audit.md) | `920763410984f6fb5a2c059e97c5f0c6b5b075dc9c1119daee02415152b2bedf` |

## 10. Closure statement

The former goal—find and validate an exact five-player selected-action HSM that
keeps every supported turn below one second, preferably below 0.5 seconds while
executing games in parallel—was **not achieved and is no longer being pursued**.
The work produced exact component proofs, multiple runnable components, a fast
but narrow B0 finalist smoke, broad targeted correctness evidence, a source-
credible parallel-v2 implementation, a large compile-only HLO census, and a
clear negative common-caller performance result. It also preserved a detailed
inventory of untried work.

No new approach follows from this report. The repository is left at the exact
partial states recorded above.
