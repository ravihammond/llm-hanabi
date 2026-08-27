# Preliminary HSM real-time candidate comparison matrix

Status: evidence-grounded preliminary synthesis. This document does not promote
any candidate, approve integration, or establish the hard selected-action gate.

## 1. Result first

No reviewed candidate is `QUALIFYING`, and no reviewed candidate has earned
`FINALIST` status.

The strongest reviewed complete-path evidence is the frozen scalar
`integrated-retained-factorized` snapshot. Its three nonqualifying CPU game
diagnostics have maxima from `0.432577` to `0.439045` seconds, but they omit a
protected oracle, maximum-history coverage, MCVP-on execution, repair coverage,
transitive provenance, and every batch width. They therefore remain
`VIABLE / REVISE`, not evidence that every supported turn is below one second.

The strongest reusable component results are:

- exact frontier residual-copy subset DP;
- an axis/pair hybrid rectangle compiler;
- exact retained literal chronology;
- historical five-family factorization and its three-relation streaming
  reduction;
- a source-exact direct current ONTIC context; and
- the private current streaming fold, but only inside a compiler-owned atomic
  selected-action seam.

The decisive systems finding is that exact scalar control does not survive a
naive outer `vmap`. The historical derived-streaming component rises from about
`0.010` seconds scalar to a `0.893909`-second width-two maximum. A qualifying
design therefore needs device-compacted homogeneous worklists, bounded pair
chunks, and short-lived lane-local plans rather than a `vmap` of the scalar
selected wrapper.

## 2. Evidence boundary and terminology

Evidence was read at `2026-08-27T00:55:54+01:00` on branch `hgroup-ravi`, Git
commit `b8cc6b2d1081167dc1232bfc49f4b9442cd52981`. The research tree and canonical
runtime audit are untracked, so the commit is not a sufficient evidence key.
The worktree already contained untracked `docs/reference/hsm-runtime-complexity-audit.md`
and `prototypes/`; this synthesis adds only this file.

The canonical [runtime audit](../../../../docs/reference/hsm-runtime-complexity-audit.md)
hash was
`ac5436ebeb212e9ef5079a9532783a92c4d876a66a6769d4b400744e4681950c`.
No Python, JAX, pytest, lowering, compilation, or benchmark command was run for
this synthesis. Existing JSON was inspected with read-only shell tools. Unless
stated otherwise, timings below are synchronized CPU results on the Apple M3
`Mac15,3`, 16 GiB host with Python 3.11.15 and JAX/jaxlib 0.4.33.

Evidence labels:

- `SOURCE FACT`: directly established by the linked source/review.
- `MEASURED COMPONENT`: a synchronized isolated component, not a selected turn.
- `MEASURED COMPLETE DIAGNOSTIC`: the complete research selected-action call,
  but without all qualification evidence.
- `PROVED BOUND`: a source-derived bound under stated premises.
- `RETAIN`: keep the exact idea or kernel even when the surrounding candidate
  is rejected.

Funnel vocabulary follows the research contract:

- `SCREENED OUT`: a source counterexample or hard mismatch prevents this
  candidate from replacing its claimed seam.
- `CONCEPTUAL`: source-plausible but not yet a reviewed runnable candidate.
- `VIABLE`: a runnable exact component or integrated prototype survives its
  declared semantic and complexity screen.
- `FINALIST`: a complete selected-action candidate has passed end-to-end
  adversarial benchmarking. None has.
- `QUALIFYING`: every hard gate has passed. None has.
- `PENDING`: the source is actively changing or has no frozen independent
  review; no evidence conclusion is drawn.

`PASS`, `REVISE`, and `REJECT` are independent-review dispositions on one axis,
not funnel promotions. A component can be `VIABLE` while its batch route is
`REJECT`.

### Frozen evidence coordinates

| Evidence artifact | SHA-256 at synthesis boundary |
| --- | --- |
| [Frontier subset-DP README](../../candidates/frontier-subset-dp/README.md) | `b8ad448b7c5cd7be13e17034553e1b8c3d8fea398073c8571ace145d4b53b00d` |
| [Frontier subset-DP review](../reviews/frontier-subset-dp-prototype-review.md) | `5d3f6604cf4a7453f52e4d303a2c1a65e4719dfd68af55751ffff58af53b757a` |
| [Frontier raw results](../../candidates/frontier-subset-dp/raw-results.json) | `abd32ed4f11f806aa2e8e1acbcb618d24b44d4fa29504cdf789017aab11b8671` |
| [Sparse-backend README](../../candidates/sparse-rectangle-backend/README.md) | `83e123a507ecbaada4b1163fdbcdd65314590daa5fa2495cae9915e32d04337b` |
| [Rectangle-rank source audit](../reviews/rectangle-rank-source-audit.md) | `ebd0ed58812259b7a441ca136e15c0dfde27c3d090412fb9e2e860328591b8c9` |
| [Sparse-backend raw results](../../candidates/sparse-rectangle-backend/results/benchmark.json) | `7f945c001cfdbec205506d8fd34dab11bcbfdf0e739b16a020caa18ee3981e86` |
| [Historical-factorized README](../../candidates/historical-factorized/README.md) | `eeea1347f921b45761734f92deb4b75943eeadfa02b10db70d29f76ac7f23602` |
| [Historical-factorized final rereview](../reviews/historical-factorized-final-rereview.md) | `468f28fa37f70b3617e5188038d632448c96aa61d87b7fcc024f1dca8d9946d4` |
| [Historical-factorized raw results](../../candidates/historical-factorized/results/benchmark-cpu-2026-08-26.json) | `b1d41f633e8032ab71c60fb04ef1ff1191366d34ffe2ef8b3e54d2f7be75f789` |
| [Retained-chronology README](../../candidates/chronology-retained/README.md) | `e0262056ba53b1bfde7b66e69cb8619dc4b5e6c8eab4890a92fb60c0bec1ae6b` |
| [Retained-chronology rereview](../reviews/chronology-retained-rereview.md) | `4c500dee61b5184730f1746486e644b42668253bc7f0c9a6dfa58cb90f655148` |
| [Final-streaming README](../../candidates/final-streaming-classifier/README.md) | `5c17802cebb0dfa6e5f91a1b692da8e42457d00f655462043f74d829de4db999` |
| [Final-streaming rereview](../reviews/final-streaming-classifier-rereview.md) | `cf99f6d97dba955d9a83e0fcd7f9c6c0cc5ebfca89bfb739f4bdedc5ddd18435` |
| [Direct-current README](../../candidates/integrated-retained-factorized/direct-current-context-README.md) | `c4631185c9575ae91d81ce433ae448b4a06ac0a56f81f6f0aa825a2b511ec94e` |
| [Direct-current prototype review](../reviews/direct-current-context-prototype-review.md) | `3537315e90039606639d9aa3424bff06bcd6b0e896f657b264113471ef911006` |
| [Historical-derived-streaming README](../../candidates/historical-derived-streaming/README.md) | `514f7c3aeef82ebd0373571c352ba4c97dcb9bef3df472a7f0b71c80e5e59967` |
| [Historical-derived-streaming review](../reviews/historical-derived-streaming-review.md) | `4574fca0f9915f4106db65eafd870c017e91d179f4e956937d862f836574590e` |
| [Integrated scalar semantic review](../reviews/integrated-retained-factorized-semantic-review.md) | `be1fad97d5d11f64aacb9a99a01486ea9cb3376584878190028ff096895cd556` |
| [Integrated batch architecture](integrated-batch-architecture.md) | `d8bf2cf0751b3cba0597324d45c1c84c858f1fc137d14d426a12932bc73c847a` |
| [Integrated batch contract review](../reviews/integrated-batch-benchmark-contract-review.md) | `568bf981e37ce8b6fb0871d884d04f9d18de769546d86dba420c986b2ddedaf7` |
| [Accepted-incremental rejection](../current/accepted-incremental-state-review.md) | `d3f6f7c638728446eef4a4e7b75382c7e460ee1c2d5850f7a3afa0274db0af99` |
| [Performance-decomposition README](../../experiments/perf-decomposition/README.md) | `7c095efa8df764c7fd8c2e9bf2e86ea29b606127b6626dcc1ffb1d56dfeb7757` |
| [Performance-decomposition review](../../experiments/perf-decomposition/review.md) | `557196b1971a25f8c0d0e179bd060fb8f738ccb2a475488a23798f6a63eb238f` |
| [Performance-decomposition raw results](../../experiments/perf-decomposition/raw-results.json) | `87fc603d363baa791f2072f2fa0991b0f25761f25b2d100e4f8262117383c427` |

Later or independently unreviewed files do not silently extend this boundary.
In particular, `integrated-streaming-finalist` is volatile and is classified
`PENDING` below.

## 3. Semantic and funnel matrix

| Candidate/family | Exact semantic scope and premises | Preliminary status | Key falsifier or rejection evidence | Retained pattern and integration dependency |
| --- | --- | --- | --- | --- |
| Frontier residual-copy subset DP | Returns exact satisfiability and every supported card/identity edge for source-shaped 50-card frames with frontier `<=4` or `<=8`, low-25-bit valid rows, singleton copy subtraction, and only standard-deck upper-copy Cardinalities. Overflow/general Cardinalities require another exact route. | `VIABLE COMPONENT`; review PASS after correction. | The first implementation treated protected invalid full-mask padding as malformed. That was corrected. Width-eight batch 1,024 later produced committed max `1.054347 s` and fresh-review max `1.155739 s`, disproving a universal large-batch sub-second claim. | `RETAIN` forward/reverse `3^W` support DP for direct current context and retained chronology. Integration must carry the frontier theorem and fail-closed/fallback boundary. |
| Sparse rectangle backend | Converts up to 42 exact four-axis boxes per root into packed grouped masks. Axis equality rows and pair joins are extensionally exact; family/root identity must remain separate. | Axis kernel `VIABLE/RETAIN`; hybrid `CONCEPTUAL`; tiled stream `SCREENED OUT`. | Axis is slower than pair on balanced rank-42 masks (`794.426 ms` versus `448.413 ms` max for 72 roots). Tiled rank-42 paths exceed one second. Naive pair `vmap` has a `2.025 GB` logical join envelope. | `RETAIN` scan-cost routing: compact roots, use axis for sparse masks and fixed-rank pair fallback for dense masks. Batch integration requires homogeneous device buckets, not a vmapped conditional. |
| Historical five-family factorization | Exact historical Violation, Source chronology, at-most-two-cut Mistaken reduction for the reviewed current writer fragment. Requires same-call `A_safe`, activation-normalized `A_complete`, shared exact all-false ONTIC base, guarded-set ownership, ordered Source-response equality, rank `<=42`, and private retained chronology provenance. It does not implement current Follow. | `VIABLE COMPONENT`; semantic correction set PASS; promotion and batch `REVISE`. | The first adapter created a measured `1,714,647,216 B` temporary. The linear rewrite removed that product, but the corrected retained chunk is unbenchmarked, and the then-complete scalar wrapper bypassed its batch scheduler. | `RETAIN` compile-once five-family masks, chronological Source query-before-add, two-cut reuse, and prejoin no-positive guard. Integrate through the private compiler-owned seam and return atomic state. |
| Retained direct chronology | Caches only observer-keyed literal `CURRENT_ACTOR` supported domains. Ordinary paired calls solve at most five new width-eight roots; repair/backlog uses a bounded 73-root rebuild. Accepted licenses, Sources, Decisions, Guards, Formulas, Mistaken state, and final classifier remain fresh. Requires trusted archive/state pairing and the frozen literal-writer/frontier theorem. | `CONCEPTUAL`; core source theorem conditional PASS, overall `REVISE`. | The original adaptive path could label malformed hand geometry exact; that was fixed. Remaining blockers are unauthenticated public state, incomplete workflow lifecycle, a lossy live-oracle benchmark design, and no retained performance result. | `RETAIN` per-observer literal carry, exact invalidation, five-root ordinary schedule, 73-root repair cap. Integrate only behind workflow-owned archive/state carry and a supervised candidate-only benchmark. |
| Standalone final streaming classifier | Exact 36-group positive-minus-negative current fold for all nine classifiers, signed DNF predicates, scalar/axis/pair paths, and fail-closed Decision/Guard/Formula exclusion—conditional on an authentic same-request compact plan, Source cut, physical context, and activation-normalized capacity evidence. | Public/integration candidate `SCREENED OUT`; fold algebra `RETAIN`. | Caller-populated fit booleans are not provenance; missing clue Sources, forged disabled cuts, and arbitrary strict physical subdomains can pass self-consistency checks. The bundled producer also used the false-on-ordinary-Play/Discard raw fit bit. | Keep only private fold kernels inside an atomic selected wrapper that owns accepted/current compilation, Sources, context, and fit. Batch axis/pair work must be genuinely compacted. |
| Direct current ONTIC context | Produces all eight `DensePhysicalContext` fields exactly for current five-player `(B,current_actor,ONTIC)` from birth-masked evidence, standard copies, exact frontier-4 residual support, and the identical dense packer. Requires same-call boundary/request/chronology/accepted-plan provenance and authenticated literal/Cardinality/all-false writer packages. | `VIABLE COMPONENT`; conditional semantic PASS; integration `REVISE`. | It is not wired into the reviewed integration. Its local `NamedTuple` is not the owner's pytree type. A malformed appended non-`BRANCH` Decision can pass the local certificate, so canonical metadata remains a trusted immediate-writer premise unless hardened. | `RETAIN` source-exact direct context to remove history-sized generic context scans. Integrate immediately after accepted compilation, using the owner type and preserving every upstream validity bit. |
| Historical derived-relation streaming | From trusted `FactorizedHistory`, retains only `focus = F0 & ~(F1|F2)`, `good = F3`, and `source = F2|F4`, plus scalar channels. Preserves pointwise union before universality, query-before-add, disabled cuts, no-positive zero pass, optional second pass, stability, and protected Mistaken transfer. | Scalar `VIABLE COMPONENT`; naive batch route `REJECT`; scheduling `REVISE`. | A correct B0+B71 width-two `vmap` has max `0.893909 s`, about 91 times scalar B71 p50. The all-root rank-42 fallback has a `5.90625 billion`-cell envelope and is unmeasured adversarially. | `RETAIN` the three-relation sufficient statistic and scalar hybrid. Integrate via branch-free axis and pair/rank root buckets, then run cheap per-lane chronological scans. |
| Integrated retained/factorized scalar snapshot | Complete research selected-action call: request, retained chronology, accepted history, Mistaken, final Source view, current compile/compaction, exact physical context, private current fold, and validity-gated retained-state adoption. Conditional on every reviewed five-player capacity/writer premise. | Preliminary `VIABLE / REVISE`; not `FINALIST`. | Three diagnostics omit protected parity, MCVP-on, B71/max history, repair, batch, and complete transitive hashes. Their local two-file manifests cannot distinguish dependency changes that already changed outputs. | `RETAIN` the atomic private composition, early no-positive guard, private current fold, and final whole-state adoption. Replace generic current context and historical storage only after frozen delta review. |
| Integrated explicit batch architecture | One direct batch module with rolled outer chunks, ordinary/full chronology worklists, no-positive compaction, homogeneous historical/current axis and pair buckets, optional second-pass worklists, and lane-local atomic state selection. | `CONCEPTUAL`; benchmark source contract PASS; execution evidence absent. | No batch result exists. The design must replace the production outer scalar `vmap`; wrapping the scalar callable recreates the branch/memory failure. The checked-in production topology is two-player while this theorem is five-player. | This is the required integration topology. Start pair widths at one, cap semantic width, keep 8.21-MB plans lane-local, and report outer games `N` separately from semantic concurrency `S`. |
| Accepted-history incremental state | Proposed full persistent replacement for accepted-root compilation, first/final Source graphs, dense plan rows, and capacity behavior. Narrow old-clue semantic payload and maximal empty-disabled Source checkpoints are append-stable. | Complete proposal `SCREENED OUT`; two narrow lemmas `RETAIN`. | Current evidence can change an early disabled Source, forcing a final Source suffix from zero. Successfully emitted rows are not a capacity-independent writer log; later base-row shifts change IDs, failures, orphan references, and partial writes that cannot be replayed exactly. | Keep only canonical clue IR/maximal checkpoint ideas. Reconsider only after a complete fixed-shape writer-operation log, collision-free occurrence keys, relinker, and exact fallback exist. |
| Integrated dense-engine performance snapshot | Older complete selected-action research path used to decompose replay, chronology, accepted history, context, Mistaken, current compile, and final classifier. | Measured version `SCREENED OUT` on hard latency; diagnostic patterns `RETAIN`. | Complete B51 max `1.743004 s`; even a deliberately inexact no-Mistaken path maxes at `1.287531 s`. Fast chronology alone maxes at `1.079252 s`. | Retain the causal finding: remove irrelevant global Cardinality scans and repeated historical physical solves before optimizing already-small Source pass one. This motivated direct/retained chronology. |
| `integrated-streaming-finalist` | Volatile active integration work. | `PENDING`; deliberately unclassified. | No frozen independent semantic, complexity, JAX, adversarial, or benchmark review at this evidence boundary. | Compare only after a stable source/raw manifest and independent review are available. |

## 4. Performance and memory matrix

All latencies are whole-call or whole-batch values. A dash means no citable
measurement for that boundary. “First” is the first synchronized call after
compilation recorded by the cited harness; it is not compilation time.

| Candidate/family | Measurement boundary | Scalar first / p99 / max | Batch evidence | Logical/compiler memory evidence |
| --- | --- | --- | --- | --- |
| Frontier DP | `MEASURED COMPONENT`: 50-row preprocessing, DP, support reconstruction | Width 4: `0.687 / 0.224 / 0.224 ms`; width 8: `24.845 / 24.714 / 24.782 ms` | Width-8 whole batches: 64 max `86.664 ms`; 512 max `362.329 ms`; 1,024 p99/max `987.997/1,054.347 ms`, one deadline exceedance. Declared component width 64. | Width-8 logical `59,528 B/lane` plus `80,812 B` shared topology. XLA temporary: scalar `106,208 B`, width 64 `6,754,384 B`, width 1,024 `108,061,168 B`. Sweep RSS `608,256,000 B`. |
| Sparse rectangle | `MEASURED COMPONENT`: mask compilation only, usually 72 roots | Rank-2 axis one root p99/max `0.128/0.128 ms`. For 72 roots: typical rank-2 axis p99/max `9.556/9.560 ms`; typical rank-42 `138.966/139.007 ms`; balanced axis `794.118/794.426 ms`; balanced pair `448.336/448.413 ms`. | Root-axis `vmap`, not game batch: typical rank-42 max `214.840 ms`, balanced max `349.708 ms`. Tiled max is `2.827093 s` (`lax.map`) and `1.278365 s` (`vmap`). | Immutable axis geometry `4,883,200 B`; output `878,976 B/root`, `63,286,656 B` for 72 roots. Axis-map temp `1,026,768 B`; pair-map `31,905,352 B`; axis-vmap `66,804,744 B`; process RSS `2,121,154,560 B` with retained outputs. |
| Historical factorized | `MEASURED COMPONENT`: pre-adapter unbucketed fixed IR, two caller-supplied cuts | `146.910 / 146.920 / 147.015 ms` | `vmap` width 2 p99/max `279.775/280.039 ms`; width 4 `557.958/558.805 ms`, `7.25 games/s`. These are not the corrected retained integration. | Fixed-IR scalar output/temp `21,096,994/23,927,904 B`; width 4 `84,387,808/95,906,336 B`. A later corrected atomic B51 compiler diagnostic reported `124,408,952 B` temp and `1,406 B` output, but no execution. |
| Retained chronology | No citable retained complete-path timing | — | No measured batch. Source schedule covers ordinary five-root and exceptional 73-root worklists. | Exact retained state `144,304 B/lane`; `140.922 MiB` at 1,024 lanes. Call-local literal plan `8,208,713 B/lane`; naive width 1,024 is about `7.828 GiB`. |
| Final streaming classifier | Revised component has no benchmark | — | Revised batch unmeasured. An older rejected polymorphic `vmap` doubled compiler temp from scalar `88,657,568 B` to width-two `177,333,216 B`. | Current pair join is about `56,250,000 B` per lane; pair chunk two about `112.5 MB` before other buffers. Current revision has no compiler or RSS result. |
| Direct current context | `MEASURED COMPONENT`: authenticated context constructor | Across B0/B3/B18/B51/B71: first `5.853–6.174 ms`; p99 `4.193–4.272 ms`; largest max `4.279 ms` at B18. At B71, direct p99/max `4.193/4.194 ms` versus generic `41.712/41.753 ms`. | No batch result; persistent tests only vmap the residual-support subfunction. | Context logical payload `49,108 B`. Direct compiler output/temp `49,172/8,205,744 B`; generic temp `8,205,760 B`. Whole-process RSS `2.288–3.069 GiB` is not path-attributable. |
| Historical derived streaming | `MEASURED COMPONENT`: prepared factor IR through derived stage-zero compile/query | B0/B3/B18/B51/B71 first `9.184–9.824 ms`; p99 `10.067–10.306 ms`; largest max `10.431 ms`. | Heterogeneous B0+B71 width two first/p99/max `860.060/892.996/893.909 ms`, throughput `2.31 lanes/s`; widths 4/8 intentionally not run. | Retained derived rows `10,547,712 B/lane`; Source carry `2,441,600 B`. Scalar output/temp `10,599,594/11,306,040 B`; width-two `21,199,020/34,525,816 B`. Naive width 1,024 derived output is about `10.06 GiB`. |
| Integrated scalar snapshot | `MEASURED COMPLETE DIAGNOSTIC`: complete candidate selected-action call | Seed 0: initial first `84.186 ms`, all-turn p99/max `428.007/433.492 ms`; seed 2: `87.171`, `429.027/432.577 ms`; seed 3: `84.133`, `437.759/439.045 ms`. | No reviewed batch result. | XLA arguments/output/temp/code `393,117 / 144,602 / 91,614,856 / 21,412,320 B`. Whole-process RSS `2.353–2.664 GB`. Output is dominated by the `144,304 B` retained state. |
| Integrated batch architecture | Source/benchmark contract only | — | Planned widths `N=1,2,4,8,...`; no raw measurements. Benchmark contract is reviewed, not executed. | Illustrative lane-local partial subtotal at semantic width `S=1/2/4/8`: `100.497/115.127/144.387/202.908 MiB`. Persistent archive plus input/output state at `N=1,024`: `530.379 MiB`; two archives/two states: `778.914 MiB`. Not peak claims. |
| Accepted incremental | Source-only rejection | — | — | One exact dense plan `8,207,249 B`; one Source graph `893,129 B`; simplest five-observer dense surrogate `45,756,413 B/lane`, or `46,854,566,912 B` at 1,024 lanes, while still semantically insufficient. |
| Dense performance decomposition | `MEASURED COMPLETE DIAGNOSTIC`: older integrated dense selected path | B51 first/p99/max `1.663188/1.739828/1.743004 s`; B18 max below one second; B33 max below one second. | Width one only. | Complete path temp/output `221,505,064/27 B`; final classifier temp `219,168,576 B`; chronology output/temp `8,214,634/3,328 B`. These are compiler buffer reports, not observed peak. |
| Volatile finalist | No frozen boundary | — | — | Pending. |

## 5. Candidate details and integration conclusions

### 5.1 Frontier subset DP

The [candidate README](../../candidates/frontier-subset-dp/README.md),
[raw JSON](../../candidates/frontier-subset-dp/raw-results.json), and superseding
[independent review](../reviews/frontier-subset-dp-prototype-review.md) support
promotion only at the physical-copy component seam. The recurrence is exact
because each identity chooses a disjoint subset of frontier cards up to its
residual capacity; forward and reverse reachability recover every supported
edge, not merely satisfiability.

The retained integration rule is strict: invalid source-shaped rows are
canonicalized by `card_valid`; malformed active rows fail closed; frontier
overflow and nonstandard Cardinalities are unsupported, not unsatisfiable.
The width-1,024 outliers are saturation evidence and rule out adopting that
width as a universal component deadline.

### 5.2 Sparse rectangle compilation

The [source-rank audit](../reviews/rectangle-rank-source-audit.md) proves the
current historical Violation/Source primitive rank `42` and explains why the
old `181*5=905` framing is not the live rank. The [prototype README](../../candidates/sparse-rectangle-backend/README.md)
and [raw JSON](../../candidates/sparse-rectangle-backend/results/benchmark.json)
show that neither axis nor pair wins universally.

The correct retained architecture is therefore a hybrid, not a wholesale
backend replacement. Compute live rank and smaller-side identity scan cost,
compact root tasks, execute exact axis roots and fixed-rank pair roots in
separate small buckets, pack immediately, and scatter by `(lane,root,family)`.

### 5.3 Historical factorization and derived streaming

The [factorized README](../../candidates/historical-factorized/README.md),
[adapter review](../reviews/historical-factorized-adapter-review.md),
[rereview](../reviews/historical-factorized-rereview.md), and
[final rereview](../reviews/historical-factorized-final-rereview.md) establish a
conditional exact historical Mistaken component. The final correction set
closes guarded ownership, Two-Save gate implication, ordered Source equality,
private chronology provenance, the no-positive prejoin guard, and scalar
license scattering.

The [derived-streaming README](../../candidates/historical-derived-streaming/README.md)
and [independent review](../reviews/historical-derived-streaming-review.md)
prove that only three physical relations survive the query. Scalar results are
flat through B71, but the width-two `vmap` is a concrete scheduling failure.
The next integrated historical kernel should therefore preserve the
three-relation reduction while moving backend and rank dispatch outside the
game `vmap`.

The current component benchmarks expose large returned diagnostic arrays.
An integrated consumer should reduce and consume them inside the same compiled
group so those arrays do not become persistent batch outputs.

### 5.4 Retained chronology

The [candidate README](../../candidates/chronology-retained/README.md),
[first review](../reviews/chronology-retained-review.md), and
[rereview](../reviews/chronology-retained-rereview.md) retain the core theorem
but not the artifact's integration status. The valuable state is literal
physical support only. This deliberately respects the separate finding that
accepted semantic rows are not generally append-stable.

Promotion needs a workflow-owned archive/state carry, exact terminal/reset/
repair/checkpoint behavior, candidate timing separated from the protected
oracle, partial evidence persistence, current-source parity, and measured
static chunk widths. The 8.21-MB call-local plan is the dominant batch design
constraint even though the retained state itself is modest.

### 5.5 Current fold and direct context

The standalone [final-streaming README](../../candidates/final-streaming-classifier/README.md)
and [rereview](../reviews/final-streaming-classifier-rereview.md) reject its
public provenance object but retain the fold algebra. The atomic integrated
wrapper removes caller control over the plan, Source mask, physical relation,
and capacity bits; that private use is the only reviewed direction.

The [direct-context README](../../candidates/integrated-retained-factorized/direct-current-context-README.md),
[source theorem](../reviews/direct-current-ontic-context-review.md), and
[prototype review](../reviews/direct-current-context-prototype-review.md) show
that current ONTIC context construction can also be made history-independent.
It should replace the generic solver only at the immediate compiler-owned
accepted-history seam, use the common context type, and retain an explicit
trusted-writer premise or stronger Decision metadata checks.

### 5.6 Integrated scalar and batch candidates

The frozen [integrated semantic review](../reviews/integrated-retained-factorized-semantic-review.md)
supports the scalar composition's source theorem but explicitly withholds
integration approval. The three complete diagnostic files are:

- [seed 0](../../candidates/integrated-retained-factorized/raw-diagnostic-seed0-streaming-final.json),
  frozen hash `7ec1b828bacbaa883d6c2fb0cc0c937b2298cc8c615a64145723dc93a3fc64c0`;
- [seed 2](../../candidates/integrated-retained-factorized/raw-diagnostic-seed2-streaming-final.json),
  frozen hash `9e052dc40e8a947b5c14ca65a65091e5ed68bf2169d34b05e360cfca23cd8e59`;
- [seed 3](../../candidates/integrated-retained-factorized/raw-diagnostic-seed3-streaming-final.json),
  frozen hash `4b775da037465aed657b933b4ab2310cdc4081ee706f2b182f99766cf5ee58a5`.

They time the complete research selected call, so they are materially stronger
than every component table above. They still cannot establish the hard gate:
their manifests omit transitive dependencies, they use only MCVP-off, they do
not reach the declared maximum-history envelope, they do not compare the
protected result, and they have no simultaneous-game width.

The required batch topology is specified in the [batch architecture](integrated-batch-architecture.md).
The [benchmark-contract review](../reviews/integrated-batch-benchmark-contract-review.md)
approves the source contract for collecting future diagnostic results, not any
result. A future batch artifact must preserve fresh-process isolation, whole-
batch makespan, failure/timeouts, full before/after manifests, scalar parity,
and candidate timing before comparator/oracle work.

### 5.7 Rejected accepted-history persistence

The [accepted-incremental review](../current/accepted-incremental-state-review.md)
is an analytical `SCREENED OUT`, so no prototype or timing is required. Its two
counterexamples are structural: final Source creation can require replay from
zero, and stored emitted rows do not encode counterfactual capacity behavior.
The narrow clue-payload and maximal-Source checkpoint lemmas can inform a
future capacity-independent writer IR, but they do not remove the current hard
suffix or provide an exact compact cache today.

### 5.8 Performance-decomposition baseline

The [experiment README](../../experiments/perf-decomposition/README.md),
[review](../../experiments/perf-decomposition/review.md), and
[raw JSON](../../experiments/perf-decomposition/raw-results.json) are negative
complete-path evidence. They establish that eliminating Mistaken work alone
was insufficient and localize the severe older late-turn cost to chronological
physical solving, including a quadratic inert Cardinality scan over nonmatching
frames.

This baseline is not comparable byte-for-byte with the later integrated scalar
snapshot. Its retained value is causal: it justifies direct physical support,
retained chronology, and source-exact current context as first-order algorithm
changes rather than cosmetic tuning.

## 6. Coherent retained architecture

The evidence supports one integrated direction rather than a buffet of kernels:

1. Keep workflow-owned observer-keyed literal chronology state; ordinary lanes
   solve at most five new width-eight roots and repair lanes use bounded root
   chunks.
2. Build accepted history fresh and retain separate `A_safe` and activation-
   normalized `A_complete`; do not install the rejected accepted-plan cache.
3. Build the current shared ONTIC relation with the direct source-exact
   frontier-four constructor at the immediate compiler-owned seam.
4. Detect no-positive history before rectangle packing.
5. For positive lanes, normalize the rank-42 historical IR once, compact
   `(lane,root)` work into homogeneous axis and pair/rank buckets, and reduce
   each root immediately to the three sufficient relations.
6. Run chronological Source query zero and compact only lanes needing the
   stable second query.
7. Compile the current action from the final Source cut and evaluate the
   private nine-classifier fold with homogeneous scalar/axis/pair lane buckets.
8. Select old versus proposed state with the complete final validity bit and
   return only compact semantics/state across the outer chunk scan.

`PROVED BOUND`: fixed `H=72`, at most two Source queries, frontier widths four
and eight, historical rank 42, and bounded current rank prevent the current
kind of history-dependent search explosion within the reviewed specialization.
This is not a wall-clock proof. The rank-42 historical pair envelope, current
rank-180 pair fallback, repair route, and batch worklists remain mandatory
adversarial measurements.

## 7. Preliminary gate assessment

| Hard gate | Current evidence |
| --- | --- |
| Exact observable HSM semantics | Not closed. Component proofs compose plausibly, but complete protected parity, full convention/priority coverage, repairs, MCVP-on, capacity edges, and volatile finalist review remain missing. |
| Integrated runnable prototype | Yes for the frozen scalar research composition; no reviewed complete batch finalist. |
| Every warmed turn below 1.0 s | Not established. Three scalar diagnostics pass; older complete versions and component batch routes fail; maximum/adversarial supported coverage is absent. |
| Preferred max `<=0.5 s` or p99 `<=0.5 s` with max `<1 s` | Observed only in three incomplete scalar diagnostics. Not a qualification result. |
| No later-turn explosion | Structural component bounds are strong; unmeasured pair and repair envelopes prevent closure. |
| JAX without host control | Source-level scalar PASS. Explicit batch topology is conceptual/unmeasured. |
| Meaningful simultaneous-game width | Not demonstrated for the complete selected operation. |
| Batch makespan, throughput, memory | Component-only results exist; complete batch results do not. |
| Independent semantic/complexity/JAX/adversarial approval | Not obtained for a frozen integrated finalist. |
| Protected files unchanged | Outside this matrix's comparison scope; final worktree audit remains required. |

The volatile integrated-streaming finalist must remain `PENDING` until its own
frozen source, raw results, exact scope, and independent reviews replace this
preliminary matrix boundary.
