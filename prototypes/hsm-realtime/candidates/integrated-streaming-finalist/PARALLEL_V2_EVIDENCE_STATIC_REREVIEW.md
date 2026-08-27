# Parallel-v2 evidence final static rereview

Review date: 2026-08-27

Verdict: **IMPORT_LIGHT_TESTS_GO_SEPARATELY; EVIDENCE `run` AND EVERY
JAX SCREEN REMAIN NO-GO; REVISE FAILURE DURABILITY FIRST**.

This verdict authorizes only the two named import-light static/mutation test
files, each in its own fresh pytest process. It does not authorize importing
JAX, constructing fixtures, lowering or compiling a candidate, running
`parallel_v2_evidence.py run`, running either campaign, or treating any result
as evidence. The one immutable nonqualifying screen is not an appropriate next
execution step at this coordinate.

## Review method and execution statement

I read every `parallel_v2_evidence*.py` file, both source-shaped fake/mutation
test files, `PARALLEL_V2_EVIDENCE.md`, the preceding static review, and the new
performance diagnosis. I used only shell text, line-count, filename, and
SHA-256 inspection. I did not invoke Python, import a Python module, invoke
pytest, import or query JAX, generate a fixture, lower or compile a program, or
run the evidence harness. The only write made by this rereview is this report.

The supplied five hashes matched before review, immediately before this write,
and after this write. All other reviewed evidence inputs also remained at the
coordinate below.

## Exact reviewed coordinate

| File | SHA-256 |
| --- | --- |
| `parallel_v2_evidence.py` | `70153029e1a3f10f3d7dd32057103b0664480dc331afbe17ca8f33a2c5a71f68` |
| `parallel_v2_evidence_contract.py` | `a97eacc14a9e30f28661f8cd1f47ffe3bc753ee4ef88deb486480e548fefc9ae` |
| `parallel_v2_evidence_environment.py` | `41ab2f889031deabc34f206b393c9928bab769436a5021d15fd5c10deb27bf10` |
| `parallel_v2_evidence_fixtures.py` | `c8f20022ebf9d47a4360abeedbcab3b53fe3497eff1bce6e0939af3b341eab2d` |
| `parallel_v2_evidence_provenance.py` | `2d2769470ad6a927b94d155554ff52d89c19debd698ea1fa4b8bd47dbc848944` |
| `parallel_v2_evidence_roles.py` | `fa9e45c336d63cb17f9a72697b7d5f038a06eba3bfbe8daad8f867194e629195` |
| `parallel_v2_evidence_runtime.py` | `afb86da8dc35445b4cb688744365149a40db6defbffa271b4ac144689cec55d3` |
| `parallel_v2_evidence_schema.py` | `115c75d85ba55e62c4172136573cb4068bb8fce4e61a964e3928b9b789a930a2` |
| `parallel_v2_evidence_schema_archive.py` | `4f6577218794a764852cf327edcbc5ce0e689cfeb97a92bd482b9f98007251ca` |
| `parallel_v2_evidence_schema_binding.py` | `5c7add8c98296e8cb4fecdc2fdd46cd376eafe490fda8b6dab048fb1c7223584` |
| `parallel_v2_evidence_schema_common.py` | `85713dfe9eb6c82aa3779cf3f97082d45a4385d1a9fd28f521402aef98253499` |
| `parallel_v2_evidence_schema_environment.py` | `c55963acd6967b3efde3bd1597054e92f49df3c0ea6b1aa3aff061eeed6fa904` |
| `parallel_v2_evidence_schema_failure.py` | `caf024875a114513d79aa993d1b169d0ba75a2c28453b2c6179bc809201ee291` |
| `parallel_v2_evidence_schema_fixture.py` | `50369ceec778af4fcc82467a4ea041c522bb7053fc7934f09c237232b06dfdee` |
| `parallel_v2_evidence_schema_identity.py` | `46fb7b18f6581fbc3b0718331538b3d40ee23abe7005f067839a4a623a17c243` |
| `parallel_v2_evidence_schema_progress.py` | `add7d349cb654270dcf87433ed55933c202ee23fc068509f2216d705e7076e1c` |
| `parallel_v2_evidence_schema_runtime.py` | `0d8c80213202d37f58cb1ef24daeefb79f86107e8b8dab7d9a3aabc54bbc7e97` |
| `parallel_v2_evidence_security.py` | `5e3c29f090656b501d9404b9c9ca89ec31312336f6a332f011741a2e76875c27` |
| `parallel_v2_evidence_statistics.py` | `3701a71e3a148da96adec85f5df0638879dba4e36073635d13b29c51907eacfe` |
| `parallel_v2_evidence_test_fakes.py` | `300f0acc6fe4ab46da02bd3e50c67b59e3307998198eb493369005a979a89787` |
| `parallel_v2_evidence_worker.py` | `9328061de9482c00d3ff594cda5ff65f3529e5a277acad640ae431a24a279e13` |
| `test_parallel_v2_evidence_contract_static.py` | `03335db1ecac48c50f72abf7767a5163b7a53fd5bd4ae9f77f189b775fe3c9ff` |
| `test_parallel_v2_evidence_supervision_static.py` | `56c21a2b1ddfc920ea87782644878dd1686cfe99beab630833a340207c6cb027` |
| `PARALLEL_V2_EVIDENCE.md` | `4908fe62885456586709cd7e584f09021bd0a6dda41bfb7ece079956614e5250` |

The frozen candidate authorities also remain exact:

| File | SHA-256 |
| --- | --- |
| `parallel_batch_v2.py` | `c7f4c0787dea4f2693472d84305a6ede33295e95f4a9c3fc5af599d6090f6c79` |
| `parallel_batch_v2_common.py` | `393e6e0fe0c9e21040c16fa51382c3d45ce80c148672045caba46ab79d3d11ed` |
| `parallel_batch_v2_chronology.py` | `e782080c37ce1e82528eab6c7527997f15499786711be9e1177f1f56ff8f7ad7` |
| `parallel_batch_v2_history.py` | `48eff3b0e740361e18c1e87ed1ae7a8010fe95449b845c93788c3c0d850559bc` |
| `parallel_batch_v2_current.py` | `23dc8b1238d5f78789c5420171177841ea97f35d431178e3c10e22223630d4ae` |
| `parallel_batch_v2_semantics.py` | `f45cd64500fcc610d2d8cf7cff03286e09415897cd4bf5351400ff7adfc22769` |
| `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |

The externally supplied negative performance coordinate was independently
rehash-checked: `PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md` is
`e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`.

All reviewed evidence Python files and the evidence document are at most 1,000
physical lines. The largest Python file is `parallel_v2_evidence_schema.py` at
966 lines. A shell indentation/span scan found the largest top-level callable
to be `parallel_v2_evidence_runtime.py::_schedule_validation` at exactly 100
physical lines; the next largest is 99. The five nested callables are visibly
shorter. No Python parser was invoked because this review explicitly prohibited
Python execution.

## First-review blocker closure

### Strict JSON scalar types: PASS

`contract.json_exact` first requires identical concrete types and then recurses
through exact key and list domains (`parallel_v2_evidence_contract.py:93-112`).
The shared integer/number predicates reject Booleans
(`parallel_v2_evidence_schema_common.py:12-22`), and the immutable plan is
compared in that exact domain (`parallel_v2_evidence_contract.py:443-458`;
`parallel_v2_evidence_schema.py:107-117`). Mutations cover plan, compile,
schedule, identity, controls, return-code, device-ID, and count substitutions
(`test_parallel_v2_evidence_contract_static.py:269-345`;
`test_parallel_v2_evidence_supervision_static.py:240-293`).

### Worker JSON, progress JSONL, and raw/tar bindings: PASS for represented states

Canonical worker JSON and JSONL render with the required terminal newline
(`parallel_v2_evidence_schema_common.py:41-66`). Success wrappers recompute
both exact byte pairs (`parallel_v2_evidence_schema.py:639-723`). Failure
wrappers distinguish canonical, rejected, unparseable, and absent output and
bind canonical variants to the correct parsed object
(`parallel_v2_evidence_schema_failure.py:57-118,120-195`). Raw manifests bind
each wrapper projection, require the exact member set, and rehash every regular
tar member (`parallel_v2_evidence_schema_archive.py:26-190`). The final JSON
requires its exact absolute sibling tar path for both success and failure
(`parallel_v2_evidence_schema_archive.py:192-236,239-302`). Same-length
payload/progress substitutions, failure raw bytes, wrong siblings, absence,
and tampering are mutation-covered
(`test_parallel_v2_evidence_supervision_static.py:336-448`).

### Aggregate identity and raw totals: PASS for success

Every successful wrapper is tied to exact attempt, campaign, plan, controls,
source manifest, capability, global role/coordinate index, coordinate ID,
attempt root, and derived path family
(`parallel_v2_evidence_schema_identity.py:55-167`). Fixture coordinates,
actions, masks, fixture SHA/size/manifest identity, and timing/audit output
digests are cross-joined (`parallel_v2_evidence_schema_binding.py:8-75`). Raw
warmup, sample, probe, and pair totals are recomputed from nested rows
(`parallel_v2_evidence_schema_identity.py:170-202`). The corresponding
controls/source/path/fixture mutations are present
(`test_parallel_v2_evidence_contract_static.py:148-188,298-325`).

### RSS termination and every-role runtime: PASS for ordinary represented rows

The adjacent-over-budget condition is independently derived from exact positive
integer samples (`parallel_v2_evidence_schema_common.py:69-79`). Success rejects
an adjacent breach (`parallel_v2_evidence_schema.py:726-788`); failure requires
the derived flag, a terminal high pair for a resource kill, a negative signal
return, and the supervisor-owned failure kind
(`parallel_v2_evidence_schema_failure.py:197-280`). False-negative,
high-low-high reset, false-positive, and terminal-pair mutations are covered
(`test_parallel_v2_evidence_supervision_static.py:240-333`).

Every fixture, timing, audit, and memory runtime record is deeply typed and
bound to its worker dependency versions
(`parallel_v2_evidence_schema_environment.py:78-113`). Reference-host matching
uses all four roles (`parallel_v2_evidence_schema_environment.py:116-156`;
launcher source at `parallel_v2_evidence.py:565-595`), with non-timing-role
mutations at `test_parallel_v2_evidence_contract_static.py:327-345`.

### Nested semantics, statistics, completeness, and non-claims: PASS statically

Fixture validation reconstructs legal-mask certificates, exact fixed-lane
activity, every turn/array key, unique trace identities, action counts, and
terminal/prevalidation facts (`parallel_v2_evidence_schema_fixture.py:57-203`;
`parallel_v2_evidence_schema_fixture.py:240-363`). Runtime validation derives
schedule workload/conservation maps, lane-vector checks, tree-digest
equalities, every active scalar field and retained-state digest, incoming-state
equality, alternating pair ratios, and probe medians
(`parallel_v2_evidence_schema_runtime.py:187-245`;
`parallel_v2_evidence_schema_runtime.py:291-461`;
`parallel_v2_evidence_schema_runtime.py:487-600`). Timing/audit candidate
digests are joined later
(`parallel_v2_evidence_schema_binding.py:60-75`).

Useful concurrency has exactly eight fixed profile-by-G cells, derives a
geometric mean inside each cell, and then equal-weights the eight cell means
(`parallel_v2_evidence_statistics.py:117-174`). A mutation deliberately makes
cell weighting and raw-pair weighting disagree
(`test_parallel_v2_evidence_supervision_static.py:489-518`). Empty cells cannot
pass. Plan exactness, per-row lengths, complete prefixes, raw totals, and fixed
role counts prevent vacuous success (`parallel_v2_evidence_schema.py:824-908`).

Emitted `matches` flags do not alone establish a decisive semantic, schedule,
timing-summary, parity, concurrency, memory, or aggregate gate. Their underlying
vectors/digest pairs/counts/raw observations are recomputed. A few workflow
facts such as “outputs dropped” and “baseline checked before probe” remain
source assertions, but frozen-source provenance binds the implementation and
none can independently promote the screen or broader workflow claims. Screen
gates are forcibly false and both compiled-common-caller and Selected Rollout
Timing claims remain false (`parallel_v2_evidence_schema.py:791-821`; status
handling at `parallel_v2_evidence_schema.py:887-903`).

## Remaining static blockers

### P1 — raw-publication failure can prevent the promised final failure envelope

`_publish_raw` mutates each in-memory wrapper's `durable_artifacts` while it is
still copying files, then sets `raw_manifest`, and only afterward creates and
links the tar (`parallel_v2_evidence.py:431-481`). If copying, tar creation, or
linking raises after any wrapper assignment but before `raw_output` exists, the
exception path retries publication and may fail again
(`parallel_v2_evidence.py:765-799`). `_raw_aggregate_fields` then correctly
reports all archive evidence fields as `None` because no tar exists
(`parallel_v2_evidence.py:710-726`), but the failure verifier rejects an absent
archive whenever any wrapper retains a non-`None` durable claim
(`parallel_v2_evidence_schema_archive.py:260-274`). The launcher raises
`failure aggregate schema` before `atomic_write_new(args.output, payload)` at
`parallel_v2_evidence.py:800`; it therefore does not emit the documented final
`FAILED_INVALID_EVIDENCE` JSON for this raw-publication failure.

This cannot create false success, and the last already-written progress
checkpoint still preserves a prefix. It does contradict the failure and final
publication contract at `PARALLEL_V2_EVIDENCE.md:263-284`. Publication must
stage durable projections without mutating live wrappers until the tar link is
successful, or roll the projections back on failure. Add an import-light fault
test that raises after at least one wrapper projection and proves a valid final
failure aggregate can still be written.

### P1 — a memory worker with no successful RSS sample has no valid failure form

The process-group sampler returns integer zero, not an error, when `ps` has no
matching row (`parallel_v2_evidence.py:60-78`). `_communicate` records every
non-`None` value and can also return an enabled record with `samples_bytes=[]`
and maximum `None` when a launched memory worker exits before the first sample
(`parallel_v2_evidence.py:105-143`). Success correctly requires a nonempty list
of positive samples (`parallel_v2_evidence_schema.py:753-775`), but the failure
schema also requires every enabled sample and its maximum to be positive even
for an ordinary early worker failure
(`parallel_v2_evidence_schema_failure.py:228-277`). Thus either an empty
pre-sample exit or the poll/exit race that records zero invalidates the success
wrapper and also invalidates the fallback
failure aggregate. Again, `run` can raise before publishing its final failure
JSON.

Represent “polling enabled but no successful sample” explicitly for invalid
campaigns, and treat a zero group sum as a poll/process-exit observation rather
than a positive RSS sample. Add empty, zero, and all-poll-failure mutations.
The existing adjacent-pair and reset tests remain correct but do not cover this
failure-durability state.

## Execution gate after the 47.5-minute negative diagnostic

The immutable screen fixes a 3,600-second timeout per worker
(`parallel_v2_evidence_contract.py:353-376`) and has ten profile/G coordinates,
each with seven selected-call rows (`parallel_v2_evidence_contract.py:131-138`;
`parallel_v2_evidence_contract.py:173-196`). A timing worker performs two
warmups, five samples, and two excluded
candidate calls per row, plus one first-postcompile candidate call: 64 direct
candidate executions for one G/N/profile timing worker
(`parallel_v2_evidence_roles.py:13-43,81-104`). Audit separately compiles the
candidate and Adapter, runs candidate/scalar parity, and adds Adapter warmups
and five AB/BA pairs for every screen probe
(`parallel_v2_evidence_roles.py:127-235`;
`parallel_v2_evidence_runtime.py:693-732`). Memory then executes every row once
(`parallel_v2_evidence_roles.py:238-281`). Roles and coordinates are serialized
and the timeout is applied independently to each child
(`parallel_v2_evidence.py:535-556,771-774,313-319`); there is no smaller public
screen selector or campaign-level deadline.

The independently rehashed negative diagnosis reports that a genuine
G10/N16/off compiled common-caller rollout had still not returned after about
47.5--48 minutes and was manually terminated, with one CPU core active in a
nested XLA `WhileThunk`
(`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:5-15`;
`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:25-40`). That invocation
contains up to 56 direct N-wide v2 calls and the diagnosis recommends a
candidate-only real-clock G1/N1 then G10/N16 direct-turn screen before broader
work (`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:49-75`;
`PARALLEL_V2_COMMON_CALLER_PERFORMANCE_DIAGNOSIS.md:177-206`). It does not establish a direct-turn duration, but it is enough
to show that 64 direct calls plus audit and memory work under a one-hour child
cap is not a prudent first execution gate.

Therefore:

- **Import-light contract test file: GO in its own process.** Its import graph
  stops at contract/provenance/schema/statistics/source-shaped fakes; none imports
  JAX, NumPy, JAXMARL, or candidate runtime.
- **Import-light supervision test file: GO in a second fresh process, only after
  the contract file returns.** It adds standard-library temporary JSON/tar I/O
  but no heavy runtime import.
- **`verify` source is import-light, but no empirical verifier result exists.**
- **Current `screen`: NO-GO.** Being permanently nonqualifying does not make its
  resource scope safe or appropriately diagnostic.
- **`qualification`: NO-GO.** It is broader still.
- **Next JAX gate: not present in this public interface.** Design and freeze a
  separately labeled, supervised, candidate-only real-clock diagnostic with
  one direct B0 G1/N1 coordinate followed by one direct B0 G10/N16 coordinate,
  separate compile/execution deadlines, durable phase progress, and whole-group
  termination. It requires its own independent review before execution.

Prospective commands authorized by this report, in this order and never in one
pytest process, are:

```bash
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_evidence_contract_static.py' -q
uv run pytest 'prototypes/hsm-realtime/candidates/integrated-streaming-finalist/test_parallel_v2_evidence_supervision_static.py' -q
```

Passing them would establish only that the current import-light fake/mutation
suite passes. It would not clear the two uncovered failure-durability findings,
authorize `parallel_v2_evidence.py run`, or establish any runtime, latency,
memory, concurrency, semantic, production, or promotion claim.

## Superseding test-only delta

The reported authorized contract-file collection exited 2 with `SyntaxError` at `test_parallel_v2_evidence_contract_static.py:210`; the sole correction renames `test_worker_source_manifest_rejects_a_same-path_size_mutation` to the valid `test_worker_source_manifest_rejects_a_same_path_size_mutation`, changing that test SHA-256 from `03335db1ecac48c50f72abf7767a5163b7a53fd5bd4ae9f77f189b775fe3c9ff` to `8551fb786235589261a1bf44bdb0ae09f50006f103b71f32c71527fc75ede34a` while the supervision test remains `56c21a2b1ddfc920ea87782644878dd1686cfe99beab630833a340207c6cb027`; mechanically restoring the hyphen reproduces the old hash exactly, a static scan of every top-level and nested function declaration in both files finds no other invalid identifier, and the corrected contract file is GO for the same isolated import-light rerun only (all runtime/JAX NO-GO findings remain unchanged).

## Superseding correction-wave delta rereview

Delta verdict: **BOTH IMPORT-LIGHT TEST FILES GO SEPARATELY; THE REPAIRED
FAILURE-DURABILITY SOURCE DESIGN PASSES STATIC REVIEW; EVIDENCE `run` AND EVERY
JAX SCREEN REMAIN NO-GO**.

This delta was reviewed against this report at
`c6c0c35e38e55f1c69cea57d0d634130f72489a51fd61afa5e64288939e2c551`.
I used only shell text, SHA-256, filename, declaration, and physical-line
inspection. I did not invoke Python, import any module, invoke pytest, import
JAX, run `verify`, run either campaign, or execute any candidate code. The five
changed inputs are exactly:

| Input | Previous SHA-256 | Reviewed SHA-256 |
| --- | --- | --- |
| `parallel_v2_evidence.py` | `70153029e1a3f10f3d7dd32057103b0664480dc331afbe17ca8f33a2c5a71f68` | `5504a73cac112d17fcd5c003661c7c9367d113fb984fe5422eaba1ff9db1041b` |
| `parallel_v2_evidence_schema_failure.py` | `caf024875a114513d79aa993d1b169d0ba75a2c28453b2c6179bc809201ee291` | `00690fda4ac63a6a94cde9e11656fb0a7162d0c7fa14997e78b70f15473d1504` |
| `parallel_v2_evidence_statistics.py` | `3701a71e3a148da96adec85f5df0638879dba4e36073635d13b29c51907eacfe` | `c512077ff22cff800e65c5f17935b384f162aa9b18906adc3fcff60ba7137034` |
| `test_parallel_v2_evidence_supervision_static.py` | `56c21a2b1ddfc920ea87782644878dd1686cfe99beab630833a340207c6cb027` | `b228c37636da74709f6aa76be75e5df59878396184618fd9f6d27923cb1887f8` |
| `PARALLEL_V2_EVIDENCE.md` | `4908fe62885456586709cd7e584f09021bd0a6dda41bfb7ece079956614e5250` | `c59539bacda2813216ac6e92eabbbfafba3a43606c6c555f695449d9d2cd5ced` |

The corrected contract test remains
`8551fb786235589261a1bf44bdb0ae09f50006f103b71f32c71527fc75ede34a`.
The other 18 evidence inputs and all frozen candidate authorities match the
coordinate above exactly.

### Standards axis: PASS

No new repository-standard violation or material baseline smell is present.
The staging helper is a narrow fault-injection seam for the required
transaction test rather than an unsupported public abstraction. Changed files
are 898, 441, 229, 683, and 350 physical lines respectively, all below 1,000;
the largest changed source span between callable declarations is 97 lines
(`parallel_v2_evidence.py:_supervise`), and the modified failure supervisor
validator spans 93, both below 100. A declaration scan found no invalid
top-level or nested function identifier, no conflict marker, and no trailing
whitespace. Exact integer predicates continue to reject Booleans
(`parallel_v2_evidence_schema_failure.py:39-48,210-219,233-244`), while the
new observation guard uses `type(value) is int`
(`parallel_v2_evidence_statistics.py:182-193`). No deterministic source-shape,
Boolean/integer, or size defect was found; this is not an executed parser result.

### Spec axis: PASS for the correction wave

Nested failure-prefix diagnostics now preserve the leaf error. The progress
validator derives `operational_progress.row.N` from each malformed row
(`parallel_v2_evidence_schema_progress.py:51-93`), and the failure validator
extends the aggregate errors with that exact nested item before adding its
parent contract label
(`parallel_v2_evidence_schema_failure.py:142-199`). The mutation changes a
retained failure row's rollout position and requires the leaf label
(`test_parallel_v2_evidence_supervision_static.py:237-263`), so the old generic-
parent-only behavior cannot satisfy the test source.

Raw durable projections are now staged privately
(`parallel_v2_evidence.py:436-471`). `_publish_raw` does not mutate a live
wrapper until after the tar hard link and parent-directory fsync succeed
(`parallel_v2_evidence.py:474-512`); its `BaseException` path nulls every staged
wrapper projection, clears the manifest, removes any new link, and fsyncs that
removal (`parallel_v2_evidence.py:513-530`). The fault test raises immediately
after the first complete private projection, then requires a null live claim,
no tar, no manifest, a schema-valid `FAILED_INVALID_EVIDENCE` aggregate, and a
published final JSON (`test_parallel_v2_evidence_supervision_static.py:176-217,286-325`).
This closes the prior false-durable-claim/final-envelope blocker statically.

Zero RSS is now returned as a named poll/process-exit failure, not a sample
(`parallel_v2_evidence.py:58-83`); collection appends only non-null samples and
retains each polling failure, with a null maximum for an empty sample list
(`parallel_v2_evidence.py:86-163`). Success still requires a nonempty list of
positive exact integers and no poll failures
(`parallel_v2_evidence_schema.py:726-788`), and aggregate statistics cannot
mistake an incomplete maximum for a gate result
(`parallel_v2_evidence_statistics.py:177-229`). The failure schema admits the
explicit empty/null form and nonempty polling-error strings while continuing
to reject zero as a positive sample
(`parallel_v2_evidence_schema_failure.py:202-292`). Source-shaped mutations
cover success rejection of empty, zero, and all-poll-failure rows; the zero-sum
conversion; and failure admission of empty and all-poll-failure forms while
rejecting empty labels and zero samples
(`test_parallel_v2_evidence_supervision_static.py:327-458`).

The execution ledger remains honest. It labels the old invalid contract hash
as collection-red, the corrected contract hash as 13/13 green, and only the old
supervision hash as 10/11, one red
(`PARALLEL_V2_EVIDENCE.md:309-318`). It explicitly describes the new
supervision corrections as unexecuted and denies any campaign, verifier, JAX,
or benchmark inference (`PARALLEL_V2_EVIDENCE.md:320-326`). The current files
declare 13 contract tests and 14 supervision tests; no result is claimed for
the current 14-test supervision coordinate.

The contract file at `8551fb786235589261a1bf44bdb0ae09f50006f103b71f32c71527fc75ede34a`
is GO for one isolated import-light pytest process. Only after it returns, the
supervision file at
`b228c37636da74709f6aa76be75e5df59878396184618fd9f6d27923cb1887f8`
is GO in a second fresh process. Their visible import closures remain standard-
library plus import-light evidence modules; neither imports JAX, NumPy,
JAXMARL, the worker, or candidate runtime. This static GO does not establish
that either corrected file passes.

The prior `e8e727daef3bc5cc5ae4e8277ca3f61299148dcb49bc96fc6af588f65f042252`
performance diagnosis is unaffected. Nothing in this failure-durability delta
reduces the immutable 70-coordinate/350-call workload or resolves the genuine
G10/N16/off call that remained in compiled XLA work for about 47.5 minutes.
Consequently `parallel_v2_evidence.py run`, the nonqualifying screen,
qualification, JAX import, lowering, compilation, and every candidate runtime
campaign remain NO-GO pending the separately reviewed tiny real-clock
diagnostic described above.
