# Integrated streaming finalist smoke `a2` independent review

Date: 2026-08-27  
Review type: independent frozen-artifact review  
Execution: shell, `jq`, hashing, filesystem metadata, and static source reading
only; no Python, JAX, pytest, candidate, protected comparator, fixture builder,
or benchmark execution  
Mutation: this review file only; the raw aggregate, retained worker files,
private fixture, candidate, protected source, and benchmark source were read-only

Verdict: **PASS as an intact two-coordinate, two-sample, MCVP-off B0 smoke
diagnostic with protected B0 public-semantic evidence. It is explicitly NOT a
performance qualification, tail bound, all-supported-turn result,
both-static-profile result, canonical campaign, or parallel-execution result.**

The raw artifact's own status remains
`MEASURED_NONQUALIFYING_SERIAL_REFERENCE_PENDING_INDEPENDENT_REVIEW`. This
review supplies the external review disposition; the frozen JSON must not be
edited to change that field.

## 1. Frozen artifact

| Property | Observed value |
| --- | --- |
| Path | `prototypes/hsm-realtime/evidence/raw-results/finalist-smoke-off-protected-a2.json` |
| SHA-256 before review | `44c39541d8d249be8ac1bc8fa48b1ed2a74918baa1f18cb80447208d6288c89b` |
| Physical representation | one line, 5,045,252 bytes |
| Attempt | `1787804303365445000-c089b6377328` |
| Campaign/profile | `smoke`, `off` |
| Controls | zero explicit warmups, two repetitions, 1.0-second deadline, 1,800-second whole-worker timeout |
| Protected comparator | requested and complete |
| Aggregate schema | valid, empty error list |

The attempt directory is still present. Its fixture and all seven worker JSON
files are still present. The raw aggregate was rehashed after all inspection
and after writing this review; section 11 records the result.

## 2. Reviewed contract coordinate

This review uses the final F1--F5 contract recheck plus the narrower approved
B0 route-evidence repair. The current 13-file harness coordinate exactly
matches the aggregate's manifest and the files on disk:

| File | Current and manifested SHA-256 |
| --- | --- |
| `benchmark.py` | `9760b75b87499352b4501baad5586b98e993725542d762060d44a3919fcfccb3` |
| `benchmark_contract.py` | `335ab59f05d7abce8e7f47885ac9654c828ed5977cf927f008c4a9a48aee79f4` |
| `benchmark_common.py` | `3c8878d7f37e6452c00c4020eeebc6eeccb7969c7b4a29bd9bc902822cb22e30` |
| `benchmark_authority.py` | `a0a42f32be12dcb6535a1063cd5b0ed280f0c4dcb86271b8eeda58cf7676ff31` |
| `benchmark_envelopes.py` | `d752a8307c91fa60ca3e6a04750b366cd7f6eedc671dcad61159f6545acc9002` |
| `benchmark_fixtures.py` | `664cef65b386d41e0427cf3b2a59f0b61e7c7bd751bd4d9086c2eeafba6b8de7` |
| `benchmark_workers.py` | `3d3dd61db45fb93da8f41e82810227ac98efb50ccba3b02755095ff0e4e290e7` |
| `benchmark_schema.py` | `e96e34a80c53ab19f64ca8d87f84e1ce55defc28d8beb14b7f256202e0850478` |
| `benchmark_security.py` | `0be8c2ed3bde6bbf2092e70743764107ec2b6ecf0253df9b916ad3468d6207ad` |
| `benchmark_test_fakes.py` | `82b96d1e106c7ec0d9d7eb247b81d08e7b7348493efd198a2e706483aa273d81` |
| `test_benchmark_contract_static.py` | `5a1d0a50d0f267c88470732dd83fddbb0969cfc05ad9951006b31f7513dcf71c` |
| `test_benchmark_supervision_static.py` | `5dea695661c350a092df9cab063657329c8018027634163d3b4ed79ef875d9b8` |
| `BENCHMARK.md` | `974dabea61e65f65f9f99635b6c8f3371782e3e1a1b4d68d589fa7117af4eb72` |

The scalar candidate, serial batch reference, both fixture helpers, both
corpora, and the two decisive protected-profiler inputs also match their
reviewed hashes:

| Input | Current and manifested SHA-256 |
| --- | --- |
| `integrated.py` | `4decfb88357e9ad17b7fcf2b01ee3f774bc14e84829f73c6cf9e7aa9d5faa088` |
| `batch.py` | `5aa2c1d08957bd548d212cda306b03297b971bf405bfa21aa971cae9271be14b` |
| `validation_fixtures.py` | `d5753b82c69cdd46f8f07cf3f248f6dfb1a9d98cfbbbc979962fda916c437843` |
| `repair_fixtures.py` | `ac98d37ec951ec90495d711c13edfeeff6cfd83ba015041cfe5afcf2ad8b1ea6` |
| maximum-history corpus | `f0a64496c6a22a2f9181db8636e0f9e4126dd326e7986bf08ecd516475b569e1` |
| packaged Preset corpus | `126ffa770c0c5e4435bbde3faf94fb1188236d5cc577ab21732d76d29bf03e3e` |
| protected `profiler/transition.py` | `4be34ee28e43c4759f23244fd067d81850b72660fa0a0db968deb06d67122283` |
| protected `profiler/preset.py` | `27be6f997d997979c6dfc78aad0873dda355d5a7f7234c7058c4bb7c39e522ae` |

The current `BENCHMARK.md` intentionally remains the pre-retry frozen contract
and therefore still says the retry has not run. That statement is stale after
`a2`, but it is not a contradiction inside the frozen raw evidence. Update it
only as a later, separately reviewed documentation change.

## 3. Source, manifest, fixture, and retained-worker integrity

The aggregate's launcher provenance contains 414 per-file SHA entries,
including 170 installed JAXMARL Python files and 36 finalist sibling Python
files. Mechanical checks found:

- before and after launcher SHA maps are byte-for-byte equal;
- before and after launcher provenance objects are equal;
- each of seven workers has equal before/after provenance;
- every worker SHA map, Git commit, branch, dirty snapshot, JAXMARL closure,
  and candidate-sibling count equals the launcher's corresponding value;
- all 414 manifested paths still exist and all 414 current file hashes equal
  the recorded values; and
- independently rebuilding the manifest byte stream as
  `label + NUL + sha256 + newline`, sorted by label, yields
  `9a995b51a95edda94133db50b3d4d6e2d3b3aff844f8d1510bfe3a6ab5d7092c`,
  exactly the recorded manifest digest.

Immediately before this review file was created, the Git dirty snapshot had
one later addition only,
`integrated-streaming-finalist-scanner-pure-delta-review.md`; no recorded entry
had disappeared or changed. That unrelated post-run review is outside the
manifest closure and does not alter this benchmark coordinate.

The fixture contract is exactly
`{"selected_roles":["b0"],"current_envelopes":[],"historical_envelopes":[]}`.
Its independently recomputed canonical digest is
`207ce269a79d93a0b346dd4ecdcca2460aa808a682ff35b9ee31951c1acd6604`.
The retained private fixture is 551,491 bytes and rehashes to
`6440f923a5a054795669be785288d00bc241d493b2cbab43291e73e582cd31bc`,
matching the fixture worker and every non-fixture identity.

The retained worker files are:

| Sequence | Role/coordinate | Raw worker SHA-256 |
| ---: | --- | --- |
| 0 | fixture/off | `ca763eb30f5e52e4cccb4287ffc4d92cca3f7fe299b2f09aae9e7ad419254261` |
| 1 | timing/scalar B0 | `7f91476a9f968aca6705a6a75b170df5d8a8778a15044f86c6239823095f354f` |
| 2 | timing/batch homogeneous B0 width 1 | `6fc7b7fbfe96227e4f0bd320371c0ea66aa20007b10e01344022133912e7fb78` |
| 3 | parity/scalar B0 | `4d1e0d67aadf6c3d92e263305c930dd8c5207025502bf57d53b2110119bd3ddb` |
| 4 | parity/batch homogeneous B0 width 1 | `6768eb2dbfa7fddbb5904fc88935258f920da54da46b6c2867a5ad246e9cdc76` |
| 5 | protected/scalar B0 | `3d95fcf664ee2ed8d113d46ffba65222be2e73593340732996222e460a7c77d6` |
| 6 | protected/batch homogeneous B0 width 1 | `d5940742b127f817401b141d5cc16250e17f22e1989e208dbc0810ef95bd37e6` |

For all seven, the canonical retained file object exactly equals the aggregate
row after removing only the supervisor-added `launcher` record. Both coordinate
digests also recompute exactly: scalar B0
`349c9d0efbb7c7ae1c4645923425282050ff8102373462d0bd198317f1b5f527`
and batch homogeneous B0 width 1
`7b56b0aae25b8011ffc914241aeb774a9ddf07dd128e34a185535bb24af829fa`.

## 4. Nonvacuous campaign and serial ordering

The campaign has one profile, two requested coordinates, and seven actual
workers. Exact role completion is:

| Role | Planned | Attempted | Successful | Failed | Hard timeouts | Complete |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| fixture | 1 | 1 | 1 | 0 | 0 | true |
| timing | 2 | 2 | 2 | 0 | 0 | true |
| parity | 2 | 2 | 2 | 0 | 0 | true |
| protected | 2 | 2 | 2 | 0 | 0 | true |

The unique sequence is exactly fixture 0, timing 1--2, parity 3--4, protected
5--6. Thus all candidate timing completed before any comparator, and every
ordinary parity completed before protected comparison. Requested coordinates
equal timing coordinates in order, and the two attached aggregate coordinate
records are exact timing/parity/protected joins.

`worker_failure_count`, `worker_hard_timeout_count`,
`launcher_source_drift_failure_count`,
`planned_but_unattempted_role_count`, and
`total_failure_or_incompletion_count` all recompute to zero. Completion is
therefore nonvacuous; it is not an empty-plan success.

## 5. Disposable-fixture B0 authority and state evidence

The fixture consumes only Preset seed 0 through boundary 0; the maximum corpus
is correctly marked unconsumed. The selected role set is exactly B0. The empty
accepted prefix canonical digest recomputes to
`4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945`.

The selected action is 28. The authority and protected-validator masks both
mark 28 legal, and the numeric legal-action set contains it. The accepted
transition independently satisfies the recorded equations: turn 0 to 1,
archive transition count 0 to 1, actor 0 to 1 in both physical and archive
views, archived action 28, nonterminal return, and all legality, chronology,
archive-consistency, and terminal-match claims true.

The literal B0 workload and observed workload agree exactly: Preset seed 0,
boundary 0, zero historical passes, one solved root, no full rebuild, and
current `(rectangle_count, scan_cost, backend_id) = (0, 0, 0)`. Both route
observations are false, as required by the reviewed B0 schema repair.

The archive digest is unchanged. Incremental and empty-state-oracle state
digests are identical; their semantic/state projection digests are identical;
the semantic fields and retained state are exact. This closes the specific
false-positive schema failure that invalidated retained attempt `a1`.

## 6. Raw timing recomputation

Each worker compiled first, performed one recorded first post-compilation call,
then recorded two warmed whole-call samples. There were no explicit warmup
calls. Startup, input construction, host-to-device transfer, lowering,
compilation, two validation calls, parity, and protected comparison are
explicitly excluded. Whole-call latency is not divided by semantic width.

| Coordinate | First postcompile (s) | Two raw warmed samples (s) | Recomputed p50/mean (s) | Recomputed p95 (s) | Recomputed p99 (s) | Recomputed max (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| scalar B0 | 0.082939334 | 0.077852292, 0.077262167 | 0.0775572295 | 0.07782278575000001 | 0.07784639075000001 | 0.077852292 |
| serial batch homogeneous B0 width 1 | 0.088847542 | 0.083139792, 0.083497625 | 0.0833187085 | 0.08347973335000002 | 0.08349404667000002 | 0.083497625 |

The population variances independently recompute to
`8.706187890624908e-08` and `3.201111397225033e-08` seconds squared. The
width-one throughput samples recompute exactly to
`[12.844836989513423, 12.942945283944727]` and
`[12.027934830532171, 11.976388549973725]` semantic lanes per second. Their
reported p50 and minimum values also recompute exactly.

For each coordinate, the sample list cardinalities, first/warmup/measurement
attempt-success-failure counts, total call counts, deadline equations, and all
reported descriptive statistics equal independent `jq` recomputation. There
were three candidate calls per coordinate, six total, with no candidate call
failure and no first-call, warmup, or measured deadline exceedance. Every one
of the six observed calls is below both 0.5 seconds and 1.0 second.

The aggregate measurement summary also recomputes exactly: two successful
timing coordinates, zero deadline exceedances, and an observed warmed maximum
of 0.083497625 seconds. It correctly labels this as serial-reference-only and
not parallel-execution evidence.

The p95 and p99 values are only two-point linear interpolation. They are
arithmetically correct but have no useful tail-confidence interpretation.

## 7. Post-timing, scalar/batch, and protected parity

Both timing workers' two excluded validation outputs are stable and equal to
their retained validation digest. The scalar exact field map has exactly the
19 contract fields, all true. The batch map has exactly the 23 contract fields
after the separately checked downstream-slot count, all true. Timing-side and
fresh parity-side retained-state equality are true for both coordinates.

The batch parity additionally confirms exact lane order `b0`, exact scatter
contract, exact downstream slot count, and unchanged archive lanes. Both fresh
parity workers executed the candidate before the comparator and reproduced the
timing-worker digest:

- scalar: `cd8c1bc25fc43307de8cef0b1c095756606dd5c90c7b08df4accd538abaf120b`;
- batch: `3f7ee60f49ecc3c3c5a368be22ff45e1a6b72a17ad3f7ffe8d80fd0e5ff08d40`.

Both protected workers likewise executed and digest-bound the candidate first.
For both width-one coordinates, `matches`, `public_follow_violation_exact`,
`timing_worker_output_matches`, the candidate/timing digest relationships, and
the lane count are exact. Protected lowering, compilation, and execution are
separately recorded and explicitly excluded from candidate performance
evidence. Protected evidence covers the public Follow/Violation result only;
retained-state exactness comes from the timing and scalar/batch parity paths,
not from the protected public oracle.

## 8. Runtime and memory labels

All seven workers record CPU backend, one `TFRT_CPU_0` device, arm64 macOS,
eight logical CPUs, Python 3.11.15, JAX/JAXLIB 0.4.33, JAXMARL 0.1.0, and x64
disabled. Persistent compilation caching is disabled, and all seven workers
have distinct per-worker cache directories.

The scalar and batch timing workers report final process-lifetime high-water
RSS of 3,077,029,888 and 3,295,395,840 bytes. Across all serial child workers,
the maximum is 4,545,036,288 bytes, from the protected batch worker, exactly
matching the aggregate. These values are labeled process-lifetime high-water
marks, not phase deltas.

Compiler memory analysis reports buffer-assignment estimates, not observed
peak memory: temporary bytes are 127,853,800 scalar and 129,312,808 batch.
Backend allocator statistics are unavailable and explicitly labeled lifetime
allocator statistics rather than device RSS. No simultaneous process/device
peak is available. Therefore the artifact must not be used as a complete host
plus device peak-memory measurement.

The live review host reports Apple M3, 16 GB, and eight CPU cores, consistent
with the declared reference host and the artifact's generic arm64/eight-logical-
CPU record. The JSON itself does not record chip model or installed RAM, so the
exact M3/16-GB identity is contextual, not artifact-bound. A qualifying
campaign should record those hardware fields directly.

## 9. Qualification and scope limits

The artifact correctly keeps all qualification gates false:

- `hard_subsecond_gate_met=false`;
- `semantic_qualification_complete=false`;
- `parallel_execution_gate_met=false`;
- `parallel_execution_evidence=false`; and
- `parallel_width=null` for both coordinates.

It also correctly reports `canonical_campaign_requested=false`, every
canonical-completion field false, only one static profile, and
`finite_coordinate_campaign_not_a_tail_guarantee=true`. The width-one batch is
the serial compacted `lax.map` reference, not parallel lane execution.

Consequently, this smoke establishes only that B0/off compiled and ran cleanly
on the observed host, that all six observed complete calls were far below the
deadline, and that B0 scalar/batch/protected semantics and retained state met
the declared checks. It says nothing decisive about B1/B3/B18/B51/B71,
q0/qmid/q46 repairs, heterogeneous widths, widths 2/4/8, the MCVP-on static
profile, late-turn worst cases, repeated-run tails, parallel JAX execution, or
all-supported-turn subsecond behavior.

## 10. Exact disposition

**Accept `a2` into the evidence ledger as reviewed, nonqualifying smoke and B0
semantic evidence. Do not cite it as finalist approval, a subsecond guarantee,
a below-0.5-second guarantee, canonical completion, memory qualification, or
parallel-training evidence.**

The observed margin is encouraging: the worst warmed sample is about 83.5 ms
and the worst first post-compilation call is about 88.8 ms. The evidence volume
and scenario breadth are nevertheless intentionally too small to extrapolate
that margin to the project's all-supported-turn target.

## 11. Post-review immutability check

The frozen raw aggregate was rehashed after all inspection and after this
review was written:

- SHA-256: `44c39541d8d249be8ac1bc8fa48b1ed2a74918baa1f18cb80447208d6288c89b`;
- physical representation: one line, 5,045,252 bytes.

It is byte-identical to the pre-review artifact.
