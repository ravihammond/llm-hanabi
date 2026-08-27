# Mechanical review: parallel batch v2 compact optimized HLO recapture

Date: 2026-08-27 (Europe/London)

## Decision

**COMPACT OPTIMIZED-HLO RECAPTURE PASS AT N=16 / C=8 / S=2 / MCVP-OFF
B0.**

The one authorized fresh CPU process reproduced the prior optimized module at
exactly 697,409,662 UTF-8 bytes/characters, retained its SHA-256, and closed
the fields lost to console truncation in the earlier compiler review. The
compact artifact contains exact instruction, name-digest, source-site,
legacy-marker, selected-shape, and leading-N-shape censuses. It contains no
raw HLO and records zero calls of the candidate executable.

This upgrades the earlier **OPTIMIZED-HLO STRUCTURE PARTIAL PASS / COMPACT
RECAPTURE REQUIRED** disposition to an optimized-HLO structure pass for this
single compile-only coordinate. It does not add candidate correctness,
runtime peak-memory, useful-concurrency, first-call, warmed-latency, tail, or
other-coordinate evidence.

## Evidence identity

The one-line compact JSON is:

`evidence/raw-results/parallel-v2-n16-c8-s2-b0-off-hlo-compact.json`

| Artifact fact | Value |
| --- | --- |
| compact JSON SHA-256 | `8a6c7906368acb1f633a16e654e2fb4d13ce0c8df8b0ef1762a39be8cf3a282c` |
| compact JSON physical lines / bytes | 1 / 457,285 |
| schema / status | `parallel-v2-hlo-compact-v1` / `CAPTURED_COMPILE_ONLY_ZERO_EXECUTION` |
| optimized-HLO SHA-256 | `76bc30d7248ce2e57f6eb1c229dc8831601df229137bae27f1ba1345df18a2d4` |
| optimized-HLO characters / UTF-8 bytes | 697,409,662 / 697,409,662 |
| optimized-HLO lines / parsed instructions | 413,678 / 372,597 |
| instructions with `op_name` metadata | 218,357 |

The raw hash was recomputed after the process exited. A `jq -e` mechanical
audit then required the coordinate, frozen hashes, HLO size, opcode/name
counts, rolling signature, selected heavy shapes, legacy zeros, and
zero-execution assertions recorded below. The audit passed.

## Frozen source and exact fixture

Hashes before and after lower/compile/HLO inspection were identical for the
six v2 runtime modules, test support, and the exact core test that authored the
fixture:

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

Importing the support module also reverified all twelve of its pinned runtime,
scalar/serial, trusted, authority, repair, and edge dependencies. Their actual
hash map exactly equals `support.EXPECTED_HASHES` and is retained in the raw
artifact.

The process reconstructed the authored fixture rather than synthesizing an
abstract shape:

- B0 seeds 0 through 7, repeated once in the same order;
- selected actions
  `28,28,9,43,43,28,43,28,28,28,9,43,43,28,43,28`;
- active mask `True x9, False x7`;
- `N=16`, `C=8`, `S=2`, `Kr=8`, `Ka/Kp=2/1`, and `Kca/Kcp=2/1`;
- MCVP disabled; and
- 71 input leaves and 6,380,896 logical input bytes.

The deterministic fixture-pytree digest is
`1b544685a70d051fc719b1af1f07587aa619db85ab9badc22369dbf6b80cd71e`.
The raw artifact specifies the digest algorithm and retains separate incoming,
selected-action, and active-mask hashes.

## Exact instruction and site census

The optimized executable contains exactly:

| Opcode | Instructions | Sorted-name SHA-256 |
| --- | ---: | --- |
| `while` | 1,300 | `ac15433c91be814440d2f02c091a3bf42e7a4dae72d72fb8a4d8c606de17addd` |
| `conditional` | 21 | `d6a5d45011d14341785056d2a8f2c389b003a42828381fac89e88ad7bebd405e` |
| `select` | 23,196 | `39db3100f6bf5a39e24c0b270f717acb3f55b580591bee9376df6d606219a747` |

The raw artifact retains all 1,300 while records and all 21 conditional
records with instruction name, normalized source site when present, and a
SHA-256 of the complete instruction line. It retains the exact sorted-name
digest for the much larger select set. Its complete `opcode_by_source_file`
and `opcode_by_source_site` tables sum exactly to the three global counts.

The 21 conditionals have the same complete placement found in the partial
capture:

| Source guard | Count |
| --- | ---: |
| accepted-history guards, `accepted_history.py:112` | 2 |
| current scalar/axis/pair, `parallel_batch_v2_current.py:244/250/258` | 3 |
| historical axis, `parallel_batch_v2_history.py:193` | 1 |
| four historical pair buckets, history line 204 | 4 |
| Source assembly, history line 302 | 2 |
| positive-history branch, history line 530 | 1 |
| Source-graph guards, `source_graph.py:433` | 4 |
| early-game guards, `early_game.py:115` | 4 |

The retained named-site projection additionally covers chronology ordinary,
full, and exact compaction; semantic compaction; history axis/pair
compaction; Source assembly and second-pass loops; positive-history routing;
and current scalar/axis/pair worklists. XLA attributes several loop
instructions to the corresponding `jnp.nonzero` compaction line rather than
the later `lax.while_loop` call line. Zero rows for those later source lines
therefore do not mean that the loop disappeared; the complete source-site
table and instruction records are authoritative.

## Rolled outer schedule

Exactly one of all 1,300 optimized while records contains a `pred[2,8]` typed
shape. It is `%while.20513`, with 36 such textual occurrences and complete
instruction-line SHA-256
`0a31a28fb36cd05a2c190de9a6741083a9cb45a860e32a9a889ee0bbee9407e3`.
This independently reproduces the earlier retained tail showing two scan
iterations by eight lanes, rather than an N=16 heavy semantic kernel.

The instruction carries no `source_file` metadata. Consequently the raw
artifact's convenience `outer_rolled_while_records` field, which requires both
`parallel_batch_v2.py:280` metadata and a while opcode, is empty. This is an
attribution-filter result, not missing evidence: the unfiltered all-while
census retains `%while.20513`, its exact name, `[2,8]` evidence, and line hash.

## Heavy-shape census

Selected exact textual shape counts are:

| Role | Signature | Count |
| --- | --- | ---: |
| forbidden N-wide history descriptor | `pred[16,72,42,4]` | 0 |
| forbidden N-wide history Source words | `u32[16,72,12208]` | 0 |
| forbidden N-wide history dense pair join | `s32[16,5,625,625]` | 0 |
| forbidden N-wide current dense pair join | `s32[16,36,625,625]` | 0 |
| expected S-wide history descriptor | `pred[2,72,42,4]` | 10 |
| expected S-wide history/Source storage | `u32[2,72,12208]` | 1,729 |
| expected S-wide homogeneous history result | `u32[2,5,12208]` | 91 |
| expected S-wide history/current axis tile | `u32[2,36,128]` | 85 |
| absent S-wide history dense pair join | `s32[2,5,625,625]` | 0 |
| retained scalar history pair join | `s32[5,625,625]` | 28 |
| absent S-wide current dense pair join | `s32[2,36,625,625]` | 0 |
| retained scalar current pair join | `s32[36,625,625]` | 7 |
| absent full-family-by-Source tensor | `u32[2,72,5,12208]` | 0 |
| retained scalar Source value | `u32[72,12208]` | 769 |

Both checked current pair operand spellings, `s8[36,180,625]` and its
S-leading variant, have zero exact occurrences, as in the earlier capture.
The retained scalar joined result is the stronger proof that the scalar-width
current pair branch remains present.

The complete leading-N census declares an inclusive 65,536-logical-byte
threshold and reports every normalized typed shape with a non-parameter,
non-ROOT instruction occurrence. It contains ten shapes only:

```text
pred[16,5,73,50] pred[16,89,50] pred[16,90,50] s8[16,90,50]
u32[16,5,73,50] u32[16,5,73,5] u32[16,73,50]
u32[16,90,5,50] u32[16,90,50] u8[16,90,50]
```

These are retained archive/state-shaped 73/89/90-boundary values. There is no
N-leading 72-by-12,208 Source shape, 72-by-42-by-4 descriptor shape, or dense
history/current pair-join shape in the complete above-threshold census. This
closes the previously truncated leading-shape question at the inspected
coordinate; it is a textual HLO census, not simultaneous-live buffer
allocation evidence.

## Legacy-path and conditional-to-select checks

Exact raw-HLO counts are zero for:

- `compile_chronological_knowledge_retained_batch`;
- `evaluate_selected_action_batch`;
- the rejected `parallel_batch.py` source filename; and
- the prose marker `retained chronology batch`.

The intended `parallel_batch_v2.py` source filename occurs 1,235 times. No
optimized `op_name` contains either `batch` or `Batch`, and the exact legacy
substrings are also absent from all `op_name` values.

The global select count is now retained rather than inferred: 23,196. The 21
relevant conditional instructions also survive at their exact sites. Thus XLA
does use selects extensively in the semantic program, but it did not transform
the reviewed heterogeneous history/current guards wholesale into select-only
outer-lane work. This does not claim that every select is cheap or that another
backend will preserve the same lowering.

## Compiler memory and process boundary

The compact recapture reproduces the previous compiler allocation exactly:

| Compiler field | Bytes |
| --- | ---: |
| arguments | 6,380,896 |
| outputs | 6,382,668 |
| aliases | 0 |
| temporaries | 164,737,376 |
| generated code | 19,407,584 |

Lowering took 9.927973 seconds and compilation took 56.043220 seconds. These
are explicitly diagnostic walls, not first-call or warmed selected-action
latency. Process-lifetime high-water RSS was 4,416,471,040 bytes (4,211.875
MiB), including imports, fixture construction, lowering, compilation,
compiler state, the 665-MiB optimized-HLO string, and compact parsing. It is
not executable peak memory. XLA `memory_analysis()` is buffer assignment, not
an observed process/device peak.

Exactly one command was used for the recapture:

```text
JAX_PLATFORMS=cpu uv run python -
```

It ran JAX/jaxlib 0.4.33 on `TFRT_CPU_0`, Darwin arm64, and exited zero. Its
recorded operations are only `jit.lower`, `lowered.compile`,
`memory_analysis`, `compiled.as_text`, and compact in-memory parsing. The
compiled executable was never invoked, candidate public execution calls and
selected-action candidate evaluations are both zero, pytest was not used, and
raw HLO was neither printed nor saved.

## Remaining qualification

This compact artifact closes only the missing optimized-HLO summary gate for
the frozen N=16/off/B0 compile. It must be combined with independent semantic
correctness and schedule-counter evidence. Runtime/process peak measurement,
other profiles and turn roles, true simultaneous-game timing, warmups, tail
distributions, deadline qualification, and the declared sub-second latency
goal remain separate gates.
