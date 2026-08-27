# Independent review: parallel batch v2 HLO attempt

Date: 2026-08-27 (Europe/London)

## Decision

**INCONCLUSIVE / HLO GATE UNRUN.** The one authorized fresh JAX process
stopped before it imported the v2 support module, constructed the N=16
fixture, lowered the public program, compiled it, or queried HLO or compiler
memory. The failure was a reviewer-harness module-path defect, not a candidate
runtime failure. It adds no HLO, buffer, memory, correctness, latency, or
parallel-execution evidence.

I did not retry. No candidate, test, protected, or authority file was edited.

## Attempt boundary

The intended coordinate exactly mirrored
`test_width_sixteen_outer_scan_keeps_compiler_counts_equal_to_live_lanes`:

- outer width `N=16`, lane chunk `C=8`, semantic width `S=2`;
- repair width `Kr=8`, history axis/pair widths `2/1`, and current axis/pair
  widths `2/1`;
- MCVP disabled;
- authentic B0 seeds 0 through 7 repeated once; and
- nine active lanes followed by seven inactive lanes.

The harness was written to call `support.program(16, False).lower(...)`, then
`compile()`, `memory_analysis()`, and `compiled.as_text()`. It contained no
call of the compiled candidate. The process never reached any of those lines.

Exactly one command in the authorized JAX window was started:

```text
uv run python -
```

The tool observed exit code 1 after about 0.247 seconds. Its complete output
was:

```text
Traceback (most recent call last):
  File "<stdin>", line 39, in <module>
ModuleNotFoundError: No module named 'parallel_batch_v2_test_support'
```

The script imported `jax`, `jax.numpy`, and `jaxlib` immediately before this
failure, but it did not import a candidate module or initialize the fixture.
There was therefore no candidate selected-action execution, lower/compile
wall, executable, optimized HLO, `memory_analysis()` result, or raw HLO
artifact.

## Cause and safe correction

The standalone process ran from the repository root. The authored test imports
`parallel_batch_v2_test_support` by its short module name; pytest normally puts
the test file's directory on the import path, while a root-level stdin script
does not. The inspection harness needed to insert
`prototypes/hsm-realtime/candidates/integrated-streaming-finalist` into
`sys.path` before that import, or load the support file explicitly through
`importlib`.

That correction is confined to a future inspection harness. No repository
source change is warranted. Because the authorization allowed exactly one
fresh process and required stopping on error, this review does not execute the
corrected command.

## Frozen coordinate

Shell SHA-256 checks immediately before and after the failed process matched:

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

The inspected prior reviews also remained at their frozen hashes:

- static rereview: `1ac4dd00a215ce72220edc778c57b732a1c740961035e31055c962cc9efdb13a`;
- evidence rereview: `f3850ce1ec601b89d51e3130d833aad0b644ac7e79c83dea06aa4b077bb03537`.

All eight assigned runtime/support/test files are below 1,000 physical lines.
No protected production source was touched.

## Unresolved HLO questions

Every requested compiler question remains **unmeasured**:

| Inspection gate | Result |
| --- | --- |
| compiler argument/output/temporary/code/alias bytes | unrun |
| optimized outer `C` scan/while | unrun |
| compact ordinary/full chronology and `Kr` loops | unrun |
| semantic-group and live materialization loops | unrun |
| historical axis/pair loops | unrun |
| Source 72-transition and optional second-pass placement | unrun |
| current scalar/axis/pair loops | unrun |
| hidden outer-`N` heavy tensors | unrun |
| full-`S` padded factor or Source work | unrun |
| retained legacy `compile_*_batch` path | unrun |
| heterogeneous `vmap(cond)` conversion to `select` | unrun |

The separately reported N=16 correctness-node pass is not changed by this
procedural failure, but it cannot be relabelled as optimized-HLO or memory
evidence. A newly authorized isolated process must repeat this inspection with
the corrected import path before the HLO gate can receive a verdict.
