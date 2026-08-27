# Integrated-streaming-finalist scanner manifest-stability review

Verdict: **REVISE**.

This was an independent static/read-only review of the exact manifest-stability
correction. I did not import or execute Python, pytest, JAX, the scanner, or the
candidate. I used only source inspection and shell text/hash checks. No
scanner, candidate, protected, test, or raw-evidence file was edited.

## Reviewed coordinate

Every authored file matched the requested SHA-256 before review:

| File | SHA-256 | Lines |
|---|---|---:|
| `scanner_manifest.py` | `1b0f2baed8c14e923852219cba178e325123a08a8feff820ab4f72d5d9f7babd` | 251 |
| `scanner_contract.py` | `3ea086f3de549c0eefe4686595eb54638f3a0e1b2c39dd50537e955d18831244` | 729 |
| `scan_legal_action_envelope.py` | `e5fcadf45a595f45afffd1f60271f68f6a17d442fb8a6edb85ec5774c80ef302` | 982 |
| `scanner_validation.py` | `5dce0605f16cf069a87a5290f85819cca72238f22fb5dd45959aefad651ed2f6` | 982 |
| `test_result_validation.py` | `47d2b948680b5af8978aee14025df36f627898f9f3b32bbb70b36e457176456f` | 827 |
| `test_scanner_contract.py` | `f9a7ee99b5c96e20f55114adb05bdcaded72467e1d3193fdfb56f838d4dde905` | 345 |
| `test_scanner_safety.py` | `c31b7d2e7c051831b805707f6b1516a6199a11bf1c4be7bfbddd3e41a1907104` | 535 |
| `README.md` | `2bb9c4e64f887202a9b486a019c9c3b85e76058bf83220bb10733aa9d6594303` | 305 |
| `schema.md` | `d3343b67d9d758f99d9ec6d0d797d565ce716bb562e42e3bc1c5b818e1de4209` | 240 |

All reviewed files are below 1,000 physical lines. Static function-span
inspection found no reviewed callable above 100 physical lines.

## Spec findings

### 1. Blocker: an added finder is not proven to be owned by its claimed source

`scanner_manifest.py:53-89` derives `module` and `qualname` from the finder
type, looks up `sys.modules[module]`, and hashes that module's claimed
`__file__` (or accepts its claimed built-in/frozen origin). It never proves
that resolving `qualname` from that module yields the exact live finder type.
It also does not prove that an arbitrary `sys.modules` object genuinely owns
the claimed file/origin.

Consequently, a dynamically created finder type can set `__module__` and
`__qualname__` to a loaded, file-backed or frozen module and be serialized as
if that module defined it. An injected module object can likewise claim an
unrelated existing file or a `frozen` origin. The record is then accepted by
`_validate_finder_record`, retained in the observation, and normalized away
from the authenticated pre-import coordinate. This does not meet the required
generic but sound source/ownership grounding.

The purported positive coverage demonstrates the gap rather than closing it.
`test_scanner_safety.py:404-405` defines `_RuntimeFinder` in the test module,
while `test_scanner_safety.py:408-414,471-485` serializes it as
`synthetic.finders._RuntimeFinder` with a frozen origin. `_guard_fixture`
monkeypatches `build_manifest` to return that canned record, so the positive
test never calls `finder_coordinate`, never hashes the actual provider, and
accepts a live/serialized ownership mismatch.

Required correction: resolve the recorded qualname through the exact provider
module and require object identity with the live finder type; reject local or
unresolvable ownership. File-backed modules should also have mutually
consistent module/spec/loader ownership, and built-in/frozen claims should be
validated against actual interpreter-owned specs. This remains generic and
does not require an `absl`/`six` allowlist. Replace the canned positive with a
real temporary file-backed provider and add forged-module, forged-qualname,
and forged-frozen-origin negatives.

### 2. Blocker: the controller authenticates the raw record, not the added provider bytes

`scanner_manifest.py:119-140` validates only the shape of a serialized finder
source and the lexical form of its SHA-256. `validate_post_runtime_pair` at
lines 224-251 recomputes the unnormalized coordinate digest, but that proves
only that the claimed path/hash record was not changed independently of the
claimed digest. It does not recompute the hash of the source path.

Added-provider files are not part of the pre-import `executable_files`
coordinate, and normalization deliberately restores the pre-import
`meta_path`. Therefore neither the normalized coordinate nor the controller's
post-worker/pre-replace manifests bind the actual bytes behind a newly added
finder record. A self-consistent forged record, or provider bytes changed
between worker observation and controller publication, survives the pure
controller validator.

Required correction: at controller validation and again before publication,
resolve every file-backed post-import finder source label and recompute its
bytes, or promote those providers into an equivalently revalidated manifest
partition. Add negatives for wrong source digest, source replacement, missing
source, and an unnormalized-coordinate digest recomputed over a false source
claim. The raw-coordinate digest test should be separate from the source-byte
test.

### 3. The original-object order check has a duplicate-identity loophole

`_require_identity_extension` at `scanner_manifest.py:98-106` tests only
whether the original tuple is an ordered subsequence of the final tuple. For a
baseline `[A, B]`, a final list `[B, A, B]` passes: the later `A, B` is the
accepted subsequence even though the same original `B` object has also moved
ahead of `A`. `_is_ordered_subsequence` has the analogous serialized-record
loophole.

The authored negatives cover `[B]` and `[B, A]`, but not duplicated original
objects or equivalent duplicated records. Filter the post list by identity
against the original object set and require one occurrence of each in exact
order; explicitly reject duplicate occurrences of an original identity. Add
`[B, A, B]`, `[A, A, B]`, and serialized duplicate-record adversaries.

### 4. Serialized post-observation tampering lacks direct negative coverage

The implementation's raw digest reconstruction at
`scanner_manifest.py:248-251` is structurally correct: it deep-copies the
normalized coordinate, restores the observed meta-path, and hashes canonical
JSON. However, no authored test independently mutates the observed finder
sequence, source record, or `unnormalized_coordinate_sha256` and calls
`validate_post_runtime_pair`. The only direct pair call is on the positive
fixture. Add focused serialized-pair negatives so a later aliasing or digest
regression is caught without relying on the live guard to fail first.

## Requirements that pass static inspection

- `prepare_post_runtime_guard` captures the worker pre-import manifest,
  authenticates its digest against the supervisor coordinate, seals a deep
  copy, captures the original finder objects, and returns a zero-input finish
  closure. The caller cannot inject a replacement baseline into that seam, and
  mutation of the returned baseline is detected.
- `_normalize_post_manifest` authenticates both manifests, requires exact
  worker roles and invocation equality, compares every non-resolution
  coordinate field, and compares every non-meta-path resolution field. The
  resolution shape is closed, so a newly introduced field cannot be silently
  ignored.
- The normalized post coordinate is recomputed and required to equal the
  pre-import coordinate. The complete observed meta-path and raw coordinate
  digest are retained rather than discarded.
- The worker obtains the sealed finish closure before runtime imports, invokes
  it after the scan, and runs imported-module ownership checks both before and
  after scanning. Positive result validation checks the pre/post roles,
  invocation pair, normalized coordinate, owner maps, and supervisor coordinate.
- The synthetic result/progress/controller fixtures use canonical sorted-key
  digests and map equality rather than relying on JSON object insertion order.
  The private-checkpoint relay test actually writes and rereads sorted JSON;
  no static key-order inconsistency was found.
- There is no hardcoded `absl` or `six` allowlist in the correction.

Those passes do not offset the source-ownership blockers: the correction's
purpose is to accept runtime finder growth only when it is genuinely grounded.

## External failed artifacts and documentation

The four external files exist and match the documented hashes:

| Artifact | SHA-256 |
|---|---|
| `/private/tmp/hsm-streaming-finalist-legal-b0-a1.json` | `8129644e6c7a8f3a5d882ec7b498c53be0f21016ca1821dcf1166a48522343d4` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a1.json.progress.json` | `cc47faa3ce3bf00c577bddf0da5f11198dc4ce0d988baa222752241589714aa7` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a2.json` | `9e10f1458f8edc8306c9fb5331be52efd2122607feb6679c836a4447928cf0e8` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a2.json.progress.json` | `c329ffc36e6e43d04107a588085e29c73042c3412a0edeb1b862f34571ca3811` |

Shell text inspection confirms both results are
`FAILED_DIAGNOSTIC_NO_POSITIVE_EVIDENCE`, both failures identify
`post_scan_manifest`, and all positive/maxima/summary/game result slots in the
failure envelopes are null. Both progress files retain 27 completed legal
alternatives, 53 completed boundaries, a completed-game list, and zero pending
games. `README.md:180-207` accurately keeps both attempts external, failed,
and non-positive. It does not upgrade either artifact.

The README/schema claim that every accepted added finder is source-grounded is
currently too strong because of findings 1 and 2. The failed/no-positive
classification itself is accurate.

## Standards axis

The correction follows the repository's `uv`/static-test documentation,
Google-style docstrings, comment guidance, and physical-size limits. No
protected or production source is changed. The main design smell is duplicated
trust logic: live finder provenance is created in `finder_coordinate`, while
serialized provenance is validated only as shape/digest text in
`_validate_finder_record`. A single ownership certificate validator that can
perform live identity/source checks and controller byte revalidation would
make the trust boundary easier to audit.

## Final assessment

The stable-field comparison, sealed zero-input baseline, normalized/raw digest
construction, role/invocation checks, imported-owner preservation, JSON
key-order handling, and failed-artifact documentation are materially improved
and statically coherent. The exact correction must nevertheless remain
**REVISE** until added finders are proven to be the actual types owned by the
recorded modules and their recorded source bytes are independently revalidated.
The current positive test must not be treated as evidence of that property.
