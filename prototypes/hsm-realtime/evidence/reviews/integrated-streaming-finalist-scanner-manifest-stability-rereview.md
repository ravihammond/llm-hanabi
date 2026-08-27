# Integrated-streaming-finalist scanner manifest-stability rereview

Verdict: **PASS** for the exact static correction reviewed here.

This is a fresh independent static/read-only rereview of the post-REVISE
coordinate. I did not import or execute Python, pytest, JAX, the scanner, the
candidate, or any authored test. Inspection used source text and shell
path/hash checks only. I edited no scanner, candidate, protected, test, or raw
evidence file.

The first REVISE review remains byte-exact at SHA-256
`a6b6ea3a4570747ced9649d2a5e02ee71375caba9a719fdefbce2586144f2d61`.

## Exact reviewed coordinate

All requested hashes and physical line counts matched before rereview:

| File | SHA-256 | Lines |
|---|---|---:|
| `scanner_manifest.py` | `ce1c7eebe3f77a2464fed805801e95169a148da7a105cca394b921ec5610b9e2` | 361 |
| `scanner_contract.py` | `3ea086f3de549c0eefe4686595eb54638f3a0e1b2c39dd50537e955d18831244` | 729 |
| `scan_legal_action_envelope.py` | `e5fcadf45a595f45afffd1f60271f68f6a17d442fb8a6edb85ec5774c80ef302` | 982 |
| `scanner_validation.py` | `ef78ccba514758815b1e6198ac812848ece2c0b214e606553243c64d6f226f3c` | 983 |
| `test_result_validation.py` | `36e4444cd73882dd327ef37b61f1d5fa56cafbc5f968a0109b83aff5bd4bb53a` | 831 |
| `test_scanner_contract.py` | `f9a7ee99b5c96e20f55114adb05bdcaded72467e1d3193fdfb56f838d4dde905` | 345 |
| `test_scanner_safety.py` | `bc44886aede186479ebf5fa160135b087c7ebfddc9735550dd580d8e80e4efde` | 599 |
| `README.md` | `c873f819f0b02c6b487f55c63debcffe08abe3f0e3f86e745417e9694d12c1b1` | 318 |
| `schema.md` | `3e73ce227f566f69e43bfd0b20def656f489c7381480ad45a119be1b1d8c5ff8` | 244 |

Every reviewed file is below 1,000 physical lines. Static definition-span
inspection found no new or changed callable above 100 physical lines; the
largest pre-existing reviewed callables also remain within the repository
limit.

## Prior blocker closure

### 1. Exact live finder ownership: closed

`scanner_manifest.py:53-66` now resolves the finder type through its provider
module's exported qualname and rejects local, missing, non-type, and alias
exports. `finder_coordinate` at lines 140-156 requires the resolved export to
be the exact live type object.

The provider certificate is no longer a claimed `__file__` alone:

- `_finder_source` requires `module.__spec__.name` to equal the provider module;
- `_loader_identity` requires `module.__loader__ is module.__spec__.loader`;
- the loader's own type must resolve to its exact exported live type;
- file-backed `module.__file__` and `spec.origin` must resolve to the same
  regular file;
- directly code-bearing class methods, including class/static methods and
  property accessors, must resolve to that exact provider source for Python
  source/bytecode providers; and
- the record binds kind, canonical absolute path, manifest label, bytes, and
  loader identity. Built-in/frozen providers have an explicit separate shape.

This is generic and contains no `absl`/`six` allowlist.

The positive fixture no longer supplies canned false ownership.
`test_scanner_safety.py:423-428,469-514` sends the real `_FirstFinder`,
`_SecondFinder`, and `_RuntimeFinder` objects through the production
`finder_coordinate` recorder, then checks the runtime provider's actual source
path/hash and the serialized pair. The claimed-module-alias negative at lines
517-526 creates a distinct live type with the genuine export's name and
requires rejection.

### 2. Provider-byte revalidation: closed

File records now carry both an absolute resolved path and its independently
derived manifest label. `_validate_finder_record` at
`scanner_manifest.py:190-239` requires complete callbacks as a pair, resolves
the path strictly, requires its canonical absolute spelling and exact label,
and rehashes the current file bytes.

`validate_post_runtime_pair` requires those callbacks and applies them to both
the normalized pre-import resolution sequence and every retained post-import
record. Thus baseline provider bytes and runtime-added provider bytes are both
revalidated. `scanner_validation.py:800-803` passes the controller's exact
`path_label` and `sha256_file` functions; no stale call site with the old
signature remains.

The focused test at `test_scanner_safety.py:529-557` validates a canonical
temporary provider record, changes its bytes without changing the serialized
record, and requires controller-side rejection. That is independent of the raw
coordinate digest: a self-consistent JSON record no longer substitutes for
the provider bytes.

The validation happens during the worker's strict pre-handoff result check and
again after JSON handoff in the controller's `_verify_result`, before completed
progress is relayed. The README/schema accurately say "before positive relay";
they do not claim immutable-launcher attestation.

### 3. Duplicate/reorder loophole: closed

`_require_identity_extension` at `scanner_manifest.py:165-175` requires every
original object to occur by identity exactly once and requires its unique
positions to preserve order. `_is_ordered_subsequence` at lines 178-187 applies
the same exact-once/order rule to serialized records. Therefore the former
counterexample, pre `[A, B]` and post `[B, A, B]`, is rejected rather than
finding a later acceptable subsequence.

The authored negative matrix now includes removal, ordinary reorder, and the
duplicate/reorder sequence at `test_scanner_safety.py:579-590`. The authentic
growth positive still inserts one distinct runtime finder between originals,
so the stricter rule does not prohibit legitimate additive growth.

## Digest, normalization, and controller path

The correction preserves the sound parts of the prior implementation:

- both pre and raw post coordinates are authenticated before comparison;
- roles and invocation remain exact;
- every non-resolution coordinate field and every non-meta-path resolution
  field is compared;
- the resolution field set is closed rather than forward-ignored;
- the raw post finder sequence is deep-copied into
  `post_import_resolution_observation` with its original coordinate digest;
- only `python_resolution.meta_path` is replaced by the sealed pre-import
  sequence;
- the normalized coordinate is recomputed and must equal the supervisor's
  pre-import digest; and
- serialized validation deep-copies the normalized coordinate, restores the
  retained raw finder sequence, and recomputes the unnormalized digest.

The source-record additions are JSON-native scalars. Validators compare key
sets/maps without depending on insertion order, while coordinate digests use
canonical `sort_keys=True` JSON. The frozen synthetic result fixture now has
the expanded loader/source shape, and all calls to
`validate_post_runtime_pair` supply the new path/hash callbacks. The existing
private controller checkpoint test writes compact sorted JSON and rereads it;
no static round-trip or key-sorting inconsistency was found.

## Installed-environment compatibility audit

The repository virtual environment declares CPython 3.11. Static inspection
of its startup `.pth` files and installed provider sources found no expected
incompatibility with the new gate:

| Provider source | Static compatibility | SHA-256 |
|---|---|---|
| `_virtualenv.py` | `_Finder` is exported; its finder methods are in this file; loaded by `_virtualenv.pth` | `cfb3db86aaa53bb62b5ff764970bec2d71c9228590a0ebec57f6ec926cc0bf1a` |
| `_distutils_hack/__init__.py` | `DistutilsMetaFinder` is exported; its direct methods are in this file; loaded by `distutils-precedence.pth` | `df81e6bcba34ee3e3952f776551fb669143b9490fdd6c4caeb32609f97e985b4` |
| `_pytest/assertion/rewrite.py` | `AssertionRewritingHook` is an exported loader type; rewritten test code retains the source filename | `376adab93672026552858ffaca009cbef553f082f2e4dee87ace75e7966d4b10` |
| `absl/flags/_flagvalues.py` | `ReloadDetector` is exported and defines `__init__`/`find_spec` in this file | `42a08c4f11c825dc2a630958859efa9ee5f3b0942d176d114f3abec744bfb4f8` |
| `six.py` | `_SixMetaPathImporter` is exported and its finder/loader methods are in this file | `c51c91f703d3d4b3696c923cb5fec213e05e75d9215393befac7f2fa6a3904df` |

The ordinary file-backed modules use Python's exported `SourceFileLoader`; the
default built-in/frozen finders and their `FrozenImporter` loader are exported
interpreter types. On this static evidence the two observed additions that
caused B0 attempt `a2` are structurally compatible with the generic rule.
Actual live module/spec/loader identity remains, correctly, a runtime gate and
is not claimed as executed evidence here.

## Documentation and evidence boundary

`README.md` and `schema.md` accurately describe exact-once identity/order,
exported type and loader identity, provider path/label/hash binding, controller
rehashing, normalization, and the retained raw digest. They retain the two
external B0 artifacts as failed diagnostics with no positive evidence and say
the correction is unexecuted. The correction does not upgrade scanner,
semantic, protected-parity, or latency evidence.

## Standards axis

No documented repository-standard violation was found. The new helpers have
Google-style docstrings, non-obvious trust checks are named/commented, the
standard-library-only boundary remains intact, and source/callable sizes remain
within limits. The trust logic is concentrated in `scanner_manifest.py` rather
than duplicated between worker and controller; callbacks supply only the
environment-specific path/hash operations.

## Final assessment

The three prior REVISE blockers are closed at this exact coordinate. I found no
new static correctness, provenance, JSON-roundtrip, role/invocation, call-site,
documentation, or size blocker. Verdict: **PASS** for advancing to the
separately authorized pure/static test stage. This PASS is not a test result
and does not authorize or imply JAX/scanner execution by this reviewer.
