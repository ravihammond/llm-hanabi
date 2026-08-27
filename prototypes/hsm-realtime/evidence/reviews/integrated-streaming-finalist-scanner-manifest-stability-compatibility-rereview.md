# Integrated-streaming-finalist scanner manifest-stability compatibility rereview

Verdict: **PASS** for the exact static coordinate reviewed here.

This was a fresh independent static/read-only compatibility rereview. I did
not run or import Python, pytest, JAX, the scanner, the candidate, or any
authored test. I used source-text inspection and shell path/hash/text checks
only. I edited no scanner, test, documentation, candidate, protected, or raw
evidence file.

The prior REVISE and PASS reviews remain byte-exact at SHA-256
`a6b6ea3a4570747ced9649d2a5e02ee71375caba9a719fdefbce2586144f2d61`
and
`18d9a62e281dfa47758d125c10c1f387c87fb4417deadb556a0aac7d8d79a328`,
respectively.

## Exact reviewed coordinate

All final requested hashes and physical line counts matched before review:

| File | SHA-256 | Lines |
|---|---|---:|
| `scanner_manifest.py` | `598d2e71e4380803c90859b4c565e54b9e5d01e980b17513a733383199399860` | 590 |
| `scanner_contract.py` | `3ea086f3de549c0eefe4686595eb54638f3a0e1b2c39dd50537e955d18831244` | 729 |
| `scan_legal_action_envelope.py` | `e5fcadf45a595f45afffd1f60271f68f6a17d442fb8a6edb85ec5774c80ef302` | 982 |
| `scanner_validation.py` | `ef78ccba514758815b1e6198ac812848ece2c0b214e606553243c64d6f226f3c` | 983 |
| `test_result_validation.py` | `ff65674e46ceeebaf922ef907942ed15a137a0bbbe0ee084e43e8a66d0f348bb` | 828 |
| `test_scanner_contract.py` | `f9a7ee99b5c96e20f55114adb05bdcaded72467e1d3193fdfb56f838d4dde905` | 345 |
| `test_scanner_safety.py` | `1db78c8eb696f3b2f76c2173dcd3d11aa97102fa894a07ff6eafa7efd97d5d69` | 770 |
| `README.md` | `a7113764404a2be9703552562c1e0d9030dedbd4d0c3e60bc59dd5c01b9f08b4` | 339 |
| `schema.md` | `fd6f2f89a68a75ca68020e900216c218d4a61cd6d6da4930b5fca94dfb55e3fd` | 256 |

Every reviewed file is below 1,000 physical lines. Static definition-span
inspection found every reviewed Python callable at or below 100 physical
lines, including all newly added manifest helpers and tests.

## Frozen-code compatibility correction

The reported compatibility failure is addressed at the actual seam rather
than by weakening file ownership. Static inspection of installed pytest source
confirms that `_pytest.assertion.rewrite.AssertionRewritingHook` defines its
ordinary methods in `_pytest/assertion/rewrite.py` but assigns
`_find_spec = importlib.machinery.PathFinder.find_spec`. The borrowed callable
therefore legitimately has the exact interpreter filename
`<frozen importlib._bootstrap_external>`, module
`_frozen_importlib_external`, and qualname `PathFinder.find_spec` while the
finder provider itself remains file-backed.

`scanner_manifest.py` now treats those two owners separately:

- ordinary code filenames are resolved as filesystem owners, and any such
  owner outside the exact provider path is rejected for every file-backed
  provider;
- Python file providers must still have nonempty provider-owned method code;
- only exact module-shaped `built-in`/`frozen` pseudo filenames enter the
  interpreter-code path;
- classmethod and staticmethod descriptors are unwrapped before both code and
  callable provenance resolution;
- the pseudo-filename code object must be the identical code object of an
  exported live callable;
- its loaded module must have the matching `built-in`/`frozen` spec origin and
  exact spec name; and
- module/spec loader identity and the loader's exported live type are bound in
  the record and revalidated.

This accepts pytest's real borrowed `PathFinder.find_spec` without converting
its sentinel into a fake repository path. It still rejects arbitrary and
exact-looking compiled pseudo filenames, a mismatched live export, and an
extra filesystem code owner. No provider-name allowlist for pytest, absl, or
six appears in the implementation.

## Serialized owner and controller grounding

The controller no longer validates an observed addition as source-shaped text
alone. With path/hash callbacks present, every serialized finder follows one
of two fail-closed paths:

1. If its provider module is live, the controller resolves the exact exported
   finder type and recomputes the complete module/spec/loader/source/code-owner
   record. The serialized record must equal that recomputation exactly.
2. If the module is absent, only a file-backed `.py` provider is allowed. Its
   canonical absolute path and label are checked, its current bytes are
   rehashed, its claimed module path must be derivable from the authenticated
   pre-import `sys.path`, its loader must be the exported standard
   `_frozen_importlib_external.SourceFileLoader`, and its claimed qualname must
   identify one unique AST class definition containing `find_spec` or
   `find_module`. This fallback rejects interpreter-code borrowing because no
   live class is available to relate that borrow to.

The enclosing finder record is preserved while its interpreter subrecords are
validated; the final `code_record` loop variable cannot substitute a callable
subrecord for the finder-level live-owner check. Consequently a name-only fake
frozen addition, arbitrary module/qualname/loader substitution, unrelated
rehashed file, or mutated provider bytes does not survive controller
validation. Both the normalized baseline list and the retained observed list
receive the authenticated `sys_path` and path/hash callbacks.

Static inspection of the installed sources supports compatibility with the
two authentic runtime additions:

| Provider source | Relevant shape | SHA-256 |
|---|---|---|
| `absl/flags/_flagvalues.py` | exported top-level `ReloadDetector`; direct `find_spec`; ordinary source module path | `42a08c4f11c825dc2a630958859efa9ee5f3b0942d176d114f3abec744bfb4f8` |
| `six.py` | exported top-level `_SixMetaPathImporter`; direct finder/loader methods; ordinary source module path | `c51c91f703d3d4b3696c923cb5fec213e05e75d9215393befac7f2fa6a3904df` |

Both files sit at their dotted module paths beneath the authenticated virtual
environment site-packages entry, contain the claimed class and a direct finder
method, have no borrowed interpreter-code owner in those classes, and are
ordinarily resolved by `SourceFileLoader`. The installed pytest provider
source inspected for the live-record path has SHA-256
`376adab93672026552858ffaca009cbef553f082f2e4dee87ace75e7966d4b10`.
Actual module/spec object identity remains a runtime gate; this review does
not claim it was executed.

## Stability, normalization, and test coherence

The compatibility work preserves the earlier manifest-stability guarantees:

- the supervisor coordinate must equal the worker pre-import coordinate before
  runtime imports;
- the captured baseline is privately deep-copied, the returned baseline is
  checked for mutation, and the finishing closure accepts no caller baseline;
- every original finder object must remain exactly once and in relative order;
  serialized records apply the same exact-once/order rule;
- roles and invocation remain exact;
- every non-Python-resolution coordinate field and every non-meta-path
  resolution field is compared, with a closed resolution-field set;
- the complete raw post-import finder sequence and original raw coordinate
  digest are retained under `post_import_resolution_observation`;
- only the authenticated additive meta-path difference is normalized, and the
  recomputed normalized coordinate must equal the pre-import digest; and
- the controller reconstructs the raw coordinate from the normalized
  coordinate plus the retained sequence and checks its canonical digest.

The source records are JSON-native. Canonical digests use sorted-key compact
JSON, while validators use exact key sets and mapping equality, so serialization
order does not alter the coordinate. The synthetic result fixture now obtains
the real production `BuiltinImporter` record rather than a canned incomplete
frozen record. The focused tests cover the real pytest positive, legitimate
file-backed growth, arbitrary/exact-looking pseudo filenames, extra file
owners, interpreter-field mutations, fake frozen additions, unloaded
module/qualname/loader mutations, provider-byte replacement, every stable
resolution field, removal/reorder/duplicate identity, and returned-baseline
substitution. No likely pure-test call-site or fixture-shape mismatch remained
on static inspection.

## Evidence and documentation boundary

The two external B0 result/progress pairs remain present and matched their
documented hashes:

| Artifact | SHA-256 |
|---|---|
| `/private/tmp/hsm-streaming-finalist-legal-b0-a1.json` | `8129644e6c7a8f3a5d882ec7b498c53be0f21016ca1821dcf1166a48522343d4` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a1.json.progress.json` | `cc47faa3ce3bf00c577bddf0da5f11198dc4ce0d988baa222752241589714aa7` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a2.json` | `9e10f1458f8edc8306c9fb5331be52efd2122607feb6679c836a4447928cf0e8` |
| `/private/tmp/hsm-streaming-finalist-legal-b0-a2.json.progress.json` | `c329ffc36e6e43d04107a588085e29c73042c3412a0edeb1b862f34571ca3811` |

README documentation accurately keeps both attempts external, failed at
`post_scan_manifest`, and non-positive. It also accurately records the later
compatibility diagnostic: the focused new selection completed 13/13, the full
`test_scanner_safety.py` run then produced two failures at
`python_resolution_coordinate()` from the one pytest borrowed-frozen-method
cause, and that diagnostic is failed compatibility evidence rather than
scanner-positive evidence. It does not claim an authentic scan of the present
correction.

## Standards and final assessment

The correction remains standard-library-only, uses Google-style docstrings,
keeps the trust logic in the dedicated manifest helper, and stays within the
repository size limits. Documentation describes the implemented live-owner
and constrained unloaded-source branches without upgrading failed evidence.

I found no remaining static correctness, source-grounding, compatibility,
normalization, raw-digest, JSON-roundtrip, role/invocation, test-fixture,
documentation, or size blocker at this exact coordinate. Verdict: **PASS** for
the separately authorized pure/static compatibility test stage. This PASS is
not a test result and does not authorize or imply JAX or scanner execution by
this reviewer.
