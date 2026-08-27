# Independent scanner pure-delta review

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/scanner_pure_delta_review`, independent of the scanner author

Baseline: `integrated-streaming-finalist-scanner-final-corrected-rereview.md`,
verified SHA-256
`e5d58608e70c420a153a5d01944e420273f2ecf7e55a5c287c648b0e952121a4`.

Execution boundary: static inspection only. I did not run or import Python,
pytest, JAX, JAXMARL, the scanner, or the finalist. The three green pure-suite
counts below are execution results reported to this review, not rerun here.
This review is the only file I wrote.

## Verdict

**PASS; no lifecycle, security, size, or whitespace blocker. The reported
58/58, 16/16, and 14/14 pure results at the hashes below authorize only the
single focused JAX test
`test_same_call_state_jit.py::test_authentic_b0_same_call_jit_adopts_exact_private_state`,
after the repository-required JAX version check and in one isolated pytest
process.** The file contains exactly that one test, so file and node scope are
equivalent at SHA-256 `acdc957c...`.

This does not yet authorize the B0 scanner. That still requires a green focused
JIT result followed by an idle-writer rehash of the governing coordinate.

## Exact delta and hashes

The complete scanner-tree hash comparison against the baseline table found
only these three changes:

| File | Prior SHA-256 / lines | Current SHA-256 / lines | Result |
|---|---|---|---|
| `scanner_corpus.py` | `f482a9238bb00aeaaec9d2f9861c637da8c8a98a90e54ad250c3c41e4937eeb4` / 76 | `c279d305f18ebcbba1b9e8502cf42c2365d1a9c6d7726bce59ce9e24719349ab` / 78 | PASS |
| `test_result_validation.py` | `9205a3643850e8eba28bef497f6e11d90f6e08462f4a00422e7e9bbb81fe48d1` / 818 | `a1d9ab92eb3bbd9b429f76b5adb90956538a2e51280b07583dfe60405bb86fef` / 808 | PASS |
| `test_scanner_safety.py` | `e8dca74a5074a97065f116bda9539585b520671303bf090501ae0e1cf3844e08` / 397 | `b846592d0f5661fed347478c5c9de864bd7bd3a19187268b5049d29eea4f87db` / 393 | PASS |

The scanner, supervisor, positive/failure validators, contracts, schemas,
README, records, guard, focused JIT test, and other pure test retain every hash
recorded by the baseline review. In particular:

- `scan_legal_action_envelope.py`: `0e34fc2e...`;
- `scanner_validation.py`: `c22a2cb7...`;
- `scanner_failure_validation.py`: `5ef85a82...`;
- `scanner_supervisor.py`: `414bd2d2...`; and
- `test_same_call_state_jit.py`: `acdc957c...`.

The coordinate remains branch `hgroup-ravi`, commit
`b8cc6b2d1081167dc1232bfc49f4b9442cd52981`; protected H-Group source/test
diffs are empty.

## Lifecycle and security audit

1. **Completed progress now matches the real writer lifecycle.**
   `_boundary_progress()` retains the terminal `boundary_accepted` coordinate,
   full inspected-turn list, accepted transitions, and zero pending actions.
   The completion fixture changes only status, sequence, pending-game count,
   and completed games. This is exactly what `_run_worker` does: its last
   boundary checkpoint installs that partial; game completion appends the game
   without clearing it; post-scan completion changes status and sequence only.
   The test therefore no longer invents a current-alternative partial for a
   completed game, and it still exercises exact result/game/global-coordinate
   validation.

2. **The decoded corpus bytes are now the authenticated bytes.**
   `read_actions` reads once into `consumed_bytes`, hashes those bytes, compares
   a preset digest with the protected resource before decoding, and calls
   `json.loads` on the same byte object. Its persisted `file_sha256` is therefore
   the digest of the bytes actually decoded. Positive-game validation later
   binds that digest to the signed `corpus_inputs` record, while the worker's
   before/after manifests retain the wider source/corpus coordinate. This
   closes the prior separate-read change-and-revert evidence seam without
   weakening maximum-history handling.

3. **The confinement regression now traverses the authentic manifest path.**
   `_signed_direct_spec` creates a complete signed request for the real
   protected preset corpus and real private capability paths. The safety test
   no longer substitutes a one-field manifest: `_run_worker` builds the full
   manifest, then the structurally valid but unattainable all-zero expected
   digest forces the intended pre-import mismatch. The existing strict failure
   validator accepts only the resulting full manifest envelope; publication
   remains inside fresh private child/progress paths, and the external sentinel
   must remain byte-identical. No production or protected source changed.

## Pure gate and static standards

Reported serialized results cover all three pure files at the new coordinate:

- `test_result_validation.py`: 58 passed;
- `test_scanner_contract.py`: 16 passed; and
- `test_scanner_safety.py`: 14 passed.

The unchanged contract suite exercises the changed corpus helper, while the
other two results directly cover the lifecycle and real-manifest confinement
repairs. Separate serialized file processes are sufficient here: the modules
use exact-path loaders with distinct test-owned names, and the shared scanner
loader rejects a conflicting owner.

All changed files are below 1,000 physical lines. The largest changed callable
remains `_valid_fixture` at 97 physical lines; `read_actions` is 70 lines, and
the changed safety helpers/tests are smaller. Changed callables retain
Google-style docstrings. Static whitespace inspection found no trailing
spaces/tabs, and all three files end with a newline.

## Authorized next action

Run the prescribed JAX version check, then run exactly the one focused node
above in one JAX pytest process. Do not broaden to other JAX tests, execute the
scanner, or cite B0/latency/protected-parity evidence on the strength of this
pure gate alone.
