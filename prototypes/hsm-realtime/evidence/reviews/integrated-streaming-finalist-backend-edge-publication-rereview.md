# Backend-edge publication rereview

Date: 2026-08-27 (Europe/London)

Reviewer: `/root/backend_edge_doc_recheck`

Mode: static documentation and hash inspection only. I did not import or run
Python, pytest, JAX, lowering, HLO generation, or benchmarks.

## Decision

**PASS.** This note narrowly supersedes the evidence-publication `REVISE` in
`integrated-streaming-finalist-backend-edge-review.md`; it does not broaden
that review's synthetic scalar/per-root component scope or authenticate the
reported executions.

Reviewed coordinates:

- original review SHA-256:
  `72883a2d69a224db5395620967b29f851011bca44bd5c1fcb15334ceec4b005c`;
- corrected finalist `README.md` SHA-256:
  `c5bb98cf250785dc734f6f0968f241c4438463ec1fa9ec6ee5c3f0f43224f6ee`;
- unchanged edge-test SHA-256:
  `5dfea131c6d0b194722703c0b077e16424b0d3f079a04e8c7676b47c268ce69f`.

The backend-edge section now says that the frozen wave completed the recorded
gates; the former stale "static and unexecuted" wording is gone. Other
unexecuted wording in the README is scoped to the separate parallel successor,
not this wave. The closing `19 passed` record writes the full edge-test hash
next to the result and retains the no-raw-artifact, nonbenchmark limitations.

The current pair-480/rank-180 prose explicitly discloses identical repeated
rectangle masks and limits the result to routing, declared count/capacity, and
idempotent-union behavior. It expressly does not claim arbitrary per-row
rectangle consumption, satisfying the original scope correction.

All three explicit local Markdown links in the README resolve. Static
whitespace inspection (`git diff --check`) is clean. The corrected README and
unchanged edge test are each 547 physical lines, below the 1,000-line file
limit; because the edge-test hash is unchanged, the original review's
53-line maximum-callable finding also remains applicable.
