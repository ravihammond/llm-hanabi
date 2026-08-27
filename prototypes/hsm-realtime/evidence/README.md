# HSM real-time research evidence

This directory is the machine-readable and reviewer-facing evidence ledger for
the isolated HSM replacement investigation. It is research material, not part
of the production HSM implementation.

## Evidence labels

- `SOURCE FACT`: established by a repository source or an opened external source.
- `MEASURED`: supported by retained raw observations.
- `PROVED BOUND`: derived under explicitly stated assumptions.
- `INFERENCE`: reasoned from cited evidence but not directly measured.
- `HYPOTHESIS`: not yet validated.

The source ledger uses one JSON object per line and follows
`source-ledger.schema.json`. Repository sources use repository-relative paths;
external sources use their canonical URL.

Candidate-funnel rows use one JSON object per line and follow
`candidate-ledger.schema.json`. Funnel status is one of `SCREENED OUT`,
`CONCEPTUAL`, `VIABLE`, `FINALIST`, or `QUALIFYING`; proof prose alone cannot
advance a row to `VIABLE`, and only an integrated candidate can reach the last
two stages.
