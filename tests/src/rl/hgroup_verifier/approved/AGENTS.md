# Approved H-Group regressions

These game prefixes are personally reviewed ground truth. The verifier reads
`games/*.json`; it does not generate or update expectations.

- Preserve approved filenames, formatting, values, and JSON source line numbers.
- Never edit or regenerate approved games to make verification pass.
- Never invoke `hsm-profiler --capture-game` during refactoring or validation;
  the user captures reviewed games manually.
- Keep verifier comparison and replay behavior independent of expected results.
- The authorized namespace migration moves existing games directly here once.
  Do not create another authoritative approval directory or copy.
