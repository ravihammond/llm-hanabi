# Bot Failures Fail Loudly by Default

In MVP `hanabi-live` sessions, bot process startup failures, action timeouts, invalid actions, and Bot Game Mirror layout or event mismatches should stop the current game with a clear error while preserving logs and replay artifacts. The failure report should include the failed action request/response or startup context; random legal-action fallback is allowed only behind an explicit debug or research config flag, because silent fallback would corrupt agent-evaluation evidence.
