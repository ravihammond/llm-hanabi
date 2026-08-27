# Five-player maximum-history corpus

This validation corpus is generated through the unmodified JAXMARL authority
and `CanonicalReplay`. The deterministic policy spends every available clue
token and otherwise discards the first live card. It creates 72 accepted legal
actions: the audited five-player history capacity is full, and the terminal
action is selected at Replay Boundary 71.

The corpus is not performance evidence by itself. A qualifying candidate must
time every one of these selected turns, including its persistent-state update,
and separately exercise Grounded Repair and malformed-state invalidation.

Reproduce from the repository root:

```bash
uv run python \
  prototypes/hsm-realtime/validation/max-history-corpus/generate.py \
  --seeds 0,1,2,3 \
  --output \
  prototypes/hsm-realtime/validation/max-history-corpus/corpus.json
```
