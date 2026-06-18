# WillFlame IPPO Baseline Validation

Date: 2026-06-18

Command:

```bash
uv run python -m willflame_interface.eval_driver \
  --checkpoint-dir src/obl/obl_train/outputs/2026-06-16/06-16-12 \
  --seed-file src/obl/obl_train/outputs/2026-06-16/06-16-12/IPPO_2P_seed_0.safetensors \
  --num-games 100 \
  --level 1 \
  --run-seed 0 \
  --output agent-docs/audits/willflame-ippo-baseline-2026-06-18.json
```

Result:

- Requested games: 100
- Completed games: 84
- Excluded bot crashes/timeouts: 16
- Mean score: 13.310 +/- 0.788
- Bomb-out rate: 0.6786
- Bot seat 0: 42/50 completed, mean 13.857 +/- 1.081, bomb-out rate 0.6905
- Bot seat 1: 42/50 completed, mean 12.762 +/- 1.155, bomb-out rate 0.6667

Interpretation:

The WillFlame eval driver completed the baseline run and wrote the structured JSON artifact. The score and bomb-out rate are not a strong cross-play result for this checkpoint, but the run validates the checkpoint-derived eval path, both-seat reporting, crash exclusion, and artifact emission. Treat the low score as a model/checkpoint quality signal rather than evidence that the eval driver failed.
