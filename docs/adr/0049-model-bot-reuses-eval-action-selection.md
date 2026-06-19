# Model Bot Reuses the Eval Action-Selection Path

The live bot bridge selects actions through the exact same code path as offline evaluation (`RLConvPolicy` / `BcVaeAgent.act` reading architecture and conventions from the model folder's `config.yaml`), and exposes no harness-side action knob. We chose this so the model does at live test-time precisely what it does at eval test-time — the orchestration layer has zero influence over the policy's behavior, preserving research validity.

## Consequences

- Default selection is greedy (`argmax` over legal-masked logits), matching `GREEDY_EVAL: true` in the RCPO checkpoint and the `--eval_mode greedy` default of `sample_crossplay` / `make play-web`. No `--eval-mode` flag is added to `hanabi-live`.
- The bot's Bot Game Mirror is a JAXMARL env seeded with the injected Deck Order, advanced by Canonical Public Events, so observations and legal moves are exactly the training/eval encoding ([ADR-0016](0016-bot-game-mirror-initializes-from-layout.md)).
- The inference primitives in `proxy_eval/manual_game.py` and `sample_crossplay.py` are retained for reuse even though the `web_game.py` UI that also used them is deleted.
