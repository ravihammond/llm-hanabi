# Use Real JAXMARL Source for Seat Order

During development, `llm-hanabi` should use a pinned JAXMARL branch, commit, or local path override, with the local checkout living under `third_party/jaxmarl` when needed. The Seat Order change should be made in that JAXMARL source and submitted upstream as a JAXMARL pull request; for stable use, `llm-hanabi` should pin a released JAXMARL version containing `shuffle_player_order`, and `src/hanabi_live/adapters/jaxmarl_layout.py` should fail fast if the installed env state does not expose `seat_order`.
