# willflame — will-hanabi-bot SP trajectories → JAXmarl BC training

Converts self-play games from the
[will-hanabi-bot](https://github.com/WillFlame14/hanabi-bot) (H-Group JS bot)
into the `.safetensors` schema consumed by `obl.obl_train.datasets.dataset` and
the existing BC training pipeline.

---

## Directory layout

```
willflame/
  convert_bot_games.py    # JSON replay → .safetensors
  generate_and_convert.sh # End-to-end shell wrapper
  validate_dataset.py     # Replay-based sanity check
  README.md               # This file
```

---

## 1. Prerequisites

```bash
# Node / npm for the bot
node --version   # ≥ 18 recommended
npm --version

# From the repository root, synchronize the project environment.
uv sync
```

---

## 2. Generate raw replays

```bash
cd /path/to/willflame-bot
npm install
npm run self-play -- players=2 games=1000 seed=0 convention=HGroup level=1
# Bot writes JSON files to seeds/
```

Repeat for multiple seeds to get diverse games:

```bash
for seed in 0 1 2 3 4; do
  npm run self-play -- players=2 games=1000 seed=$seed convention=HGroup level=1
  mv seeds seeds_$seed
done
```

Rough timings: ~50–200 ms/game → 1 000 games ≈ 1–3 min.

---

## 3. Convert to safetensors

### Option A — shell wrapper (generates + converts in one shot)

```bash
bash src/obl/obl_train/willflame/generate_and_convert.sh \
  --bot-dir  /path/to/willflame-bot \
  --output   /path/to/bot_games.safetensors \
  --games    1000 \
  --seeds    "0 1 2 3 4" \
  --min-score 0
```

### Option B — convert existing replays

```bash
# From src/obl/obl_train/
uv run python willflame/convert_bot_games.py \
  --input-dir  /path/to/seeds/ \
  --output     /path/to/bot_games.safetensors \
  --min-score  0          # drop games below this score (optional)
  --max-games  10000      # cap number of games (optional)
```

The script merges all `*.json` files in `--input-dir` (from any number of
seed directories you copy there).

---

## 4. Validate

```bash
# From src/obl/obl_train/
uv run python willflame/validate_dataset.py \
  --dataset /path/to/bot_games.safetensors \
  --n       50          # number of games to replay in JAXmarl
```

Each game is replayed step-by-step in the JAXmarl environment.  The script
compares the stored score against the replayed score and exits with code 1 if
any mismatch is found. Use it to check converted replay scores before consuming
the dataset.

---

## 5. Dataset consumers

The shared loader and dataloader live outside the retired AH2AC2 trainer tree:

```python
from obl.obl_train.datasets.dataset import HanabiLiveGamesDataset
from obl.obl_train.datasets.dataloader import HanabiLiveGamesDataloader
```

The retained `bc.py` workflow consumes these shared dataset owners. Its existing
configuration includes the training and validation dataset paths:

```yaml
DATASET_PATH_TRAIN: "/path/to/bot_games_train.safetensors"
DATASET_PATH_VAL:   "/path/to/bot_games_val.safetensors"
```

Dataset preparation does not establish that legacy cloning training runs with
the current dependencies. AH2AC2 trainer commands are retired.

---

## 6. Output schema

Matches `_Games` in `obl.obl_train.datasets.dataset`:

| Key | dtype | Shape | Notes |
|---|---|---|---|
| `game_ids` | int32 | (N,) | Sequential index into source files |
| `scores` | int32 | (N,) | Final fireworks sum 0–25 |
| `decks` | int32 | (N, 50, 2) | (color, rank) 0-indexed, top-of-deck first |
| `actions` | int32 | (N, 89, 2) | Per-player action per timestep; no-op = 20 |
| `num_actions` | int32 | (N,) | Number of real turns (not last index) |
| `num_players` | int32 | scalar | Always 2 for 2-player games |

### JAXmarl action encoding (2 players, hand_size = 5)

| Range | Meaning |
|---|---|
| 0–4 | Discard hand position i |
| 5–9 | Play hand position i |
| 10–14 | Color hint: suit index 0–4 |
| 15–19 | Rank hint: rank 0–4 (0-indexed) |
| 20 | No-op / padding |

---

## 7. Key assumptions & risks

### Dealing order
The `HandTracker` in `convert_bot_games.py` initialises player hands using
**sequential** dealing (player 0 gets deck[0..4], player 1 gets deck[5..9]),
matching `HanabiGame.get_first_state`.  If the bot uses **round-robin**
dealing (player 0 gets orders 0, 2, 4, 6, 8) the conversion will fail loudly
with a `ValueError` on the first play/discard action — so the bug is loud, not
silent.  The `validate_dataset.py` script provides a second layer of
verification.

### Rank encoding
Bot `rank` fields are 1-indexed.  The converter subtracts 1 when building
`deck_pairs` and when mapping rank-hint actions.

### Color augmentation
`HanabiLiveGamesDataset.__getitem__` permutes colors on every batch when
`color_shuffle_key` is set.  H-Group level 1 on No Variant is color-symmetric,
so this augmentation is safe.

### Score filtering
Level 1 bots typically average ~18–22.  Use `--min-score` to filter low-scoring
games if you want a higher-quality dataset for pretraining.
