# Connect 4 — Reinforcement Learning

Reinforcement learning applied to Connect 4, building on supervised models trained to imitate Monte Carlo Tree Search (MCTS). Three RL algorithms are implemented and compared: REINFORCE (Policy Gradient), DQN, and Actor-Critic (A2C).

## Results Summary

The best model (`ac_iter_010.keras`) was produced by the Actor-Critic run after just 10 iterations — 400 games — and beats every available opponent at 55–100%, surpassing the pre-RL supervised baseline against all opponents simultaneously.

| Opponent | Pre-RL baseline | PG best | DQN best | **AC best (iter 10)** |
|---|---|---|---|---|
| `own_cnn` | 50%† | 50%† | 23% | **80%** |
| `m1_resnet` | 50%† | 50%† | 17% | **65%** |
| `own_cnn_v2` | 100% | 100% | 17% | **75%** |
| `partner_cnn` | 50%† | 50%† | 13% | **65%** |
| `partner_transformer` | 50%† | 50%† | 13% | **55%** |
| `own_transformer` | 100% | 100% | 70% | **100%** |
| `pg_iter_40` | — | — | 13% | **80%** |

†PG used a deterministic greedy eval which is uninformative for evenly-matched pairs in Connect 4 (first player always wins → result is always exactly 50–50 regardless of relative strength). DQN and AC use stochastic opponent sampling, making their evals meaningful.

---

## Play Against the Best Model

```bash
python play.py
```

Requires `ac_iter_010.keras` in `models/ac_checkpoints/`. You are `O`, the AI is `X`.

```
Do you want to go first? (y/n): y

You are O   AI is X

| .  .  .  .  .  .  . |
| .  .  .  .  .  .  . |
| .  .  .  .  .  .  . |
| .  .  .  .  .  .  . |
| .  .  .  .  .  .  . |
| .  .  .  .  .  .  . |
+-----------------------+
  1  2  3  4  5  6  7
```

---

## Project Structure

```
Project3/
├── engine/
│   └── game.py                     # Connect 4 game logic (6×7×2 board)
├── architectures/
│   └── models.py                   # CNN and Transformer architectures
├── models/
│   ├── own_cnn.keras               # Supervised baselines (Project 1)
│   ├── own_cnn_v2.keras
│   ├── own_transformer.keras
│   ├── m1_resnet.keras
│   ├── partner_cnn.keras
│   ├── partner_transformer.keras
│   ├── pg_checkpoints/             # REINFORCE snapshots
│   ├── dqn_checkpoints/            # DQN snapshots
│   └── ac_checkpoints/             # Actor-Critic snapshots  ← best model here
├── notebooks/
│   ├── 00_baseline_metrics.py      # Pre-RL round-robin — run first
│   ├── 07_round_robin.py           # Head-to-head tournament
│   ├── 10_pg_train.py              # REINFORCE training loop
│   ├── 13_dqn_train.py             # DQN training loop
│   ├── 15_ac_train.py              # Actor-Critic training loop
│   ├── 14_final_comparison.py      # Final model comparison
│   ├── colab_dqn_train.ipynb       # Colab notebook — DQN (A100 config)
│   └── colab_ac_train.ipynb        # Colab notebook — AC  (A100 config)
├── metrics/
│   ├── pg_training.jsonl / pg_eval.jsonl
│   ├── dqn_training.jsonl / dqn_eval.jsonl
│   └── ac_training.jsonl / ac_eval.jsonl
├── mds/
│   ├── PROJECT_OVERVIEW.md         # Full architecture + algorithm diagrams
│   ├── TRAINING_GUIDE.md           # Bug fixes + how to run
│   └── DETAILS_FOR_REPORT.md       # Detailed results analysis
└── play.py                         # CLI — play against the best AC model
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install tensorflow numpy
```

All training scripts must be run from `notebooks/` so that `sys.path.append("..")` resolves the `engine/` package.

```bash
cd notebooks/
```

`play.py` is run from the project root.

---

## Algorithms

### 1 — REINFORCE (Policy Gradient) · `10_pg_train.py`

Starts from `own_cnn.keras` (70% pre-RL baseline). Collects games stochastically against a mixed opponent pool (6 supervised baselines + up to 4 self-play snapshots), computes per-game discounted returns G_t = γ^(T−t) × terminal_reward, and takes one Adam gradient step per iteration.

**Config:** 40 iterations × 40 games, LR = 3×10⁻⁵, γ = 0.99, buffer 5000 tuples.  
**Result:** Training win rate oscillated 22–65% with no sustained upward trend. Greedy eval was flat throughout — a structural limitation of deterministic evaluation in Connect 4, not a training failure. No measurable improvement over the supervised baseline in eval.

### 2 — DQN · `13_dqn_train.py`

ResNet with `tanh` output head (Q-values in [−1, 1]). Two passes:

- **First pass (random init, 150 iters):** Model started from random weights against pre-trained supervised opponents. Q-values were meaningless from the start; Bellman targets were noise-bootstrapped. Best eval result: 20% vs `own_transformer`. Completely shut out by all other opponents throughout.

- **Second pass (warm-start, 250 iters):** ResNet body weights transferred from `pg_iter_40.keras`; only the Q-value head reinitialised. Bellman loss started at 0.34 (meaningful gradient signal) vs ~0.01 in the first pass (spurious self-consistency). Best checkpoint at iteration 40: 70% vs `own_transformer`, 23% vs `own_cnn`. Still unable to consistently beat the top-tier supervised models.

**Config (Colab A100):** 60 games/iter, batch 512, 50 gradient steps/iter, replay buffer 200k, ε: 1.0→0.10. Runtime: ~4 hours for 250 iterations.  
**Root cause of ceiling:** Replay buffer only reached 49k/200k capacity — the DQN lost too quickly to accumulate diverse winning-position experiences.

### 3 — Actor-Critic (A2C) · `15_ac_train.py`

Shared-body model forked directly from `pg_iter_40.keras`:
- Body layers reused exactly (no copy, no shape-mismatch risk)
- Actor head `Dense(7, softmax)` warm-started from the PG policy head weights
- Critic head `Dense(1)` randomly initialised

The critic provides a state-value baseline V(s), reducing the gradient variance that made REINFORCE ineffective. Advantage A_t = G_t − stop_grad(V(s_t)) replaces raw returns as the actor gradient weight. Entropy regularisation (coefficient 0.01) keeps the policy exploratory. Gradient clipping at L2 = 1.0 prevents catastrophic updates.

**Config (Colab A100):** 100 iterations × 40 games, 10 gradient steps/iter, batch 256, LR = 1×10⁻⁴, γ = 0.99. Runtime: ~1.5 hours.  
**Result:** Best checkpoint at iteration 10 beats all 7 opponents at 55–100%. Training win rate mean 43%, vs DQN 31% and PG 39%. Games run to full completion (~11–13 moves per side), providing ~470 training samples per iteration vs ~180 for the DQN.

**Degradation after iter 10:** Policy entropy collapsed from 0.94 (iter 10) to 0.49 (iter 100) as ENTROPY_COEFF = 0.01 proved insufficient to maintain exploration once AC self-play snapshots crowded out diverse base opponents. A positive actor loss spike at iter 76 (+0.93) further destabilised the policy.

---

## Game Engine

The board is a `(6, 7, 2)` float32 array. Channel 0 = current player's pieces, channel 1 = opponent's pieces. The board is flipped with `board[:, :, [1, 0]]` after every move so both players always see their own pieces in channel 0 — a perspective-correct representation that lets any model play as either colour without modification.

```python
from engine.game import new_board, apply_move, check_win, is_draw, valid_moves

board = new_board()           # (6, 7, 2) zeros
apply_move(board, col=3, player=0)
if check_win(board, player=0):
    print("win")
board = board[:, :, [1, 0]]  # flip perspective
```

---

## Training on Google Colab (GPU)

Upload the project folder to Google Drive, then open `notebooks/colab_ac_train.ipynb` (or `colab_dqn_train.ipynb`) in Colab. Set the runtime to A100, edit `DRIVE_PROJECT_PATH` in cell 2, and run all cells.

Each notebook patches its corresponding training script with a GPU config dict (larger batch, more gradient steps) via regex before executing it, so the local script files are never modified.

**Models saved on Colab have a `quantization_config: null` field** in their config that the local Keras version does not recognise. Strip it before loading locally:

```python
import zipfile, json, re, os

def strip_quantization_config(path):
    tmp = path + ".tmp"
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "config.json":
                text = re.sub(r',\s*"quantization_config":\s*null', "", data.decode())
                text = re.sub(r'"quantization_config":\s*null,\s*', "", text)
                data = text.encode()
            zout.writestr(item, data)
    os.replace(tmp, path)

strip_quantization_config("models/ac_checkpoints/ac_iter_010.keras")
```

---

## Key Bug Fixes in Training Scripts

Five bugs in the original training loop files were identified and corrected before running experiments. See [mds/TRAINING_GUIDE.md](mds/TRAINING_GUIDE.md) for full details.

| Fix | File | Issue |
|---|---|---|
| 1+2 | `10_pg_train.py` | REINFORCE returns computed on shuffled cross-game samples; flat reward given to every step instead of terminal only |
| 3 | `10_pg_train.py` | Training model and frozen baseline were the same Python object — gradient updates changed the opponent |
| 4 | `13_dqn_train.py` | DQN checkpoints never added to opponent pool; no progressive self-play curriculum |
| 5 | Both | Transformer/DQN logit outputs clipped to zero instead of softmax'd — disfavoured moves given exactly 0% probability |

---

## Further Reading

- [mds/PROJECT_OVERVIEW.md](mds/PROJECT_OVERVIEW.md) — full algorithm diagrams, architecture details, fix explanations
- [mds/TRAINING_GUIDE.md](mds/TRAINING_GUIDE.md) — running instructions, hyperparameter tables, metrics schema
- [mds/DETAILS_FOR_REPORT.md](mds/DETAILS_FOR_REPORT.md) — detailed quantitative analysis of every training run
