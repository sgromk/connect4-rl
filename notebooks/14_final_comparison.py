"""
14_final_comparison.py  —  Final PG vs DQN comparison

Run this AFTER both training loops are complete.  It:
  1. Evaluates the best PG checkpoint against every base opponent.
  2. Evaluates the best DQN checkpoint against every base opponent.
  3. Runs a direct PG vs DQN head-to-head.
  4. Compares both against the pre-RL baseline from 00_baseline_metrics.py.

All results are saved to metrics/final_comparison.json for the report.

Usage:
  Edit PG_BEST_CKPT and DQN_BEST_CKPT below to point at your best checkpoints,
  or leave them as None to auto-select by highest eval win rate from the JSONL
  metrics files.
"""

import os, sys, json, datetime
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw

# ──────────────────────────────────────────────────
# config — set to None to auto-select from metrics
# ──────────────────────────────────────────────────
PG_BEST_CKPT  = None   # e.g. "../models/pg_checkpoints/pg_iter_25.keras"
DQN_BEST_CKPT = None   # e.g. "../models/dqn_checkpoints/dqn_iter_30.keras"

MODEL_DIR   = "../models"
PG_DIR      = "../models/pg_checkpoints"
DQN_DIR     = "../models/dqn_checkpoints"
METRICS_DIR = "../metrics"
OUTPUT_PATH = os.path.join(METRICS_DIR, "final_comparison.json")

N_GAMES_PER_PAIR = 20

# ──────────────────────────────────────────────────
# auto-select best checkpoints from eval metrics
# ──────────────────────────────────────────────────
def best_checkpoint_from_jsonl(path, checkpoint_key="checkpoint"):
    """
    Reads a pg_eval.jsonl or dqn_eval.jsonl file and returns the checkpoint
    path that had the highest benchmark win rate.
    """
    if not os.path.exists(path):
        return None
    best_path = None
    best_wr   = -1
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            eval_d = rec.get("eval", {})
            # try the CNN benchmark first
            for key in ["partner_cnn.keras"]:
                if key in eval_d:
                    wr = eval_d[key].get("win_rate", -1)
                    if wr > best_wr:
                        best_wr   = wr
                        best_path = rec.get(checkpoint_key)
    return best_path

if PG_BEST_CKPT is None:
    PG_BEST_CKPT = best_checkpoint_from_jsonl(
        os.path.join(METRICS_DIR, "pg_eval.jsonl"))
    print(f"auto-selected PG best: {PG_BEST_CKPT}")

if DQN_BEST_CKPT is None:
    DQN_BEST_CKPT = best_checkpoint_from_jsonl(
        os.path.join(METRICS_DIR, "dqn_eval.jsonl"))
    print(f"auto-selected DQN best: {DQN_BEST_CKPT}")

if PG_BEST_CKPT is None or not os.path.exists(PG_BEST_CKPT):
    raise FileNotFoundError(
        f"PG checkpoint not found: {PG_BEST_CKPT}\n"
        "Run 10_pg_train.py first, or set PG_BEST_CKPT manually.")

if DQN_BEST_CKPT is None or not os.path.exists(DQN_BEST_CKPT):
    raise FileNotFoundError(
        f"DQN checkpoint not found: {DQN_BEST_CKPT}\n"
        "Run 13_dqn_train.py first, or set DQN_BEST_CKPT manually.")

# ──────────────────────────────────────────────────
# custom objects
# ──────────────────────────────────────────────────
_CONFIG = {"label_smoothing": 0.1}

def sparse_categorical_crossentropy_with_label_smoothing(y_true, y_pred):
    num_classes   = 7
    ls            = _CONFIG["label_smoothing"]
    y_true_oh     = tf.one_hot(tf.cast(y_true, tf.int32), num_classes)
    y_true_smooth = y_true_oh * (1 - ls) + ls / num_classes
    return keras.losses.categorical_crossentropy(y_true_smooth, y_pred)

class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim    = embed_dim
        self.num_heads    = num_heads
        self.ff_dim       = ff_dim
        self.dropout_rate = dropout
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="gelu"),
            layers.Dense(embed_dim)])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1   = layers.Dropout(dropout)
        self.dropout2   = layers.Dropout(dropout)

    def call(self, inputs, training=None):
        x = self.att(inputs, inputs, training=training)
        x = self.dropout1(x, training=training)
        x = self.layernorm1(inputs + x)
        y = self.ffn(x)
        y = self.dropout2(y, training=training)
        return self.layernorm2(x + y)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                    "ff_dim": self.ff_dim, "dropout": self.dropout_rate})
        return cfg

_CUSTOM = {
    "TransformerBlock": TransformerBlock,
    "sparse_categorical_crossentropy_with_label_smoothing":
        sparse_categorical_crossentropy_with_label_smoothing
}

# ──────────────────────────────────────────────────
# load all models
# ──────────────────────────────────────────────────
print("\nloading models…")
base_models = {}

for name in ["own_cnn_v2.keras", "own_cnn.keras",
             "m1_resnet.keras", "own_transformer.keras"]:
    base_models[name] = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, name))
    print("  loaded:", name)

base_models["partner_cnn.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_cnn.keras"), custom_objects=_CUSTOM)
print("  loaded: partner_cnn.keras")

base_models["partner_transformer.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_transformer.keras"),
    custom_objects=_CUSTOM)
print("  loaded: partner_transformer.keras")

pg_model  = tf.keras.models.load_model(PG_BEST_CKPT)
dqn_model = tf.keras.models.load_model(DQN_BEST_CKPT)
print(f"  loaded PG  : {PG_BEST_CKPT}")
print(f"  loaded DQN : {DQN_BEST_CKPT}")

# ──────────────────────────────────────────────────
# move selection (fix 5)
# ──────────────────────────────────────────────────
def pick_move_argmax(model, board):
    x   = board[None, ...].astype(np.float32)
    raw = model(x, training=False).numpy().ravel()
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    illegal = board[0].sum(axis=1) > 0
    if raw.min() < 0:
        raw = raw - raw.max()
        raw = np.exp(raw)
    else:
        raw = np.maximum(raw, 0.0)
    raw[illegal] = 0.0
    if raw.sum() <= 0:
        return int(np.random.choice(np.where(~illegal)[0]))
    return int(np.argmax(raw))

# ──────────────────────────────────────────────────
# evaluation helpers
# ──────────────────────────────────────────────────
def play_eval_game(model_a, model_b):
    """Perspective-correct evaluation game. Returns 'a', 'b', or 'draw'."""
    board   = new_board()
    current = "a"
    for _ in range(42):
        model = model_a if current == "a" else model_b
        move  = pick_move_argmax(model, board)
        apply_move(board, move, 0)
        if check_win(board, 0):
            return current
        if is_draw(board):
            return "draw"
        board   = board[:, :, [1, 0]]
        current = "b" if current == "a" else "a"
    return "draw"


def head_to_head(model_a, model_b, n_games=N_GAMES_PER_PAIR):
    """n_games alternating first move. Returns (a_wins, b_wins, draws)."""
    a_wins = b_wins = draws = 0
    for i in range(n_games):
        if i % 2 == 0:
            r = play_eval_game(model_a, model_b)
            if r == "a":   a_wins += 1
            elif r == "b": b_wins += 1
            else:          draws  += 1
        else:
            r = play_eval_game(model_b, model_a)
            if r == "b":   a_wins += 1
            elif r == "a": b_wins += 1
            else:          draws  += 1
    return a_wins, b_wins, draws


def eval_vs_all(model, model_label, opponent_dict):
    """Runs head_to_head against every opponent in opponent_dict."""
    results = {}
    for opp_name, opp_model in opponent_dict.items():
        w, l, d = head_to_head(model, opp_model)
        results[opp_name] = {
            "wins": w, "losses": l, "draws": d,
            "win_rate": round(w / N_GAMES_PER_PAIR, 3)
        }
        print(f"  {model_label:8s} vs {opp_name:45s}  {w}W {l}L {d}D")
    return results

# ──────────────────────────────────────────────────
# run comparisons
# ──────────────────────────────────────────────────
print(f"\n── PG best vs all base opponents ──")
pg_vs_base  = eval_vs_all(pg_model,  "PG",  base_models)

print(f"\n── DQN best vs all base opponents ──")
dqn_vs_base = eval_vs_all(dqn_model, "DQN", base_models)

print(f"\n── PG best vs DQN best (direct head-to-head) ──")
pg_wins, dqn_wins, h2h_draws = head_to_head(pg_model, dqn_model)
print(f"  PG wins: {pg_wins}  DQN wins: {dqn_wins}  Draws: {h2h_draws}")

# ──────────────────────────────────────────────────
# load pre-RL baseline for delta comparison
# ──────────────────────────────────────────────────
baseline_path = os.path.join(METRICS_DIR, "baseline_round_robin.json")
baseline      = None
if os.path.exists(baseline_path):
    with open(baseline_path) as f:
        baseline = json.load(f)
    print("\nbaseline loaded — computing improvement deltas")
else:
    print("\nbaseline_round_robin.json not found — run 00_baseline_metrics.py first")

# compute improvement of each RL model over the unimproved m1_resnet
deltas_pg  = {}
deltas_dqn = {}

if baseline:
    base_agg = baseline.get("aggregate", {})
    for opp_name in base_models:
        # find the baseline win rate of m1_resnet against this opponent
        key_ab = f"m1_resnet.keras  vs  {opp_name}"
        key_ba = f"{opp_name}  vs  m1_resnet.keras"
        base_wr = None
        h2h = baseline.get("head_to_head", {})
        if key_ab in h2h:
            base_wr = h2h[key_ab]["a_win_rate"]
        elif key_ba in h2h:
            base_wr = h2h[key_ba]["b_win_rate"]

        if base_wr is not None:
            pg_wr  = pg_vs_base[opp_name]["win_rate"]  if opp_name in pg_vs_base  else None
            dqn_wr = dqn_vs_base[opp_name]["win_rate"] if opp_name in dqn_vs_base else None
            deltas_pg[opp_name]  = round(pg_wr  - base_wr, 3) if pg_wr  is not None else None
            deltas_dqn[opp_name] = round(dqn_wr - base_wr, 3) if dqn_wr is not None else None

    print("\n── improvement over unimproved M1 (m1_resnet) ──")
    print(f"  {'opponent':45s}  {'PG Δ':>8}  {'DQN Δ':>8}")
    for opp_name in base_models:
        pg_d  = deltas_pg.get(opp_name,  "n/a")
        dqn_d = deltas_dqn.get(opp_name, "n/a")
        print(f"  {opp_name:45s}  {str(pg_d):>8}  {str(dqn_d):>8}")

# ──────────────────────────────────────────────────
# save everything
# ──────────────────────────────────────────────────
output = {
    "timestamp":           datetime.datetime.now().isoformat(),
    "pg_checkpoint":       PG_BEST_CKPT,
    "dqn_checkpoint":      DQN_BEST_CKPT,
    "n_games_per_pair":    N_GAMES_PER_PAIR,
    "pg_vs_base":          pg_vs_base,
    "dqn_vs_base":         dqn_vs_base,
    "pg_vs_dqn": {
        "pg_wins":   pg_wins,
        "dqn_wins":  dqn_wins,
        "draws":     h2h_draws,
        "pg_win_rate":  round(pg_wins  / N_GAMES_PER_PAIR, 3),
        "dqn_win_rate": round(dqn_wins / N_GAMES_PER_PAIR, 3),
    },
    "improvement_over_baseline": {
        "pg_deltas":  deltas_pg,
        "dqn_deltas": deltas_dqn,
    },
    "baseline_available": baseline is not None,
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nsaved to {OUTPUT_PATH}")
