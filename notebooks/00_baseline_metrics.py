"""
00_baseline_metrics.py  —  Pre-RL baseline round-robin

Run this ONCE before any RL training.  It plays every pair of Project-1 models
against each other and saves the results to metrics/baseline_round_robin.json.

This gives the "before RL" reference point needed to show improvement in the
report.  Load with:
    import json
    baseline = json.load(open("../metrics/baseline_round_robin.json"))
"""

import os, sys, json, datetime
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw

# ──────────────────────────────────────────────────
# paths
# ──────────────────────────────────────────────────
MODEL_DIR   = "../models"
METRICS_DIR = "../metrics"
os.makedirs(METRICS_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(METRICS_DIR, "baseline_round_robin.json")

N_GAMES_PER_PAIR = 20   # enough for stable win rates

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
# load all base models
# ──────────────────────────────────────────────────
print("loading models…")
models = {}

for name in ["own_cnn_v2.keras", "own_cnn.keras",
             "m1_resnet.keras", "own_transformer.keras"]:
    models[name] = tf.keras.models.load_model(os.path.join(MODEL_DIR, name))
    print("  loaded:", name)

models["partner_cnn.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_cnn.keras"), custom_objects=_CUSTOM)
print("  loaded: partner_cnn.keras")

models["partner_transformer.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_transformer.keras"), custom_objects=_CUSTOM)
print("  loaded: partner_transformer.keras")

# ──────────────────────────────────────────────────
# move selection (fix 5: softmax for logit models)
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
# one evaluation game (perspective-correct)
# ──────────────────────────────────────────────────
def play_eval_game(model_a, model_b):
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

# ──────────────────────────────────────────────────
# head-to-head: n_games alternating first move
# ──────────────────────────────────────────────────
def head_to_head(model_a, model_b, n_games=N_GAMES_PER_PAIR):
    a_wins = b_wins = draws = 0
    for i in range(n_games):
        if i % 2 == 0:
            r = play_eval_game(model_a, model_b)
            if r == "a":    a_wins += 1
            elif r == "b":  b_wins += 1
            else:           draws  += 1
        else:
            r = play_eval_game(model_b, model_a)
            if r == "b":    a_wins += 1
            elif r == "a":  b_wins += 1
            else:           draws  += 1
    return a_wins, b_wins, draws

# ──────────────────────────────────────────────────
# round-robin
# ──────────────────────────────────────────────────
names   = list(models.keys())
results = {}

print(f"\nrunning round-robin  ({len(names)} models, {N_GAMES_PER_PAIR} games per pair)\n")

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        name_a = names[i]
        name_b = names[j]
        a_wins, b_wins, draws = head_to_head(models[name_a], models[name_b])
        key = f"{name_a}  vs  {name_b}"
        results[key] = {
            "model_a":      name_a,
            "model_b":      name_b,
            "a_wins":       a_wins,
            "b_wins":       b_wins,
            "draws":        draws,
            "a_win_rate":   round(a_wins / N_GAMES_PER_PAIR, 3),
            "b_win_rate":   round(b_wins / N_GAMES_PER_PAIR, 3),
            "games":        N_GAMES_PER_PAIR,
        }
        print(f"{name_a:40s} vs {name_b:40s}  →  {a_wins}W / {b_wins}W / {draws}D")

# ──────────────────────────────────────────────────
# per-model aggregate win rate (wins as first + second player)
# ──────────────────────────────────────────────────
total_games = {n: 0 for n in names}
total_wins  = {n: 0 for n in names}

for entry in results.values():
    na, nb = entry["model_a"], entry["model_b"]
    total_games[na] += entry["games"]
    total_games[nb] += entry["games"]
    total_wins[na]  += entry["a_wins"]
    total_wins[nb]  += entry["b_wins"]

aggregate = {}
for n in names:
    aggregate[n] = {
        "total_wins":  total_wins[n],
        "total_games": total_games[n],
        "win_rate":    round(total_wins[n] / total_games[n], 3) if total_games[n] else 0,
    }

print("\n── aggregate win rates ──")
for n, stats in sorted(aggregate.items(), key=lambda x: -x[1]["win_rate"]):
    print(f"  {n:45s}  {stats['win_rate']:.3f}  ({stats['total_wins']}/{stats['total_games']})")

# ──────────────────────────────────────────────────
# save
# ──────────────────────────────────────────────────
output = {
    "timestamp":       datetime.datetime.now().isoformat(),
    "n_games_per_pair": N_GAMES_PER_PAIR,
    "models":          names,
    "head_to_head":    results,
    "aggregate":       aggregate,
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nsaved to {OUTPUT_PATH}")
