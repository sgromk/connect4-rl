"""
13_dqn_train.py  —  DQN training loop (corrected)

Fixes applied (vs original 13_dqn_train_loop.py):
  Fix 4    After every SAVE_EVERY checkpoint, the saved DQN is added to the
           opponent pool so subsequent iterations train against increasingly
           strong versions of itself, as the project spec requires.
  Fix 5    pick_move_sample auto-detects logit-output models (Transformer, and
           also DQN checkpoints whose tanh output can be negative) by checking
           for negative values and applying a numerically-stable softmax instead
           of clipping negatives to zero.  DQN opponents therefore contribute a
           meaningful Boltzmann policy rather than a corrupted distribution.

All training and evaluation metrics are appended to JSONL files under
../metrics/ for downstream analysis.
Load them with:  pd.read_json("../metrics/dqn_training.jsonl", lines=True)
"""

import os, sys, json, random, datetime
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw

# ──────────────────────────────────────────────────
# config
# ──────────────────────────────────────────────────
MODEL_DIR    = "../models"
PG_DIR       = "../models/pg_checkpoints"
DQN_DIR      = "../models/dqn_checkpoints"
METRICS_DIR  = "../metrics"
os.makedirs(DQN_DIR,     exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

N_ITER              = 50
GAMES_PER_ITER      = 40       # was 20 — more data per iter for the ResNet to learn from
BATCH_SIZE          = 128
REPLAY_MAXLEN       = 50_000
MIN_REPLAY_TO_TRAIN = 500      # don't start gradient updates until buffer has 500+ samples
TRAIN_STEPS_PER_ITER = 10      # gradient updates per iteration (was 1 — far too few)
TARGET_SYNC_EVERY   = 5
SAVE_EVERY          = 5
MAX_DQN_SNAPSHOTS   = 3        # FIX 4: cap on DQN self-play opponents
GAMMA               = 0.99
LR                  = 1e-4
EPSILON_START       = 1.0
EPSILON_MIN         = 0.10
EPSILON_DECAY       = 0.90     # faster decay: reaches ~10% by iter ~22 vs never with 0.95
MAX_RAND_OPENING    = 6
EVAL_GAMES          = 20

TRAIN_METRICS_PATH = os.path.join(METRICS_DIR, "dqn_training.jsonl")
EVAL_METRICS_PATH  = os.path.join(METRICS_DIR, "dqn_eval.jsonl")

# ──────────────────────────────────────────────────
# custom objects for loading project-1 models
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
# DQN architecture
# Same ResNet body as m1_resnet; final Dense uses tanh so Q-values
# are bounded in [-1, +1], matching the reward range.
# ──────────────────────────────────────────────────
def _res_block(x, filters):
    skip = x
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Add()([skip, x])
    return layers.Activation("relu")(x)

def build_dqn(input_shape=(6, 7, 2), n_actions=7):
    inp  = layers.Input(shape=input_shape)
    x    = layers.Conv2D(96, 3, padding="same", use_bias=False)(inp)
    x    = layers.BatchNormalization()(x)
    x    = layers.Activation("relu")(x)
    x    = layers.Conv2D(96, 3, padding="same", use_bias=False)(x)
    x    = layers.BatchNormalization()(x)
    x    = layers.Activation("relu")(x)
    x    = layers.Conv2D(96, 3, padding="same", use_bias=False)(x)
    x    = layers.BatchNormalization()(x)
    proj = layers.Conv2D(96, 1, padding="same", use_bias=False)(inp)
    proj = layers.BatchNormalization()(proj)
    proj = layers.Activation("relu")(proj)
    x    = layers.Add()([proj, x])
    x    = layers.Activation("relu")(x)
    x    = _res_block(x, 96)
    x    = _res_block(x, 96)
    x    = layers.Conv2D(128, 1, padding="same", use_bias=False)(x)
    x    = layers.BatchNormalization()(x)
    x    = layers.Activation("relu")(x)
    x    = _res_block(x, 128)
    x    = _res_block(x, 128)
    x    = layers.GlobalAveragePooling2D()(x)
    x    = layers.Dense(256, activation="relu")(x)
    x    = layers.Dropout(0.25)(x)
    out  = layers.Dense(n_actions, activation="tanh")(x)   # Q in [-1, 1]
    return Model(inp, out)

# ──────────────────────────────────────────────────
# load opponent models
# ──────────────────────────────────────────────────
print("loading opponent models…")
usable_models = {}

for name in ["own_cnn_v2.keras", "own_cnn.keras",
             "m1_resnet.keras", "own_transformer.keras"]:
    usable_models[name] = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, name))
    print("  loaded:", name)

usable_models["partner_cnn.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_cnn.keras"), custom_objects=_CUSTOM)
print("  loaded: partner_cnn.keras")

usable_models["partner_transformer.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_transformer.keras"), custom_objects=_CUSTOM)
print("  loaded: partner_transformer.keras")

# include the best PG checkpoint if it exists
_pg_best = os.path.join(PG_DIR, "pg_iter_40.keras")
if os.path.exists(_pg_best):
    usable_models["pg_iter_40.keras"] = \
        tf.keras.models.load_model(_pg_best)
    print("  loaded: pg_iter_40.keras  (PG best)")
else:
    print("  PG checkpoint not found, skipping:", _pg_best)

# ──────────────────────────────────────────────────
# opponent pool — FIX 4 adds DQN snapshots here
# ──────────────────────────────────────────────────
# base_opponent_names is fixed throughout training
base_opponent_names = list(usable_models.keys())

# DQN snapshots are appended as training progresses
dqn_snapshot_names  = []

def get_opponent_pool():
    return base_opponent_names + dqn_snapshot_names

def resolve_model(name):
    if name in usable_models:
        return usable_models[name]
    # lazy-load DQN snapshots on first use
    m = tf.keras.models.load_model(name)
    usable_models[name] = m
    return m

# ──────────────────────────────────────────────────
# FIX 5 ── move selection handles logit / Q-value outputs
# ──────────────────────────────────────────────────
def pick_move_sample(model, board):
    """
    Stochastic move for opponents.  Works for both softmax-probability models
    (CNN) and logit/Q-value models (Transformer, DQN snapshots).
    """
    x   = board[None, ...].astype(np.float32)
    raw = model(x, training=False).numpy().ravel()
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    illegal = board[0].sum(axis=1) > 0

    if raw.min() < 0:        # logits or Q-values — apply softmax
        raw = raw - raw.max()
        raw = np.exp(raw)
    else:
        raw = np.maximum(raw, 0.0)

    raw[illegal] = 0.0
    if raw.sum() <= 0:
        return int(np.random.choice(np.where(~illegal)[0]))

    probs = raw / raw.sum()
    return int(np.random.choice(len(probs), p=probs))


def pick_move_smart_opponent(model, board):
    """
    Enhanced opponent move selection per the project spec:
      1. Play any immediate winning move.
      2. Block any immediate winning threat from the DQN.
      3. Fall back to stochastic NN sampling.
    """
    illegal = board[0].sum(axis=1) > 0
    legal   = list(np.where(~illegal)[0])

    for col in legal:                    # 1. win immediately
        b = board.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col

    flipped = board[:, :, [1, 0]]       # 2. block DQN's immediate threat
    for col in legal:
        b = flipped.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col

    return pick_move_sample(model, board)   # 3. NN fallback


def legal_moves(board):
    return np.where(board[0].sum(axis=1) == 0)[0]


def pick_move_argmax_q(model, board):
    """Greedy Q-value move for the DQN agent itself."""
    moves = legal_moves(board)
    if len(moves) == 0:
        return None
    x = board[None, ...].astype(np.float32)
    q = model(x, training=False).numpy().ravel()
    q[board[0].sum(axis=1) > 0] = -1e9
    return int(np.argmax(q))


def pick_move_epsilon_greedy(model, board, epsilon):
    moves = legal_moves(board)
    if len(moves) == 0:
        return None
    if np.random.rand() < epsilon:
        return int(np.random.choice(moves))
    return pick_move_argmax_q(model, board)

# ──────────────────────────────────────────────────
# random opening
# ──────────────────────────────────────────────────
def apply_random_opening(board, n_moves):
    current = 0
    for _ in range(n_moves):
        moves = legal_moves(board)
        if len(moves) == 0:
            break
        apply_move(board, int(np.random.choice(moves)), current)
        if check_win(board, current) or is_draw(board):
            return None
        board   = board[:, :, [1, 0]]
        current = 1 - current
    return board

# ──────────────────────────────────────────────────
# one DQN episode — returns transitions and game result
# ──────────────────────────────────────────────────
def play_one_dqn_game(dqn_model, opponent_model, epsilon, max_random_opening=MAX_RAND_OPENING):
    """
    Plays one game and returns:
      transitions — list of (state, action, reward, next_state, done) tuples.
                    next_state is the board from the DQN's perspective at its
                    NEXT turn (opponent's move is skipped over).
      result      — "win" | "loss" | "draw"
    """
    board = new_board()

    n_rand = np.random.randint(4, max_random_opening + 1)
    opened = apply_random_opening(board.copy(), n_rand)
    if opened is None:
        return [], "draw"
    board = opened

    transitions   = []
    dqn_first     = bool(np.random.randint(0, 2))
    current       = "dqn" if dqn_first else "opp"
    pending_state  = None
    pending_action = None
    result         = "draw"

    for _ in range(42):
        if current == "dqn":
            state_snap = board.copy()
            move       = pick_move_epsilon_greedy(dqn_model, board, epsilon)
            if move is None:
                break
            apply_move(board, move, 0)

            if check_win(board, 0):
                transitions.append((state_snap, move, 1.0,
                                    np.zeros((6, 7, 2), dtype=np.float32), True))
                result = "win"
                return transitions, result

            if is_draw(board):
                transitions.append((state_snap, move, 0.0,
                                    np.zeros((6, 7, 2), dtype=np.float32), True))
                result = "draw"
                return transitions, result

            pending_state  = state_snap
            pending_action = move
            board          = board[:, :, [1, 0]]
            current        = "opp"

        else:
            move = pick_move_smart_opponent(opponent_model, board)
            apply_move(board, move, 0)

            if check_win(board, 0):
                if pending_state is not None:
                    transitions.append((pending_state, pending_action, -1.0,
                                        np.zeros((6, 7, 2), dtype=np.float32), True))
                result = "loss"
                return transitions, result

            if is_draw(board):
                if pending_state is not None:
                    transitions.append((pending_state, pending_action, 0.0,
                                        np.zeros((6, 7, 2), dtype=np.float32), True))
                result = "draw"
                return transitions, result

            board = board[:, :, [1, 0]]
            if pending_state is not None:
                transitions.append((pending_state, pending_action, 0.0,
                                    board.copy(), False))
                pending_state  = None
                pending_action = None

            current = "dqn"

    return transitions, result

# ──────────────────────────────────────────────────
# DQN training step
# ──────────────────────────────────────────────────
loss_fn = tf.keras.losses.MeanSquaredError()

def train_dqn_step(online_model, target_model, replay_buffer, optimizer):
    batch      = random.sample(list(replay_buffer), BATCH_SIZE)
    states     = np.array([b[0] for b in batch], dtype=np.float32)
    actions    = np.array([b[1] for b in batch], dtype=np.int32)
    rewards    = np.array([b[2] for b in batch], dtype=np.float32)
    next_states = np.array([b[3] for b in batch], dtype=np.float32)
    dones      = np.array([b[4] for b in batch], dtype=np.float32)

    next_q     = target_model(next_states, training=False).numpy()
    max_next_q = np.max(next_q, axis=1)
    targets    = rewards + (1.0 - dones) * GAMMA * max_next_q

    with tf.GradientTape() as tape:
        q_values  = online_model(states, training=True)
        chosen_q  = tf.gather(q_values, actions, axis=1, batch_dims=1)
        loss      = loss_fn(targets, chosen_q)

    grads = tape.gradient(loss, online_model.trainable_variables)
    optimizer.apply_gradients(zip(grads, online_model.trainable_variables))
    return float(loss.numpy())

# ──────────────────────────────────────────────────
# evaluation (perspective-correct)
# ──────────────────────────────────────────────────
def play_eval_game_dqn(dqn_model, opponent_model, dqn_first=True):
    """
    Evaluation game with perspective flipping.
    DQN uses greedy Q-value selection; opponent uses stochastic sampling.
    Returns "win", "loss", or "draw".
    """
    board   = new_board()
    current = "dqn" if dqn_first else "opp"

    for _ in range(42):
        if current == "dqn":
            move = pick_move_argmax_q(dqn_model, board)
            if move is None:
                return "draw"
            apply_move(board, move, 0)
            if check_win(board, 0):
                return "win"
            if is_draw(board):
                return "draw"
            board   = board[:, :, [1, 0]]
            current = "opp"
        else:
            move = pick_move_sample(opponent_model, board)
            apply_move(board, move, 0)
            if check_win(board, 0):
                return "loss"
            if is_draw(board):
                return "draw"
            board   = board[:, :, [1, 0]]
            current = "dqn"

    return "draw"


def evaluate_dqn(dqn_model, opponent_model, n_games=EVAL_GAMES):
    wins = losses = draws = 0
    for i in range(n_games):
        r = play_eval_game_dqn(dqn_model, opponent_model, dqn_first=(i % 2 == 0))
        if r == "win":   wins   += 1
        elif r == "loss": losses += 1
        else:             draws  += 1
    return wins, losses, draws

# ──────────────────────────────────────────────────
# metrics helper
# ──────────────────────────────────────────────────
def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

# ──────────────────────────────────────────────────
# initialise networks and replay buffer
# ──────────────────────────────────────────────────
dqn_online = build_dqn()

# Warm-start: transfer ResNet body weights from the PG checkpoint.
# Both models share the same architecture except for the final Dense
# (softmax in PG vs tanh in DQN).  Copying the body gives the DQN a
# board representation that already understands Connect 4, so it only
# needs to learn Q-values rather than the game from scratch.
_warm_start_path = _pg_best
if os.path.exists(_warm_start_path):
    _pg_src = tf.keras.models.load_model(_warm_start_path)
    _transferred = 0
    for dqn_layer, pg_layer in zip(dqn_online.layers[:-1], _pg_src.layers[:-1]):
        w = pg_layer.get_weights()
        if w:
            try:
                dqn_layer.set_weights(w)
                _transferred += 1
            except ValueError:
                pass
    print(f"warm-start: transferred weights from {_warm_start_path} "
          f"({_transferred} layers, final Dense re-initialised randomly)")
    del _pg_src
else:
    print("warm-start: PG checkpoint not found, starting from random weights")

dqn_target = build_dqn()
dqn_target.set_weights(dqn_online.get_weights())

optimizer     = tf.keras.optimizers.Adam(learning_rate=LR)
replay_buffer = deque(maxlen=REPLAY_MAXLEN)

epsilon         = EPSILON_START
best_eval_wins  = -1
best_ckpt_path  = None

print(f"\nstarting DQN training")
print(f"iters={N_ITER}  games/iter={GAMES_PER_ITER}  batch={BATCH_SIZE}"
      f"  γ={GAMMA}  ε: {EPSILON_START}→{EPSILON_MIN}\n")

# ──────────────────────────────────────────────────
# training loop
# ──────────────────────────────────────────────────
for iteration in range(1, N_ITER + 1):
    t0 = datetime.datetime.now()

    total_transitions = 0
    iter_wins = iter_losses = iter_draws = 0
    game_lens      = []
    opp_faced_list = []
    pool = get_opponent_pool()

    for _ in range(GAMES_PER_ITER):
        opp_name  = random.choice(pool)
        opp_model = resolve_model(opp_name)

        transitions, result = play_one_dqn_game(
            dqn_online, opp_model, epsilon=epsilon)

        for t in transitions:
            replay_buffer.append(t)
        total_transitions += len(transitions)
        game_lens.append(len(transitions))
        opp_faced_list.append(opp_name)

        if result == "win":   iter_wins   += 1
        elif result == "loss": iter_losses += 1
        else:                  iter_draws  += 1

    loss_val = None
    if len(replay_buffer) >= MIN_REPLAY_TO_TRAIN:
        for _ in range(TRAIN_STEPS_PER_ITER):
            loss_val = train_dqn_step(dqn_online, dqn_target, replay_buffer, optimizer)

    # sync target network on schedule
    if iteration % TARGET_SYNC_EVERY == 0:
        dqn_target.set_weights(dqn_online.get_weights())

    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

    win_rate  = iter_wins / GAMES_PER_ITER
    pool_size = len(pool)

    print(f"iter {iteration:02d}  W/L/D={iter_wins}/{iter_losses}/{iter_draws}"
          f"  wr={win_rate:.2f}  ε={epsilon:.3f}"
          f"  buf={len(replay_buffer)}  loss={loss_val:.5f}" if loss_val else
          f"iter {iteration:02d}  W/L/D={iter_wins}/{iter_losses}/{iter_draws}"
          f"  wr={win_rate:.2f}  ε={epsilon:.3f}"
          f"  buf={len(replay_buffer)}  loss=None")

    opp_games_by_name = {}
    for name in set(opp_faced_list):
        opp_games_by_name[name] = opp_faced_list.count(name)

    # ── per-iteration metrics ──
    append_jsonl(TRAIN_METRICS_PATH, {
        "iteration":          iteration,
        "timestamp":          t0.isoformat(),
        "dqn_wins":           iter_wins,
        "dqn_losses":         iter_losses,
        "draws":              iter_draws,
        "win_rate":           round(win_rate, 4),
        "games":              GAMES_PER_ITER,
        "transitions_added":  total_transitions,
        "buffer_size":        len(replay_buffer),
        "epsilon":            round(epsilon, 4),
        "loss":               round(loss_val, 6) if loss_val is not None else None,
        "pool_size":          pool_size,
        "dqn_snapshots":      len(dqn_snapshot_names),
        "avg_game_len":       round(float(np.mean(game_lens)), 2) if game_lens else None,
        "min_game_len":       int(min(game_lens)) if game_lens else None,
        "max_game_len":       int(max(game_lens)) if game_lens else None,
        "opponent_dist":      opp_games_by_name,
    })

    # ── checkpoint + evaluation + FIX 4 self-play expansion ──
    if iteration % SAVE_EVERY == 0:
        ckpt_path = os.path.join(DQN_DIR, f"dqn_iter_{iteration:02d}.keras")
        dqn_online.save(ckpt_path)
        print(f"  saved {ckpt_path}")

        # FIX 4: add DQN snapshot to opponent pool
        dqn_snapshot_names.append(ckpt_path)
        if len(dqn_snapshot_names) > MAX_DQN_SNAPSHOTS:
            dqn_snapshot_names[:] = dqn_snapshot_names[-MAX_DQN_SNAPSHOTS:]
        print(f"  DQN pool now has {len(dqn_snapshot_names)} snapshot(s)")

        # evaluate against all base opponents (mirrors PG eval for direct comparison)
        eval_results = {}
        for opp_name in base_opponent_names:
            opp_model = resolve_model(opp_name)
            w, l, d   = evaluate_dqn(dqn_online, opp_model)
            eval_results[opp_name] = {
                "wins": w, "losses": l, "draws": d,
                "win_rate": round(w / EVAL_GAMES, 2)
            }
            print(f"    vs {opp_name:45s}  {w}W {l}L {d}D")

        # also evaluate against PG agent if loaded
        if "pg_iter_40.keras" in usable_models:
            pg_model   = usable_models["pg_iter_40.keras"]
            w2, l2, d2 = evaluate_dqn(dqn_online, pg_model)
            eval_results["pg_iter_40.keras"] = {
                "wins": w2, "losses": l2, "draws": d2,
                "win_rate": round(w2 / EVAL_GAMES, 2)
            }
            print(f"    vs pg_iter_40.keras  {w2}W {l2}L {d2}D")

        benchmark_wins = eval_results["partner_cnn.keras"]["wins"]
        is_best = benchmark_wins > best_eval_wins
        if is_best:
            best_eval_wins = benchmark_wins
            best_ckpt_path = ckpt_path
            print(f"  *** new best ({benchmark_wins}/{EVAL_GAMES} vs benchmark) ***")

        append_jsonl(EVAL_METRICS_PATH, {
            "iteration":          iteration,
            "timestamp":          datetime.datetime.now().isoformat(),
            "checkpoint":         ckpt_path,
            "epsilon":            round(epsilon, 4),
            "dqn_snapshots":      len(dqn_snapshot_names),
            "eval":               eval_results,
            "is_best":            is_best,
        })

print(f"\ntraining complete")
print(f"best eval wins (vs partner_cnn, {EVAL_GAMES} games): {best_eval_wins}")
print(f"best checkpoint: {best_ckpt_path}")
print(f"training metrics : {TRAIN_METRICS_PATH}")
print(f"eval metrics     : {EVAL_METRICS_PATH}")
