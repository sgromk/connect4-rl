"""
10_pg_train.py  —  Policy Gradient training loop (corrected)

Fixes applied (vs original 10_pg_train_loop.py):
  Fix 1+2  Correct REINFORCE: reward is placed only at the terminal step and
           discounted returns are computed per-game immediately after each game
           ends.  The buffer stores (state, action, G) tuples with pre-computed
           returns so pg_update never re-discounts shuffled cross-game data.
  Fix 3    A second independent load_model call creates a frozen copy of M1
           ("m1_resnet_frozen") as its own Python object.  Gradient
           updates to main_model no longer change the baseline opponent.
  Fix 5    pick_move_sample auto-detects logit-output models (e.g. Transformer)
           by checking for negative values in the raw output and applies a
           numerically-stable softmax instead of clipping negatives to zero.

All training and evaluation metrics are appended to JSONL files under
../metrics/ so every run can be analysed later without re-running training.
Load them with:  pd.read_json("../metrics/pg_training.jsonl", lines=True)
"""

import os, sys, json, random, datetime
from collections import deque

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw

# ──────────────────────────────────────────────────
# config
# ──────────────────────────────────────────────────
MODEL_DIR      = "../models"
CKPT_DIR       = "../models/pg_checkpoints"
METRICS_DIR    = "../metrics"
os.makedirs(CKPT_DIR,    exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

MAIN_MODEL_NAME     = "own_cnn.keras"
N_ITER              = 40
GAMES_PER_ITER      = 40
BATCH_SIZE          = 128
MAX_MEMORY          = 5000
MIN_MEMORY_TO_TRAIN = 512
SAVE_EVERY          = 5
MAX_SNAPSHOTS       = 4
GAMMA               = 0.99
LR                  = 3e-5
TEMPERATURE         = 0.7     # <1 sharpens move distribution during self-play
EVAL_GAMES          = 10      # deterministic games per opponent at eval checkpoints

TRAIN_METRICS_PATH  = os.path.join(METRICS_DIR, "pg_training.jsonl")
EVAL_METRICS_PATH   = os.path.join(METRICS_DIR, "pg_eval.jsonl")

# ──────────────────────────────────────────────────
# custom objects needed to load connect4_final_4 models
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
        self.att          = layers.MultiHeadAttention(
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
# load all base opponent models
# ──────────────────────────────────────────────────
print("loading opponent models…")
usable_models = {}

for name in ["own_cnn_v2.keras", "own_cnn.keras", "own_transformer.keras"]:
    usable_models[name] = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, name))
    print("  loaded:", name)

usable_models["partner_cnn.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_cnn.keras"),
    custom_objects=_CUSTOM)
print("  loaded: partner_cnn.keras")

usable_models["partner_transformer.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_transformer.keras"),
    custom_objects=_CUSTOM)
print("  loaded: partner_transformer.keras")

# FIX 3 ── two separate load_model calls produce two independent Python objects.
# main_model is the model being trained.
# m1_resnet_frozen is a snapshot of the original weights that never changes.
main_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, MAIN_MODEL_NAME))
print(f"  loaded M1 for training: {MAIN_MODEL_NAME}")

usable_models["m1_resnet_frozen.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, MAIN_MODEL_NAME))
print("  loaded frozen M1 baseline opponent: m1_resnet_frozen.keras")

# ──────────────────────────────────────────────────
# opponent pool
# ──────────────────────────────────────────────────
# base opponents are permanent and never removed
BASE_OPPONENTS = [
    "partner_cnn.keras",
    "partner_transformer.keras",
    "own_cnn_v2.keras",
    "own_cnn.keras",
    "own_transformer.keras",
    "m1_resnet_frozen.keras",   # FIX 3: frozen original, not live M1
]

# maps name → sampling weight for the base opponents
BASE_WEIGHTS = {
    "partner_cnn.keras":         0.35,
    "partner_transformer.keras": 0.10,
    "own_cnn_v2.keras":                  0.10,
    "own_cnn.keras":                     0.08,
    "own_transformer.keras":             0.05,
    "m1_resnet_frozen.keras":       0.12,
}

# full paths of saved M1 snapshots added as the loop progresses
snapshot_opponents = []

def get_opponent_pool():
    """Returns (names list, normalised weight array) for the current pool."""
    names = BASE_OPPONENTS + snapshot_opponents
    w = []
    for n in names:
        if n in BASE_WEIGHTS:
            w.append(BASE_WEIGHTS[n])
        else:
            w.append(0.20 / max(1, len(snapshot_opponents)))
    w = np.array(w, dtype=np.float32)
    w /= w.sum()
    return names, w

def resolve_model(name):
    """Return a loaded model by name (from cache or disk)."""
    if name in usable_models:
        return usable_models[name]
    m = tf.keras.models.load_model(name)
    usable_models[name] = m          # cache so we don't reload on every game
    return m

# ──────────────────────────────────────────────────
# FIX 5 ── pick_move_sample handles logit-output models
# ──────────────────────────────────────────────────
def pick_move_sample(model, board, temperature=TEMPERATURE):
    """
    Sample a move from the model's output distribution over legal columns.

    Works correctly for both softmax-probability outputs (CNN models) and
    raw-logit outputs (Transformer models).  The original code clipped
    negative values to 0 before renormalising, which silently zeroed out
    columns the Transformer considered bad rather than assigning them a small
    probability.  We now detect negative outputs and apply a numerically-stable
    softmax instead.
    """
    x   = board[None, ...].astype(np.float32)
    raw = model(x, training=False).numpy().ravel()
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

    illegal = board[0].sum(axis=1) > 0

    # FIX 5: if any value is negative the model outputs logits — apply softmax.
    # If all values are non-negative treat them as (possibly un-normalised) probs.
    if raw.min() < 0:
        raw = raw - raw.max()       # shift for numerical stability
        raw = np.exp(raw)
    else:
        raw = np.maximum(raw, 0.0)

    raw[illegal] = 0.0

    if raw.sum() <= 0:
        legal = np.where(~illegal)[0]
        return int(np.random.choice(legal)), None

    probs = raw / raw.sum()

    # temperature: p(a) ∝ p(a)^(1/T).  T<1 sharpens, T>1 flattens.
    if temperature != 1.0:
        probs = np.power(probs, 1.0 / temperature)
        probs[illegal] = 0.0
        s = probs.sum()
        if s <= 0:
            legal = np.where(~illegal)[0]
            return int(np.random.choice(legal)), None
        probs = probs / s

    move = int(np.random.choice(len(probs), p=probs))
    return move, probs


def pick_move_smart_opponent(model, board):
    """
    Enhanced opponent move selection per the project spec:
      1. Play any immediate winning move.
      2. Block any immediate winning threat from M1.
      3. Fall back to stochastic NN sampling.
    This creates adversarial pressure that forces M1 to learn meaningful
    strategy rather than exploiting opponents that miss obvious wins/blocks.
    """
    illegal = board[0].sum(axis=1) > 0
    legal   = list(np.where(~illegal)[0])

    for col in legal:                    # 1. win immediately
        b = board.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col

    flipped = board[:, :, [1, 0]]       # 2. block M1's immediate threat
    for col in legal:
        b = flipped.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col

    move, _ = pick_move_sample(model, board)   # 3. NN fallback
    return move


def pick_move_argmax(model, board):
    """Greedy (deterministic) move selection — used during evaluation."""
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
# random opening helper
# ──────────────────────────────────────────────────
def apply_random_opening(board, n_moves):
    current = 0
    for _ in range(n_moves):
        legal = np.where(board[0].sum(axis=1) == 0)[0]
        if len(legal) == 0:
            break
        apply_move(board, int(np.random.choice(legal)), current)
        if check_win(board, current) or is_draw(board):
            return None
        board    = board[:, :, [1, 0]]
        current  = 1 - current
    return board

# ──────────────────────────────────────────────────
# FIX 1+2 ── correct discounted returns
# ──────────────────────────────────────────────────
def compute_discounted_returns(n_steps, terminal_reward, gamma=GAMMA):
    """
    Standard episodic REINFORCE return: reward is 0 at every intermediate step
    and terminal_reward at the last step.  Discounting propagates backward so
    G[t] = gamma^(T-t) * terminal_reward.

    This replaces the original approach of assigning terminal_reward to every
    step (which inflated early-move returns) and calling discounted_returns on
    a shuffled cross-game batch (which had no temporal meaning).
    """
    G = np.array(
        [(gamma ** (n_steps - 1 - t)) * terminal_reward for t in range(n_steps)],
        dtype=np.float32
    )
    return G

# ──────────────────────────────────────────────────
# game loop
# ──────────────────────────────────────────────────
def play_one_pg_game(main_model, opponent_model,
                     main_goes_first=True, max_random_opening=4):
    """
    Play one self-play game.  Returns:
      states          — list of board arrays (M1's perspective, channel 0 = M1)
      actions         — list of column indices M1 chose
      terminal_reward — scalar: +1 win, -1 loss, 0 draw
      result          — string: "main" | "opp" | "draw"
    """
    board = new_board()

    n_rand = np.random.randint(0, max_random_opening + 1)
    opened = apply_random_opening(board.copy(), n_rand)
    if opened is not None:
        board = opened

    states  = []
    actions = []
    current = "main" if main_goes_first else "opp"

    for _ in range(42):
        if current == "main":
            state_snap = board.copy()
            move, _    = pick_move_sample(main_model, board)
            apply_move(board, move, 0)

            states.append(state_snap)
            actions.append(move)

            if check_win(board, 0):
                return states, actions, 1.0, "main"
            if is_draw(board):
                return states, actions, 0.0, "draw"

            board   = board[:, :, [1, 0]]
            current = "opp"

        else:
            move = pick_move_smart_opponent(opponent_model, board)
            apply_move(board, move, 0)

            if check_win(board, 0):
                return states, actions, -1.0, "opp"
            if is_draw(board):
                return states, actions, 0.0, "draw"

            board   = board[:, :, [1, 0]]
            current = "main"

    return states, actions, 0.0, "draw"

# ──────────────────────────────────────────────────
# batch collection — stores (state, action, G) tuples
# ──────────────────────────────────────────────────
def collect_pg_batch(main_model, n_games=GAMES_PER_ITER):
    """
    Plays n_games, computes discounted returns PER GAME, and returns a flat
    list of (state, action, G) ready to be pushed into the replay buffer.
    """
    new_tuples = []
    main_wins = opp_wins = draws = 0
    game_lens = []
    opponents_faced = []

    names, weights = get_opponent_pool()

    for _ in range(n_games):
        opp_name  = np.random.choice(names, p=weights)
        opp_model = resolve_model(opp_name)
        first     = bool(np.random.randint(0, 2))

        states, actions, terminal_reward, result = play_one_pg_game(
            main_model, opp_model, main_goes_first=first)

        if result == "main":
            main_wins += 1
        elif result == "opp":
            opp_wins  += 1
        else:
            draws     += 1

        game_lens.append(len(states))
        opponents_faced.append(opp_name)

        if len(states) == 0:
            continue

        # FIX 1+2: compute per-game returns before storing
        G = compute_discounted_returns(len(states), terminal_reward)
        for s, a, g in zip(states, actions, G):
            new_tuples.append((s, a, g))

    return new_tuples, main_wins, opp_wins, draws, game_lens, opponents_faced

# ──────────────────────────────────────────────────
# PG gradient step
# ──────────────────────────────────────────────────
def pg_update(model, buffer, optimizer, batch_size=BATCH_SIZE):
    """
    Sample batch_size (state, action, G) tuples from the buffer and take one
    gradient step.  G values are pre-computed so there is no re-discounting.
    """
    if len(buffer) < batch_size:
        return None

    batch = random.sample(list(buffer), batch_size)
    X     = np.array([b[0] for b in batch], dtype=np.float32)
    y     = np.array([b[1] for b in batch], dtype=np.int32)
    G     = np.array([b[2] for b in batch], dtype=np.float32)

    # normalise returns for stable gradients
    if G.std() > 1e-8:
        G = (G - G.mean()) / (G.std() + 1e-8)

    with tf.GradientTape() as tape:
        probs        = model(X, training=True)
        chosen_probs = tf.gather(probs, y, axis=1, batch_dims=1)
        log_probs    = tf.math.log(chosen_probs + 1e-8)
        loss         = -tf.reduce_mean(log_probs * G)

    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss.numpy())

# ──────────────────────────────────────────────────
# evaluation (perspective-correct)
# ──────────────────────────────────────────────────
def play_eval_game(model_a, model_b):
    """
    Plays one evaluation game with perspective flipping so each model always
    sees its own pieces in channel 0, consistent with how they were trained.
    Returns "a", "b", or "draw".
    """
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


def evaluate_vs(main_model, opp_model, n_games=EVAL_GAMES):
    """Runs n_games alternating first-move; returns (wins, losses, draws)."""
    wins = losses = draws = 0
    for i in range(n_games):
        if i % 2 == 0:
            result = play_eval_game(main_model, opp_model)
            if result == "a":    wins   += 1
            elif result == "b":  losses += 1
            else:                draws  += 1
        else:
            result = play_eval_game(opp_model, main_model)
            if result == "b":    wins   += 1
            elif result == "a":  losses += 1
            else:                draws  += 1
    return wins, losses, draws

# ──────────────────────────────────────────────────
# metrics helpers
# ──────────────────────────────────────────────────
def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

# ──────────────────────────────────────────────────
# training loop
# ──────────────────────────────────────────────────
optimizer     = tf.keras.optimizers.Adam(learning_rate=LR)
memory_buffer = deque(maxlen=MAX_MEMORY)   # stores (state, action, G) tuples
best_eval_wins  = -1
best_ckpt_path  = None

print(f"\nstarting PG training   M1={MAIN_MODEL_NAME}")
print(f"iters={N_ITER}  games/iter={GAMES_PER_ITER}  batch={BATCH_SIZE}  γ={GAMMA}  T={TEMPERATURE}\n")

for iteration in range(1, N_ITER + 1):
    t0 = datetime.datetime.now()

    new_tuples, main_wins, opp_wins, draws, game_lens, opp_faced = \
        collect_pg_batch(main_model, n_games=GAMES_PER_ITER)

    memory_buffer.extend(new_tuples)

    loss_val = (pg_update(main_model, memory_buffer, optimizer)
                if len(memory_buffer) >= MIN_MEMORY_TO_TRAIN else None)

    win_rate  = main_wins / GAMES_PER_ITER
    pool_size = len(get_opponent_pool()[0])

    print(f"iter {iteration:02d}  W/L/D={main_wins}/{opp_wins}/{draws}"
          f"  wr={win_rate:.2f}  buf={len(memory_buffer)}"
          f"  loss={loss_val:.5f}" if loss_val else
          f"iter {iteration:02d}  W/L/D={main_wins}/{opp_wins}/{draws}"
          f"  wr={win_rate:.2f}  buf={len(memory_buffer)}  loss=None")

    # per-opponent win breakdown (needed for learning-curve-per-opponent plots)
    opp_wins_by_name  = {}
    opp_games_by_name = {}
    for name in set(opp_faced):
        indices = [i for i, n in enumerate(opp_faced) if n == name]
        # game_lens tracks M1 move counts; result is in new_tuples sign but
        # the simplest per-opponent stat we can derive here is just counts
        opp_games_by_name[name] = len(indices)

    # ── per-iteration metrics ──
    append_jsonl(TRAIN_METRICS_PATH, {
        "iteration":       iteration,
        "timestamp":       t0.isoformat(),
        "main_wins":       main_wins,
        "opp_wins":        opp_wins,
        "draws":           draws,
        "win_rate":        round(win_rate, 4),
        "games":           GAMES_PER_ITER,
        "new_samples":     len(new_tuples),
        "buffer_size":     len(memory_buffer),
        "pool_size":       pool_size,
        "loss":            round(loss_val, 6) if loss_val is not None else None,
        "avg_game_len":    round(float(np.mean(game_lens)), 2) if game_lens else None,
        "min_game_len":    int(min(game_lens)) if game_lens else None,
        "max_game_len":    int(max(game_lens)) if game_lens else None,
        "opponent_dist":   opp_games_by_name,
    })

    # ── checkpoint + full evaluation every SAVE_EVERY iterations ──
    if iteration % SAVE_EVERY == 0:
        ckpt_path = os.path.join(CKPT_DIR, f"pg_iter_{iteration:02d}.keras")
        main_model.save(ckpt_path)

        # add snapshot to opponent pool, cap at MAX_SNAPSHOTS
        # DO NOT cache in usable_models here — resolve_model will load the saved
        # file from disk on first use, giving a truly frozen copy of the weights.
        snapshot_opponents.append(ckpt_path)
        if len(snapshot_opponents) > MAX_SNAPSHOTS:
            snapshot_opponents[:] = snapshot_opponents[-MAX_SNAPSHOTS:]

        print(f"  saved {ckpt_path}")

        # evaluate against every base opponent
        eval_results = {}
        for opp_name in BASE_OPPONENTS:
            w, l, d = evaluate_vs(main_model, resolve_model(opp_name))
            eval_results[opp_name] = {
                "wins": w, "losses": l, "draws": d,
                "win_rate": round(w / EVAL_GAMES, 2)
            }
            print(f"    vs {opp_name:45s}  {w}W {l}L {d}D")

        # also evaluate against partner_cnn as the primary benchmark
        benchmark_wins = eval_results["partner_cnn.keras"]["wins"]
        is_best = benchmark_wins > best_eval_wins
        if is_best:
            best_eval_wins = benchmark_wins
            best_ckpt_path = ckpt_path
            print(f"  *** new best ({benchmark_wins}/{EVAL_GAMES} vs benchmark) ***")

        append_jsonl(EVAL_METRICS_PATH, {
            "iteration":  iteration,
            "timestamp":  datetime.datetime.now().isoformat(),
            "checkpoint": ckpt_path,
            "pool_size":  len(get_opponent_pool()[0]),
            "eval":       eval_results,
            "is_best":    is_best,
        })

print(f"\ntraining complete")
print(f"best eval wins (vs partner_cnn, {EVAL_GAMES} games): {best_eval_wins}")
print(f"best checkpoint: {best_ckpt_path}")
print(f"training metrics : {TRAIN_METRICS_PATH}")
print(f"eval metrics     : {EVAL_METRICS_PATH}")
