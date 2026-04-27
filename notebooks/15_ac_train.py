"""
15_ac_train.py  —  Actor-Critic (A2C) training loop

Architecture: shared-body actor-critic model, forked from the PG checkpoint.
  · Body (all layers before the PG policy head) is reused directly.
  · Actor head: Dense(7, softmax) — warm-started from the PG policy head weights.
  · Critic head: Dense(1)         — randomly initialised state-value baseline V(s).

Algorithm: MC Actor-Critic with per-iteration on-policy batches.
  · Collect N games stochastically using the actor policy (temperature sampling).
  · Compute per-game discounted returns G_t  (same formula as REINFORCE).
  · Advantage: A_t = G_t − stop_grad(V(s_t))
  · Normalise advantages per mini-batch for stable gradient magnitudes.
  · Actor loss:  −E[log π(a|s) · A_t]
  · Critic loss:  MSE(G_t, V(s_t))
  · Entropy bonus: +E[H(π(·|s))]           prevents premature policy collapse
  · Total:  actor_loss + VALUE_COEFF · critic_loss − ENTROPY_COEFF · entropy
  · Gradient clipping at GRAD_CLIP L2 norm.
  · GRAD_STEPS_PER_ITER mini-batch passes over each iteration's fresh data.
  · Data is NOT reused across iterations — strictly on-policy.

Improvements over plain REINFORCE (10_pg_train.py):
  1. Advantage baseline (critic) dramatically reduces gradient variance.
  2. Multiple gradient steps per iteration make better use of collected data.
  3. Gradient clipping prevents catastrophic weight updates.
  4. Entropy regularisation keeps the policy exploratory throughout training.

Checkpoints:
  · Full dual-head model saved to ac_checkpoints/ac_iter_NNN.keras
  · Policy-only model saved to ac_checkpoints/ac_policy_iter_NNN.keras
    (used in the opponent pool — compatible with pick_move_sample)
"""

import os, sys, json, random, datetime

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw

# ── config ────────────────────────────────────────────────────────────────────
MODEL_DIR   = "../models"
PG_DIR      = "../models/pg_checkpoints"
AC_DIR      = "../models/ac_checkpoints"
METRICS_DIR = "../metrics"
os.makedirs(AC_DIR,      exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

N_ITER              = 100
GAMES_PER_ITER      = 40
GRAD_STEPS_PER_ITER = 10    # mini-batch gradient steps per iteration
BATCH_SIZE          = 256
LR                  = 1e-4
GAMMA               = 0.99
VALUE_COEFF         = 0.5   # critic loss weight
ENTROPY_COEFF       = 0.01  # entropy bonus weight
GRAD_CLIP           = 1.0   # max gradient L2 norm
TEMPERATURE         = 1.0   # actor sampling temperature during training
MAX_AC_SNAPSHOTS    = 4
SAVE_EVERY          = 10
EVAL_GAMES          = 20

TRAIN_METRICS_PATH = os.path.join(METRICS_DIR, "ac_training.jsonl")
EVAL_METRICS_PATH  = os.path.join(METRICS_DIR, "ac_eval.jsonl")

# ── custom objects for loading project-1 models ───────────────────────────────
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
        sparse_categorical_crossentropy_with_label_smoothing,
}

# ── actor-critic model ────────────────────────────────────────────────────────
def build_actor_critic(pg_checkpoint_path):
    """
    Fork a saved PG policy model into a shared-body actor-critic.

    Strategy: identify the last Dense layer in the PG model (the policy head),
    tap its input tensor as the shared body output, and attach two new heads:
      · actor  — Dense(7, softmax), warm-started from PG's policy head weights
      · critic — Dense(1),          randomly initialised

    Using the PG model's own layer objects means zero architectural mismatch:
    the body is an exact reuse, not a copy, so all feature extraction knowledge
    transfers perfectly regardless of the underlying architecture (CNN / ResNet).
    """
    pg = tf.keras.models.load_model(pg_checkpoint_path)

    # walk backwards to find the last Dense layer (policy head)
    last_dense_idx = max(
        i for i, lyr in enumerate(pg.layers)
        if isinstance(lyr, layers.Dense)
    )

    # tap the tensor that feeds into the policy head → shared body output
    body_out = pg.layers[last_dense_idx].input

    actor_out  = layers.Dense(7, activation="softmax", name="actor")(body_out)
    critic_out = layers.Dense(1, name="critic")(body_out)
    ac_model   = Model(inputs=pg.input, outputs=[actor_out, critic_out])

    # warm-start the actor head with the PG policy weights
    try:
        ac_model.get_layer("actor").set_weights(
            pg.layers[last_dense_idx].get_weights())
        print("  warm-start: actor head ← PG policy head weights")
    except Exception as e:
        print(f"  warm-start: actor head shape mismatch ({e}); using random init")

    print(f"  warm-start: {last_dense_idx} body layers reused from {pg_checkpoint_path}")
    print("  warm-start: critic head randomly initialised")
    del pg
    return ac_model

# ── load base opponent models ─────────────────────────────────────────────────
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

_pg_best = os.path.join(PG_DIR, "pg_iter_40.keras")
if os.path.exists(_pg_best):
    usable_models["pg_iter_40.keras"] = tf.keras.models.load_model(_pg_best)
    print("  loaded: pg_iter_40.keras  (PG best)")
else:
    print("  PG checkpoint not found, skipping:", _pg_best)

# ── opponent pool ─────────────────────────────────────────────────────────────
BASE_OPPONENTS = [
    "own_cnn_v2.keras", "own_cnn.keras", "m1_resnet.keras",
    "own_transformer.keras", "partner_cnn.keras", "partner_transformer.keras",
]
if "pg_iter_40.keras" in usable_models:
    BASE_OPPONENTS.append("pg_iter_40.keras")

# AC self-play snapshots (policy-only, single-output — compatible with pick_move_sample)
ac_snapshot_names = []

def get_opponent_pool():
    return BASE_OPPONENTS + ac_snapshot_names

def resolve_model(name):
    if name in usable_models:
        return usable_models[name]
    m = tf.keras.models.load_model(name)
    usable_models[name] = m
    return m

# ── move selection ────────────────────────────────────────────────────────────
def pick_move_sample(model, board):
    """Stochastic move for base opponents (handles softmax probs and logits)."""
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
    probs = raw / raw.sum()
    return int(np.random.choice(len(probs), p=probs))


def pick_move_ac_sample(ac_model, board, temperature=TEMPERATURE):
    """Stochastic move for the AC agent (uses actor head only)."""
    x = board[None, ...].astype(np.float32)
    actor_probs, _ = ac_model(x, training=False)
    probs = actor_probs.numpy().ravel()
    illegal = board[0].sum(axis=1) > 0
    probs[illegal] = 0.0
    if probs.sum() <= 0:
        return int(np.random.choice(np.where(~illegal)[0]))
    probs = probs / probs.sum()
    if temperature != 1.0:
        probs = np.power(probs, 1.0 / temperature)
        probs[illegal] = 0.0
        if probs.sum() <= 0:
            return int(np.random.choice(np.where(~illegal)[0]))
        probs = probs / probs.sum()
    return int(np.random.choice(7, p=probs))


def pick_move_ac_greedy(ac_model, board):
    """Greedy move for evaluation (argmax over actor probabilities)."""
    x = board[None, ...].astype(np.float32)
    actor_probs, _ = ac_model(x, training=False)
    probs = actor_probs.numpy().ravel()
    illegal = board[0].sum(axis=1) > 0
    probs[illegal] = 0.0
    if probs.sum() <= 0:
        return int(np.random.choice(np.where(~illegal)[0]))
    return int(np.argmax(probs))


def pick_move_smart_opponent(model, board):
    """Win immediately → block → sample NN."""
    illegal = board[0].sum(axis=1) > 0
    legal   = list(np.where(~illegal)[0])
    for col in legal:
        b = board.copy(); apply_move(b, col, 0)
        if check_win(b, 0): return col
    flipped = board[:, :, [1, 0]]
    for col in legal:
        b = flipped.copy(); apply_move(b, col, 0)
        if check_win(b, 0): return col
    return pick_move_sample(model, board)

# ── random opening ────────────────────────────────────────────────────────────
def apply_random_opening(board, n_moves):
    current = 0
    for _ in range(n_moves):
        legal = np.where(board[0].sum(axis=1) == 0)[0]
        if len(legal) == 0:
            break
        apply_move(board, int(np.random.choice(legal)), current)
        if check_win(board, current) or is_draw(board):
            return None
        board   = board[:, :, [1, 0]]
        current = 1 - current
    return board

# ── discounted returns ────────────────────────────────────────────────────────
def compute_discounted_returns(n_steps, terminal_reward, gamma=GAMMA):
    return np.array(
        [(gamma ** (n_steps - 1 - t)) * terminal_reward for t in range(n_steps)],
        dtype=np.float32)

# ── game loop ─────────────────────────────────────────────────────────────────
def play_one_ac_game(ac_model, opponent_model,
                     ac_goes_first=True, max_random_opening=4):
    """
    Play one game and return:
      states          — board arrays from the AC agent's perspective
      actions         — column indices chosen by the AC agent
      terminal_reward — +1 win, −1 loss, 0 draw
      result          — "win" | "loss" | "draw"
    """
    board  = new_board()
    n_rand = np.random.randint(0, max_random_opening + 1)
    opened = apply_random_opening(board.copy(), n_rand)
    if opened is not None:
        board = opened

    states, actions = [], []
    current = "ac" if ac_goes_first else "opp"

    for _ in range(42):
        if current == "ac":
            state_snap = board.copy()
            move = pick_move_ac_sample(ac_model, board)
            apply_move(board, move, 0)
            states.append(state_snap)
            actions.append(move)
            if check_win(board, 0):
                return states, actions, 1.0, "win"
            if is_draw(board):
                return states, actions, 0.0, "draw"
            board   = board[:, :, [1, 0]]
            current = "opp"
        else:
            move = pick_move_smart_opponent(opponent_model, board)
            apply_move(board, move, 0)
            if check_win(board, 0):
                return states, actions, -1.0, "loss"
            if is_draw(board):
                return states, actions, 0.0, "draw"
            board   = board[:, :, [1, 0]]
            current = "ac"

    return states, actions, 0.0, "draw"

# ── on-policy batch collection ────────────────────────────────────────────────
def collect_ac_batch(ac_model, n_games=GAMES_PER_ITER):
    """
    Play n_games and return a flat list of (state, action, return) tuples.
    Data is fresh each call — NOT accumulated across iterations.
    """
    tuples = []
    wins = losses = draws = 0
    game_lens = []
    opp_faced = []
    pool = get_opponent_pool()

    for _ in range(n_games):
        opp_name  = random.choice(pool)
        opp_model = resolve_model(opp_name)
        first     = bool(np.random.randint(0, 2))

        states, actions, terminal_reward, result = play_one_ac_game(
            ac_model, opp_model, ac_goes_first=first)

        if   result == "win":  wins   += 1
        elif result == "loss": losses += 1
        else:                  draws  += 1

        game_lens.append(len(states))
        opp_faced.append(opp_name)

        if len(states) == 0:
            continue

        G = compute_discounted_returns(len(states), terminal_reward)
        for s, a, g in zip(states, actions, G):
            tuples.append((s, a, g))

    return tuples, wins, losses, draws, game_lens, opp_faced

# ── AC gradient update ────────────────────────────────────────────────────────
optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

def ac_update(ac_model, batch_tuples):
    """
    Run GRAD_STEPS_PER_ITER mini-batch gradient steps over the iteration data.
    Returns a dict of scalar losses averaged across steps, or None if the batch
    is too small.
    """
    if len(batch_tuples) < BATCH_SIZE:
        return None

    all_states  = np.array([t[0] for t in batch_tuples], dtype=np.float32)
    all_actions = np.array([t[1] for t in batch_tuples], dtype=np.int32)
    all_returns = np.array([t[2] for t in batch_tuples], dtype=np.float32)

    totals = {"total": 0.0, "actor": 0.0, "critic": 0.0, "entropy": 0.0}

    for _ in range(GRAD_STEPS_PER_ITER):
        idx = np.random.choice(len(batch_tuples), BATCH_SIZE, replace=False)
        states  = tf.constant(all_states[idx],  dtype=tf.float32)
        actions = tf.constant(all_actions[idx], dtype=tf.int32)
        returns = tf.constant(all_returns[idx], dtype=tf.float32)

        with tf.GradientTape() as tape:
            actor_probs, values = ac_model(states, training=True)
            values = tf.squeeze(values, axis=-1)

            # advantage with per-batch normalisation
            advantages = returns - tf.stop_gradient(values)
            adv_mean, adv_var = tf.nn.moments(advantages, axes=[0])
            advantages = (advantages - adv_mean) / (tf.sqrt(adv_var) + 1e-8)

            # actor loss: policy gradient with advantage baseline
            chosen_probs = tf.gather(actor_probs, actions, axis=1, batch_dims=1)
            log_probs    = tf.math.log(chosen_probs + 1e-8)
            actor_loss   = -tf.reduce_mean(log_probs * advantages)

            # critic loss: MSE on state values
            critic_loss  = tf.reduce_mean(tf.square(returns - values))

            # entropy bonus: encourage exploration
            entropy      = -tf.reduce_sum(
                actor_probs * tf.math.log(actor_probs + 1e-8), axis=-1)
            entropy_mean = tf.reduce_mean(entropy)

            total_loss = (actor_loss
                          + VALUE_COEFF   * critic_loss
                          - ENTROPY_COEFF * entropy_mean)

        grads = tape.gradient(total_loss, ac_model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, GRAD_CLIP)
        optimizer.apply_gradients(zip(grads, ac_model.trainable_variables))

        totals["total"]   += float(total_loss.numpy())
        totals["actor"]   += float(actor_loss.numpy())
        totals["critic"]  += float(critic_loss.numpy())
        totals["entropy"] += float(entropy_mean.numpy())

    n = GRAD_STEPS_PER_ITER
    return {k: round(v / n, 6) for k, v in totals.items()}

# ── evaluation ────────────────────────────────────────────────────────────────
def play_eval_game_ac(ac_model, opponent_model, ac_first=True):
    """AC uses greedy actor; opponent uses stochastic sampling."""
    board   = new_board()
    current = "ac" if ac_first else "opp"
    for _ in range(42):
        if current == "ac":
            move = pick_move_ac_greedy(ac_model, board)
            apply_move(board, move, 0)
            if check_win(board, 0): return "win"
            if is_draw(board):      return "draw"
            board   = board[:, :, [1, 0]]
            current = "opp"
        else:
            move = pick_move_sample(opponent_model, board)
            apply_move(board, move, 0)
            if check_win(board, 0): return "loss"
            if is_draw(board):      return "draw"
            board   = board[:, :, [1, 0]]
            current = "ac"
    return "draw"

def evaluate_ac(ac_model, opponent_model, n_games=EVAL_GAMES):
    wins = losses = draws = 0
    for i in range(n_games):
        r = play_eval_game_ac(ac_model, opponent_model, ac_first=(i % 2 == 0))
        if   r == "win":  wins   += 1
        elif r == "loss": losses += 1
        else:             draws  += 1
    return wins, losses, draws

# ── metrics ───────────────────────────────────────────────────────────────────
def append_jsonl(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

# ── initialise model ──────────────────────────────────────────────────────────
print("\nbuilding actor-critic model…")
if not os.path.exists(_pg_best):
    raise FileNotFoundError(
        f"PG checkpoint not found: {_pg_best}\n"
        "Run 10_pg_train.py first.")

ac_model = build_actor_critic(_pg_best)

best_eval_wins = -1
best_ckpt_path = None

print(f"\nstarting AC training")
print(f"iters={N_ITER}  games/iter={GAMES_PER_ITER}  "
      f"grad_steps={GRAD_STEPS_PER_ITER}  batch={BATCH_SIZE}  "
      f"lr={LR}  γ={GAMMA}  T={TEMPERATURE}\n")

# ── training loop ─────────────────────────────────────────────────────────────
for iteration in range(1, N_ITER + 1):
    t0   = datetime.datetime.now()
    pool = get_opponent_pool()

    batch, wins, losses, draws, game_lens, opp_faced = collect_ac_batch(ac_model)

    loss_info = ac_update(ac_model, batch)

    win_rate = wins / GAMES_PER_ITER

    if loss_info:
        print(f"iter {iteration:03d}  W/L/D={wins}/{losses}/{draws}"
              f"  wr={win_rate:.2f}"
              f"  actor={loss_info['actor']:+.4f}"
              f"  critic={loss_info['critic']:.4f}"
              f"  entropy={loss_info['entropy']:.4f}"
              f"  samples={len(batch)}")
    else:
        print(f"iter {iteration:03d}  W/L/D={wins}/{losses}/{draws}"
              f"  wr={win_rate:.2f}  loss=None  samples={len(batch)}")

    opp_dist = {}
    for name in set(opp_faced):
        opp_dist[name] = opp_faced.count(name)

    append_jsonl(TRAIN_METRICS_PATH, {
        "iteration":    iteration,
        "timestamp":    t0.isoformat(),
        "ac_wins":      wins,
        "ac_losses":    losses,
        "draws":        draws,
        "win_rate":     round(win_rate, 4),
        "games":        GAMES_PER_ITER,
        "samples":      len(batch),
        "pool_size":    len(pool),
        "ac_snapshots": len(ac_snapshot_names),
        "avg_game_len": round(float(np.mean(game_lens)), 2) if game_lens else None,
        "loss_total":   loss_info["total"]   if loss_info else None,
        "loss_actor":   loss_info["actor"]   if loss_info else None,
        "loss_critic":  loss_info["critic"]  if loss_info else None,
        "entropy":      loss_info["entropy"] if loss_info else None,
        "opponent_dist": opp_dist,
    })

    if iteration % SAVE_EVERY == 0:
        # save full dual-head model
        ckpt_path = os.path.join(AC_DIR, f"ac_iter_{iteration:03d}.keras")
        ac_model.save(ckpt_path)
        print(f"  saved {ckpt_path}")

        # save policy-only model for opponent pool
        # (single-output — compatible with pick_move_sample used by all base opponents)
        policy_model = Model(
            inputs=ac_model.input,
            outputs=ac_model.get_layer("actor").output,
            name="ac_policy")
        policy_path = os.path.join(AC_DIR, f"ac_policy_iter_{iteration:03d}.keras")
        policy_model.save(policy_path)
        print(f"  saved {policy_path}  (policy-only, for opponent pool)")

        ac_snapshot_names.append(policy_path)
        if len(ac_snapshot_names) > MAX_AC_SNAPSHOTS:
            ac_snapshot_names[:] = ac_snapshot_names[-MAX_AC_SNAPSHOTS:]
        print(f"  AC pool now has {len(ac_snapshot_names)} snapshot(s)")

        eval_results = {}
        for opp_name in BASE_OPPONENTS:
            opp_model = resolve_model(opp_name)
            w, l, d   = evaluate_ac(ac_model, opp_model)
            eval_results[opp_name] = {
                "wins": w, "losses": l, "draws": d,
                "win_rate": round(w / EVAL_GAMES, 2)
            }
            print(f"    vs {opp_name:45s}  {w}W {l}L {d}D")

        benchmark_wins = eval_results.get("partner_cnn.keras", {}).get("wins", 0)
        is_best = benchmark_wins > best_eval_wins
        if is_best:
            best_eval_wins = benchmark_wins
            best_ckpt_path = ckpt_path
            print(f"  *** new best ({benchmark_wins}/{EVAL_GAMES} vs partner_cnn) ***")

        append_jsonl(EVAL_METRICS_PATH, {
            "iteration":    iteration,
            "timestamp":    datetime.datetime.now().isoformat(),
            "checkpoint":   ckpt_path,
            "ac_snapshots": len(ac_snapshot_names),
            "eval":         eval_results,
            "is_best":      is_best,
        })

print(f"\ntraining complete")
print(f"best eval wins (vs partner_cnn, {EVAL_GAMES} games): {best_eval_wins}")
print(f"best checkpoint: {best_ckpt_path}")
print(f"training metrics : {TRAIN_METRICS_PATH}")
print(f"eval metrics     : {EVAL_METRICS_PATH}")
