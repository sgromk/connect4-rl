#!/usr/bin/env python3
"""
test_run.py  —  Pre-training diagnostic script.

Run this before a full training run to confirm all invariants hold.
Completes in ~2 minutes on CPU.  Prints PASS / FAIL for each check.

Usage:
    cd notebooks
    python test_run.py
"""

import os, sys, json, random, tempfile, datetime
import numpy as np
import tensorflow as tf
import keras as _keras_standalone
from tensorflow import keras
from tensorflow.keras import layers, Model
from collections import deque

sys.path.append("..")
from engine.game import new_board, apply_move, check_win, is_draw, valid_moves

# ── output helpers ─────────────────────────────────────────────────────────
MODEL_DIR   = "../models"
METRICS_DIR = "../metrics"
PASS_COUNT  = 0
FAIL_COUNT  = 0

def ok(name):
    global PASS_COUNT
    PASS_COUNT += 1
    print(f"  PASS  {name}")

def fail(name, detail=""):
    global FAIL_COUNT
    FAIL_COUNT += 1
    msg = f"  FAIL  {name}"
    if detail:
        msg += f"  [{detail}]"
    print(msg)

def section(title):
    print(f"\n{'─'*60}")
    print(f" {title}")
    print(f"{'─'*60}")

# ── custom objects for loading project-1 transformer models ────────────────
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


@_keras_standalone.saving.register_keras_serializable(package="Custom")
class ClassToken(layers.Layer):
    def __init__(self, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.cls = self.add_weight(
            shape=(1, 1, self.projection_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="cls_token",
        )
        super().build(input_shape)

    def call(self, inputs):
        batch = tf.shape(inputs)[0]
        cls_broadcast = tf.tile(self.cls, [batch, 1, 1])
        return tf.concat([cls_broadcast, inputs], axis=1)

    def get_config(self):
        cfg = super().get_config()
        cfg["projection_dim"] = self.projection_dim
        return cfg


@_keras_standalone.saving.register_keras_serializable(package="Custom")
class AddPositionEmbedding(layers.Layer):
    def __init__(self, num_tokens, projection_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens     = num_tokens
        self.projection_dim = projection_dim

    def build(self, input_shape):
        self.pos_emb = self.add_weight(
            shape=(1, self.num_tokens, self.projection_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="pos_emb",
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs + self.pos_emb

    def get_config(self):
        cfg = super().get_config()
        cfg["num_tokens"]     = self.num_tokens
        cfg["projection_dim"] = self.projection_dim
        return cfg


_CUSTOM = {
    "TransformerBlock": TransformerBlock,
    "ClassToken": ClassToken,
    "AddPositionEmbedding": AddPositionEmbedding,
    "sparse_categorical_crossentropy_with_label_smoothing":
        sparse_categorical_crossentropy_with_label_smoothing,
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Model Loading & Inference
# ─────────────────────────────────────────────────────────────────────────────
section("1 — Model Loading & Inference")

STANDARD_MODELS = [
    "own_cnn.keras",
    "own_cnn_v2.keras",
    "own_transformer.keras",
    "own_transformer_v2.keras",
    "m1_resnet.keras",
]
CUSTOM_MODELS = [
    "m1_transformer.keras",
    "partner_cnn.keras",
    "partner_transformer.keras",
]

loaded_models = {}

for name in STANDARD_MODELS:
    path = os.path.join(MODEL_DIR, name)
    try:
        m = tf.keras.models.load_model(path)
        loaded_models[name] = m
        ok(f"load  {name}")
    except Exception as e:
        fail(f"load  {name}", str(e)[:80])

for name in CUSTOM_MODELS:
    path = os.path.join(MODEL_DIR, name)
    try:
        m = tf.keras.models.load_model(path, custom_objects=_CUSTOM)
        loaded_models[name] = m
        ok(f"load  {name}")
    except Exception as e:
        fail(f"load  {name}", str(e)[:80])

# output shape
dummy = new_board()[None, ...].astype(np.float32)
for name, model in loaded_models.items():
    try:
        out = model(dummy, training=False).numpy()
        if out.shape == (1, 7):
            ok(f"shape (1,7)  {name}")
        else:
            fail(f"shape (1,7)  {name}", f"got {out.shape}")
    except Exception as e:
        fail(f"shape (1,7)  {name}", str(e)[:80])

# CNN / softmax-head models: should output a probability distribution (sum ≈ 1)
SOFTMAX_MODELS = ["own_cnn.keras", "own_cnn_v2.keras", "partner_cnn.keras",
                  "own_transformer_v2.keras", "partner_transformer.keras",
                  "m1_transformer.keras", "m1_resnet.keras"]
for name in SOFTMAX_MODELS:
    if name not in loaded_models:
        continue
    try:
        s = float(loaded_models[name](dummy, training=False).numpy().sum())
        if abs(s - 1.0) < 0.05:
            ok(f"softmax sum≈1  {name}  (sum={s:.4f})")
        else:
            fail(f"softmax sum≈1  {name}", f"sum={s:.4f}")
    except Exception as e:
        fail(f"softmax sum≈1  {name}", str(e)[:80])

# logit-output models: should have at least one negative value (no softmax head)
LOGIT_MODELS = ["own_transformer.keras"]
for name in LOGIT_MODELS:
    if name not in loaded_models:
        continue
    try:
        mn = float(loaded_models[name](dummy, training=False).numpy().min())
        if mn < 0:
            ok(f"logit model has negatives  {name}  (min={mn:.4f})")
        else:
            fail(f"logit model has negatives  {name}", f"min={mn:.4f}")
    except Exception as e:
        fail(f"logit model has negatives  {name}", str(e)[:80])

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Game Engine Invariants
# ─────────────────────────────────────────────────────────────────────────────
section("2 — Game Engine Invariants")

b = new_board()
if b.shape == (6, 7, 2) and b.dtype == np.float32:
    ok("new_board: shape=(6,7,2) dtype=float32")
else:
    fail("new_board shape/dtype", f"{b.shape} {b.dtype}")

# horizontal win
b = new_board()
for col in range(4):
    apply_move(b, col, 0)
if check_win(b, 0) and not check_win(b, 1):
    ok("check_win: horizontal")
else:
    fail("check_win: horizontal")

# vertical win
b = new_board()
for _ in range(4):
    apply_move(b, 0, 0)
if check_win(b, 0):
    ok("check_win: vertical")
else:
    fail("check_win: vertical")

# diagonal win (bottom-left to top-right via gravity)
# target squares: (5,0) (4,1) (3,2) (2,3)
# to reach row r in column c, need c filler pieces in col c first
b = new_board()
for c in range(4):
    for _ in range(c):               # fillers raise the floor in col c
        apply_move(b, c, 1)
    apply_move(b, c, 0)              # player 0 lands at row 5-c
if check_win(b, 0):
    ok("check_win: diagonal")
else:
    fail("check_win: diagonal")

# gravity: first piece in a column lands at row 5 (bottom)
b = new_board()
apply_move(b, 3, 0)
if b[5, 3, 0] == 1.0:
    ok("apply_move: gravity (first piece at row 5)")
else:
    fail("apply_move: gravity", f"b[5,3,0]={b[5, 3, 0]}")

# is_draw: full board
b = new_board()
for col in range(7):
    for _ in range(6):
        apply_move(b, col, 0)   # fill every cell with player 0
if is_draw(b):
    ok("is_draw: full board")
else:
    fail("is_draw: full board")

# valid_moves excludes full column
b = new_board()
for _ in range(6):
    apply_move(b, 0, 0)
moves = list(valid_moves(b))
if 0 not in moves and len(moves) == 6:
    ok("valid_moves: excludes full column")
else:
    fail("valid_moves: excludes full column", f"moves={moves}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Smart Opponent Logic
# ─────────────────────────────────────────────────────────────────────────────
section("3 — Smart Opponent Logic")

def _build_tiny_policy():
    inp = layers.Input(shape=(6, 7, 2))
    x   = layers.Flatten()(inp)
    out = layers.Dense(7, activation="softmax")(x)
    return Model(inp, out)

_dummy_policy = _build_tiny_policy()

def _pick_move_sample(model, board):
    x   = board[None, ...].astype(np.float32)
    raw = model(x, training=False).numpy().ravel()
    raw = np.nan_to_num(raw, nan=0.0)
    illegal = board[0].sum(axis=1) > 0
    if raw.min() < 0:
        raw = raw - raw.max()
        raw = np.exp(raw)
    else:
        raw = np.maximum(raw, 0.0)
    raw[illegal] = 0.0
    if raw.sum() <= 0:
        return int(np.random.choice(np.where(~illegal)[0]))
    return int(np.random.choice(len(raw), p=raw / raw.sum()))

def _pick_move_smart_opponent(model, board):
    illegal = board[0].sum(axis=1) > 0
    legal   = list(np.where(~illegal)[0])
    for col in legal:                       # 1. win immediately
        b = board.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col
    flipped = board[:, :, [1, 0]]          # 2. block adversary's immediate win
    for col in legal:
        b = flipped.copy()
        apply_move(b, col, 0)
        if check_win(b, 0):
            return col
    return _pick_move_sample(model, board)  # 3. NN fallback

# test: plays immediate winning move (smart_opp has cols 0,1,2 → win at col 3)
b = new_board()
for col in [0, 1, 2]:
    apply_move(b, col, 0)   # channel 0 = smart opponent
move = _pick_move_smart_opponent(_dummy_policy, b)
if move == 3:
    ok("smart_opponent: plays immediate win (col 3)")
else:
    fail("smart_opponent: plays immediate win", f"chose col {move}, expected 3")

# test: blocks adversary's immediate win threat
# channel 1 = adversary has cols 0,1,2 at bottom row → smart_opp must block col 3
b = new_board()
for col in [0, 1, 2]:
    apply_move(b, col, 1)   # channel 1 = adversary
move = _pick_move_smart_opponent(_dummy_policy, b)
if move == 3:
    ok("smart_opponent: blocks adversary win (col 3)")
else:
    fail("smart_opponent: blocks adversary win", f"chose col {move}, expected 3")

# test: win takes priority over block
# smart_opp has 3-in-a-row at cols 3,4,5 (wins col 6)
# adversary  has 3-in-a-row at cols 0,1,2 (would win col 3 if not blocked)
b = new_board()
for col in [3, 4, 5]:
    apply_move(b, col, 0)   # smart_opp threat
for col in [0, 1, 2]:
    apply_move(b, col, 1)   # adversary threat
move = _pick_move_smart_opponent(_dummy_policy, b)
if move == 6:
    ok("smart_opponent: win takes priority over block (col 6)")
else:
    fail("smart_opponent: win takes priority over block", f"chose col {move}, expected 6")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: PG Return Computation (REINFORCE)
# ─────────────────────────────────────────────────────────────────────────────
section("4 — PG Return (REINFORCE) Invariants")

GAMMA = 0.99

def compute_pg_returns(rewards, gamma=GAMMA):
    G = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        G[t] = running
    return G

T = 10
rewards_win  = [0.0] * (T - 1) + [1.0]
rewards_loss = [0.0] * (T - 1) + [-1.0]
G_win  = compute_pg_returns(rewards_win)
G_loss = compute_pg_returns(rewards_loss)

if np.all(G_win > 0):
    ok("PG returns: win trajectory all G > 0")
else:
    fail("PG returns: win trajectory all G > 0", f"min={G_win.min():.4f}")

if np.all(G_loss < 0):
    ok("PG returns: loss trajectory all G < 0")
else:
    fail("PG returns: loss trajectory all G < 0", f"max={G_loss.max():.4f}")

# G[0] < G[-1] for a win: early states get discounted returns, terminal gets full reward
if G_win[0] < G_win[-1]:
    ok(f"PG returns: discounting holds  G[0]={G_win[0]:.4f} < G[-1]={G_win[-1]:.4f}")
else:
    fail("PG returns: discounting", f"G[0]={G_win[0]:.4f}  G[-1]={G_win[-1]:.4f}")

# mini PG training step — verifies gradient flow
_pg_model = _build_tiny_policy()
_pg_opt   = tf.keras.optimizers.Adam(1e-3)

buffer = []
for _ in range(5):
    b = new_board()
    states, actions = [], []
    for _ in range(42):
        x   = b[None, ...].astype(np.float32)
        raw = _pg_model(x, training=False).numpy().ravel()
        illegal = b[0].sum(axis=1) > 0
        raw[illegal] = 0.0
        raw = np.maximum(raw, 0.0)
        if raw.sum() <= 0:
            raw = np.ones(7) / 7.0
        else:
            raw /= raw.sum()
        action = int(np.random.choice(7, p=raw))
        states.append(b.copy())
        actions.append(action)
        apply_move(b, action, 0)
        if check_win(b, 0):
            terminal_reward = 1.0
            break
        if is_draw(b):
            terminal_reward = 0.0
            break
        b = b[:, :, [1, 0]]
    else:
        terminal_reward = 0.0
    step_rewards = [0.0] * len(states)
    step_rewards[-1] = terminal_reward
    G = compute_pg_returns(step_rewards)
    for s, a, g in zip(states, actions, G):
        buffer.append((s, a, g))

states_np  = np.array([t[0] for t in buffer], dtype=np.float32)
actions_np = np.array([t[1] for t in buffer], dtype=np.int32)
returns_np = np.array([t[2] for t in buffer], dtype=np.float32)
returns_np = (returns_np - returns_np.mean()) / (returns_np.std() + 1e-8)

with tf.GradientTape() as tape:
    probs = _pg_model(states_np, training=True)
    log_p = tf.math.log(tf.clip_by_value(
        tf.reduce_sum(probs * tf.one_hot(actions_np, 7), axis=1), 1e-8, 1.0))
    pg_loss = -tf.reduce_mean(log_p * returns_np)

pg_grads = tape.gradient(pg_loss, _pg_model.trainable_variables)
_pg_opt.apply_gradients(zip(pg_grads, _pg_model.trainable_variables))

loss_val  = float(pg_loss.numpy())
grad_norm = float(tf.linalg.global_norm(pg_grads).numpy())

if np.isfinite(loss_val):
    ok(f"PG training step: finite loss={loss_val:.4f}")
else:
    fail("PG training step: finite loss", f"loss={loss_val}")

if np.isfinite(grad_norm) and grad_norm > 0:
    ok(f"PG training step: finite grad norm={grad_norm:.4f}")
else:
    fail("PG training step: finite grad norm", f"norm={grad_norm}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: Snapshot Isolation (verifies Fix 6 is working)
# ─────────────────────────────────────────────────────────────────────────────
section("5 — Snapshot Isolation (Fix 6 verification)")

with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_path = os.path.join(tmpdir, "snap_test.keras")

    snap_model = _build_tiny_policy()
    snap_model.save(ckpt_path)
    pre_update_w = [w.numpy().copy() for w in snap_model.trainable_variables]

    # take a gradient step on the live model
    dummy_s = np.random.randn(8, 6, 7, 2).astype(np.float32)
    dummy_a = np.random.randint(0, 7, 8).astype(np.int32)
    dummy_r = np.random.randn(8).astype(np.float32)
    snap_opt = tf.keras.optimizers.Adam(1e-2)
    with tf.GradientTape() as tape:
        probs = snap_model(dummy_s, training=True)
        log_p = tf.math.log(tf.clip_by_value(
            tf.reduce_sum(probs * tf.one_hot(dummy_a, 7), axis=1), 1e-8, 1.0))
        snap_loss = -tf.reduce_mean(log_p * dummy_r)
    snap_g = tape.gradient(snap_loss, snap_model.trainable_variables)
    snap_opt.apply_gradients(zip(snap_g, snap_model.trainable_variables))
    post_update_w = [w.numpy().copy() for w in snap_model.trainable_variables]

    weights_changed = any(
        not np.array_equal(pre, post)
        for pre, post in zip(pre_update_w, post_update_w)
    )
    if weights_changed:
        ok("gradient step modified snap_model weights")
    else:
        fail("gradient step modified snap_model weights", "no change detected")

    # fresh load from disk must match pre-update (not post-update) weights
    fresh = tf.keras.models.load_model(ckpt_path)
    fresh_w = [w.numpy() for w in fresh.trainable_variables]

    matches_pre  = all(np.allclose(f, p) for f, p in zip(fresh_w, pre_update_w))
    matches_post = all(np.allclose(f, p) for f, p in zip(fresh_w, post_update_w))

    if matches_pre and not matches_post:
        ok("snapshot isolation: fresh load matches pre-update weights")
    elif matches_post:
        fail("snapshot isolation", "fresh load == post-update — Fix 6 is broken!")
    else:
        fail("snapshot isolation", "fresh load matches neither pre nor post weights")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: DQN Transition Invariants
# ─────────────────────────────────────────────────────────────────────────────
section("6 — DQN Transition Invariants")

def _build_tiny_dqn():
    inp = layers.Input(shape=(6, 7, 2))
    x   = layers.Flatten()(inp)
    out = layers.Dense(7, activation="tanh")(x)
    return Model(inp, out)

def _pick_argmax_q(model, board):
    moves = np.where(board[0].sum(axis=1) == 0)[0]
    if len(moves) == 0:
        return None
    x = board[None, ...].astype(np.float32)
    q = model(x, training=False).numpy().ravel()
    q[board[0].sum(axis=1) > 0] = -1e9
    return int(np.argmax(q))

def _play_dqn_game(dqn_model, epsilon=0.9):
    board      = new_board()
    dqn_first  = bool(np.random.randint(0, 2))
    current    = "dqn" if dqn_first else "opp"
    pending_s  = None
    pending_a  = None
    transitions = []

    for _ in range(42):
        if current == "dqn":
            s = board.copy()
            moves = np.where(board[0].sum(axis=1) == 0)[0]
            if len(moves) == 0:
                break
            move = (int(np.random.choice(moves)) if np.random.rand() < epsilon
                    else _pick_argmax_q(dqn_model, board))
            apply_move(board, move, 0)
            if check_win(board, 0):
                transitions.append((s, move, 1.0,
                    np.zeros((6, 7, 2), dtype=np.float32), True))
                return transitions, "win"
            if is_draw(board):
                transitions.append((s, move, 0.0,
                    np.zeros((6, 7, 2), dtype=np.float32), True))
                return transitions, "draw"
            pending_s = s
            pending_a = move
            board     = board[:, :, [1, 0]]
            current   = "opp"
        else:
            opp_moves = np.where(board[0].sum(axis=1) == 0)[0]
            if len(opp_moves) == 0:
                break
            move = int(np.random.choice(opp_moves))
            apply_move(board, move, 0)
            if check_win(board, 0):
                if pending_s is not None:
                    transitions.append((pending_s, pending_a, -1.0,
                        np.zeros((6, 7, 2), dtype=np.float32), True))
                return transitions, "loss"
            if is_draw(board):
                if pending_s is not None:
                    transitions.append((pending_s, pending_a, 0.0,
                        np.zeros((6, 7, 2), dtype=np.float32), True))
                return transitions, "draw"
            board = board[:, :, [1, 0]]
            if pending_s is not None:
                transitions.append((pending_s, pending_a, 0.0, board.copy(), False))
                pending_s = None
                pending_a = None
            current = "dqn"

    return transitions, "draw"

_tiny_dqn    = _build_tiny_dqn()
all_trans    = []
for _ in range(20):
    ts, _ = _play_dqn_game(_tiny_dqn)
    all_trans.extend(ts)

if len(all_trans) > 0:
    ok(f"DQN transitions collected: {len(all_trans)} from 20 games")
else:
    fail("DQN transitions collected", "0 transitions from 20 games")

# reward values must be in {-1, 0, +1}
reward_vals = set(t[2] for t in all_trans)
if reward_vals.issubset({-1.0, 0.0, 1.0}):
    ok(f"DQN rewards ∈ {{-1, 0, +1}}: seen {sorted(reward_vals)}")
else:
    fail("DQN rewards ∈ {-1, 0, +1}", f"unexpected values: {reward_vals}")

# terminal transitions: done=True, next_state=zeros
terminal_ts    = [t for t in all_trans if t[4]]
non_terminal_ts = [t for t in all_trans if not t[4]]

if terminal_ts:
    zeros = np.zeros((6, 7, 2), dtype=np.float32)
    ns_zero = all(np.array_equal(t[3], zeros) for t in terminal_ts)
    if ns_zero:
        ok(f"terminal transitions ({len(terminal_ts)}): next_state=zeros")
    else:
        fail("terminal transitions: next_state=zeros",
             "some terminal transitions have non-zero next_state")
else:
    fail("terminal transitions exist", "0 terminal transitions — games may never end")

# non-terminal transitions: done=False, next_state valid
if non_terminal_ts:
    ns_valid = all(0.0 <= t[3].min() and t[3].max() <= 1.0 for t in non_terminal_ts)
    if ns_valid:
        ok(f"non-terminal transitions ({len(non_terminal_ts)}): next_state in [0,1]")
    else:
        fail("non-terminal next_state range", "values outside [0, 1]")

# Bellman targets finite and bounded in [-1.1, 1.1] for tanh DQN
BATCH_SIZE = min(32, len(all_trans))
if len(all_trans) >= BATCH_SIZE:
    loss_fn  = tf.keras.losses.MeanSquaredError()
    dqn_opt  = tf.keras.optimizers.Adam(1e-3)
    batch    = random.sample(all_trans, BATCH_SIZE)
    states   = np.array([b[0] for b in batch], dtype=np.float32)
    actions  = np.array([b[1] for b in batch], dtype=np.int32)
    rewards  = np.array([b[2] for b in batch], dtype=np.float32)
    nxt_s    = np.array([b[3] for b in batch], dtype=np.float32)
    dones    = np.array([b[4] for b in batch], dtype=np.float32)

    max_next = np.max(_tiny_dqn(nxt_s, training=False).numpy(), axis=1)
    targets  = rewards + (1.0 - dones) * 0.99 * max_next

    if np.all(np.isfinite(targets)):
        ok(f"Bellman targets finite: min={targets.min():.3f}  max={targets.max():.3f}")
    else:
        fail("Bellman targets finite",
             f"{int(np.sum(~np.isfinite(targets)))} non-finite values")

    if targets.min() >= -1.1 and targets.max() <= 1.1:
        ok("Bellman targets bounded [-1.1, 1.1]")
    else:
        fail("Bellman targets bounded",
             f"range=[{targets.min():.3f}, {targets.max():.3f}]")

    with tf.GradientTape() as tape:
        q_vals   = _tiny_dqn(states, training=True)
        chosen_q = tf.reduce_sum(q_vals * tf.one_hot(actions, 7), axis=1)
        dqn_loss = loss_fn(targets, chosen_q)
    dqn_grads = tape.gradient(dqn_loss, _tiny_dqn.trainable_variables)
    dqn_opt.apply_gradients(zip(dqn_grads, _tiny_dqn.trainable_variables))

    dqn_loss_val  = float(dqn_loss.numpy())
    dqn_grad_norm = float(tf.linalg.global_norm(dqn_grads).numpy())

    if np.isfinite(dqn_loss_val):
        ok(f"DQN training step: finite loss={dqn_loss_val:.6f}")
    else:
        fail("DQN training step: finite loss", f"loss={dqn_loss_val}")

    if np.isfinite(dqn_grad_norm) and dqn_grad_norm > 0:
        ok(f"DQN training step: finite grad norm={dqn_grad_norm:.4f}")
    else:
        fail("DQN training step: finite grad norm", f"norm={dqn_grad_norm}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: Metrics & Persistence
# ─────────────────────────────────────────────────────────────────────────────
section("7 — Metrics & Persistence")

os.makedirs(METRICS_DIR, exist_ok=True)

with tempfile.TemporaryDirectory() as tmpdir:
    # JSONL round-trip
    jsonl_path = os.path.join(tmpdir, "test.jsonl")
    record = {
        "iteration": 1,
        "timestamp": datetime.datetime.now().isoformat(),
        "wins": 3, "losses": 2, "draws": 5,
        "win_rate": 0.3,
        "epsilon": 0.85,
        "loss": 0.12345,
    }
    with open(jsonl_path, "a") as f:
        f.write(json.dumps(record) + "\n")
    with open(jsonl_path) as f:
        loaded_rec = json.loads(f.readline())
    if loaded_rec == record:
        ok("JSONL write/read round-trip")
    else:
        fail("JSONL write/read round-trip", f"mismatch: {loaded_rec}")

    # Keras save/load weight round-trip
    persist_model = _build_tiny_policy()
    ckpt_path     = os.path.join(tmpdir, "persist_test.keras")
    orig_w        = [w.numpy().copy() for w in persist_model.trainable_variables]
    persist_model.save(ckpt_path)
    reloaded      = tf.keras.models.load_model(ckpt_path)
    new_w         = [w.numpy() for w in reloaded.trainable_variables]
    if all(np.allclose(o, n) for o, n in zip(orig_w, new_w)):
        ok("Keras save/load weight round-trip")
    else:
        fail("Keras save/load weight round-trip", "weights differ after reload")

# metrics dir is writable
test_file = os.path.join(METRICS_DIR, "_test_write.tmp")
try:
    with open(test_file, "w") as f:
        f.write("ok")
    os.remove(test_file)
    ok(f"metrics/ dir writable ({METRICS_DIR})")
except Exception as e:
    fail("metrics/ dir writable", str(e)[:80])

# model checkpoints dirs exist
for d in ["../models/pg_checkpoints", "../models/dqn_checkpoints"]:
    if os.path.isdir(d):
        ok(f"checkpoint dir exists: {d}")
    else:
        fail(f"checkpoint dir exists: {d}", "missing — training will fail")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
total = PASS_COUNT + FAIL_COUNT
print(f"\n{'═'*60}")
print(f" RESULTS:  {PASS_COUNT} passed  /  {FAIL_COUNT} failed  /  {total} total")
print(f"{'═'*60}")
if FAIL_COUNT == 0:
    print(" All checks passed — safe to start full training run.")
else:
    print(f" {FAIL_COUNT} check(s) failed — investigate before training.")
