import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

sys.path.append("..")

from engine.game import new_board, apply_move, check_win, is_draw

# --------------------------------------------------
# custom loss for connect4_final_4 models
# --------------------------------------------------
CONFIG = {
    "label_smoothing": 0.1
}

def sparse_categorical_crossentropy_with_label_smoothing(y_true, y_pred):
    num_classes = 7
    label_smoothing = CONFIG["label_smoothing"]
    y_true_one_hot = tf.one_hot(tf.cast(y_true, tf.int32), num_classes)
    y_true_smoothed = y_true_one_hot * (1 - label_smoothing) + label_smoothing / num_classes
    return keras.losses.categorical_crossentropy(y_true_smoothed, y_pred)

# --------------------------------------------------
# custom transformer block for partner_transformer.keras
# --------------------------------------------------
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

        self.att = layers.MultiHeadAttention(
            num_heads = num_heads,
            key_dim = embed_dim // num_heads
        )

        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation = "gelu"),
            layers.Dense(embed_dim)
        ])

        self.layernorm1 = layers.LayerNormalization(epsilon = 1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon = 1e-6)
        self.dropout1 = layers.Dropout(dropout)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, inputs, training = None):
        attn_output = self.att(inputs, inputs, training = training)
        attn_output = self.dropout1(attn_output, training = training)
        out1 = self.layernorm1(inputs + attn_output)

        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training = training)

        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate
        })
        return config

MODEL_DIR = "../models"

usable_models = {}

normal_models = [
    "own_cnn_v2.keras",
    "own_cnn.keras",
    "m1_resnet.keras",
    "own_transformer.keras"
]

for name in normal_models:
    usable_models[name] = tf.keras.models.load_model(os.path.join(MODEL_DIR, name))

usable_models["partner_cnn.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_cnn.keras"),
    custom_objects = {
        "sparse_categorical_crossentropy_with_label_smoothing":
            sparse_categorical_crossentropy_with_label_smoothing
    }
)

usable_models["partner_transformer.keras"] = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "partner_transformer.keras"),
    custom_objects = {
        "TransformerBlock": TransformerBlock,
        "sparse_categorical_crossentropy_with_label_smoothing":
            sparse_categorical_crossentropy_with_label_smoothing
    }
)

def pick_move_sample(model, board):
    x = board[None, ...].astype(np.float32)
    probs = model(x, training = False).numpy().ravel()

    # make sure everything is numeric
    probs = np.nan_to_num(probs, nan = 0.0, posinf = 0.0, neginf = 0.0)

    # if a model gives logits or tiny negative values, clip them
    probs = np.maximum(probs, 0.0)

    # mask illegal moves
    illegal = board[0].sum(axis = 1) > 0
    probs[illegal] = 0.0

    # fallback in case all probabilities get wiped out
    if probs.sum() <= 0:
        legal_moves = np.where(~illegal)[0]
        return int(np.random.choice(legal_moves))

    # renormalize to a proper probability distribution
    probs = probs / probs.sum()

    move = np.random.choice(len(probs), p = probs)
    return int(move)

def play_game(model_a, model_b):
    board = new_board()
    player = 0

    for turn in range(42):
        if player == 0:
            move = pick_move_sample(model_a, board)
        else:
            move = pick_move_sample(model_b, board)

        apply_move(board, move, player)

        if check_win(board, player):
            return player, turn + 1

        if is_draw(board):
            return -1, turn + 1

        player = 1 - player

    return -1, 42

def compare_models(model_a, model_b, n_games = 10):
    a_wins = 0
    b_wins = 0
    draws = 0
    lengths = []

    for i in range(n_games):
        if i % 2 == 0:
            result, turns = play_game(model_a, model_b)

            if result == 0:
                a_wins += 1
            elif result == 1:
                b_wins += 1
            else:
                draws += 1

        else:
            result, turns = play_game(model_b, model_a)

            if result == 0:
                b_wins += 1
            elif result == 1:
                a_wins += 1
            else:
                draws += 1

        lengths.append(turns)

    return a_wins, b_wins, draws, lengths

names = list(usable_models.keys())

print("\nROUND ROBIN RESULTS\n")

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        name_a = names[i]
        name_b = names[j]

        a_wins, b_wins, draws, lengths = compare_models(
            usable_models[name_a],
            usable_models[name_b],
            n_games = 10
        )

        print(name_a, "vs", name_b)
        print("  a wins :", a_wins)
        print("  b wins :", b_wins)
        print("  draws  :", draws)
        print("  avg turns:", round(np.mean(lengths), 2))
        print("-" * 50)