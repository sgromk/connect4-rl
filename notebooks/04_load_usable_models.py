import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

sys.path.append("..")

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

# --------------------------------------------------
# load all usable models
# --------------------------------------------------
MODEL_DIR = "../models"

usable_models = {}

# models that load normally
normal_models = [
    "own_cnn_v2.keras",
    "own_cnn.keras",
    "m1_resnet.keras",
    "own_transformer.keras"
]

for name in normal_models:
    path = os.path.join(MODEL_DIR, name)
    try:
        usable_models[name] = tf.keras.models.load_model(path)
        print("loaded:", name)
    except Exception as e:
        print("failed:", name, "->", e)

# connect4 cnn final 4
try:
    usable_models["partner_cnn.keras"] = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "partner_cnn.keras"),
        custom_objects = {
            "sparse_categorical_crossentropy_with_label_smoothing":
                sparse_categorical_crossentropy_with_label_smoothing
        }
    )
    print("loaded: partner_cnn.keras")
except Exception as e:
    print("failed: partner_cnn.keras ->", e)

# connect4 transformer final 4
try:
    usable_models["partner_transformer.keras"] = tf.keras.models.load_model(
        os.path.join(MODEL_DIR, "partner_transformer.keras"),
        custom_objects = {
            "TransformerBlock": TransformerBlock,
            "sparse_categorical_crossentropy_with_label_smoothing":
                sparse_categorical_crossentropy_with_label_smoothing
        }
    )
    print("loaded: partner_transformer.keras")
except Exception as e:
    print("failed: partner_transformer.keras ->", e)

# --------------------------------------------------
# verify outputs
# --------------------------------------------------
dummy = np.zeros((1, 6, 7, 2), dtype = np.float32)

print("\noutput test:")
for name, model in usable_models.items():
    try:
        out = model(dummy, training = False).numpy()
        print(name, "->", out.shape)
    except Exception as e:
        print(name, "-> error:", e)

print("\ntotal usable models:", len(usable_models))