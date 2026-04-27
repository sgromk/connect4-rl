import tensorflow as tf
from tensorflow.keras import layers, Model

def res_block(x, filters, k = 3):
    skip = x

    x = layers.Conv2D(filters, k, padding = "same", use_bias = False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(filters, k, padding = "same", use_bias = False)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([skip, x])
    x = layers.Activation("relu")(x)

    return x

def build_cnn(input_shape = (6, 7, 2), n_classes = 7):
    inp = layers.Input(shape = input_shape)

    x = layers.Conv2D(96, 3, padding = "same", use_bias = False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(96, 3, padding = "same", use_bias = False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(96, 3, padding = "same", use_bias = False)(x)
    x = layers.BatchNormalization()(x)

    proj = layers.Conv2D(96, 1, padding = "same", use_bias = False)(inp)
    proj = layers.BatchNormalization()(proj)
    proj = layers.Activation("relu")(proj)

    x = layers.Add()([proj, x])
    x = layers.Activation("relu")(x)

    x = res_block(x, 96)
    x = res_block(x, 96)

    x = layers.Conv2D(128, 1, padding = "same", use_bias = False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = res_block(x, 128)
    x = res_block(x, 128)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation = "relu")(x)
    x = layers.Dropout(0.25)(x)

    out = layers.Dense(n_classes, activation = "softmax")(x)

    return Model(inp, out)

def transformer_block(x, n_heads, d_model, ff_dim, dropout):
    x_norm = layers.LayerNormalization(epsilon = 1e-6)(x)

    attn = layers.MultiHeadAttention(
        num_heads = n_heads,
        key_dim = d_model // n_heads,
        dropout = dropout
    )(x_norm, x_norm)

    x = layers.Add()([x, attn])

    x_norm = layers.LayerNormalization(epsilon = 1e-6)(x)

    ff = layers.Dense(ff_dim, activation = "gelu")(x_norm)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(d_model)(ff)

    x = layers.Add()([x, ff])
    return x


def build_transformer(
    board_shape = (6, 7, 2),
    n_classes = 7,
    d_model = 128,
    n_heads = 8,
    n_layers = 4,
    ff_dim = 256,
    dropout = 0.15
):
    inp = layers.Input(shape = board_shape)

    n_tokens = board_shape[0] * board_shape[1]

    x = layers.Reshape((n_tokens, board_shape[2]))(inp)

    x = layers.Dense(d_model)(x)

    pos_idx = tf.range(start = 0, limit = n_tokens, delta = 1)
    pos_emb = layers.Embedding(input_dim = n_tokens, output_dim = d_model)(pos_idx)
    x = x + pos_emb

    x = layers.Dropout(dropout)(x)

    for _ in range(n_layers):
        x = transformer_block(x, n_heads = n_heads, d_model = d_model, ff_dim = ff_dim, dropout = dropout)

    x = layers.LayerNormalization(epsilon = 1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(256, activation = "gelu")(x)
    x = layers.Dropout(dropout)(x)

    out = layers.Dense(n_classes)(x)

    model_t = tf.keras.Model(inp, out)
    return model_t