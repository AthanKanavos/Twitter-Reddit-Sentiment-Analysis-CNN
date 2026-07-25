from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, layers


def build_cnn_model(
    vocabulary_size: int,
    sequence_length: int = 1211,
    embedding_dim: int = 20,
    learning_rate: float = 1e-3,
) -> Model:
    inputs = layers.Input(
        shape=(sequence_length,),
        dtype="int32",
        name="tokens",
    )

    x = layers.Embedding(
        input_dim=vocabulary_size,
        output_dim=embedding_dim,
        name="embedding",
    )(inputs)

    x = layers.Conv1D(
        filters=32,
        kernel_size=3,
        activation="relu",
        name="conv1d_32",
    )(x)
    x = layers.MaxPooling1D(pool_size=3, name="max_pool_1")(x)

    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        activation="relu",
        name="conv1d_64",
    )(x)
    x = layers.MaxPooling1D(pool_size=3, name="max_pool_2")(x)

    x = layers.Conv1D(
        filters=128,
        kernel_size=3,
        activation="relu",
        name="conv1d_128",
    )(x)
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)

    outputs = layers.Dense(
        3,
        activation="softmax",
        name="sentiment",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="twitter_reddit_cnn")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
