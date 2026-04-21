"""
model.py
Define the two-layer LSTM model for conditional signal reconstruction.

Input shape : (window_size, 5)  — 1 mixed signal value + 4 one-hot label values per timestep
Output shape: (window_size,)    — reconstructed clean source window
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


def build_model(cfg: dict) -> Model:
    """
    Build and compile the LSTM model.

    Architecture
    ------------
    Input (W, 5)
      → LSTM layer 1  (lstm_units, return_sequences=True)
      → LSTM layer 2  (lstm_units, return_sequences=False)
      → Dense (window_size, linear activation)
    Output (W,)
    """
    W = cfg["dataset"]["window_size"]
    units = cfg["model"]["lstm_units"]
    lr = cfg["model"]["learning_rate"]
    num_layers = cfg["model"]["lstm_layers"]
    num_sources = len(cfg["signal"]["frequencies"])

    inputs = layers.Input(shape=(W, 1 + num_sources), name="mixed_with_label")

    x = inputs
    for i in range(num_layers):
        return_seq = (i < num_layers - 1)  # True for all layers except the last
        x = layers.LSTM(units, return_sequences=return_seq,
                        name=f"lstm_{i + 1}")(x)

    # Reconstruct the full window in one Dense layer
    outputs = layers.Dense(W, activation="linear", name="reconstruction")(x)

    model = Model(inputs=inputs, outputs=outputs, name="signal_reconstructor")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="mse"
    )

    print("[model] Model built.")
    model.summary()
    return model
