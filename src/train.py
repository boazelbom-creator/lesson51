"""
train.py
Train the LSTM model, apply early stopping, and plot the loss curve.
"""

import matplotlib.pyplot as plt
import tensorflow as tf


def train_model(model, X_train, y_train, X_val, y_val, cfg: dict) -> tf.keras.callbacks.History:
    """
    Train the model with early stopping.
    Returns the Keras History object.
    """
    epochs = cfg["model"]["epochs"]
    batch_size = cfg["model"]["batch_size"]
    patience = cfg["model"]["early_stopping_patience"]

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )

    print("[train] Starting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )
    print("[train] Training complete.")
    return history


def plot_loss(history, save_path: str) -> None:
    """Plot training vs validation MSE loss and save to file."""
    train_loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(train_loss) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(epochs_range, train_loss, label="Train MSE", linewidth=2)
    plt.plot(epochs_range, val_loss, label="Validation MSE", linewidth=2, linestyle="--")

    # Mark the epoch where early stopping chose the best model
    best_epoch = val_loss.index(min(val_loss)) + 1
    plt.axvline(x=best_epoch, color="red", linestyle=":", label=f"Best epoch ({best_epoch})")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[train] Loss curve saved to {save_path}.")
