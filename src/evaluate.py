"""
evaluate.py
Evaluate the trained model: compute MSE and SNR per source,
plot reconstruction examples and FFT comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def compute_snr(clean: np.ndarray, reconstructed: np.ndarray) -> float:
    """Signal-to-Noise Ratio in dB. Higher is better."""
    noise = clean - reconstructed
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power == 0:
        return float("inf")
    return 10 * np.log10(signal_power / noise_power)


def evaluate(model, X_val: np.ndarray, y_val: np.ndarray,
             val_df: pd.DataFrame, cfg: dict) -> dict:
    """
    Run inference on the validation set (using only X_val — no ground truth during prediction).
    Then compute MSE and SNR per source using y_val strictly for metrics.
    """
    print("[evaluate] Running inference on validation set...")
    y_pred = model.predict(X_val, verbose=0)   # shape (rows, W)

    num_sources = len(cfg["signal"]["frequencies"])
    freqs = cfg["signal"]["frequencies"]
    label_cols = [f"label_{i}" for i in range(num_sources)]
    labels = val_df[label_cols].values  # (rows, num_sources)
    source_indices = np.argmax(labels, axis=1)  # which source each row targets

    results = {}
    for src in range(num_sources):
        mask = source_indices == src
        if mask.sum() == 0:
            continue
        mse = float(np.mean((y_val[mask] - y_pred[mask]) ** 2))
        snr = float(np.mean([compute_snr(y_val[mask][i], y_pred[mask][i])
                              for i in range(mask.sum())]))
        results[freqs[src]] = {"mse": mse, "snr_db": snr, "mask": mask}
        print(f"[evaluate] Source {freqs[src]} Hz — MSE: {mse:.6f} | SNR: {snr:.2f} dB")

    overall_mse = float(np.mean((y_val - y_pred) ** 2))
    overall_snr = float(np.mean([compute_snr(y_val[i], y_pred[i]) for i in range(len(y_val))]))
    print(f"[evaluate] Overall       — MSE: {overall_mse:.6f} | SNR: {overall_snr:.2f} dB")

    results["overall"] = {"mse": overall_mse, "snr_db": overall_snr}
    results["_y_pred"] = y_pred
    return results


def plot_reconstructions(X_val, y_val, y_pred, val_df, cfg, save_path):
    """For each source, plot one example: mixed input, ground truth, reconstruction."""
    num_sources = len(cfg["signal"]["frequencies"])
    freqs = cfg["signal"]["frequencies"]
    label_cols = [f"label_{i}" for i in range(num_sources)]
    labels = val_df[label_cols].values
    source_indices = np.argmax(labels, axis=1)

    fig, axes = plt.subplots(num_sources, 1, figsize=(12, 3 * num_sources))
    for src in range(num_sources):
        mask = np.where(source_indices == src)[0]
        if len(mask) == 0:
            continue
        idx = mask[0]
        mixed_window = X_val[idx, :, 0]   # first feature is the mixed signal
        ax = axes[src]
        ax.plot(mixed_window, label="Mixed input", alpha=0.6)
        ax.plot(y_val[idx], label="Clean ground truth", linewidth=2)
        ax.plot(y_pred[idx], label="Reconstructed", linewidth=2, linestyle="--")
        ax.set_title(f"Source {freqs[src]} Hz")
        ax.legend(fontsize=8)
        ax.set_xlabel("Sample index")
        ax.set_ylabel("Amplitude")

    plt.suptitle("Reconstruction Examples per Source", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[evaluate] Reconstruction plot saved to {save_path}.")


def plot_fft(y_val, y_pred, val_df, cfg, save_path):
    """FFT comparison of ground truth vs reconstruction for one example per source."""
    num_sources = len(cfg["signal"]["frequencies"])
    freqs = cfg["signal"]["frequencies"]
    sr = cfg["signal"]["sampling_rate"]
    W = cfg["dataset"]["window_size"]
    label_cols = [f"label_{i}" for i in range(num_sources)]
    labels = val_df[label_cols].values
    source_indices = np.argmax(labels, axis=1)
    freq_axis = np.fft.rfftfreq(W, d=1.0 / sr)

    fig, axes = plt.subplots(num_sources, 1, figsize=(12, 3 * num_sources))
    for src in range(num_sources):
        mask = np.where(source_indices == src)[0]
        if len(mask) == 0:
            continue
        idx = mask[0]
        fft_gt = np.abs(np.fft.rfft(y_val[idx]))
        fft_pred = np.abs(np.fft.rfft(y_pred[idx]))
        ax = axes[src]
        ax.plot(freq_axis, fft_gt, label="Ground truth FFT", linewidth=2)
        ax.plot(freq_axis, fft_pred, label="Reconstructed FFT", linewidth=2, linestyle="--")
        ax.set_title(f"FFT — Source {freqs[src]} Hz")
        ax.legend(fontsize=8)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("|Amplitude|")

    plt.suptitle("FFT Comparison: Ground Truth vs Reconstruction", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[evaluate] FFT plot saved to {save_path}.")
