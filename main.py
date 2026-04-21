"""
main.py
Entry point — runs the full pipeline:
  1. Load config
  2. Set random seeds
  3. Generate signals
  4. Build, save, and split dataset
  5. Train model
  6. Evaluate and plot results
  7. Update README with metrics
"""

import random
import numpy as np
import tensorflow as tf
import yaml
import os

from src.signal_generator import build_signals
from src.dataset_builder import build_dataset, split_dataset, save_dataset, df_to_arrays
from src.model import build_model
from src.train import train_model, plot_loss
from src.evaluate import evaluate, plot_reconstructions, plot_fft


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    print(f"[main] Random seeds set to {seed}.")


def update_readme(results: dict, cfg: dict) -> None:
    """Append evaluation metrics and plot references to README.md."""
    freqs = cfg["signal"]["frequencies"]
    lines = [
        "\n---\n",
        "## Run Output\n",
        "### Evaluation Metrics\n",
        "| Source | MSE | SNR (dB) |",
        "|---|---|---|",
    ]
    for f in freqs:
        r = results.get(f, {})
        lines.append(f"| {f} Hz | {r.get('mse', 'N/A'):.6f} | {r.get('snr_db', 'N/A'):.2f} |")
    r = results.get("overall", {})
    lines.append(f"| **Overall** | **{r.get('mse', 'N/A'):.6f}** | **{r.get('snr_db', 'N/A'):.2f}** |")

    lines += [
        "\n### Plots\n",
        f"![Loss Curve]({cfg['paths']['loss_plot']})",
        f"![Reconstruction]({cfg['paths']['reconstruction_plot']})",
        f"![FFT Comparison]({cfg['paths']['fft_plot']})",
    ]

    with open("README.md", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("[main] README.md updated with results.")


def main():
    # 1. Load config
    cfg = load_config()

    # 2. Set seeds
    seed = cfg["dataset"]["random_seed"]
    set_seeds(seed)
    rng = np.random.default_rng(seed)

    # Ensure output directories exist
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 3. Generate signals
    mixed, norm_sources = build_signals(cfg, rng)

    # 4. Build, save, and split dataset
    df = build_dataset(mixed, norm_sources, cfg, rng)
    save_dataset(df, cfg["paths"]["dataset_csv"])
    train_df, val_df = split_dataset(df, cfg, rng)

    X_train, y_train = df_to_arrays(train_df, cfg)
    X_val, y_val = df_to_arrays(val_df, cfg)

    # 5. Build and train model
    model = build_model(cfg)
    history = train_model(model, X_train, y_train, X_val, y_val, cfg)
    model.save(cfg["paths"]["model_save"])
    plot_loss(history, cfg["paths"]["loss_plot"])

    # 6. Evaluate (inference uses only X_val — no ground truth during prediction)
    results = evaluate(model, X_val, y_val, val_df, cfg)
    y_pred = results.pop("_y_pred")

    plot_reconstructions(X_val, y_val, y_pred, val_df, cfg,
                         cfg["paths"]["reconstruction_plot"])
    plot_fft(y_val, y_pred, val_df, cfg, cfg["paths"]["fft_plot"])

    # 7. Update README
    update_readme(results, cfg)

    print("[main] Pipeline complete.")


if __name__ == "__main__":
    main()
