"""
dataset_builder.py
Slice signals into windows, randomly assign one source per row,
attach a one-hot label, shuffle, split, and save to CSV.
"""

import numpy as np
import pandas as pd


def build_dataset(mixed: np.ndarray, norm_sources: np.ndarray,
                  cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """
    Build a DataFrame with num_windows rows.

    Each row contains:
      - mixed_0 ... mixed_{W-1}      : window from the mixed signal
      - clean_0 ... clean_{W-1}      : window from one randomly chosen source
      - label_0 ... label_{3}        : one-hot vector (which source was chosen)

    Windows are drawn from random starting positions in the signal.
    """
    num_windows = cfg["dataset"]["num_windows"]
    W = cfg["dataset"]["window_size"]
    num_sources = norm_sources.shape[0]
    signal_len = mixed.shape[0]
    max_start = signal_len - W  # last valid window start index

    rows = []
    for _ in range(num_windows):
        # Random window start position
        start = rng.integers(0, max_start)
        mixed_window = mixed[start: start + W]

        # Randomly pick one source
        src_idx = rng.integers(0, num_sources)
        clean_window = norm_sources[src_idx, start: start + W]

        # One-hot label
        label = np.zeros(num_sources, dtype=np.float32)
        label[src_idx] = 1.0

        rows.append(np.concatenate([mixed_window, clean_window, label]))

    # Column names
    mixed_cols = [f"mixed_{i}" for i in range(W)]
    clean_cols = [f"clean_{i}" for i in range(W)]
    label_cols = [f"label_{i}" for i in range(num_sources)]
    columns = mixed_cols + clean_cols + label_cols

    df = pd.DataFrame(rows, columns=columns)
    print(f"[dataset_builder] Built dataset: {df.shape[0]} rows × {df.shape[1]} columns.")
    return df


def split_dataset(df: pd.DataFrame, cfg: dict,
                  rng: np.random.Generator) -> tuple:
    """Shuffle and split into train / validation DataFrames."""
    df = df.sample(frac=1, random_state=int(rng.integers(0, 99999))).reset_index(drop=True)
    split = int(len(df) * cfg["dataset"]["train_ratio"])
    train_df = df.iloc[:split].reset_index(drop=True)
    val_df = df.iloc[split:].reset_index(drop=True)
    print(f"[dataset_builder] Train: {len(train_df)} rows | Validation: {len(val_df)} rows.")
    return train_df, val_df


def save_dataset(df: pd.DataFrame, path: str) -> None:
    """Save full dataset to CSV."""
    df.to_csv(path, index=False)
    print(f"[dataset_builder] Dataset saved to {path}.")


def df_to_arrays(df: pd.DataFrame, cfg: dict) -> tuple:
    """
    Convert a DataFrame split into numpy arrays ready for the model.

    Returns
    -------
    X : np.ndarray, shape (rows, W, 5)
        Mixed window + one-hot label concatenated at each timestep.
    y : np.ndarray, shape (rows, W)
        Clean source window (ground truth).
    """
    W = cfg["dataset"]["window_size"]
    num_sources = len(cfg["signal"]["frequencies"])

    mixed_cols = [f"mixed_{i}" for i in range(W)]
    clean_cols = [f"clean_{i}" for i in range(W)]
    label_cols = [f"label_{i}" for i in range(num_sources)]

    mixed = df[mixed_cols].values.astype(np.float32)   # (rows, W)
    clean = df[clean_cols].values.astype(np.float32)   # (rows, W)
    labels = df[label_cols].values.astype(np.float32)  # (rows, num_sources)

    # Repeat label across all W timesteps: (rows, W, num_sources)
    labels_repeated = np.repeat(labels[:, np.newaxis, :], W, axis=1)

    # Combine: mixed reshaped to (rows, W, 1) + labels (rows, W, 4) → (rows, W, 5)
    X = np.concatenate([mixed[:, :, np.newaxis], labels_repeated], axis=2)
    y = clean

    return X, y
