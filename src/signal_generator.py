"""
signal_generator.py
Generate noisy sine waves, mix them, and normalize both the mix and each source.
"""

import numpy as np


def generate_source_signals(cfg: dict, rng: np.random.Generator) -> tuple:
    """
    Generate one sine wave per frequency with amplitude and phase noise.

    Returns
    -------
    t : np.ndarray, shape (N,)
        Time axis.
    sources : np.ndarray, shape (num_freqs, N)
        Clean (pre-noise) normalized source signals.
    noisy_sources : np.ndarray, shape (num_freqs, N)
        Noisy versions (used to build the mix).
    """
    sr = cfg["signal"]["sampling_rate"]
    duration = cfg["signal"]["duration"]
    freqs = cfg["signal"]["frequencies"]
    amp_noise = cfg["signal"]["amplitude_noise"]
    phase_max = cfg["signal"]["phase_noise_max"]

    N = sr * duration  # total number of samples
    t = np.linspace(0, duration, N, endpoint=False)

    clean_sources = []
    noisy_sources = []

    for f in freqs:
        # Clean sine wave (no noise)
        clean = np.sin(2 * np.pi * f * t)

        # Random amplitude and phase noise per source
        amp_factor = 1.0 + rng.uniform(-amp_noise, amp_noise)
        phase_offset = rng.uniform(0, phase_max)
        noisy = amp_factor * np.sin(2 * np.pi * f * t + phase_offset)

        clean_sources.append(clean)
        noisy_sources.append(noisy)

    clean_sources = np.array(clean_sources)   # (num_freqs, N)
    noisy_sources = np.array(noisy_sources)   # (num_freqs, N)
    return t, clean_sources, noisy_sources


def normalize(signal: np.ndarray) -> np.ndarray:
    """Normalize a signal to the range [-1, 1] using global min/max."""
    s_min, s_max = signal.min(), signal.max()
    if s_max - s_min == 0:
        return signal
    return 2 * (signal - s_min) / (s_max - s_min) - 1


def build_signals(cfg: dict, rng: np.random.Generator) -> tuple:
    """
    Build the mixed signal and normalized source signals.

    Returns
    -------
    mixed : np.ndarray, shape (N,)
        Normalized mixture of all noisy sources.
    norm_sources : np.ndarray, shape (num_freqs, N)
        Each clean source normalized independently.
    """
    t, clean_sources, noisy_sources = generate_source_signals(cfg, rng)

    # Mix is the sum of noisy sources, then globally normalized
    mixed = normalize(noisy_sources.sum(axis=0))

    # Each clean source is normalized independently
    norm_sources = np.array([normalize(s) for s in clean_sources])

    print(f"[signal_generator] Generated {len(cfg['signal']['frequencies'])} sources, "
          f"{mixed.shape[0]} samples each.")
    return mixed, norm_sources
