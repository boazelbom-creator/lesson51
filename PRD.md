# Product Requirements Document
## Signal Source Reconstruction — ML Project

---

## 1. Project Goal

Train a two-layer LSTM neural network to conditionally reconstruct a single clean source sine wave from a noisy mixture of multiple signals.
Given a window of the mixed signal and a label indicating which source to extract, the model outputs the reconstructed clean version of that specific source.

---

## 2. Project Structure

```
project/
├── configs/
│   └── config.yaml         # All experiment parameters
├── data/
│   └── dataset.csv         # Generated dataset (saved for inspection)
├── src/
│   ├── signal_generator.py # Sine wave generation + noise + mixing
│   ├── dataset_builder.py  # Windowing, labeling, saving dataset
│   ├── model.py            # LSTM model definition
│   ├── train.py            # Training pipeline
│   └── evaluate.py         # Evaluation + plotting
├── outputs/
│   └── (plots saved here)
├── main.py                 # Single entry point
├── requirements.txt
└── README.md               # Updated with output plots after run
```

- Max 150 lines of code per file
- Virtual environment via VS Code (.venv)

---

## 3. Configuration (config.yaml)

All parameters must be read from config at runtime. No hard-coded values.

| Parameter | Default |
|---|---|
| Sampling rate | 1000 Hz |
| Signal duration | 10 seconds |
| Source frequencies | 100, 200, 300, 350 Hz |
| Amplitude noise | ±20% |
| Phase noise range | 0 to 2π |
| Window size | 32 samples |
| Number of windows (rows) | 3000 |
| Train / validation split | 80% / 20% |
| LSTM units | 64 |
| LSTM layers | 2 |
| Learning rate | 0.002 |
| Batch size | 32 |
| Epochs | 30 |
| Random seed | configurable |

---

## 4. Signal Generation

- Generate 4 sine waves at the configured frequencies
- Add amplitude noise (random scale within ±20%) and phase noise (random offset 0–2π)
- Combine into a single mixed signal
- Normalize the mixed signal globally
- Normalize each source signal globally

---

## 5. Dataset

### Structure
Each row contains 3 components:

| Column group | Description | Size |
|---|---|---|
| `mixed_window` | Window from the noisy mixed signal | 32 values |
| `clean_window` | Corresponding window from one randomly chosen **normalized** clean source | 32 values |
| `label` | One-hot vector indicating which source was chosen | 4 values |

**Total: 3000 rows × 68 columns**

### Rules
- For each window position, randomly select one of the 4 sources
- One-hot label: e.g. source #2 → `[0, 1, 0, 0]`
- Dataset is shuffled before train/validation split
- Saved as `data/dataset.csv` (human-readable, openable in Notepad)
- Random seed is configurable and applied to numpy, tensorflow, and python random

### Split
- 80% training (2400 rows)
- 20% validation (600 rows)

---

## 6. Model Architecture

**Two inputs combined into one:**
1. Mixed window: shape `(32, 1)` — one value per timestep
2. One-hot label: repeated across all 32 timesteps → shape `(32, 4)`
3. Concatenated: shape `(32, 5)` — fed into the LSTM

**Architecture:**
```
Input: (32 timesteps × 5 features)
        ↓
  LSTM layer 1 (64 units, return_sequences=True)
        ↓
  LSTM layer 2 (64 units, return_sequences=False)
        ↓
  Dense layer → 32 output samples (linear activation)
```

**Loss function:** Mean Squared Error (MSE)

---

## 7. Training Pipeline

- Load config → generate signals → build dataset → save CSV → train model
- Early stopping (monitor validation loss)
- Plot training and validation loss curves across epochs (no accuracy metric — this is regression)
- All random seeds set: numpy, tensorflow, python random

---

## 8. Evaluation

- Inference uses only mixed window + one-hot label (no ground truth during prediction)
- Ground truth used only after all predictions are generated, strictly for metrics
- **Metrics:** MSE and SNR (Signal-to-Noise Ratio)
- **Plots (saved to outputs/):**
  - Loss curve (train vs validation)
  - Example windows: mixed input vs clean ground truth vs reconstructed signal
  - Optional: FFT comparison of ground truth vs reconstructed

---

## 9. README

- Brief project description, structure overview, setup and run instructions
- Full config.yaml parameter table with default values and descriptions
- All training and evaluation plots embedded (loss curve, reconstruction windows per source, FFT comparison) along with final MSE and SNR metrics per source

---

## 10. Code Style

- Clear, descriptive function names
- Meaningful comments where logic is not self-evident
- No unnecessary abstractions
- No hard-coded parameters anywhere
- Max 150 lines per file
