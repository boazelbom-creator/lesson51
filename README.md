# Signal Source Reconstruction — LSTM Project

A machine learning project that trains a two-layer LSTM to conditionally reconstruct a clean sine wave from a noisy mixture of multiple signals. Given a window of the mixed signal and a label indicating which source to extract, the model outputs the reconstructed clean version of that specific source.

---

## Project Structure

```
project/
├── configs/
│   └── config.yaml         # All experiment parameters
├── data/
│   └── dataset.csv         # Generated dataset (3000 rows, human-readable)
├── outputs/
│   ├── model.keras         # Saved trained model
│   ├── loss_curve.png      # Training vs validation loss plot
│   ├── reconstruction.png  # Example reconstructions per source
│   └── fft_comparison.png  # FFT comparison per source
├── src/
│   ├── signal_generator.py # Sine wave generation, noise, mixing, normalization
│   ├── dataset_builder.py  # Windowing, one-hot labeling, CSV export
│   ├── model.py            # LSTM model definition
│   ├── train.py            # Training loop, early stopping, loss plot
│   └── evaluate.py         # MSE/SNR metrics, reconstruction and FFT plots
├── main.py                 # Single entry point
├── requirements.txt
└── README.md
```

---

## Setup

1. **Create a virtual environment** (via VS Code or terminal):
   ```bash
   python -m venv .venv
   ```

2. **Activate it:**
   - Windows: `.venv\Scripts\activate`
   - Linux/Mac: `source .venv/bin/activate`

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Run

```bash
python main.py
```

This single command will:
1. Load the configuration from `configs/config.yaml`
2. Generate noisy sine wave signals
3. Build and save the dataset to `data/dataset.csv`
4. Train the LSTM model
5. Evaluate on the validation set
6. Save all plots to `outputs/`
7. Append metrics and plots to this README

---

## Configuration Parameters

All parameters are stored in `configs/config.yaml`. Change them there — no code edits needed.

| Parameter | Default | Description |
|---|---|---|
| `signal.sampling_rate` | 1000 | Samples per second (Hz) |
| `signal.duration` | 10 | Signal duration (seconds) |
| `signal.frequencies` | [100, 200, 300, 350] | Source sine wave frequencies (Hz) |
| `signal.amplitude_noise` | 0.20 | Amplitude noise fraction (±20%) |
| `signal.phase_noise_max` | 6.2832 | Max phase noise offset (0 to 2π radians) |
| `dataset.num_windows` | 3000 | Total dataset rows |
| `dataset.window_size` | 32 | Samples per window |
| `dataset.train_ratio` | 0.80 | Fraction used for training (rest = validation) |
| `dataset.random_seed` | 42 | Seed for full reproducibility |
| `model.lstm_units` | 64 | Units per LSTM layer |
| `model.lstm_layers` | 2 | Number of LSTM layers |
| `model.learning_rate` | 0.002 | Adam optimizer learning rate |
| `model.batch_size` | 32 | Training batch size |
| `model.epochs` | 30 | Maximum training epochs |
| `model.early_stopping_patience` | 5 | Stop if val_loss does not improve for N epochs |

---

## Dataset Format

`data/dataset.csv` contains **3000 rows × 68 columns**:

| Column group | Columns | Description |
|---|---|---|
| `mixed_0` … `mixed_31` | 32 | Window from the noisy mixed signal |
| `clean_0` … `clean_31` | 32 | Window from one randomly chosen normalized source |
| `label_0` … `label_3` | 4 | One-hot vector indicating which source (e.g. `[0,1,0,0]` = source 2) |

---

## Training

- **Loss function:** Mean Squared Error (MSE) — regression task, no accuracy metric
- **Early stopping:** monitors validation loss, restores best weights
- **Plot:** training vs validation MSE loss curve with best epoch marked

---

## Evaluation

Inference uses **only the mixed signal window + one-hot label** — ground truth is never seen during prediction. Ground truth is used strictly after all predictions are generated, only for computing metrics.

**Metrics computed per source and overall:**
- **MSE** — Mean Squared Error between reconstructed and clean signal
- **SNR** — Signal-to-Noise Ratio in dB (higher = better reconstruction)

**Plots generated:**
- `loss_curve.png` — training vs validation MSE across epochs
- `reconstruction.png` — for each source: mixed input / clean ground truth / reconstructed output
- `fft_comparison.png` — frequency-domain comparison of ground truth vs reconstruction per source

---

## Run Output

### Evaluation Metrics

| Source | MSE | SNR (dB) |
|---|---|---|
| 100 Hz | 0.000150 | 36.24 |
| 200 Hz | 0.000131 | 36.67 |
| 300 Hz | 0.000198 | 34.95 |
| 350 Hz | 0.000560 | 30.30 |
| **Overall** | **0.000276** | **34.33** |

### Plots

![Loss Curve](outputs/loss_curve.png)
![Reconstruction](outputs/reconstruction.png)
![FFT Comparison](outputs/fft_comparison.png)
