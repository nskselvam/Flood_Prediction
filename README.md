# Flood Prediction (Baseline)

⚠️ **Note:** This project is a research/demo baseline for flood risk classification using a small, custom C++ neural-network framework (Tensor, Layers, Optimizers). It is **not** an operational forecasting system.

---

## Overview ✅

A lightweight C++ ML framework (similar to a minimal PyTorch) and a baseline Flood Prediction pipeline using tabular time-series features. The goal is a Phase-1 MVP that predicts flood risk for a region on a given day (3-class classification).

## Input Features (one sample = one region on one day) 🔢

1. `rainfall_24h_mm`          — last 24 hours rainfall (0–300 mm)
2. `rainfall_72h_mm`          — last 3 days cumulative rainfall (0–700 mm)
3. `rainfall_168h_mm`         — last 7 days cumulative rainfall (0–1200 mm)
4. `river_level_m`            — current river water level (1.0–15.0 m)
5. `river_level_delta_m`      — change in river level from previous day (-0.5–3.0 m)
6. `reservoir_release_cumecs` — dam release volume (0–5000 cumecs)
7. `soil_moisture_index`      — 0.1–1.0
8. `elevation_m`              — 0–1000 m
9. `slope_deg`                — 0–45 degrees
10. `distance_to_river_km`    — 0.1–20 km

**Output (one-hot, size 3):**
- `0`: No Flood  → `[1,0,0]`
- `1`: Alert     → `[0,1,0]`
- `2`: Severe    → `[0,0,1]`

## Model (Phase-1 MVP) 🧠

Simple MLP classifier:
```
Input (10)
 → FullyConnected(10 → 32) → ReLU
 → FullyConnected(32 → 16) → ReLU
 → FullyConnected(16 → 3)  (logits)
```
- Loss: `CrossEntropyLoss` (expects logits)
- Optimizer: `Adam` (lr ≈ 0.001)

## Synthetic Data Rules (used by tests) 🌧️
- Dataset: 300 samples, balanced (100 per class)
- Generation heuristics:
  - Severe: high rainfall + rising river + dam release
  - Alert: moderate rainfall, stable river
  - No Flood: low rainfall, stable/declining river
- Features normalized via standardization (mean/std)

## Tests & How to run 🧪

Build and run the test programs from project root (macOS example):

- Compile & run CNN softmax/cross-entropy test:

  clang++ -std=gnu++14 -g neural_network/tests/cnn_softmax_crossentropy_test.cpp -o neural_network/tests/cnn_softmax_crossentropy_test
  ./neural_network/tests/cnn_softmax_crossentropy_test

- Compile & run Flood pipeline (generation, training, evaluation):

  clang++ -std=gnu++14 -g neural_network/tests/flood_prediction_pipeline.cpp -o neural_network/tests/flood_prediction_pipeline
  ./neural_network/tests/flood_prediction_pipeline

**The Flood pipeline test will:**
- Run gradient checks (Finite differences)
- Train MLP for 30 epochs and print epoch-wise avg loss & accuracy
- Print final accuracy, confusion matrix, and sample predictions
- Perform a sanity check on a high-risk example

## Key files & where to look 🔎
- Model: `neural_network/flood/FloodMLP.hpp`
- Flood pipeline test: `neural_network/tests/flood_prediction_pipeline.cpp`
- Utilities: `neural_network/utils/` (Tensor, LossFunctions, etc.)
- Layers: `neural_network/layers/` (FC, Activations, Conv, Pool)
- Gradient checker: `neural_network/tests/GradientChecker.hpp`

## Next steps / suggestions ✨
- Add a validation split and early stopping
- Add realistic noise/temporal features (multi-day sequences) for robustness
- Export model weights and add an inference CLI
- Integrate simple CI to run gradient & pipeline tests automatically

---

If you want, I can add a small GitHub Actions workflow to run the tests automatically on push. Would you like that? 



cd /Users/sudharsans/Documents/Flood_Prediction
clang++ -std=gnu++14 deforestation/deforestation_pipeline.cpp -o deforestation/deforestation_pipeline
./deforestation/deforestation_pipeline