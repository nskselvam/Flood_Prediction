#include <iostream>

int main() {
    const char* info = R"INFO(

=== Flood Prediction (Study Information) ===

Description:
  This repository implements a lightweight C++ neural-network framework and
  a baseline Flood Prediction pipeline using tabular time-series features
  (one sample = one region on one day). The model is a simple MLP trained
  on synthetic data with realistic correlations for Indian conditions.

Input features (10 floats) and example ranges:
  1. rainfall_24h_mm          (0 — 300)
  2. rainfall_72h_mm          (0 — 700)
  3. rainfall_168h_mm         (0 — 1200)
  4. river_level_m            (1.0 — 15.0)
  5. river_level_delta_m      (-0.5 — +3.0)
  6. reservoir_release_cumecs (0 — 5000)
  7. soil_moisture_index      (0.1 — 1.0)
  8. elevation_m              (0 — 1000)
  9. slope_deg                (0 — 45)
  10. distance_to_river_km    (0.1 — 20)

Output classes (one-hot, 3):
  0: No Flood       -> [1,0,0]
  1: Alert          -> [0,1,0]
  2: Severe Flood   -> [0,0,1]

Model (Phase-1 MVP):
  - MLP: 10 → 32 → ReLU → 16 → ReLU → 3 (logits)
  - Loss: CrossEntropyLoss (expects logits)
  - Optimizer: Adam (lr≈0.001)

Synthetic dataset (used in tests):
  - Balanced: 300 samples (100 per class)
  - Generation rules: high rainfall + rising river + dam release → Severe
                      moderate rainfall → Alert
                      low rainfall → No Flood
  - Normalization: standardization (mean/std)

Available tests / example commands:
  - Gradient & CNN tests: ./neural_network/tests/cnn_softmax_crossentropy_test
  - Flood pipeline test (generation, training, evaluation): ./neural_network/tests/flood_prediction_pipeline

Where to look in the code:
  - Model:    neural_network/flood/FloodMLP.hpp
  - Tests:    neural_network/tests/flood_prediction_pipeline.cpp
  - Utilities: neural_network/utils/ (Tensor, LossFunctions, ImageProcessor)
  - Layers:   neural_network/layers/ (Convolution, Pooling, FC, Activations)

What the tests print:
  - GradientChecker results (finite-difference checks)
  - Epoch logs: Epoch number, avg loss, accuracy
  - Final accuracy, confusion matrix, and sample predictions

Notes / Next steps:
  - The synthetic dataset is intentionally separable to validate training.
  - For more realism, add noise, temporal features, and a validation split.
  - You can extend the model, add regularization, early stopping, and model export.

Contact:
  - Read the code in the files listed above and run the tests to reproduce results.

)INFO";

    std::cout << info << std::endl;
    return 0;
}