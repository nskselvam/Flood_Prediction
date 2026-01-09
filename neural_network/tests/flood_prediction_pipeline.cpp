#include "../flood/FloodMLP.hpp"
#include "../tests/GradientChecker.hpp"
#include "../utils/Tensor.hpp"
#include "../utils/CSVLoader.hpp"
#include <iostream>
#include <random>
#include <vector>
#include <numeric>
#include <iomanip>
#include <algorithm>
#include <fstream>

// Synthetic data generation following the rules in the task
struct Sample {
    std::vector<double> features; // size 10
    std::vector<double> label;    // one-hot size 3
};

// Helper: clamp
inline double clamp(double x, double a, double b) { return std::max(a, std::min(b, x)); }

std::vector<Sample> generate_synthetic_dataset(int n_per_class = 100, unsigned seed = 0) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<Sample> data;

    auto make_sample = [&](int cls) {
        // Base randoms
        double rainfall24 = 0.0, rainfall72 = 0.0, rainfall168 = 0.0;
        double river_level = 1.0 + 14.0 * uni01(rng);
        double river_delta = -0.5 + 3.5 * uni01(rng); // -0.5 to 3.0
        double reservoir_release = 5000.0 * uni01(rng);
        double soil = 0.1 + 0.9 * uni01(rng);
        double elevation = 1000.0 * uni01(rng);
        double slope = 45.0 * uni01(rng);
        double dist = 0.1 + 19.9 * uni01(rng);

        if (cls == 2) {
            // Severe Flood: high rainfall, rising river, dam release
            rainfall24 = 150.0 + 150.0 * uni01(rng); // 150-300
            rainfall72 = 400.0 + 300.0 * uni01(rng);
            rainfall168 = 600.0 + 600.0 * uni01(rng);
            river_delta = 1.0 + 2.0 * uni01(rng);
            reservoir_release = 2000.0 + 3000.0 * uni01(rng);
            soil = 0.5 + 0.5 * uni01(rng);
            // bring river level higher
            river_level = 8.0 + 7.0 * uni01(rng);
        } else if (cls == 1) {
            // Alert: moderate rainfall, stable river
            rainfall24 = 40.0 + 60.0 * uni01(rng);
            rainfall72 = 100.0 + 150.0 * uni01(rng);
            rainfall168 = 200.0 + 200.0 * uni01(rng);
            river_delta = -0.1 + 0.6 * uni01(rng);
            reservoir_release = 500.0 + 1500.0 * uni01(rng);
            soil = 0.3 + 0.5 * uni01(rng);
            river_level = 4.0 + 3.0 * uni01(rng);
        } else {
            // No Flood: low rainfall, stable/declining river
            rainfall24 = 0.0 + 20.0 * uni01(rng);
            rainfall72 = 0.0 + 30.0 * uni01(rng);
            rainfall168 = 0.0 + 50.0 * uni01(rng);
            river_delta = -0.4 + 0.2 * uni01(rng);
            reservoir_release = 0.0 + 300.0 * uni01(rng);
            soil = 0.1 + 0.4 * uni01(rng);
            river_level = 1.0 + 3.0 * uni01(rng);
        }

        // Apply some correlations
        // if rainfall high, increase soil moisture
        soil = clamp(soil + 0.001 * rainfall72, 0.1, 1.0);

        std::vector<double> f = {rainfall24, rainfall72, rainfall168, river_level, river_delta,
                                 reservoir_release, soil, elevation, slope, dist};

        std::vector<double> label = {0.0, 0.0, 0.0};
        label[cls] = 1.0;
        return Sample{f, label};
    };

    for (int i = 0; i < n_per_class; ++i) {
        data.push_back(make_sample(0));
        data.push_back(make_sample(1));
        data.push_back(make_sample(2));
    }

    // shuffle
    std::shuffle(data.begin(), data.end(), rng);
    return data;
}

// Normalize features (standardization: mean/std)
struct Normalizer {
    std::vector<double> mean, std;
    bool fitted = false;
    void fit(const std::vector<Sample>& data) {
        int n = data.size();
        int d = data[0].features.size();
        mean.assign(d, 0.0);
        std.assign(d, 0.0);
        for (auto &s : data) for (int i = 0; i < d; ++i) mean[i] += s.features[i];
        for (int i = 0; i < d; ++i) mean[i] /= n;
        for (auto &s : data) for (int i = 0; i < d; ++i) std[i] += (s.features[i] - mean[i]) * (s.features[i] - mean[i]);
        for (int i = 0; i < d; ++i) std[i] = std::sqrt(std[i] / n);
        for (int i = 0; i < d; ++i) if (std[i] == 0) std[i] = 1.0;
        fitted = true;
    }
    void transform(std::vector<Sample>& data) {
        if (!fitted) throw std::runtime_error("Normalizer not fitted");
        int d = mean.size();
        for (auto &s : data) for (int i = 0; i < d; ++i) s.features[i] = (s.features[i] - mean[i]) / std[i];
    }
    Tensor to_tensor(const std::vector<double>& v) {
        return Tensor(std::vector<int>{(int)v.size()}, v, false);
    }
};

// Evaluate accuracy and confusion
struct Metrics {
    int tp[3][3];
    int total = 0;
    Metrics() { memset(tp, 0, sizeof(tp)); }
    void add(int truec, int pred) { tp[truec][pred] += 1; total++; }
    double accuracy() const {
        int correct = 0;
        for (int i = 0; i < 3; ++i) correct += tp[i][i];
        return 100.0 * double(correct) / total;
    }
    void print() const {
        std::cout << "Confusion matrix (rows=true, cols=pred):\n";
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) std::cout << std::setw(6) << tp[i][j];
            std::cout << "\n";
        }
    }
};

int main() {
    std::cout << "Flood prediction pipeline test\n";

    // 1) Data
    std::vector<Sample> dataset;

    // If sample CSV exists, load it; otherwise generate synthetic data
    std::ifstream testf("sample_data/flood_samples.csv");
    if (testf) {
        std::cout << "Loading dataset from sample_data/flood_samples.csv" << std::endl;
        auto csv = load_flood_csv("sample_data/flood_samples.csv");
        for (auto &r : csv) {
            Sample s;
            s.features = r.features;
            s.label = {0.0, 0.0, 0.0};
            if (r.label >= 0 && r.label <= 2) s.label[r.label] = 1.0;
            dataset.push_back(s);
        }
        // shuffle to avoid grouped classes
        std::mt19937 rng(42);
        std::shuffle(dataset.begin(), dataset.end(), rng);
    } else {
        dataset = generate_synthetic_dataset(100, /*seed*/ 42); // 300 samples
    }

    Normalizer norm;
    norm.fit(dataset);
    norm.transform(dataset);

    // split train/test (use all as training for this exercise but we can show metrics)
    std::vector<Sample> train = dataset; // all

    // 2) Gradient checks
    {
        std::cout << "\n=== Gradient checks ===" << std::endl;
        GradientChecker checker(1e-6, 1e-4);

        // fc layer checks
        FloodMLP model(0.001, false);
        // fc1
        Tensor input({10}, false);
        input.random_normal();
        Tensor out_grad({32}, false);
        out_grad.random_normal();
        bool ok1 = checker.check_layer_gradients(model.get_fc1(), input, out_grad, "fc1");
        if (!ok1) { std::cerr << "fc1 grad check failed\n"; return 1; }
        // final loss grad check
        Tensor logits({3}, false);
        logits.random_normal();
        Tensor target({3}, false); target.fill(0.0); target[1] = 1.0;
        bool ok2 = checker.check_loss_gradients(logits, target, "CrossEntropy");
        if (!ok2) { std::cerr << "CrossEntropy grad check failed\n"; return 1; }
        std::cout << "Gradient checks passed" << std::endl;
    }

    // 3) Training
    FloodMLP model(0.001, true);

    int epochs = 30;
    for (int e = 1; e <= epochs; ++e) {
        double epoch_loss = 0.0;
        int correct = 0;
        for (size_t i = 0; i < train.size(); ++i) {
            Tensor x = norm.to_tensor(train[i].features);
            Tensor y(train[i].label.size() == 3 ? std::vector<int>{3} : std::vector<int>{3}, false); // shape [3]
            // Build target tensor
            Tensor target({3}, false);
            target.get_data() = train[i].label;

            Tensor logits = model.forward(x);
            int pred = model.predict_class(logits);
            int truec = (train[i].label[0] == 1.0 ? 0 : (train[i].label[1] == 1.0 ? 1 : 2));
            if (pred == truec) correct++;

            double loss = model.backward_and_update(logits, target);
            epoch_loss += loss;
        }

        double avg_loss = epoch_loss / train.size();
        double acc = 100.0 * double(correct) / train.size();
        std::cout << "Epoch " << e << " - Avg Loss: " << std::fixed << std::setprecision(4) << avg_loss
                  << " - Acc: " << std::fixed << std::setprecision(2) << acc << "%\n";
    }

    // 4) Final evaluation (training data)
    Metrics m;
    int correct = 0;
    for (auto &s : train) {
        Tensor x = norm.to_tensor(s.features);
        Tensor logits = model.forward(x);
        int pred = model.predict_class(logits);
        int truec = (s.label[0] == 1.0 ? 0 : (s.label[1] == 1.0 ? 1 : 2));
        if (pred == truec) correct++;
        m.add(truec, pred);
    }
    double final_acc = m.accuracy();
    std::cout << "\nFinal Accuracy on training data: " << std::fixed << std::setprecision(2) << final_acc << "%\n";
    m.print();

    // 5) Prediction sanity check
    Sample extreme;
    extreme.features = { 250.0, 700.0, 900.0, 12.0, 2.0, 3000.0, 0.9, 50.0, 5.0, 0.5 };
    extreme.label = {0.0, 0.0, 1.0}; // severe
    // normalize
    for (int i = 0; i < extreme.features.size(); ++i) extreme.features[i] = (extreme.features[i] - norm.mean[i]) / norm.std[i];
    Tensor xext = norm.to_tensor(extreme.features);
    Tensor lex = model.forward(xext);
    int pred_ext = model.predict_class(lex);
    std::cout << "\nSanity check sample -> Predicted class: " << pred_ext << " (0=No,1=Alert,2=Severe)\n";
    auto probs = model.predict_probs(lex);
    std::cout << "Probabilities: [" << probs[0] << ", " << probs[1] << ", " << probs[2] << "]\n";

    // 6) Print sample predictions
    std::cout << "\nSample predictions:\n";
    for (int i = 0; i < 5; ++i) {
        auto &s = train[i];
        Tensor x = norm.to_tensor(s.features);
        Tensor logits = model.forward(x);
        int pred = model.predict_class(logits);
        std::cout << "Features: ";
        for (double v : s.features) std::cout << std::fixed << std::setprecision(2) << v << " ";
        std::cout << " => True: ";
        int truec = (s.label[0] == 1.0 ? 0 : (s.label[1] == 1.0 ? 1 : 2));
        std::cout << truec << ", Pred: " << pred << "\n";
    }

    // 7) Assertions for tests
    if (!(final_acc >= 80.0)) {
        std::cerr << "Training accuracy < 80%: " << final_acc << "%\n";
        return 1;
    }

    std::cout << "\nFlood prediction pipeline PASSED\n";
    return 0;
}
