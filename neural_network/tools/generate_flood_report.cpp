#include "../flood/FloodMLP.hpp"
#include "../utils/CSVLoader.hpp"
#include "../tests/GradientChecker.hpp"
#include "../utils/Tensor.hpp"
#include <fstream>
#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <random>

struct Normalizer {
    std::vector<double> mean, std;
    bool fitted = false;
    void fit(const std::vector<std::pair<std::vector<double>, int>>& data) {
        int n = data.size();
        int d = data[0].first.size();
        mean.assign(d, 0.0);
        std.assign(d, 0.0);
        for (auto &s : data) for (int i = 0; i < d; ++i) mean[i] += s.first[i];
        for (int i = 0; i < d; ++i) mean[i] /= n;
        for (auto &s : data) for (int i = 0; i < d; ++i) std[i] += (s.first[i] - mean[i]) * (s.first[i] - mean[i]);
        for (int i = 0; i < d; ++i) std[i] = std::sqrt(std[i] / n);
        for (int i = 0; i < d; ++i) if (std[i] == 0) std[i] = 1.0;
        fitted = true;
    }
    void transform(std::vector<std::pair<std::vector<double>, int>>& data) {
        if (!fitted) throw std::runtime_error("Normalizer not fitted");
        int d = mean.size();
        for (auto &s : data) for (int i = 0; i < d; ++i) s.first[i] = (s.first[i] - mean[i]) / std[i];
    }
    Tensor to_tensor(const std::vector<double>& v) {
        return Tensor(std::vector<int>{(int)v.size()}, v, false);
    }
};

std::string assessment_for(int cls) {
    if (cls == 2) return "Severe Flood risk - Immediate action recommended: evacuate, mobilize emergency response.";
    if (cls == 1) return "Flood Alert - Monitor closely and prepare response measures.";
    return "No immediate flood risk - continue routine monitoring.";
}

int main(int argc, char** argv) {
    std::string csv_path = "sample_data/flood_samples.csv";
    if (argc > 1) csv_path = argv[1];

    std::cout << "Generating flood report using data: " << csv_path << std::endl;

    // Load data
    auto csv = load_flood_csv(csv_path);
    if (csv.empty()) {
        std::cerr << "No data loaded from CSV: " << csv_path << std::endl;
        return 1;
    }

    std::vector<std::pair<std::vector<double>, int>> dataset;
    for (auto &r : csv) dataset.emplace_back(r.features, r.label);

    // Fit normalizer and transform
    Normalizer norm;
    norm.fit(dataset);
    norm.transform(dataset);

    // Build model and train quickly
    FloodMLP model(0.001, false);

    int epochs = 10;
    for (int e = 0; e < epochs; ++e) {
        double epoch_loss = 0.0;
        int correct = 0;
        for (auto &s : dataset) {
            Tensor x = norm.to_tensor(s.first);
            Tensor target({3}, false);
            target.fill(0.0);
            if (s.second >= 0 && s.second < 3) target.get_data()[s.second] = 1.0;

            Tensor logits = model.forward(x);
            int pred = model.predict_class(logits);
            if (pred == s.second) correct++;
            double loss = model.backward_and_update(logits, target);
            epoch_loss += loss;
        }
        double avg_loss = epoch_loss / dataset.size();
        double acc = 100.0 * double(correct) / dataset.size();
        std::cout << "Epoch " << (e+1) << " - Avg Loss: " << std::fixed << std::setprecision(4) << avg_loss
                  << " - Acc: " << std::fixed << std::setprecision(2) << acc << "%" << std::endl;
    }

    // Prepare reports folder
    std::string report_dir = "reports";
    system((std::string("mkdir -p ") + report_dir).c_str());

    // Write detailed CSV report
    std::ofstream fout(report_dir + "/flood_report.csv");
    fout << "rainfall_24h_mm,rainfall_72h_mm,rainfall_168h_mm,river_level_m,river_level_delta_m,reservoir_release_cumecs,soil_moisture_index,elevation_m,slope_deg,distance_to_river_km,true_label,pred_label,prob_no,prob_alert,prob_severe,assessment,action" << std::endl;

    std::vector<int> counts(3, 0);

    for (auto &r : csv) {
        // find corresponding normalized features
        // here dataset and csv have same order
        // index
        // build normalized features for input
        std::vector<double> nf = r.features;
        for (int i = 0; i < nf.size(); ++i) nf[i] = (nf[i] - norm.mean[i]) / norm.std[i];

        Tensor x = norm.to_tensor(nf);
        Tensor logits = model.forward(x);
        auto probs = model.predict_probs(logits);
        int pred = model.predict_class(logits);
        int truec = r.label;
        counts[pred]++;

        std::string assessment = assessment_for(pred);
        std::string action = (pred == 2) ? "Evacuate low-lying areas; alert agencies" : (pred == 1 ? "Prepare resources; monitor" : "No action; routine monitoring");

        fout << std::fixed << std::setprecision(2);
        for (int i = 0; i < r.features.size(); ++i) {
            fout << r.features[i] << (i+1==r.features.size() ? "," : ",");
        }
        fout << truec << "," << pred << "," << probs[0] << "," << probs[1] << "," << probs[2] << ",";
        // quote assessment and action to be safe
        fout << '"' << assessment << '"' << "," << '"' << action << '"' << std::endl;
    }
    fout.close();

    // Write summary text
    std::ofstream s_out(report_dir + "/summary.txt");
    s_out << "Flood Risk Report\n";
    s_out << "=================\n";
    s_out << "Total samples: " << csv.size() << "\n";
    s_out << "Predicted distribution:\n";
    s_out << "  No Flood: " << counts[0] << "\n";
    s_out << "  Alert:    " << counts[1] << "\n";
    s_out << "  Severe:   " << counts[2] << "\n";

    if (counts[2] > 0) {
        s_out << "\nWarning: Some regions show Severe Flood risk. Immediate action recommended for these regions.\n";
    } else if (counts[1] > 0) {
        s_out << "\nNote: Some regions are in Alert state — monitor closely.\n";
    } else {
        s_out << "\nAll regions show No immediate flood risk.\n";
    }

    s_out << "\nDetailed report saved to: " << report_dir << "/flood_report.csv\n";
    s_out << "Summary saved to: " << report_dir << "/summary.txt\n";
    s_out.close();

    std::cout << "Report generation complete. See reports/flood_report.csv and reports/summary.txt" << std::endl;
    return 0;
}
