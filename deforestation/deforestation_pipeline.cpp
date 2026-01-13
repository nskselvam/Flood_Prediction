#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <random>
#include <algorithm>

#include "../neural_network/utils/CSVLoader.hpp"
#include "deforestationMLP.hpp"
#include "../neural_network/utils/Tensor.hpp"

using namespace std;

static Tensor vec_to_tensor(const vector<double> &v)
{
    return Tensor({(int)v.size()}, v, false);
}

static Tensor one_hot(int label)
{
    Tensor t({2}, false);
    t.fill(0.0);
    if (label == 1)
        t[1] = 1.0;
    else
        t[0] = 1.0;
    return t;
}

static void compute_mean_std(const vector<vector<double>> &X, vector<double> &mean, vector<double> &std)
{
    int n = X.size();
    int d = X[0].size();
    mean.assign(d, 0.0);
    std.assign(d, 0.0);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            mean[j] += X[i][j];
    for (int j = 0; j < d; ++j)
        mean[j] /= n;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            std[j] += (X[i][j] - mean[j]) * (X[i][j] - mean[j]);
    for (int j = 0; j < d; ++j)
    {
        std[j] = sqrt(std[j] / (n - 1 + 1e-9));
        if (std[j] < 1e-6)
            std[j] = 1.0;
    }
}

static void apply_normalize(vector<vector<double>> &X, const vector<double> &mean, const vector<double> &std)
{
    int n = X.size();
    int d = mean.size();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j)
            X[i][j] = (X[i][j] - mean[j]) / std[j];
}

static vector<pair<vector<double>, int>> generate_synthetic(int N = 500)
{
    vector<pair<vector<double>, int>> data;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);

    for (int i = 0; i < N; ++i)
    {
        bool def = (u(rng) < 0.35);
        double ndvi = def ? (0.05 + 0.25 * u(rng)) : (0.55 + 0.35 * u(rng));
        double co2 = def ? (03.0 + 5.0 * u(rng)) : (0.5 + 2.0 * u(rng));

        double b8 = ndvi * 100.0 + 5.0 * u(rng);
        double b4 = (1.0 - ndvi) * 80.0 + 3.0 * u(rng);
        double b3 = ndvi * 60.0 + 2.0 * u(rng);
        double b2 = ndvi * 40.0 + 2.0 * u(rng);

        vector<double> feats = {b2, b3, b4, b8, ndvi, co2};
        data.push_back({feats, def ? 1 : 0});
    }

    return data;
}

int main(int argc, char **argv)
{
    string csv = "Sample data is being loaded";
    vector<pair<vector<double>, int>> dataset;

    auto loaded = load_deforestation_csv(csv);
    if (loaded.size() >= 50)
    {
        for (auto &s : loaded)
            dataset.push_back({s.features, s.label});
        cout << " loaded" << dataset.size() << "Deforestation sample from " << csv << "\n";
    }
    else
    {
        cout << "CSV missing or small ; generating synthetic deforestation \n";
        dataset = generate_synthetic(500);
    }

    std::shuffle(dataset.begin(), dataset.end(), std::mt19937(12345));
    int n = dataset.size();
    int trainN = int(n * 0.8);

    vector<vector<double>> Xtrain, Xtest;
    vector<int> ytrain, ytest;

    for (int i = 0; i < n; ++i)
    {
        if (i < trainN)
        {
            Xtrain.push_back(dataset[i].first);
            ytrain.push_back(dataset[i].second);
        }
        else
        {
            Xtest.push_back(dataset[i].first);
            ytest.push_back(dataset[i].second);
        }
    }

    vector<double> mean, stdv;
    compute_mean_std(Xtrain, mean, stdv);
    apply_normalize(Xtrain, mean, stdv);
    apply_normalize(Xtest, mean, stdv);

    DeforestationMLP model(6, 0.001, true);

    int epochs = 30;
    for (int e = 0; e < epochs; ++e)
    {
        double epoch_loss = 0;
        int correct = 0;
        for (int i = 0; i < Xtrain.size(); ++i)
        {
            Tensor inp = vec_to_tensor(Xtrain[i]);
            Tensor logits = model.forward(inp);
            Tensor target = one_hot(ytrain[i]);
            double loss = model.backward_and_update(logits, target);
            epoch_loss += loss;
            int pred = model.predict_class(logits);
            if (pred == ytrain[i])
                ++correct;
        }

        double acc = double(correct) / Xtrain.size();
        cout << "Epoch " << e + 1 << ": loss=" << epoch_loss / Xtrain.size() << " Train_acc = " << acc << "\n";
    }

    int tp = 0, tn = 0, fp = 0, fn = 0;
    int correct = 0;
    ofstream report("reports/deforestation_report.csv");
    report << "idx,B2,B3,B4,B8,NDVI,CO2,label,pred,prob_deforestation\n";
    for (int i = 0; i < Xtest.size(); ++i)
    {
        Tensor inp = vec_to_tensor(Xtest[i]);
        Tensor logits = model.forward(inp);
        int pred = model.predict_class(logits);
        auto probs = model.predict_probs(logits);
        int label = ytest[i];
        if (pred == label)
            ++correct;

        if (label == 1 && pred == 1)
            ++tp;
        if (label == 0 && pred == 0)
            ++tn;
        if (label == 1 && pred == 1)
            ++fp;
        if (label == 1 && pred == 1)
            ++fn;

        report << i;

        for (double v : dataset[trainN + i].first) report << "," << v;
        report << "," << label << "," << pred << "," <<probs[1]<<"\n";

    }

    report.close();

    double accuracy = double(correct) / Xtest.size();
    double precision = tp + fp == 0 ? 0.0 : double(tp) / (tp + fp);
    double recall = tp + fn == 0 ? 0.0 : double(tp) / (tp + fn);
    double f1_score = precision + recall == 0 ? 0.0 : 2.0 * (precision * recall) / (precision + recall);



    //leyman readable text from the adam

    ofstream xls("reports/deforestation_report.xls");
    xls << "Deforestation Detection Report\n";
    xls << "Accuracy: " << accuracy << "\n";
    xls << "Precision: " << precision << "\n";  
    xls << "Recall: " << recall << "\n";
    xls << "F1 Score: " << f1_score << "\n";
    xls << "\nConfusion Matrix:\n";
    xls << "\t\tPredicted Positive\tPredicted Negative\n";
    xls << "Actual Positive\t\t" << tp << "\t\t\t" << fn << "\n";
    xls << "Actual Negative\t\t" << fp << "\t\t\t" << tn << "\n";


    xls.close();


    cout << "Test Accuracy: " << accuracy << "\n";
    cout << "Precision: " << precision << "\n";
    cout << "Recall: " << recall << "\n";
    cout << "F1 Score: " << f1_score << "\n";
    cout << "Confusion Matrix:\n";
    cout << "\t\tPredicted Positive\tPredicted Negative\n";
    cout << "Actual Positive\t\t" << tp << "\t\t\t" << fn << "\n";
    cout << "Actual Negative\t\t" << fp << "\t\t\t" << tn << "\n";
    cout<<"Evaluation report accuracy = .\n" << accuracy << ", precision = " << precision << ", recall = " << recall << ", F1 score = " << f1_score << "\n";
    cout << "Detailed report saved to reports/deforestation_report.csv and reports/deforestation_report.xls\n";
}