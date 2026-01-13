#include "../water/WaterModels.hpp"
#include "../water/RandomForestRegressor.hpp"
#include "../utils/CSVLoader.hpp"
#include "../utils/Tensor.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iomanip>

// Synthetic water delta-V generator
struct WaterSample { std::vector<double> x; double y; };

std::vector<WaterSample> generate_synthetic_water(int n, int seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<WaterSample> out; out.reserve(n);

    for (int i = 0; i < n; ++i) {
        // features: area_km2 (0.01-10), elevation_m(0-1000), rainfall_mm(0-800), rainfall_sd(0-100)
        // reservoir_release(0-5000), catchment_km2(1-100), soil_moisture(0.1-1), season(0=pre,1=monsoon,2=post), slope(0-45), distance(0.1-50), temp (10-40)
        double area = 0.01 + 9.99 * u01(rng);
        double elev = 0 + 1000 * u01(rng);
        double rainfall = 0 + 800 * u01(rng);
        double rd_sd = 0 + 100 * u01(rng);
        double release = 5000 * u01(rng);
        double catchment = 1 + 99 * u01(rng);
        double soil = 0.1 + 0.9 * u01(rng);
        int season = (int)(u01(rng) * 3.0);
        double slope = 45 * u01(rng);
        double dist = 0.1 + 49.9 * u01(rng);
        double temp = 10 + 30 * u01(rng);

        // base deltaV (m^3): area (km2) * rainfall * factor + influence of release + elevation effect + season multiplier
        double base = area * 1e6 * (rainfall/1000.0); // convert mm over area to m^3
        double release_effect = 0.5 * release * (season==1 ? 1.0 : 0.4);
        double elev_factor = 1.0 - (elev / 2000.0);
        double soil_factor = 0.5 + 0.5 * soil;
        double season_mult = (season==1) ? 1.2 : (season==2 ? 0.8 : 0.6);

        double noise = base * 0.05 * ((u01(rng)-0.5)*2.0);

        double deltaV = (base * elev_factor * soil_factor * season_mult + release_effect) + noise;

        // small negative values clipped
        if (deltaV < 0) deltaV = 0.0;

        std::vector<double> feat = {area, elev, rainfall, rd_sd, release, catchment, soil, (double)season, slope, dist, temp};
        // trim to 10 features: drop temp
        feat.pop_back(); // now size 10

        out.push_back({feat, deltaV});
    }
    return out;
}

// Simple evaluator
double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    double s = 0; int n = y_true.size();
    for (int i = 0; i < n; ++i) { double d = y_true[i]-y_pred[i]; s += d*d; }
    return s / n;
}

double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    double mean = std::accumulate(y_true.begin(), y_true.end(), 0.0) / y_true.size();
    double ss_tot = 0.0, ss_res = 0.0;
    for (int i = 0; i < y_true.size(); ++i) { ss_tot += (y_true[i]-mean)*(y_true[i]-mean); ss_res += (y_true[i]-y_pred[i])*(y_true[i]-y_pred[i]); }
    if (ss_tot == 0) return 1.0;
    return 1.0 - (ss_res/ss_tot);
}

int main() {
    std::cout << "Water spread prediction pipeline (synthetic data)" << std::endl;

    // Try loading water sample CSV first
    std::string csvpath = "sample_data/water_samples.csv";
    std::vector<std::vector<double>> X_all; std::vector<double> y_all;
    bool loaded = false;
    auto wcsv = load_water_csv(csvpath);
    if (!wcsv.empty()) {
        std::cout << "Loaded " << wcsv.size() << " samples from " << csvpath << std::endl;
        for (auto &r : wcsv) { X_all.push_back(r.features); y_all.push_back(r.deltaV); }
        loaded = true;
    }

    if (!loaded) {
        // fallback to synthetic
        std::cout << "No water CSV found, generating synthetic data..." << std::endl;
        int N = 500;
        auto data = generate_synthetic_water(N, 123);
        for (auto &s : data) { X_all.push_back(s.x); y_all.push_back(s.y); }
    }

    // shuffle and split
    int Nall = X_all.size();
    std::vector<int> idx(Nall); std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(123); std::shuffle(idx.begin(), idx.end(), rng);
    int ntrain = int(0.8 * Nall);
    std::vector<std::vector<double>> Xtrain, Xtest; std::vector<double> ytrain, ytest;
    for (int i = 0; i < Nall; ++i) {
        if (i < ntrain) { Xtrain.push_back(X_all[idx[i]]); ytrain.push_back(y_all[idx[i]]/1e6); } // scale m^3 -> million m^3
        else { Xtest.push_back(X_all[idx[i]]); ytest.push_back(y_all[idx[i]]/1e6); }
    }

    // Normalize features (standardization)
    int d = Xtrain[0].size();
    std::vector<double> mean(d,0.0), sd(d,0.0);
    for (auto &x : Xtrain) for (int j=0;j<d;++j) mean[j]+=x[j];
    for (int j=0;j<d;++j) mean[j]/=Xtrain.size();
    for (auto &x : Xtrain) for (int j=0;j<d;++j) sd[j]+= (x[j]-mean[j])*(x[j]-mean[j]);
    for (int j=0;j<d;++j) sd[j]=sqrt(sd[j]/Xtrain.size()); for (int j=0;j<d;++j) if (sd[j]==0) sd[j]=1.0;
    auto normalize = [&](std::vector<std::vector<double>>& X){ for (auto &x : X) for (int j=0;j<d;++j) x[j]=(x[j]-mean[j])/sd[j]; };
    normalize(Xtrain); normalize(Xtest);

    // Linear regressor
    LinearRegressor lr(d, 0.001, true);
    int epochs = 50;
    for (int e=0; e<epochs; ++e) {
        double loss = 0.0;
        for (int i=0;i<Xtrain.size();++i) {
            Tensor t(std::vector<int>{d}, Xtrain[i], false);
            loss += lr.train_on_sample(t, ytrain[i]);
        }
        if (e % 10 == 0) std::cout << "LinearEpoch "<<e<<" loss="<<loss/Xtrain.size()<<"\n";
    }
    auto y_pred_lr = lr.predict_batch(Xtest);
    double mse_lr = mse(ytest, y_pred_lr);
    double r2_lr = r2_score(ytest, y_pred_lr);

    // Random forest
    RandomForestRegressor rf(20, 8, 5, std::max(1,(int)std::sqrt(d)), 321);
    rf.fit(Xtrain, ytrain);
    auto y_pred_rf = rf.predict(Xtest);
    double mse_rf = mse(ytest, y_pred_rf);
    double r2_rf = r2_score(ytest, y_pred_rf);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "LinearRegressor - test MSE="<<mse_lr<<" R2="<<r2_lr<<"\n";
    std::cout << "RandomForestRegressor - test MSE="<<mse_rf<<" R2="<<r2_rf<<"\n";

    // Save a small report CSV
    std::ofstream fout("reports/water_report.csv");
    fout << "area_km2,elevation_m,rainfall_mm,rainfall_sd,reservoir_release,catchment_km2,soil,season,slope,dist,true_y_m3,lr_pred_m3,rf_pred_m3\n";
    for (int i=0;i<Xtest.size();++i) {
        for (int j=0;j<d;++j) {
            // denormalize for output
            double orig = Xtest[i][j]*sd[j]+mean[j];
            fout<<orig<<",";
        }
        double true_m3 = ytest[i]*1e6; // convert back
        double lr_m3 = y_pred_lr[i]*1e6;
        double rf_m3 = y_pred_rf[i]*1e6;
        fout<<true_m3<<","<<lr_m3<<","<<rf_m3<<"\n";
    }
    fout.close();

    std::cout<<"Report saved to reports/water_report.csv"<<std::endl;

    return 0;
}
