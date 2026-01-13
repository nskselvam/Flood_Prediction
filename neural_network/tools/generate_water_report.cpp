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
#include <sys/stat.h>

// Reuse synthetic generator from tests
static std::vector<std::vector<double>> generate_synthetic_water_features(int n, int seed=42, std::vector<double>* out_y_m3=nullptr) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<std::vector<double>> X; X.reserve(n);
    if (out_y_m3) out_y_m3->reserve(n);

    for (int i=0;i<n;++i){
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
        std::vector<double> feat = {area, elev, rainfall, rd_sd, release, catchment, soil, (double)season, slope, dist};
        double base = area * 1e6 * (rainfall/1000.0);
        double release_effect = 0.5 * release * (season==1 ? 1.0 : 0.4);
        double elev_factor = 1.0 - (elev / 2000.0);
        double soil_factor = 0.5 + 0.5 * soil;
        double season_mult = (season==1) ? 1.2 : (season==2 ? 0.8 : 0.6);
        double noise = base * 0.05 * ((u01(rng)-0.5)*2.0);
        double deltaV = (base * elev_factor * soil_factor * season_mult + release_effect) + noise; if (deltaV < 0) deltaV = 0.0;
        if (out_y_m3) out_y_m3->push_back(deltaV);
        X.push_back(feat);
    }
    return X;
}

struct Normalizer { std::vector<double> mean, sd; bool fitted=false; void fit(const std::vector<std::vector<double>>& X){ int n=X.size(), d=X[0].size(); mean.assign(d,0.0); sd.assign(d,0.0); for(auto &x:X) for(int i=0;i<d;++i) mean[i]+=x[i]; for(int i=0;i<d;++i) mean[i]/=n; for(auto &x:X) for(int i=0;i<d;++i) sd[i]+=(x[i]-mean[i])*(x[i]-mean[i]); for(int i=0;i<d;++i) sd[i]=sqrt(sd[i]/n); for(int i=0;i<d;++i) if(sd[i]==0) sd[i]=1.0; fitted=true;} void transform(std::vector<std::vector<double>>& X){ if(!fitted) throw std::runtime_error("not fitted"); int d=mean.size(); for(auto &x:X) for(int i=0;i<d;++i) x[i]=(x[i]-mean[i])/sd[i]; } Tensor to_tensor(const std::vector<double>& v){ return Tensor(std::vector<int>{(int)v.size()}, v, false);} };

int main(int argc, char** argv){
    std::string csv_path = ""; // default none
    if (argc > 1) csv_path = argv[1];

    std::vector<std::vector<double>> X;
    std::vector<double> y_m3; // true deltaV in m^3

    if (!csv_path.empty()){
        // Attempt to load CSV with features then expect label column = deltaV_m3 (last column)
        std::ifstream ifs(csv_path);
        if (ifs) {
            std::cout << "Loading features from " << csv_path << std::endl;
            // Expect 10 feature columns and 1 label
            std::string line; std::getline(ifs,line); // header
            while(std::getline(ifs,line)){
                if(line.empty()) continue;
                std::stringstream ss(line);
                std::string item; std::vector<double> vals;
                while(std::getline(ss,item,',')){
                    try{ vals.push_back(std::stod(item)); }catch(...){ vals.push_back(0.0);} }
                if (vals.size() >= 11){
                    std::vector<double> feat(vals.begin(), vals.begin()+10);
                    double label = vals[10];
                    X.push_back(feat); y_m3.push_back(label);
                }
            }
        } else {
            std::cerr << "Could not open CSV: " << csv_path << ", falling back to synthetic data" << std::endl;
        }
    }

    if (X.empty()){
        int n = 500; X = generate_synthetic_water_features(n, 202, &y_m3);
        std::cout << "Generated " << X.size() << " synthetic samples." << std::endl;
    }

    // Split train/test 80/20
    int N = X.size();
    std::vector<int> idx(N); std::iota(idx.begin(), idx.end(), 0); std::shuffle(idx.begin(), idx.end(), std::mt19937(123));
    int ntrain = int(0.8 * N);
    std::vector<std::vector<double>> Xtrain, Xtest; std::vector<double> ytrain, ytest;
    for (int i=0;i<N;++i){ if (i<ntrain){ Xtrain.push_back(X[idx[i]]); ytrain.push_back(y_m3[idx[i]]);} else { Xtest.push_back(X[idx[i]]); ytest.push_back(y_m3[idx[i]]);} }

    // Normalize features
    Normalizer norm; norm.fit(Xtrain); norm.transform(Xtrain); norm.transform(Xtest);

    // Scale targets to million m^3 for stable linear training
    for(auto &v: ytrain) v /= 1e6; for(auto &v: ytest) v /=1e6;

    // Train Linear regressor
    LinearRegressor lr((int)Xtrain[0].size(), 0.001, false);
    int epochs = 50; for (int e=0;e<epochs;++e){ double loss=0.0; for (int i=0;i<Xtrain.size();++i){ Tensor t = norm.to_tensor(Xtrain[i]); loss += lr.train_on_sample(t, ytrain[i]); } if (e%10==0) std::cout<<"LinearEpoch "<<e<<" loss="<<loss/Xtrain.size()<<"\n"; }
    auto y_pred_lr = lr.predict_batch(Xtest);
    // Random forest
    RandomForestRegressor rf(30, 8, 5, std::max(1,(int)std::sqrt((int)Xtrain[0].size())), 321);
    rf.fit(Xtrain, ytrain);
    auto y_pred_rf = rf.predict(Xtest);

    auto mse = [](const std::vector<double>& a, const std::vector<double>& b){ double s=0; int n=a.size(); for(int i=0;i<n;++i) {double d=a[i]-b[i]; s+=d*d;} return s/n; };
    auto r2 = [&](const std::vector<double>& a, const std::vector<double>& b){ double mean=accumulate(a.begin(), a.end(), 0.0)/a.size(); double ss_tot=0, ss_res=0; for (int i=0;i<a.size();++i){ ss_tot+=(a[i]-mean)*(a[i]-mean); double d=a[i]-b[i]; ss_res+=d*d; } return ss_tot==0?1.0:1.0-ss_res/ss_tot; };

    double mse_lr = mse(ytest, y_pred_lr); double mse_rf = mse(ytest, y_pred_rf);
    double r2_lr = r2(ytest, y_pred_lr); double r2_rf = r2(ytest, y_pred_rf);

    std::cout<<std::fixed<<std::setprecision(4);
    std::cout<<"LinearRegressor - test MSE="<<mse_lr<<" R2="<<r2_lr<<"\n";
    std::cout<<"RandomForestRegressor - test MSE="<<mse_rf<<" R2="<<r2_rf<<"\n";

    // Ensure reports dir
    mkdir("reports", 0755);
    std::ofstream fout("reports/water_volume_report.csv");
    fout<<"area_km2,elevation_m,rainfall_mm,rainfall_sd,reservoir_release,catchment_km2,soil,season,slope,dist,true_deltaV_m3,lr_pred_m3,rf_pred_m3,assessment,action\n";
    for (int i=0;i<Xtest.size();++i){
        // denormalize features
        for (int j=0;j<Xtest[i].size();++j){ double orig = Xtest[i][j]*norm.sd[j] + norm.mean[j]; fout<<orig<<","; }
        double true_m3 = ytest[i]*1e6; double lr_m3 = y_pred_lr[i]*1e6; double rf_m3 = y_pred_rf[i]*1e6;
        // Assessment simple rule
        std::string assess = "No significant change";
        std::string action = "Monitor";
        if (rf_m3 > 1e6) { assess = "Increase in stored water"; action = "Check reservoir operations and downstream impacts"; }
        if (rf_m3 > 50e6) { assess = "Large increase in stored water (monsoon)"; action = "Issue operational advisory"; }
        fout<<true_m3<<","<<lr_m3<<","<<rf_m3<<","<<'"'<<assess<<'"'<<","<<'"'<<action<<'"'<<"\n";
    }
    fout.close();

    // Summary
    std::ofstream sout("reports/water_summary.txt");
    sout<<"Water Volume Change Report\n"; sout<<"========================\n";
    sout<<"Samples evaluated: "<<Xtest.size()<<"\n";
    sout<<"LinearRegressor MSE (millions^2): "<<mse_lr<<" R2="<<r2_lr<<"\n";
    sout<<"RandomForestRegressor MSE (millions^2): "<<mse_rf<<" R2="<<r2_rf<<"\n";
    double avg_rf = 0; for (auto v: y_pred_rf) avg_rf += v; avg_rf /= y_pred_rf.size(); sout<<"Avg predicted deltaV (RandomForest) [million m^3]: "<<avg_rf<<"\n";
    if (avg_rf > 1.0) sout<<"Overall increase in storage observed in evaluated period.\n"; else sout<<"No major average storage increase observed.\n";
    sout<<"Detailed report: reports/water_volume_report.csv\n";
    sout.close();

    std::cout<<"Report generated: reports/water_volume_report.csv and reports/water_summary.txt"<<std::endl;
    return 0;
}
