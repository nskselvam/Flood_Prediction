#ifndef CSV_LOADER_HPP
#define CSV_LOADER_HPP

#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <iostream>

struct CSVSample {
    std::vector<double> features; // size 10
    int label; // 0/1/2
};

// Simple CSV loader for the flood samples. Assumes header present and label as last column.
inline std::vector<CSVSample> load_flood_csv(const std::string& path, char delim = ',') {
    std::vector<CSVSample> out;
    std::ifstream ifs(path);
    if (!ifs) return out;
    std::string line;
    // read header
    if (!std::getline(ifs, line)) return out;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> tokens;
        while (std::getline(ss, item, delim)) {
            tokens.push_back(item);
        }
        if (tokens.size() < 11) continue; // expect 10 features + 1 label
        CSVSample s;
        s.features.resize(10);
        for (int i = 0; i < 10; ++i) {
            try { s.features[i] = std::stod(tokens[i]); } catch(...) { s.features[i] = 0.0; }
        }
        try { s.label = std::stoi(tokens[10]); } catch(...) { s.label = 0; }
        out.push_back(s);
    }
    return out;
}

// Water CSV sample (for volume change datasets)
struct WaterCSVSample {
    std::vector<double> features; // size 10
    double deltaV; // in cubic meters
};

inline std::vector<WaterCSVSample> load_water_csv(const std::string& path, char delim = ',') {
    std::vector<WaterCSVSample> out;
    std::ifstream ifs(path);
    if (!ifs) return out;
    std::string line;
    // read header
    if (!std::getline(ifs, line)) return out;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> tokens;
        while (std::getline(ss, item, delim)) {
            tokens.push_back(item);
        }
        // expect at least 11 values: 10 features + deltaV
        if (tokens.size() < 11) continue;
        WaterCSVSample s;
        s.features.resize(10);
        for (int i = 0; i < 10; ++i) {
            try { s.features[i] = std::stod(tokens[i]); } catch(...) { s.features[i] = 0.0; }
        }
        try { s.deltaV = std::stod(tokens[10]); } catch(...) { s.deltaV = 0.0; }
        out.push_back(s);
    }
    return out;
}

// Deforestation CSV sample: Sentinel-2 bands + NDVI + CO2
struct DeforestationSample {
    std::vector<double> features; // e.g., [B2,B3,B4,B8,NDVI,CO2]
    int label; // 0 = no-deforestation, 1 = deforestation
};

// Loader for deforestation CSV: header expected, columns: B2,B3,B4,B8,NDVI,CO2,label
inline std::vector<DeforestationSample> load_deforestation_csv(const std::string& path, char delim = ',') {
    std::vector<DeforestationSample> out;
    std::ifstream ifs(path);
    if (!ifs) return out;
    std::string line;
    if (!std::getline(ifs, line)) return out; // header
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> tokens;
        while (std::getline(ss, item, delim)) {
            tokens.push_back(item);
        }
        if (tokens.size() < 7) continue; // expect 6 features + label
        DeforestationSample s;
        s.features.resize(6);
        for (int i = 0; i < 6; ++i) {
            try { s.features[i] = std::stod(tokens[i]); } catch(...) { s.features[i] = 0.0; }
        }
        try { s.label = std::stoi(tokens[6]); } catch(...) { s.label = 0; }
        out.push_back(s);
    }
    return out;
}

#endif // CSV_LOADER_HPP
