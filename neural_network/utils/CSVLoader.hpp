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

#endif // CSV_LOADER_HPP
