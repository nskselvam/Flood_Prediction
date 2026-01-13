#ifndef RANDOM_FOREST_REGRESSOR_HPP
#define RANDOM_FOREST_REGRESSOR_HPP

#include <vector>
#include <random>
#include <memory>
#include <algorithm>
#include <limits>
#include <numeric>

// Simple decision tree regressor (axis-aligned splits) and Random Forest ensemble
class DecisionTreeRegressor {
public:
    struct Node {
        bool leaf = true;
        double value = 0.0; // mean for leaf
        int feature_index = -1;
        double threshold = 0.0;
        std::unique_ptr<Node> left;
        std::unique_ptr<Node> right;
    };

    std::unique_ptr<Node> root;
    int max_depth = 6;
    int min_samples_split = 10;
    int max_features = 0; // if 0, use all
    std::mt19937 rng;

    DecisionTreeRegressor(int max_depth_ = 6, int min_samples_split_ = 10, int max_features_ = 0, int seed = 42)
        : max_depth(max_depth_), min_samples_split(min_samples_split_), max_features(max_features_), rng(seed) {}

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        std::vector<int> idx(X.size());
        std::iota(idx.begin(), idx.end(), 0);
        root = build_node(X, y, idx, 0);
    }

    double predict_one(const std::vector<double>& x) const {
        Node* cur = root.get();
        while (!cur->leaf) {
            if (x[cur->feature_index] <= cur->threshold) cur = cur->left.get(); else cur = cur->right.get();
        }
        return cur->value;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out; out.reserve(X.size());
        for (const auto &x : X) out.push_back(predict_one(x));
        return out;
    }

private:
    std::unique_ptr<Node> build_node(const std::vector<std::vector<double>>& X, const std::vector<double>& y,
                                     const std::vector<int>& idx, int depth) {
        auto node = std::make_unique<Node>();
        // compute mean
        double sum = 0.0;
        for (int i : idx) sum += y[i];
        node->value = sum / idx.size();

        if (depth >= max_depth || idx.size() <= min_samples_split) {
            node->leaf = true;
            return node;
        }

        int n_features = X[0].size();
        std::vector<int> features(n_features);
        std::iota(features.begin(), features.end(), 0);
        if (max_features > 0 && max_features < n_features) {
            std::shuffle(features.begin(), features.end(), rng);
            features.resize(max_features);
        }

        double best_var_red = 0.0;
        int best_f = -1;
        double best_th = 0.0;
        std::vector<int> best_left, best_right;

        double parent_var = variance(y, idx);

        for (int f : features) {
            // collect feature values
            std::vector<std::pair<double,int>> vals; vals.reserve(idx.size());
            for (int i : idx) vals.emplace_back(X[i][f], i);
            std::sort(vals.begin(), vals.end(), [](auto &a, auto &b){ return a.first < b.first; });
            // try splits between unique values
            for (int s = 1; s < vals.size(); ++s) {
                double v1 = vals[s-1].first; double v2 = vals[s].first;
                if (v2 == v1) continue;
                double th = 0.5*(v1+v2);
                std::vector<int> left, right;
                left.reserve(s); right.reserve(vals.size()-s);
                for (auto &p : vals) {
                    if (p.first <= th) left.push_back(p.second); else right.push_back(p.second);
                }
                if (left.size() < min_samples_split || right.size() < min_samples_split) continue;
                double var_left = variance(y, left);
                double var_right = variance(y, right);
                double w = double(left.size())/idx.size();
                double var_red = parent_var - (w*var_left + (1-w)*var_right);
                if (var_red > best_var_red) {
                    best_var_red = var_red;
                    best_f = f;
                    best_th = th;
                    best_left = left;
                    best_right = right;
                }
            }
        }

        if (best_f == -1) {
            node->leaf = true;
            return node;
        }

        node->leaf = false;
        node->feature_index = best_f;
        node->threshold = best_th;
        node->left = build_node(X, y, best_left, depth+1);
        node->right = build_node(X, y, best_right, depth+1);
        return node;
    }

    static double variance(const std::vector<double>& y, const std::vector<int>& idx) {
        double sum = 0.0;
        for (int i : idx) sum += y[i];
        double mean = sum / idx.size();
        double var = 0.0;
        for (int i : idx) {
            double d = y[i]-mean; var += d*d;
        }
        return var / idx.size();
    }
};

class RandomForestRegressor {
private:
    std::vector<std::unique_ptr<DecisionTreeRegressor>> trees;
    int n_estimators;
    int max_depth;
    int min_samples_split;
    int max_features;
    std::mt19937 rng;
public:
    RandomForestRegressor(int n_estimators_ = 10, int max_depth_ = 6, int min_samples_split_ = 5, int max_features_ = 0, int seed = 42)
        : n_estimators(n_estimators_), max_depth(max_depth_), min_samples_split(min_samples_split_), max_features(max_features_), rng(seed) {}

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        int n = X.size();
        trees.clear();
        for (int t = 0; t < n_estimators; ++t) {
            std::vector<int> idx(n);
            std::uniform_int_distribution<int> uni(0, n-1);
            for (int i = 0; i < n; ++i) idx[i] = uni(rng);
            std::vector<std::vector<double>> Xs; Xs.reserve(n);
            std::vector<double> ys; ys.reserve(n);
            for (int i : idx) { Xs.push_back(X[i]); ys.push_back(y[i]); }
            auto tree = std::make_unique<DecisionTreeRegressor>(max_depth, min_samples_split, max_features, int(rng()));
            tree->fit(Xs, ys);
            trees.push_back(std::move(tree));
        }
    }

    double predict_one(const std::vector<double>& x) const {
        double sum = 0.0;
        for (const auto &t : trees) sum += t->predict_one(x);
        return sum / trees.size();
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out; out.reserve(X.size());
        for (const auto &x : X) out.push_back(predict_one(x));
        return out;
    }
};

#endif // RANDOM_FOREST_REGRESSOR_HPP
