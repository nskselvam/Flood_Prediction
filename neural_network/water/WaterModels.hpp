#ifndef WATER_MODELS_HPP
#define WATER_MODELS_HPP

#include "../layers/FullyConnectedLayer.hpp"
#include "../layers/ActivationFunctions.hpp"
#include "../optimizers/Optimizers.hpp"
#include "../utils/LossFunctions.hpp"
#include "../utils/Tensor.hpp"

#include <memory>
#include <vector>
#include <iostream>

// Simple linear regressor using one fully connected layer
class LinearRegressor {
private:
    std::unique_ptr<FullyConnectedLayer> fc; // input_dim -> 1
    std::unique_ptr<Adam> optimizer;
    bool verbose;

public:
    LinearRegressor(int input_dim = 10, double lr = 0.001, bool verbose_mode = false)
        : verbose(verbose_mode) {
        fc = std::make_unique<FullyConnectedLayer>(input_dim, 1, true);
        optimizer = std::make_unique<Adam>(lr);
    }

    // Predict single sample
    double predict(const Tensor& x) {
        Tensor out = fc->forward(x); // shape [1]
        return out[0];
    }

    // Train on one sample (x: vector, y scalar)
    double train_on_sample(const Tensor& x, double y) {
        Tensor target({1}, false);
        target[0] = y;
        Tensor pred = fc->forward(x);
        double loss = MSELoss::forward(pred, target);
        Tensor grad = MSELoss::backward(pred, target);
        Tensor grad_in = fc->backward(grad);
        // update parameters
        optimizer->update(fc->get_weights(), fc->get_weight_grad());
        optimizer->update(fc->get_bias(), fc->get_bias_grad());
        return loss;
    }

    // Bulk predict
    std::vector<double> predict_batch(const std::vector<std::vector<double>>& X) {
        std::vector<double> out;
        for (const auto& v : X) {
            Tensor t(std::vector<int>{(int)v.size()}, v, false);
            out.push_back(predict(t));
        }
        return out;
    }
};

#endif // WATER_MODELS_HPP
