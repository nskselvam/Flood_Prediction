#ifndef FLOOD_MLP_HPP
#define FLOOD_MLP_HPP

#include "../layers/FullyConnectedLayer.hpp"
#include "../layers/ActivationFunctions.hpp"
#include "../optimizers/Optimizers.hpp"
#include "../utils/LossFunctions.hpp"
#include "../utils/Tensor.hpp"

#include <memory>
#include <vector>
#include <iostream>

class FloodMLP {
private:
    std::unique_ptr<FullyConnectedLayer> fc1;
    std::unique_ptr<ActivationFunctions::ReLU> relu1;
    std::unique_ptr<FullyConnectedLayer> fc2;
    std::unique_ptr<ActivationFunctions::ReLU> relu2;
    std::unique_ptr<FullyConnectedLayer> fc3; // output logits

    std::unique_ptr<Adam> optimizer;

    bool verbose;

public:
    FloodMLP(double lr = 0.001, bool verbose_mode = true) : verbose(verbose_mode) {
        fc1 = std::make_unique<FullyConnectedLayer>(10, 32);
        relu1 = std::make_unique<ActivationFunctions::ReLU>();
        fc2 = std::make_unique<FullyConnectedLayer>(32, 16);
        relu2 = std::make_unique<ActivationFunctions::ReLU>();
        fc3 = std::make_unique<FullyConnectedLayer>(16, 3);

        optimizer = std::make_unique<Adam>(lr);
    }

    // Forward for a single sample (1D tensor)
    Tensor forward(const Tensor& input) {
        Tensor x1 = fc1->forward(input);
        Tensor a1 = relu1->forward(x1);
        Tensor x2 = fc2->forward(a1);
        Tensor a2 = relu2->forward(x2);
        Tensor logits = fc3->forward(a2); // raw logits
        return logits;
    }

    // Backward and parameter update for single sample
    double backward_and_update(const Tensor& logits, const Tensor& target) {
        double loss = CrossEntropyLoss::forward(logits, target);
        Tensor grad_logits = CrossEntropyLoss::backward(logits, target);

        Tensor grad_a2 = fc3->backward(grad_logits);
        Tensor grad_x2 = relu2->backward(grad_a2);
        Tensor grad_a1 = fc2->backward(grad_x2);
        Tensor grad_x1 = relu1->backward(grad_a1);
        Tensor grad_input = fc1->backward(grad_x1);

        // Update parameters via optimizer
        optimizer->update(fc1->get_weights(), fc1->get_weight_grad());
        optimizer->update(fc1->get_bias(), fc1->get_bias_grad());

        optimizer->update(fc2->get_weights(), fc2->get_weight_grad());
        optimizer->update(fc2->get_bias(), fc2->get_bias_grad());

        optimizer->update(fc3->get_weights(), fc3->get_weight_grad());
        optimizer->update(fc3->get_bias(), fc3->get_bias_grad());

        return loss;
    }

    int predict_class(const Tensor& logits) {
        const auto& data = logits.get_data();
        int best = 0;
        double mv = data[0];
        for (int i = 1; i < data.size(); ++i) {
            if (data[i] > mv) { mv = data[i]; best = i; }
        }
        return best;
    }

    std::vector<double> predict_probs(const Tensor& logits) {
        ActivationFunctions::Softmax sm;
        Tensor probs = sm.forward(logits);
        return probs.get_data();
    }

    FullyConnectedLayer& get_fc1() { return *fc1; }
    FullyConnectedLayer& get_fc2() { return *fc2; }
    FullyConnectedLayer& get_fc3() { return *fc3; }
};

#endif // FLOOD_MLP_HPP
