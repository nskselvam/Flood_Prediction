#ifndef DEFORESTATION_MLP_HPP
#define DEFORESTATION_MLP_HPP

#include "../neural_network/layers/FullyConnectedLayer.hpp"
#include "../neural_network/layers/ActivationFunctions.hpp"
#include "../neural_network/optimizers/Optimizers.hpp"
#include "../neural_network/utils/LossFunctions.hpp"
#include "../neural_network/utils/Tensor.hpp"

#include <memory>
#include <vector>
#include <iostream>

class DeforestationMLP
{
private:
    std::unique_ptr<FullyConnectedLayer> fc1;
    std::unique_ptr<ActivationFunctions::ReLU> relu1;
    std::unique_ptr<FullyConnectedLayer> fc2;
    std::unique_ptr<ActivationFunctions::ReLU> relu2;
    std::unique_ptr<FullyConnectedLayer> fc3;

    std::unique_ptr<Adam> optimizer;
    bool verbose;

public:

//weight and processing

    DeforestationMLP(int input_size = 6, double lr = 0.001, bool verbose_mode = false) : verbose(verbose_mode)
    {
        fc1 = std::make_unique<FullyConnectedLayer>(input_size, 16);
        relu1 = std::make_unique<ActivationFunctions::ReLU>();
        fc2 = std::make_unique<FullyConnectedLayer>(16, 8);
        relu2 = std::make_unique<ActivationFunctions::ReLU>();
        fc3 = std::make_unique<FullyConnectedLayer>(8, 2);

        optimizer = std::make_unique<Adam>(lr);
    }

    Tensor forward(const Tensor &input)
    {
        Tensor x1 = fc1->forward(input);
        Tensor a1 = relu1->forward(x1);
        Tensor x2 = fc2->forward(a1);
        Tensor a2 = relu2->forward(x2);
        Tensor logits = fc3->forward(a2);
        return logits;
    }



    double backward_and_update(const Tensor &logits, const Tensor &target)
    {
        double loss = CrossEntropyLoss::forward(logits, target);
        Tensor grad_logits = CrossEntropyLoss::backward(logits, target);

        Tensor grad_a2 = fc3->backward(grad_logits);
        Tensor grad_x2 = relu2->backward(grad_a2);
        Tensor grad_a1 = fc2->backward(grad_x2);
        Tensor grad_x1 = relu1->backward(grad_a1);
        Tensor grad_input = fc1->backward(grad_x1);

        optimizer->update(fc1->get_weights(), fc1->get_weight_grad());
        optimizer->update(fc1->get_bias(), fc1->get_bias_grad());
        optimizer->update(fc2->get_weights(), fc2->get_weight_grad());
        optimizer->update(fc2->get_bias(), fc2->get_bias_grad());
        optimizer->update(fc3->get_weights(), fc3->get_weight_grad());
        optimizer->update(fc3->get_bias(), fc3->get_bias_grad());

        return loss;
    }


    //summing junctions

    int predict_class(const Tensor& logits){
        const auto& d = logits.get_data();
        return d[1] > d[0] ? 1 : 0;
    }

    std::vector<double> predict_probs(const Tensor& logits){
        ActivationFunctions::Softmax sm;
        Tensor probs = sm.forward(logits);
        return probs.get_data();
    }

};

#endif // DEFORESTATION_MLP_HPP
