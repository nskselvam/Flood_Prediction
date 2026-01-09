#include "../cnn/CNNArchitecture.hpp"
#include "GradientChecker.hpp"
#include "../layers/FullyConnectedLayer.hpp"
#include "../utils/LossFunctions.hpp"
#include <iostream>
#include <cstdlib>

int main() {
    std::srand(0);

    // 1) CrossEntropy gradient check (logits -> CrossEntropy)
    {
        std::cout << "\n--- CrossEntropy gradient check ---" << std::endl;
        Tensor logits({5}, false);
        logits.random_normal();

        Tensor targets({5}, false);
        targets.fill(0.0);
        targets[2] = 1.0; // class 2

        GradientChecker checker(1e-6, 1e-4);
        bool ok = checker.check_loss_gradients(logits, targets, "CrossEntropy");
        if (!ok) {
            std::cerr << "CrossEntropy gradient check FAILED" << std::endl;
            return 1;
        }
        std::cout << "CrossEntropy gradient check PASSED" << std::endl;
    }

    // 2) FullyConnectedLayer gradient check
    {
        std::cout << "\n--- FullyConnected layer gradient check ---" << std::endl;
        FullyConnectedLayer fc(4, 3);
        Tensor input({4}, false);
        input.random_normal();

        Tensor grad_output({3}, false);
        grad_output.random_normal();

        GradientChecker checker(1e-6, 1e-4);
        bool ok = checker.check_layer_gradients(fc, input, grad_output, "FC_layer");
        if (!ok) {
            std::cerr << "FC gradient check FAILED" << std::endl;
            return 1;
        }
        std::cout << "FC gradient check PASSED" << std::endl;
    }

    // 3) Simple training convergence test (loss should decrease)
    {
        std::cout << "\n--- Simple training convergence test ---" << std::endl;
        CNNArchitecture cnn(3, 32, 32, 5, 0.01, false);

        auto data = CNNUtils::create_synthetic_dataset(20, 32, 32);
        auto images = data.first;
        auto labels = data.second;

        auto compute_avg_loss = [&](CNNArchitecture& net) {
            double total_loss = 0.0;
            for (size_t i = 0; i < images.size(); ++i) {
                Tensor logits = net.forward(images[i]);
                double loss = CrossEntropyLoss::forward(logits, labels[i]);
                total_loss += loss;
            }
            return total_loss / images.size();
        };

        double initial_loss = compute_avg_loss(cnn);
        std::cout << "Initial avg loss: " << initial_loss << std::endl;

        int epochs = 3;
        for (int e = 0; e < epochs; ++e) {
            CNNUtils::train_cnn_epoch(cnn, images, labels, e + 1);
        }

        double final_loss = compute_avg_loss(cnn);
        std::cout << "Final avg loss after " << epochs << " epochs: " << final_loss << std::endl;

        if (!(final_loss < initial_loss)) {
            std::cerr << "Training convergence test FAILED: final loss not lower than initial" << std::endl;
            return 1;
        }
        std::cout << "Training convergence test PASSED" << std::endl;
    }

    std::cout << "\nAll tests PASSED" << std::endl;
    return 0;
}
