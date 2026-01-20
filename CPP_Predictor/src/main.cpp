#include "predictor.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <vector>
#include <iomanip>

// Helper function to parse a CSV line into a vector of doubles
std::vector<double> parse_csv_line(const std::string& line, int num_features) {
    std::vector<double> values;
    std::istringstream ss(line);
    std::string token;
    
    int count = 0;
    while (std::getline(ss, token, ',') && count < num_features) {
        values.push_back(std::stod(token));
        count++;
    }
    
    return values;
}

int main() {
    std::cout << "\n";
    std::cout << "====================================================\n";
    std::cout << "       NBA GAME PREDICTION - C++ INFERENCE         \n";
    std::cout << "====================================================\n\n";
    
    // ====== STEP 1: Load the model ======
    NBAPredictor predictor;
    
    std::cout << "Loading model...\n";
    if (!predictor.load_model("models/model_params.txt", 
                              "models/scaler_params.txt", 
                              "models/feature_names.txt")) {
        std::cerr << "Failed to load model. Exiting." << std::endl;
        return 1;
    }
    
    predictor.print_info();
    
    // ====== STEP 2: Load test cases ======
    std::cout << "Loading test cases...\n";
    std::ifstream test_file("models/test_cases.csv");
    if (!test_file.is_open()) {
        std::cerr << "Error: Cannot open test_cases.csv" << std::endl;
        return 1;
    }
    
    std::string header;
    std::getline(test_file, header);  // Skip header line
    
    std::vector<std::vector<double>> test_cases;
    std::vector<int> expected_predictions;
    std::vector<double> expected_probas;
    
    std::string line;
    int num_features = predictor.get_feature_count();
    
    while (std::getline(test_file, line)) {
        // Parse features
        std::vector<double> features = parse_csv_line(line, num_features);
        test_cases.push_back(features);
        
        // Extract expected prediction (after all features)
        std::istringstream ss(line);
        std::string token;
        for (int i = 0; i <= num_features; i++) {
            std::getline(ss, token, ',');
        }
        expected_predictions.push_back(std::stoi(token));
        
        // Extract expected probability
        std::getline(ss, token, ',');  // Skip prob_away
        std::getline(ss, token, ',');  // Get prob_home
        expected_probas.push_back(std::stod(token));
    }
    test_file.close();
    
    std::cout << "Loaded " << test_cases.size() << " test cases\n\n";
    
    // ====== STEP 3: Validate predictions ======
    std::cout << "====================================================\n";
    std::cout << "              VALIDATING PREDICTIONS                \n";
    std::cout << "====================================================\n\n";
    
    int correct = 0;
    for (size_t i = 0; i < test_cases.size(); i++) {
        int prediction = predictor.predict(test_cases[i]);
        double prob = predictor.predict_proba(test_cases[i]);
        
        std::cout << "Test " << std::setw(2) << (i+1) << ": ";
        std::cout << "Prediction=" << prediction << " (prob=" << std::fixed 
                  << std::setprecision(4) << prob << "), ";
        std::cout << "Expected=" << expected_predictions[i];
        
        // Check if prediction matches
        bool pred_match = (prediction == expected_predictions[i]);
        
        // Check if probability is close (within 0.001)
        bool prob_match = std::abs(prob - expected_probas[i]) < 0.001;
        
        if (pred_match && prob_match) {
            std::cout << " ✓" << std::endl;
            correct++;
        } else {
            std::cout << " ✗ ";
            if (!prob_match) {
                std::cout << "(Expected prob=" << expected_probas[i] << ")";
            }
            std::cout << std::endl;
        }
    }
    
    std::cout << "\nValidation: " << correct << "/" << test_cases.size() 
              << " tests passed" << std::endl;
    
    if (correct == (int)test_cases.size()) {
        std::cout << "✓ All predictions match Python!" << std::endl;
    } else {
        std::cout << "✗ Some predictions don't match - check implementation" << std::endl;
    }
    
    // ====== STEP 4: Benchmark latency ======
    std::cout << "\n====================================================\n";
    std::cout << "              BENCHMARKING PERFORMANCE              \n";
    std::cout << "====================================================\n\n";
    
    const int num_iterations = 100000;
    
    std::cout << "Running " << num_iterations << " predictions...\n";
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Run predictions many times
    for (int i = 0; i < num_iterations; i++) {
        predictor.predict(test_cases[0]);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    double avg_latency_us = duration.count() / (double)num_iterations;
    double avg_latency_ms = avg_latency_us / 1000.0;
    double throughput = num_iterations / (duration.count() / 1000000.0);
    
    std::cout << "\n--- RESULTS ---\n";
    std::cout << "Total time: " << std::fixed << std::setprecision(2) 
              << duration.count() / 1000.0 << " ms\n";
    std::cout << "Average latency: " << std::setprecision(4) 
              << avg_latency_us << " microseconds (" << avg_latency_ms << " ms)\n";
    std::cout << "Throughput: " << std::setprecision(0) 
              << throughput << " predictions/second\n";
    
    std::cout << "\n====================================================\n";
    std::cout << "                  BENCHMARK COMPLETE                \n";
    std::cout << "====================================================\n\n";
    
    // After the benchmark section, before final message
std::cout << "\n====================================================\n";
std::cout << "              MEMORY USAGE                          \n";
std::cout << "====================================================\n\n";

size_t memory_bytes = predictor.get_memory_usage();
double memory_kb = memory_bytes / 1024.0;
double memory_mb = memory_kb / 1024.0;

std::cout << "Total memory: " << memory_bytes << " bytes\n";
std::cout << "            : " << std::fixed << std::setprecision(2) 
          << memory_kb << " KB\n";
std::cout << "            : " << memory_mb << " MB\n";


    return 0;
}

