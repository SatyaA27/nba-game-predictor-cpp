#include "predictor.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

struct BenchmarkConfig {
    double trial_seconds;
    int trials;
    std::uint64_t warmup_iterations;

    BenchmarkConfig() : trial_seconds(0.75), trials(7), warmup_iterations(500000) {}
};

struct BatchResult {
    double seconds;
    double checksum;
};

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "  --trial-seconds N      Minimum target seconds per measured trial (default: 0.75)\n"
              << "  --trials N             Number of measured trials, at least 3 (default: 7)\n"
              << "  --warmup-iterations N  Untimed warmup predictions (default: 500000)\n"
              << "  --help                  Show this help\n";
}

BenchmarkConfig parse_benchmark_config(int argc, char* argv[]) {
    BenchmarkConfig config;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (index + 1 >= argc) {
            throw std::invalid_argument("Missing value for " + option);
        }
        const std::string value = argv[++index];
        if (option == "--trial-seconds") {
            config.trial_seconds = std::stod(value);
        } else if (option == "--trials") {
            config.trials = std::stoi(value);
        } else if (option == "--warmup-iterations") {
            config.warmup_iterations = std::stoull(value);
        } else {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    if (!std::isfinite(config.trial_seconds) || config.trial_seconds <= 0.0) {
        throw std::invalid_argument("--trial-seconds must be positive");
    }
    if (config.trials < 3) {
        throw std::invalid_argument("--trials must be at least 3");
    }
    if (config.warmup_iterations == 0) {
        throw std::invalid_argument("--warmup-iterations must be positive");
    }
    return config;
}

BatchResult run_prediction_batch(
    NBAPredictor& predictor,
    const std::vector<std::vector<double>>& test_cases,
    std::uint64_t iterations
) {
    volatile double checksum = 0.0;
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    for (std::uint64_t index = 0; index < iterations; ++index) {
        checksum += predictor.predict_proba(test_cases[index % test_cases.size()]);
    }
    const std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
    const std::chrono::duration<double> duration = end - start;
    BatchResult result = {duration.count(), static_cast<double>(checksum)};
    return result;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}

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

int main(int argc, char* argv[]) {
    BenchmarkConfig benchmark_config;
    try {
        benchmark_config = parse_benchmark_config(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Argument error: " << error.what() << "\n";
        print_usage(argv[0]);
        return 2;
    }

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
    if (test_cases.empty()) {
        std::cerr << "No benchmark fixtures were loaded. Exiting." << std::endl;
        return 1;
    }
    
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
        return 1;
    }
    
    // ====== STEP 4: Benchmark latency ======
    std::cout << "\n====================================================\n";
    std::cout << "              BENCHMARKING PERFORMANCE              \n";
    std::cout << "====================================================\n\n";
    
    std::cout << "Warmup predictions: " << benchmark_config.warmup_iterations << "\n";
    std::cout << "Measured trials: " << benchmark_config.trials << "\n";
    std::cout << "Target minimum trial duration: " << std::fixed << std::setprecision(2)
              << benchmark_config.trial_seconds << " s\n";

    const BatchResult warmup = run_prediction_batch(
        predictor, test_cases, benchmark_config.warmup_iterations
    );

    // Calibrate one shared iteration count. A 10% margin keeps measured trials
    // above the requested duration despite ordinary scheduler variation.
    std::uint64_t iterations_per_trial = 1000000;
    BatchResult calibration = run_prediction_batch(predictor, test_cases, iterations_per_trial);
    while (calibration.seconds < benchmark_config.trial_seconds * 1.10) {
        const double multiplier =
            (benchmark_config.trial_seconds * 1.10) / calibration.seconds;
        const std::uint64_t next_iterations = static_cast<std::uint64_t>(
            std::ceil(static_cast<double>(iterations_per_trial) * multiplier)
        );
        iterations_per_trial = std::max(iterations_per_trial + 1, next_iterations);
        calibration = run_prediction_batch(predictor, test_cases, iterations_per_trial);
    }

    std::cout << "Predictions per measured trial: " << iterations_per_trial << "\n";
    std::cout << "Calibration duration: " << std::setprecision(3)
              << calibration.seconds << " s\n\n";

    std::vector<double> throughputs;
    std::vector<double> latencies_us;
    double measured_seconds = 0.0;
    double aggregate_checksum = warmup.checksum + calibration.checksum;
    for (int trial = 0; trial < benchmark_config.trials; ++trial) {
        const BatchResult result = run_prediction_batch(predictor, test_cases, iterations_per_trial);
        const double throughput = static_cast<double>(iterations_per_trial) / result.seconds;
        const double latency_us = result.seconds * 1000000.0 / iterations_per_trial;
        throughputs.push_back(throughput);
        latencies_us.push_back(latency_us);
        measured_seconds += result.seconds;
        aggregate_checksum += result.checksum;
        std::cout << "Trial " << (trial + 1) << ": " << std::setprecision(3)
                  << result.seconds << " s, " << std::setprecision(0) << throughput
                  << " predictions/s, " << std::setprecision(4) << latency_us
                  << " us/prediction, checksum=" << std::setprecision(6)
                  << result.checksum << "\n";
    }

    const double median_throughput = median(throughputs);
    const double median_latency_us = median(latencies_us);
    const double mean_throughput =
        std::accumulate(throughputs.begin(), throughputs.end(), 0.0) / throughputs.size();
    double squared_deviation_sum = 0.0;
    for (std::size_t index = 0; index < throughputs.size(); ++index) {
        const double difference = throughputs[index] - mean_throughput;
        squared_deviation_sum += difference * difference;
    }
    const double throughput_cv =
        std::sqrt(squared_deviation_sum / throughputs.size()) / mean_throughput * 100.0;

    std::cout << "\n--- BENCHMARK SUMMARY ---\n";
    std::cout << "Median throughput: " << std::setprecision(0)
              << median_throughput << " predictions/second\n";
    std::cout << "Median latency: " << std::setprecision(4)
              << median_latency_us << " microseconds/prediction\n";
    std::cout << "Throughput min/max: " << std::setprecision(0)
              << *std::min_element(throughputs.begin(), throughputs.end()) << " / "
              << *std::max_element(throughputs.begin(), throughputs.end())
              << " predictions/second\n";
    std::cout << "Throughput coefficient of variation: " << std::setprecision(2)
              << throughput_cv << "%\n";
    std::cout << "Total measured predictions: "
              << iterations_per_trial * static_cast<std::uint64_t>(benchmark_config.trials) << "\n";
    std::cout << "Total measured time: " << std::setprecision(3)
              << measured_seconds << " s\n";
    std::cout << "Aggregate probability checksum: " << std::setprecision(6)
              << aggregate_checksum << "\n";
    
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
