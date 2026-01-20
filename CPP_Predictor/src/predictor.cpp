#include "predictor.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <stdexcept>

// Constructor - initializes intercept to 0
NBAPredictor::NBAPredictor() : intercept(0.0) {}

// Sigmoid function: converts logit (-inf to +inf) to probability (0 to 1)
// Formula: 1 / (1 + e^(-x))
double NBAPredictor::sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// Scale features using StandardScaler formula: (x - mean) / std
std::vector<double> NBAPredictor::scale_features(const std::vector<double>& features) {
    if (features.size() != scaler_mean.size()) {
        throw std::runtime_error("Feature count mismatch");
    }
    
    std::vector<double> scaled(features.size());
    for (size_t i = 0; i < features.size(); i++) {
        scaled[i] = (features[i] - scaler_mean[i]) / scaler_std[i];
    }
    return scaled;
}

// Load model parameters from files
bool NBAPredictor::load_model(const std::string& model_params_file,
                              const std::string& scaler_params_file,
                              const std::string& feature_names_file) {
    try {
        // ====== STEP 1: Load feature names ======
        std::ifstream feat_file(feature_names_file);
        if (!feat_file.is_open()) {
            std::cerr << "Error: Cannot open " << feature_names_file << std::endl;
            return false;
        }
        
        std::string line;
        while (std::getline(feat_file, line)) {
            if (!line.empty()) {
                feature_names.push_back(line);
            }
        }
        feat_file.close();
        
        int num_features = feature_names.size();
        std::cout << "Loaded " << num_features << " features" << std::endl;
        
        // Resize vectors to hold all features
        coefficients.resize(num_features);
        scaler_mean.resize(num_features);
        scaler_std.resize(num_features);
        
        // ====== STEP 2: Load model parameters (intercept + coefficients) ======
        std::ifstream model_file(model_params_file);
        if (!model_file.is_open()) {
            std::cerr << "Error: Cannot open " << model_params_file << std::endl;
            return false;
        }
        
        // Read intercept line: "intercept: 0.12345"
        std::getline(model_file, line);
        std::istringstream iss(line);
        std::string dummy;
        iss >> dummy >> intercept;  // Read "intercept" then the number
        
        std::getline(model_file, line);  // Skip "coefficients:" line
        
        // Read coefficients into a map first (feature_name: value)
        std::unordered_map<std::string, double> coef_map;
        while (std::getline(model_file, line)) {
            size_t colon_pos = line.find(':');
            if (colon_pos != std::string::npos) {
                std::string name = line.substr(0, colon_pos);
                double value = std::stod(line.substr(colon_pos + 1));
                coef_map[name] = value;
            }
        }
        model_file.close();
        
        // Map coefficients to correct order based on feature_names
        for (int i = 0; i < num_features; i++) {
            coefficients[i] = coef_map[feature_names[i]];
        }
        
        // ====== STEP 3: Load scaler parameters (mean and std) ======
        std::ifstream scaler_file(scaler_params_file);
        if (!scaler_file.is_open()) {
            std::cerr << "Error: Cannot open " << scaler_params_file << std::endl;
            return false;
        }
        
        std::unordered_map<std::string, double> mean_map, std_map;
        
        std::getline(scaler_file, line);  // Read "mean:" line
        while (std::getline(scaler_file, line) && line != "std:") {
            size_t colon_pos = line.find(':');
            if (colon_pos != std::string::npos) {
                std::string name = line.substr(0, colon_pos);
                double value = std::stod(line.substr(colon_pos + 1));
                mean_map[name] = value;
            }
        }
        
        // Already read "std:" line, now read std values
        while (std::getline(scaler_file, line)) {
            size_t colon_pos = line.find(':');
            if (colon_pos != std::string::npos) {
                std::string name = line.substr(0, colon_pos);
                double value = std::stod(line.substr(colon_pos + 1));
                std_map[name] = value;
            }
        }
        scaler_file.close();
        
        // Map scaler parameters to correct order
        for (int i = 0; i < num_features; i++) {
            scaler_mean[i] = mean_map[feature_names[i]];
            scaler_std[i] = std_map[feature_names[i]];
        }
        
        std::cout << "Model loaded successfully!" << std::endl;
        return true;
        
    } catch (const std::exception& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return false;
    }
}

// Make prediction: returns 0 (away win) or 1 (home win)
int NBAPredictor::predict(const std::vector<double>& features) {
    double prob = predict_proba(features);
    return (prob >= 0.5) ? 1 : 0;  // If prob >= 0.5, predict home win (1)
}

// Get probability of home team winning
double NBAPredictor::predict_proba(const std::vector<double>& features) {
    // Step 1: Scale features (standardize)
    std::vector<double> scaled = scale_features(features);
    
    // Step 2: Calculate logit = intercept + sum(coef[i] * feature[i])
    // This is the same as: intercept + coef · features (dot product)
    double logit = intercept;
    for (size_t i = 0; i < scaled.size(); i++) {
        logit += coefficients[i] * scaled[i];
    }
    
    // Step 3: Apply sigmoid to get probability
    return sigmoid(logit);
}

// Print model information for debugging
void NBAPredictor::print_info() const {
    std::cout << "\n========================================" << std::endl;
    std::cout << "NBA Predictor Model Info" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Number of features: " << feature_names.size() << std::endl;
    std::cout << "Intercept: " << intercept << std::endl;
    std::cout << "\nFirst 5 features:" << std::endl;
    for (int i = 0; i < std::min(5, (int)feature_names.size()); i++) {
        std::cout << "  " << feature_names[i] 
                  << " (coef: " << coefficients[i] << ")" << std::endl;
    }
    std::cout << "========================================\n" << std::endl;
}

size_t NBAPredictor::get_memory_usage() const {
    size_t total = 0;
    
    // Coefficients
    total += coefficients.size() * sizeof(double);
    
    // Scaler parameters
    total += scaler_mean.size() * sizeof(double);
    total += scaler_std.size() * sizeof(double);
    
    // Intercept
    total += sizeof(double);
    
    // Feature names (strings)
    for (const auto& name : feature_names) {
        total += name.size();
    }
    
    return total;
}