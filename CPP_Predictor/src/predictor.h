#ifndef NBA_PREDICTOR_H
#define NBA_PREDICTOR_H

#include <vector>
#include <string>
#include <unordered_map>

// This class implements logistic regression prediction for NBA games
class NBAPredictor {
private:
    // Model components
    std::vector<std::string> feature_names;    // Names of features (e.g., "home_wins_before")
    std::vector<double> coefficients;          // Model weights for each feature
    std::vector<double> scaler_mean;           // Mean values for scaling
    std::vector<double> scaler_std;            // Std deviation for scaling
    double intercept;                          // Model intercept (bias term)
    
    // Helper functions (private - only used internally)
    double sigmoid(double x);                  // Converts logit to probability
    std::vector<double> scale_features(const std::vector<double>& features);
    
public:
    // Constructor
    NBAPredictor();
    
    // Load model from files exported from Python
    bool load_model(const std::string& model_params_file,
                   const std::string& scaler_params_file,
                   const std::string& feature_names_file);
    
    // Make prediction: returns 0 (away win) or 1 (home win)
    int predict(const std::vector<double>& features);
    
    // Get probability of home team winning (0.0 to 1.0)
    double predict_proba(const std::vector<double>& features);
    
    // Get number of features expected
    int get_feature_count() const { return feature_names.size(); }
    
    // Print model information for debugging
    void print_info() const;

    size_t get_memory_usage() const;
};

#endif