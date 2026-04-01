#ifndef ML_INFERENCE_H
#define ML_INFERENCE_H

#include <deque>
#include <vector>
#include <string>
#include <cmath>
#include <memory>

// Forward declaration to avoid exposing torch headers
class MlInferenceImpl;

class MlInference {
public:
    MlInference();
    ~MlInference();

    // Load model from TorchScript format
    bool LoadModel(const std::string& model_path);

    /* MODEL 3
    // Main inference function - computes normalized features and predicts rate
    // Features: [curr_rtt_us, rtt_gradient, ecn_ratio, ack_delta, tx_delta, tx_delta_gradient, current_rate_bps]
    double Infer(
        double curr_rtt_us,
        double curr_rtt_prev_us,
        double ecn_ratio,
        double ack_delta_ns,
        double ack_delta_prev_ns,
        double tx_delta_ns,
        double tx_delta_prev_ns,
        double current_rate_bps
    );

    bool Ready() const;*/
    //MODEL 4
    double Infer(
        std::deque<std::vector<float>>& window,
        double& s_t,
        double curr_rtt_us,
        double prev_rtt_us,
        double ecn_ratio,
        double ack_delta_ns,
        double tx_delta_ns,
        double current_rate_bps
    );

    bool Ready(const std::deque<std::vector<float>>& window) const;

    // Reset state (useful between flows) -> MODEL3
    //void Reset();

private:
/* MODEL 3
    static const int WINDOW = 12;
    static const int FEATURES = 7;  // Model uses 7 features, not 8

    std::unique_ptr<MlInferenceImpl> m_impl;

    std::deque<std::vector<float>> m_window;

    // Normalization parameters (StandardScaler mean and std from training)
    // These should match the training data statistics
    std::vector<double> m_mean;
    std::vector<double> m_std;

    // Helper methods
    void PushFeatures(const std::vector<float>& feat);
    std::vector<float> BuildTensor();
    
    // Compute gradients/deltas
    double ComputeGradient(double curr, double prev);*/
//MODEL4
    static const int WINDOW = 5;    // Match your Python training window
    static const int FEATURES = 7; 
    const double m_sigma = 0.8;    // RTT smoothing factor

    std::unique_ptr<MlInferenceImpl> m_impl;

    // Normalization parameters - MUST MATCH dataset_lstm.pt
    std::vector<double> m_mean;
    std::vector<double> m_std;

    void PushFeatures(std::deque<std::vector<float>>& window, const std::vector<float>& feat);
};

#endif