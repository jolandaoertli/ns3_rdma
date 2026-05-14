#ifndef ML_INFERENCE_H
#define ML_INFERENCE_H

#include <deque>
#include <vector>
#include <string>
#include <cmath>
#include <memory>
//#define MODEL3
//#define MODEL4
//#define MODEL5
//#define MODEL6
//#define MODEL9
//#define MODEL12
//#define MODEL14
//#define MODEL22
//#define MODEL23
//#define MODEL24
#define MODEL25

// Forward declaration to avoid exposing torch headers
class MlInferenceImpl;
#ifdef MODEL5
struct RawPacketMetrics {
    double time_ns;
    double rtt_us;
    double ecn;
    double rate_bps;
};
#endif
#ifdef MODEL6
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL9
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL12
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL14
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL22
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL23
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL24
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
    double pkt_size;
};
#endif
#ifdef MODEL25
struct RawPacketMetrics {
    double time_ns;
    double rtt_ns;
    double ecn;
    double rate_bps;
};
#endif

class MlInference {
public:
    MlInference();
    ~MlInference();

    // Load model from TorchScript format
    bool LoadModel(const std::string& model_path);

    #ifdef MODEL3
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

    bool Ready() const;
    #endif
    #ifdef MODEL4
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
    #endif
    #ifdef MODEL3
    // Reset state (useful between flows) -> MODEL3
    void Reset();
    #endif
    #ifdef MODEL5
    double Infer(
        std::deque<RawPacketMetrics>& window,
        double curr_time_ns,
        double curr_rtt_us,
        double curr_ecn,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL6
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw, // Total bytes sent including headers
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL9
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL12
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL14
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL22
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL23
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
    #ifdef MODEL24
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif
     #ifdef MODEL25
    double Infer(
        const std::deque<RawPacketMetrics>& window,
        double current_rate_bps
    );
    bool Ready(const std::deque<RawPacketMetrics>& window) const;
    #endif

private:

    #ifdef MODEL3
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
    double ComputeGradient(double curr, double prev);
    #endif
    #ifdef MODEL4
    static const int WINDOW = 5;    // Match your Python training window
    static const int FEATURES = 7; 
    const double m_sigma = 0.8;    // RTT smoothing factor

    std::unique_ptr<MlInferenceImpl> m_impl;

    // Normalization parameters - MUST MATCH dataset_lstm.pt
    std::vector<double> m_mean;
    std::vector<double> m_std;

    void PushFeatures(std::deque<std::vector<float>>& window, const std::vector<float>& feat);
    #endif
    #ifdef MODEL5
    static const int WINDOW = 10;
    static const int FEATURES = 9;  

    std::unique_ptr<MlInferenceImpl> m_impl;
    std::vector<double> m_mean;
    std::vector<double> m_std;
    #endif
    #ifdef MODEL6
    static const int WINDOW = 10;
    static const int FEATURES = 11;
    std::unique_ptr<MlInferenceImpl> m_impl;
    double m_min_rtt_ns = -1.0; 
    
    std::vector<double> m_means;
    std::vector<double> m_stds;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw
    );
    #endif
    #ifdef MODEL9
    static const int WINDOW = 10;
    static const int FEATURES = 11;
    std::unique_ptr<MlInferenceImpl> m_impl;
    
    std::vector<double> m_means;
    std::vector<double> m_stds;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw
    );
    #endif
    #ifdef MODEL12
    static const int WINDOW = 10;
    static const int FEATURES = 11;
    std::unique_ptr<MlInferenceImpl> m_impl;
    
    std::vector<double> m_means;
    std::vector<double> m_stds;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw
    );
    #endif
    #ifdef MODEL14
    static const int WINDOW = 10;
    static const int FEATURES = 11;
    std::unique_ptr<MlInferenceImpl> m_impl;
    
    std::vector<double> m_means;
    std::vector<double> m_stds;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window,
        double flow_size_bytes,
        double current_bytes_sent_raw
    );
    #endif
    #ifdef MODEL22
    static const int WINDOW = 8;
    static const int FEATURES = 10;
    std::unique_ptr<MlInferenceImpl> m_impl;
    
    std::vector<double> m_mean;
    std::vector<double> m_std;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window
    );
    #endif
    #ifdef MODEL23
    static const int WINDOW = 8;
    static const int FEATURES = 10;
    std::unique_ptr<MlInferenceImpl> m_impl;
    
    std::vector<double> m_mean;
    std::vector<double> m_std;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window
    );
    #endif
    #ifdef MODEL24
    static const int WINDOW = 8;
    static const int FEATURES = 10;
    std::unique_ptr<MlInferenceImpl> m_impl;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window
    );
    #endif
    #ifdef MODEL25
    static const int WINDOW = 8;
    static const int FEATURES = 10;
    std::unique_ptr<MlInferenceImpl> m_impl;

    std::vector<float> PrepareFeatures(
        const std::deque<RawPacketMetrics>& window
    );
    #endif
};

#endif