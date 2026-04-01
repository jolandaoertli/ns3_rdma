#include "ml_inference.h"
#include <iostream>
#include <algorithm>

// Suppress operator overload ambiguity warnings from torch headers
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wambiguous-string"
#include <torch/script.h>
#pragma GCC diagnostic pop

// Implementation class - torch headers only included here, not in the public header
class MlInferenceImpl {
public:
    MlInferenceImpl() : m_loaded(false) {}
    
    torch::jit::script::Module m_model;
    bool m_loaded;
};

//always adjust for current model
MlInference::MlInference()
{
    m_impl = std::make_unique<MlInferenceImpl>();
    
    // StandardScaler mean and std extracted from dataset_try3.pt
    // These values are specific to the training data distribution
    // Features: [curr_rtt_us, rtt_gradient, ecn_ratio, ack_delta, tx_delta, tx_delta_gradient, current_rate_bps]
    /* MODEL3
    m_mean = {
        1.078661e+01,      // curr_rtt_us
        3.011672e+02,      // rtt_gradient
        2.499987e-02,      // ecn_ratio
        5.252245e+03,      // ack_delta (ns)
        2.397719e+03,      // tx_delta (ns)
        3.061325e+01,      // tx_delta_gradient
        3.899909e+10       // current_rate_bps
    };

    m_std = {
        4.073575e+02,      // curr_rtt_us
        1.344274e+05,      // rtt_gradient
        8.811109e-02,      // ecn_ratio
        5.107121e+05,      // ack_delta (ns)
        1.249849e+05,      // tx_delta (ns)
        4.288674e+04,      // tx_delta_gradient
        3.916784e+10       // current_rate_bps
    };*/
    //MODEL4
    m_mean = {
        1.510423e+01        ,  // curr_rtt_us
        -1.311992e-03       ,  // rtt_jitter
        5.354698e+02        ,  // rtt_gradient
        3.188657e-02        ,  // ecn_ratio
        5.112284e+03        ,  // ack_delta
        3.179202e+03        ,  // tx_delta
        1.715379e+10        ,  // current_rate_bps
    };

    m_std = {
        6.511745e+02        ,  // curr_rtt_us
        2.715849e-02        ,  // rtt_jitter
        1.791581e+05        ,  // rtt_gradient
        1.042697e-01        ,  // ecn_ratio
        4.109123e+05        ,  // ack_delta
        1.962754e+05        ,  // tx_delta
        1.492195e+10        ,  // current_rate_bps
    };
}

MlInference::~MlInference() = default;

bool MlInference::LoadModel(const std::string& model_path)
{
    try {
        m_impl->m_model = torch::jit::load(model_path);
        m_impl->m_model.eval();
        m_impl->m_loaded = true;
        std::cout << "ML Model loaded successfully from: " << model_path << std::endl;
        return true;
    }
    catch (const c10::Error& e) {
        std::cerr << "ERROR: Failed to load TorchScript model from " << model_path << std::endl;
        std::cerr << "Message: " << e.msg() << std::endl;
        return false;
    }
}

/* MODEL3
bool MlInference::Ready() const
{
    return m_impl->m_loaded && m_window.size() == WINDOW;
}*/
//MODEL4
bool MlInference::Ready(const std::deque<std::vector<float>>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}

/* MODEL3
void MlInference::Reset()
{
    m_window.clear();
}*/

/* MODEL 3
double MlInference::ComputeGradient(double curr, double prev)
{
    if (prev == 0.0) return 0.0;
    return curr - prev;
}*/

/* MODEL3
void MlInference::PushFeatures(const std::vector<float>& feat)
{
    if (m_window.size() >= (size_t)WINDOW)
        m_window.pop_front();

    m_window.push_back(feat);
}*/
//MODEL4
void MlInference::PushFeatures(std::deque<std::vector<float>>& window, const std::vector<float>& feat) {
    if (window.size() >= (size_t)WINDOW) window.pop_front();
    window.push_back(feat);
}

/* MODEL 3
std::vector<float> MlInference::BuildTensor()
{
    // Return normalized feature vector as std::vector instead of torch::Tensor
    // This keeps torch types out of the main code
    std::vector<float> result;
    for (int i = 0; i < WINDOW; i++) {
        for (int j = 0; j < FEATURES; j++) {
            result.push_back(m_window[i][j]);
        }
    }
    return result;
}

double MlInference::Infer(
    double curr_rtt_us,
    double curr_rtt_prev_us,
    double ecn_ratio,
    double ack_delta_ns,
    double ack_delta_prev_ns,
    double tx_delta_ns,
    double tx_delta_prev_ns,
    double current_rate_bps
)
{
    if (!m_impl->m_loaded) {
        std::cerr << "ERROR: Model not loaded, cannot infer\n";
        return current_rate_bps;
    }

    // Compute gradients
    double rtt_gradient = ComputeGradient(curr_rtt_us, curr_rtt_prev_us);
    double tx_delta_gradient = ComputeGradient(tx_delta_ns, tx_delta_prev_ns);

    // Normalize features using StandardScaler: (x - mean) / std
    // Features: [curr_rtt_us, rtt_gradient, ecn_ratio, ack_delta, tx_delta, tx_delta_gradient, current_rate_bps]
    std::vector<float> feat = {
        float((curr_rtt_us - m_mean[0]) / (m_std[0] + 1e-8)),
        float((rtt_gradient - m_mean[1]) / (m_std[1] + 1e-8)),
        float((ecn_ratio - m_mean[2]) / (m_std[2] + 1e-8)),
        float((ack_delta_ns - m_mean[3]) / (m_std[3] + 1e-8)),
        float((tx_delta_ns - m_mean[4]) / (m_std[4] + 1e-8)),
        float((tx_delta_gradient - m_mean[5]) / (m_std[5] + 1e-8)),
        float((current_rate_bps - m_mean[6]) / (m_std[6] + 1e-8))
    };

    PushFeatures(feat);

    // Need WINDOW samples before we can make a prediction
    if (!Ready())
        return current_rate_bps;

    try {
        // Build torch tensor from m_window
        torch::Tensor input = torch::zeros({1, WINDOW, FEATURES}, torch::kFloat32);
        for (int i = 0; i < WINDOW; i++) {
            for (int j = 0; j < FEATURES; j++) {
                input[0][i][j] = m_window[i][j];
            }
        }
        
        // Create list of inputs for the model
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input);

        // Run inference
        torch::Tensor output = m_impl->m_model.forward(inputs).toTensor();

        // Model outputs log-scaled normalized value [0, 1]
        // Reverse the log-scaling: exp(norm * (y_max_log - y_min_log) + y_min_log) - 1
        // where y_max_log = log1p(100e9) and y_min_log = 0
        double pred_normalized = output.item<double>();
        
        // Clamp to valid range [0, 1]
        pred_normalized = std::max(0.0, std::min(1.0, pred_normalized));
        
        // Reverse log-scaling: y_max_log ≈ 25.328 (log1p of 100e9)
        const double y_max_log = 25.328063949;  // log1p(100e9)
        double pred_log = pred_normalized * y_max_log;
        double pred_bps = std::expm1(pred_log);
        
        // Clamp to [min_rate, 100 Gbps]
        pred_bps = std::max(1e9, std::min(100e9, pred_bps));
        
        return pred_bps;
    }
    catch (const c10::Error& e) {
        std::cerr << "ERROR: Model inference failed: " << e.msg() << std::endl;
        return current_rate_bps;
    }
}*/
//MODEL4
double MlInference::Infer(
    std::deque<std::vector<float>>& window,
    double& s_t,
    double curr_rtt_us,
    double prev_rtt_us,
    double ecn_ratio,
    double ack_delta_ns,
    double tx_delta_ns,
    double current_rate_bps
) {
    if (!m_impl->m_loaded) return current_rate_bps;

    // 1. Calculate PRTT Features
    if (s_t == 0.0) s_t = curr_rtt_us;
    else s_t = (m_sigma * curr_rtt_us) + (1.0 - m_sigma) * s_t;

    double rtt_jitter = (curr_rtt_us - s_t) / (s_t + 1e-6);
    double rtt_gradient = curr_rtt_us - prev_rtt_us;

    // 2. Normalize (z-score)
    std::vector<float> feat = {
        (float)((curr_rtt_us - m_mean[0]) / m_std[0]),
        (float)((rtt_jitter - m_mean[1]) / m_std[1]),
        (float)((rtt_gradient - m_mean[2]) / m_std[2]),
        (float)((ecn_ratio - m_mean[3]) / m_std[3]),
        (float)((ack_delta_ns - m_mean[4]) / m_std[4]),
        (float)((tx_delta_ns - m_mean[5]) / m_std[5]),
        (float)((current_rate_bps - m_mean[6]) / m_std[6])
    };

    PushFeatures(window, feat);

    if (!Ready(window)) return current_rate_bps;

    try {
        // 3. Build 3D Tensor: [Batch=1, Window=5, Features=7]
        torch::Tensor input = torch::zeros({1, WINDOW, FEATURES}, torch::kFloat32);
        for (int i = 0; i < WINDOW; i++) {
            for (int j = 0; j < FEATURES; j++) {
                input[0][i][j] = window[i][j];
            }
        }

        auto output = m_impl->m_model.forward({input}).toTensor();
        double pred_norm = std::clamp(output.item<double>(), 0.0, 1.0);

        // 4. Inverse Log-Scaling
        const double y_max_log = 25.328063949; // log1p(100e9)
        return std::expm1(pred_norm * y_max_log);

    } catch (const c10::Error& e) {
        std::cerr << "ERROR: Model inference failed: " << e.msg() << std::endl;
        return current_rate_bps;
    }
}