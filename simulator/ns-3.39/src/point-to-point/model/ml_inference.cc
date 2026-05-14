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
    
    // StandardScaler mean and std extracted from dataset.pt
    // These values are specific to the training data distribution
    #ifdef MODEL3
    // Features: [curr_rtt_us, rtt_gradient, ecn_ratio, ack_delta, tx_delta, tx_delta_gradient, current_rate_bps]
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
    };
    #endif
    #ifdef MODEL4
    m_mean = {
        8.067868e+00        ,  // curr_rtt_us
        -2.652934e-04       ,  // rtt_jitter
        -3.155559e-01       ,  // rtt_gradient
        2.542339e-02        ,  // ecn_ratio
        5.056632e+03        ,  // ack_delta
        2.169428e+03        ,  // tx_delta
        4.172781e+10        ,  // current_rate_bps
    };

    m_std = {
        3.949159e+00        ,  // curr_rtt_us
        1.296885e-02        ,  // rtt_jitter
        6.327714e+02        ,  // rtt_gradient
        9.847232e-02        ,  // ecn_ratio
        8.492050e+05        ,  // ack_delta
        6.257087e+03        ,  // tx_delta
        3.801829e+10        ,  // current_rate_bps
    };
    #endif
    #ifdef MODEL5
    m_mean = {
        3.815694e+10        ,  // curr_rate_bps
        8.646141e+03        ,  // curr_rtt
        4.326469e-02        ,  // curr_ecn
        8.649584e+03        ,  // rtt_mean
        9.390758e+03        ,  // rtt_max
        -1.037942e+00       ,  // rtt_grad
        4.387562e-01        ,  // ecn_sum
        3.837505e+10        ,  // rate_bps_mean
        -6.536677e+04       ,  // rate_grad
    };

    m_std = {
        3.690543e+10        ,  // curr_rate_bps
        4.539454e+03        ,  // curr_rtt
        2.034523e-01        ,  // curr_ecn
        4.366249e+03        ,  // rtt_mean
        5.289533e+03        ,  // rtt_max
        1.180146e+01        ,  // rtt_grad
        1.206402e+00        ,  // ecn_sum
        3.672247e+10        ,  // rate_bps_mean
        7.061252e+06        ,  // rate_grad
    };
    #endif
    #ifdef MODEL6
    m_means = {
        3.385669e+10        ,  // curr_rate_bps
        9.286132e+03        ,  // curr_rtt
        4.278267e-02        ,  // curr_ecn
        9.253994e+03        ,  // rtt_mean
        -9.311848e-01       ,  // rtt_grad
        1.857226e+00        ,  // rtt_ratio
        4.334186e-01        ,  // ecn_sum
        3.407003e+10        ,  // rate_bps_mean
        -6.436031e+04       ,  // rate_grad
        4.573424e-01        ,  // flow_seniority
        2.151784e+03        ,  // ack_delta
    };

    m_stds = {
        3.445596e+10        ,  // curr_rate_bps
        4.471511e+03        ,  // curr_rtt
        2.023668e-01        ,  // curr_ecn
        4.296616e+03        ,  // rtt_mean
        1.162563e+01        ,  // rtt_grad
        8.943022e-01        ,  // rtt_ratio
        1.170064e+00        ,  // ecn_sum
        3.428923e+10        ,  // rate_bps_mean
        7.036748e+06        ,  // rate_grad
        2.819780e-01        ,  // flow_seniority
        4.092656e+03        ,  // ack_delta
    };
    #endif
    #ifdef MODEL9
    m_means = {
        3.072143e+10        ,  // curr_rate_bps
        8.943644e+03        ,  // curr_rtt
        3.101900e-02        ,  // curr_ecn
        8.939801e+03        ,  // rtt_mean
        -7.964261e-01       ,  // rtt_grad
        1.788729e+00        ,  // rtt_ratio
        3.142190e-01        ,  // ecn_sum
        3.079134e+10        ,  // rate_bps_mean
        -3.832395e+04       ,  // rate_grad
        4.594233e-01        ,  // flow_seniority
        2.162691e+03        ,  // ack_delta
    };

    m_stds = {
        3.169326e+10        ,  // curr_rate_bps
        3.903955e+03        ,  // curr_rtt
        1.733690e-01        ,  // curr_ecn
        3.766030e+03        ,  // rtt_mean
        1.046732e+01        ,  // rtt_grad
        7.807910e-01        ,  // rtt_ratio
        1.013766e+00        ,  // ecn_sum
        3.159573e+10        ,  // rate_bps_mean
        5.979956e+06        ,  // rate_grad
        2.768422e-01        ,  // flow_seniority
        3.515094e+03        ,  // ack_delta
    };
    #endif
    #ifdef MODEL12
    m_means = {
        4.056933e+10        ,  // curr_rate_bps
        8.075509e+03        ,  // curr_rtt
        2.403747e-02        ,  // curr_ecn
        8.079975e+03        ,  // rtt_mean
        -1.105726e+00       ,  // rtt_grad
        1.615102e+00        ,  // rtt_ratio
        2.434968e-01        ,  // ecn_sum
        4.059382e+10        ,  // rate_bps_mean
        -2.674471e+04       ,  // rate_grad
        4.794554e-01        ,  // flow_seniority
        1.869102e+03        ,  // ack_delta
    };

    m_stds = {
        3.739724e+10        ,  // curr_rate_bps
        3.824105e+03        ,  // curr_rtt
        1.531655e-01        ,  // curr_ecn
        3.712761e+03        ,  // rtt_mean
        1.107556e+01        ,  // rtt_grad
        7.648209e-01        ,  // rtt_ratio
        9.020145e-01        ,  // ecn_sum
        3.732747e+10        ,  // rate_bps_mean
        5.266943e+06        ,  // rate_grad
        2.848989e-01        ,  // flow_seniority
        3.165705e+03        ,  // ack_delta
    };
    #endif
    #ifdef MODEL14
   /*m_means = {
        4.051075e+10        ,  // curr_rate_bps
        8.070536e+03        ,  // curr_rtt
        2.397431e-02        ,  // curr_ecn
        8.075482e+03        ,  // rtt_mean
        -1.103277e+00       ,  // rtt_grad
        1.614107e+00        ,  // rtt_ratio
        2.428583e-01        ,  // ecn_sum
        4.053409e+10        ,  // rate_bps_mean
        -2.658397e+04       ,  // rate_grad
        4.792792e-01        ,  // flow_seniority
        1.870220e+03        ,  // ack_delta
    };

    m_stds = {
        3.736786e+10        ,  // curr_rate_bps
        3.820194e+03        ,  // curr_rtt
        1.529691e-01        ,  // curr_ecn
        3.709032e+03        ,  // rtt_mean
        1.106287e+01        ,  // rtt_grad
        7.640388e-01        ,  // rtt_ratio
        9.009591e-01        ,  // ecn_sum
        3.729885e+10        ,  // rate_bps_mean
        5.260394e+06        ,  // rate_grad
        2.846054e-01        ,  // flow_seniority
        3.162208e+03        ,  // ack_delta
    };*/
    /*m_means = {
        4.051075e+10        ,  // curr_rate_bps
        8.070536e+03        ,  // curr_rtt
        2.397431e-02        ,  // curr_ecn
        8.075482e+03        ,  // rtt_mean
        -1.103277e+00       ,  // rtt_grad
        1.614107e+00        ,  // rtt_ratio
        2.428583e-01        ,  // ecn_sum
        4.053409e+10        ,  // rate_bps_mean
        -2.658397e+04       ,  // rate_grad
        4.792792e-01        ,  // flow_seniority
        1.870220e+03        ,  // ack_delta
    };

    m_stds = {
        3.736786e+10        ,  // curr_rate_bps
        3.820194e+03        ,  // curr_rtt
        1.529691e-01        ,  // curr_ecn
        3.709032e+03        ,  // rtt_mean
        1.106287e+01        ,  // rtt_grad
        7.640388e-01        ,  // rtt_ratio
        9.009591e-01        ,  // ecn_sum
        3.729885e+10        ,  // rate_bps_mean
        5.260394e+06        ,  // rate_grad
        2.846054e-01        ,  // flow_seniority
        3.162208e+03        ,  // ack_delta
    };*/
    m_means = {
        4.051075e+10        ,  // curr_rate_bps
        8.070536e+03        ,  // curr_rtt
        2.397431e-02        ,  // curr_ecn
        8.075482e+03        ,  // rtt_mean
        -1.103277e+00       ,  // rtt_grad
        1.614107e+00        ,  // rtt_ratio
        2.428583e-01        ,  // ecn_sum
        4.053409e+10        ,  // rate_bps_mean
        -2.658397e+04       ,  // rate_grad
        4.792792e-01        ,  // flow_seniority
        1.870220e+03        ,  // ack_delta
    };

    m_stds = {
        3.736786e+10        ,  // curr_rate_bps
        3.820194e+03        ,  // curr_rtt
        1.529691e-01        ,  // curr_ecn
        3.709032e+03        ,  // rtt_mean
        1.106287e+01        ,  // rtt_grad
        7.640388e-01        ,  // rtt_ratio
        9.009591e-01        ,  // ecn_sum
        3.729885e+10        ,  // rate_bps_mean
        5.260394e+06        ,  // rate_grad
        2.846054e-01        ,  // flow_seniority
        3.162208e+03        ,  // ack_delta
    };
    #endif
    #ifdef MODEL22
    m_mean = {
        4.051269e+10        ,  // curr_rate_bps
        8.073098e+03        ,  // curr_rtt
        2.413123e-02        ,  // curr_ecn
        8.076041e+03        ,  // rtt_mean
        -1.102923e+00       ,  // rtt_grad
        1.614620e+00        ,  // rtt_ratio
        1.947888e-01        ,  // ecn_sum
        4.053542e+10        ,  // rate_bps_mean
        -2.724233e+04       ,  // rate_grad
        1.870426e+03        ,  // ack_delta
    };

    m_std = {
        3.736929e+10        ,  // curr_rate_bps
        3.826907e+03        ,  // curr_rtt
        1.534566e-01        ,  // curr_ecn
        3.740746e+03        ,  // rtt_mean
        1.106187e+01        ,  // rtt_grad
        7.653814e-01        ,  // rtt_ratio
        7.512346e-01        ,  // ecn_sum
        3.731487e+10        ,  // rate_bps_mean
        5.260786e+06        ,  // rate_grad
        3.161892e+03        ,  // ack_delta
    };
    #endif
    #ifdef MODEL23
    m_mean = {
        4.051269e+10        ,  // curr_rate_bps
        8.073098e+03        ,  // curr_rtt
        2.413123e-02        ,  // curr_ecn
        8.076041e+03        ,  // rtt_mean
        -1.237440e+00       ,  // rtt_dt
        1.614620e+00        ,  // rtt_ratio
        1.947888e-01        ,  // ecn_sum
        4.053542e+10        ,  // rate_bps_mean
        -4.347662e+06       ,  // rate_dt
        1.870426e+03        ,  // ack_delta
    };

    m_std = {
        3.736929e+10        ,  // curr_rate_bps
        3.826907e+03        ,  // curr_rtt
        1.534566e-01        ,  // curr_ecn
        3.740746e+03        ,  // rtt_mean
        6.050662e+02        ,  // rtt_dt
        7.653814e-01        ,  // rtt_ratio
        7.512346e-01        ,  // ecn_sum
        3.731487e+10        ,  // rate_bps_mean
        1.840577e+09        ,  // rate_dt
        3.161892e+03        ,  // ack_delta
    };
    #endif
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

#ifdef MODEL3
bool MlInference::Ready() const
{
    return m_impl->m_loaded && m_window.size() == WINDOW;
}
#endif
#ifdef MODEL4
bool MlInference::Ready(const std::deque<std::vector<float>>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}
#endif

#ifdef MODEL3
void MlInference::Reset()
{
    m_window.clear();
}

double MlInference::ComputeGradient(double curr, double prev)
{
    if (prev == 0.0) return 0.0;
    return curr - prev;
}

void MlInference::PushFeatures(const std::vector<float>& feat)
{
    if (m_window.size() >= (size_t)WINDOW)
        m_window.pop_front();

    m_window.push_back(feat);
}
#endif
#ifdef MODEL4
void MlInference::PushFeatures(std::deque<std::vector<float>>& window, const std::vector<float>& feat) {
    if (window.size() >= (size_t)WINDOW) window.pop_front();
    window.push_back(feat);
}
#endif
#ifdef MODEL3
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
}
#endif
#ifdef MODEL4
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
#endif
#ifdef MODEL5
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}

double MlInference::Infer(
    std::deque<RawPacketMetrics>& window,
    double curr_time_ns,
    double curr_rtt_us,
    double curr_ecn,
    double current_rate_bps
) {
    if (!m_impl->m_loaded) return current_rate_bps;

    // 1. Update the rolling window of raw metrics
    RawPacketMetrics curr_metric = {curr_time_ns, curr_rtt_us, curr_ecn, current_rate_bps};
    if (window.size() >= (size_t)WINDOW) {
        window.pop_front();
    }
    window.push_back(curr_metric);

    if (!Ready(window)) return current_rate_bps;

    // 2. Compute Windowed Statistics (matching Python pandas operations)
    double rtt_sum = 0.0, rtt_max = 0.0;
    double ecn_sum = 0.0, rate_sum = 0.0;

    for (const auto& m : window) {
        rtt_sum += m.rtt_us;
        if (m.rtt_us > rtt_max) rtt_max = m.rtt_us;
        ecn_sum += m.ecn;
        rate_sum += m.rate_bps;
    }
    
    double rtt_mean = rtt_sum / WINDOW;
    double rate_bps_mean = rate_sum / WINDOW;

    // 3. Compute Gradients (using the last two elements)
    auto curr = window.back();
    auto prev = window[window.size() - 2];
    double time_delta = curr.time_ns - prev.time_ns;
    if (time_delta == 0.0) time_delta = 1.0; // Avoid division by zero

    double rtt_grad = (curr.rtt_us - prev.rtt_us) / time_delta;
    double rate_grad = (curr.rate_bps - prev.rate_bps) / time_delta;

    // 4. Assemble the exact 9 features
    std::vector<float> features = {
        (float)curr.rate_bps,
        (float)curr.rtt_us,
        (float)curr.ecn,
        (float)rtt_mean,
        (float)rtt_max,
        (float)rtt_grad,
        (float)ecn_sum,
        (float)rate_bps_mean,
        (float)rate_grad
    };

    // 5. Normalize using StandardScaler logic
    for (int i = 0; i < 9; ++i) {
        features[i] = (features[i] - m_mean[i]) / (m_std[i] + 1e-8f);
    }

    try {
        // 6. Build 2D Tensor for FCNN: [Batch=1, Features=9]
        torch::Tensor input = torch::zeros({1, 9}, torch::kFloat32);
        for (int i = 0; i < 9; ++i) {
            input[0][i] = features[i];
        }

        // 7. Inference
        auto output = m_impl->m_model.forward({input}).toTensor();
        double pred_norm = std::clamp(output.item<double>(), 0.0, 1.0);

        // 8. Inverse Log-Scaling
        const double y_max_log = 25.328063949; // log1p(100e9)
        return std::expm1(pred_norm * y_max_log);

    } catch (const c10::Error& e) {
        std::cerr << "ERROR: Model inference failed: " << e.msg() << std::endl;
        return current_rate_bps;
    }
}
#endif
#ifdef MODEL6
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}
std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw
) {
    const auto& curr = window.back();
    const auto& prev = window.size() > 1 ? window[window.size() - 2] : curr;

    // 1. Update Min RTT 
    double global_base_rtt_ns = 5000.0;
    // 1. Update Min RTT (Ignore "junk" values < 5us)
    /*if (curr.rtt_ns > 5000.0) {
        if (m_min_rtt_ns < 0 || curr.rtt_ns < m_min_rtt_ns) {
            m_min_rtt_ns = curr.rtt_ns;
        }
    }
    double safe_min_rtt = (m_min_rtt_ns < 0) ? curr.rtt_ns : m_min_rtt_ns;*/

    // 2. Calculate Window Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 3. Seniority with Header Correction (48 bytes)
    // We assume current_bytes_sent_raw is (pkt_count * 48) + payload
    // To match Python: (total_raw_bytes - (packet_count * 48)) / flow_size
    double est_packet_count = std::round(current_bytes_sent_raw / curr.pkt_size); 
    double payload_sent = current_bytes_sent_raw;
    double seniority = std::min(1.0, payload_sent / std::max(1.0, flow_size_bytes));

    // 4. Time Deltas for Gradients
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);
    double ack_delta = dt; // Time since last ACK/Event

    // 5. Assemble Raw Feature Vector (Match the 11-feature order from v8)
    std::vector<double> raw_f = {
        curr.rate_bps,                      // curr_rate_bps
        curr.rtt_ns,                        // curr_rtt
        curr.ecn,                           // curr_ecn
        rtt_sum / window.size(),            // rtt_mean
        (curr.rtt_ns - prev.rtt_ns) / dt,   // rtt_grad
        curr.rtt_ns / global_base_rtt_ns, // rtt_ratio
        ecn_sum,                            // ecn_sum
        rate_sum / window.size(),           // rate_bps_mean
        (curr.rate_bps - prev.rate_bps) / dt, // rate_grad
        seniority,                          // flow_seniority
        ack_delta                           // ack_delta
    };

    // 6. Apply Standard Scaling
    std::vector<float> scaled_f(11);
    for (int i = 0; i < 11; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_means[i]) / m_stds[i]);
    }

    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    // Prepare features and convert to Tensor
    std::vector<float> features = PrepareFeatures(window, flow_size_bytes, current_bytes_sent_raw);
    torch::Tensor input_tensor = torch::from_blob(features.data(), {1, 11}).clone();

    // Run Forward Pass
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input_tensor);
    
    at::Tensor output = m_impl->m_model.forward(inputs).toTensor();
    float normalized_rate = output.item<float>();

    // Reverse Normalization (Log1p -> Exp)
    // Values below must match data["y_min_log"] and data["y_max_log"] from Python
    double y_min = 0.000000;
    double y_max = 25.328436;
    
    double log_rate = normalized_rate * (y_max - y_min) + y_min;
    return std::expm1(log_rate);
}
#endif
#ifdef MODEL9
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw
) {
    const auto& curr = window.back();
    const auto& prev = window.size() > 1 ? window[window.size() - 2] : curr;
    
    const double GLOBAL_BASE_RTT_NS = 5000.0;

    // 1. Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 2. Seniority (matching Python logic)
    double seniority = std::min(1.0, current_bytes_sent_raw / std::max(1.0, flow_size_bytes));

    // 3. Gradients & Delta
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);

    // 4. Assemble Raw Features (Order must match features list in Python)
    std::vector<double> raw_f = {
        curr.rate_bps,                       // curr_rate_bps
        curr.rtt_ns,                         // curr_rtt
        curr.ecn,                            // curr_ecn
        rtt_sum / window.size(),             // rtt_mean
        (curr.rtt_ns - prev.rtt_ns) / dt,    // rtt_grad
        curr.rtt_ns / GLOBAL_BASE_RTT_NS,    // rtt_ratio
        ecn_sum,                             // ecn_sum
        rate_sum / window.size(),            // rate_bps_mean
        (curr.rate_bps - prev.rate_bps) / dt, // rate_grad
        seniority,                           // flow_seniority
        dt                                   // ack_delta
    };

    // 5. Standard Scaling
    std::vector<float> scaled_f(FEATURES);
    for (int i = 0; i < FEATURES; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_means[i]) / (m_stds[i] + 1e-8));
    }

    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        // Prepare features and convert to Tensor
        std::vector<float> features = PrepareFeatures(window, flow_size_bytes, current_bytes_sent_raw);
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}).clone();

        // Run Forward Pass
        at::Tensor output = m_impl->m_model.forward({input_tensor}).toTensor();
        float normalized_val = output.item<float>();

        /**
         * Model 9 Denormalization:
         * The Sigmoid output [0, 1] maps to a multiplier ratio [0.1, 2.0].
         * Formula: $multiplier = (normalized\_val \times 1.9) + 0.1$
         */
        double multiplier = (static_cast<double>(normalized_val) * 1.9) + 0.1;

        return current_rate_bps * multiplier;

    } catch (const std::exception& e) {
        return current_rate_bps; // Safety fallback
    }
}
#endif
#ifdef MODEL12
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() == (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw
) {
    const auto& curr = window.back();
    const auto& prev = window.size() > 1 ? window[window.size() - 2] : curr;
    
    const double GLOBAL_BASE_RTT_NS = 5000.0;

    // 1. Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 2. Seniority (matching Python logic)
    double seniority = std::min(1.0, current_bytes_sent_raw / std::max(1.0, flow_size_bytes));

    // 3. Gradients & Delta
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);

    // 4. Assemble Raw Features (Order must match features list in Python)
    std::vector<double> raw_f = {
        curr.rate_bps,                       // curr_rate_bps
        curr.rtt_ns,                         // curr_rtt
        curr.ecn,                            // curr_ecn
        rtt_sum / window.size(),             // rtt_mean
        (curr.rtt_ns - prev.rtt_ns) / dt,    // rtt_grad
        curr.rtt_ns / GLOBAL_BASE_RTT_NS,    // rtt_ratio
        ecn_sum,                             // ecn_sum
        rate_sum / window.size(),            // rate_bps_mean
        (curr.rate_bps - prev.rate_bps) / dt, // rate_grad
        seniority,                           // flow_seniority
        dt                                   // ack_delta
    };

    // 5. Standard Scaling
    std::vector<float> scaled_f(FEATURES);
    for (int i = 0; i < FEATURES; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_means[i]) / (m_stds[i] + 1e-8));
    }

    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        // Prepare features and convert to Tensor
        std::vector<float> features = PrepareFeatures(window, flow_size_bytes, current_bytes_sent_raw);
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}).clone();

        // Run Forward Pass
        at::Tensor output = m_impl->m_model.forward({input_tensor}).toTensor();
        float sigmoid_out = output.item<float>();

        /**
         * Model 9 Denormalization:
         * The Sigmoid output [0, 1] maps to a multiplier ratio [0.1, 2.0].
         * Formula: $multiplier = (normalized\_val \times 1.9) + 0.1$
         */
        const auto& curr = window.back();
        const double GLOBAL_BASE_RTT_NS = 5000.0;
        float ml_multiplier = (sigmoid_out * 1.9f) + 0.1f;
        if (ml_multiplier < 0.5f && curr.ecn == 0 && (curr.rtt_ns / GLOBAL_BASE_RTT_NS) < 2.0) {
            ml_multiplier = 0.8f; // Soften the "panic" if RTT/ECN look okay
        }

        return current_rate_bps * ml_multiplier;

    } catch (const std::exception& e) {
        return current_rate_bps; // Safety fallback
    }
}
#endif
#ifdef MODEL14
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() >= (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw
) {
    const auto& curr = window.back();
    const auto& prev = window[window.size() - 2];
    const double GLOBAL_BASE_RTT_NS = 5000.0;

    // 1. Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 2. Deltas
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);

    // 3. Raw Feature Vector (Matching the 11 features in data_prep.py)
    std::vector<double> raw_f = {
        curr.rate_bps,                                // curr_rate_bps
        curr.rtt_ns,                                  // curr_rtt
        curr.ecn,                                     // curr_ecn
        rtt_sum / window.size(),                      // rtt_mean
        (curr.rtt_ns - prev.rtt_ns) / dt,             // rtt_grad
        curr.rtt_ns / GLOBAL_BASE_RTT_NS,             // rtt_ratio
        ecn_sum,                                      // ecn_sum
        rate_sum / window.size(),                     // rate_bps_mean
        (curr.rate_bps - prev.rate_bps) / dt,          // rate_grad
        std::min(1.0, current_bytes_sent_raw / flow_size_bytes), // flow_seniority
        dt                                            // ack_delta
    };

    // 4. Standard Scaling (Z-Score)
    std::vector<float> scaled_f(FEATURES);
    for (int i = 0; i < FEATURES; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_means[i]) / (m_stds[i] + 1e-8));
    }
    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double flow_size_bytes,
    double current_bytes_sent_raw,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        std::vector<float> features = PrepareFeatures(window, flow_size_bytes, current_bytes_sent_raw);
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}).clone();

        auto output = m_impl->m_model.forward({input_tensor}).toTensor();
        float pred_pct = output.item<float>(); // Model outputs [0, 100]

        // Convert percentage of 100Gbps back to bps
        //double capacity_bps = 100e9; 
        //double pred_bps = (static_cast<double>(pred_pct) / 100.0) * capacity_bps;

        return static_cast<double>(pred_pct);
    } catch (const std::exception& e) {
        return current_rate_bps;
    }
}
#endif
#ifdef MODEL22
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() >= (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window
) {
    const auto& curr = window.back();
    const auto& prev = window[window.size() - 2];
    const double GLOBAL_BASE_RTT_NS = 5000.0;

    // 1. Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 2. Deltas
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);

    // 3. Raw Feature Vector (Matching the 11 features in data_prep.py)
    std::vector<double> raw_f = {
        curr.rate_bps,                                // curr_rate_bps
        curr.rtt_ns,                                  // curr_rtt
        curr.ecn,                                     // curr_ecn
        rtt_sum / window.size(),                      // rtt_mean
        (curr.rtt_ns - prev.rtt_ns) / dt,             // rtt_grad
        curr.rtt_ns / GLOBAL_BASE_RTT_NS,             // rtt_ratio
        ecn_sum,                                      // ecn_sum
        rate_sum / window.size(),                     // rate_bps_mean
        (curr.rate_bps - prev.rate_bps) / dt,          // rate_grad
        dt                                            // ack_delta
    };

    // 4. Standard Scaling (Z-Score)
    std::vector<float> scaled_f(FEATURES);
    for (int i = 0; i < FEATURES; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_mean[i]) / (m_std[i] + 1e-8));
    }
    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        std::vector<float> features = PrepareFeatures(window);
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}).clone();

        auto output = m_impl->m_model.forward({input_tensor}).toTensor();
        float pred_pct = output.item<float>(); // Model outputs [0, 100]

        // Convert percentage of 100Gbps back to bps
        //double capacity_bps = 100e9; 
        //double pred_bps = (static_cast<double>(pred_pct) / 100.0) * capacity_bps;

        return static_cast<double>(pred_pct);
    } catch (const std::exception& e) {
        return current_rate_bps;
    }
}
#endif
#ifdef MODEL23
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() >= (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window
) {
    const auto& curr = window.back();
    const auto& prev = window[window.size() - 2];
    const double GLOBAL_BASE_RTT_NS = 5000.0;

    // 1. Aggregates
    double rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += p.rtt_ns;
        ecn_sum += p.ecn;
        rate_sum += p.rate_bps;
    }

    // 2. Deltas
    double dt = std::max(1.0, curr.time_ns - prev.time_ns);

    // 3. Raw Feature Vector (Matching the 11 features in data_prep.py)
    std::vector<double> raw_f = {
        curr.rate_bps,                                // curr_rate_bps
        curr.rtt_ns,                                  // curr_rtt
        curr.ecn,                                     // curr_ecn
        rtt_sum / window.size(),                      // rtt_mean
        (curr.rtt_ns - prev.rtt_ns),             // rtt_delta
        curr.rtt_ns / GLOBAL_BASE_RTT_NS,             // rtt_ratio
        ecn_sum,                                      // ecn_sum
        rate_sum / window.size(),                     // rate_bps_mean
        (curr.rate_bps - prev.rate_bps),          // rate_delta
        dt                                            // ack_delta
    };

    // 4. Standard Scaling (Z-Score)
    std::vector<float> scaled_f(FEATURES);
    for (int i = 0; i < FEATURES; ++i) {
        scaled_f[i] = static_cast<float>((raw_f[i] - m_mean[i]) / (m_std[i] + 1e-8));
    }
    return scaled_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        std::vector<float> features = PrepareFeatures(window);
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}).clone();

        auto output = m_impl->m_model.forward({input_tensor}).toTensor();
        float pred_pct = output.item<float>(); // Model outputs [0, 100]

        // Convert percentage of 100Gbps back to bps
        //double capacity_bps = 100e9; 
        //double pred_bps = (static_cast<double>(pred_pct) / 100.0) * capacity_bps;

        return static_cast<double>(pred_pct);
    } catch (const std::exception& e) {
        return current_rate_bps;
    }
}
#endif
#ifdef MODEL24
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    return m_impl->m_loaded && window.size() >= (size_t)WINDOW;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window
) {
    const auto& curr = window.back();
    const auto& prev = window[window.size() - 2];
    const float GLOBAL_BASE_RTT_NS = 5000.0f;

    // 1. Aggregates
    float rtt_sum = 0, ecn_sum = 0, rate_sum = 0;
    for (const auto& p : window) {
        rtt_sum += static_cast<float>(p.rtt_ns);
        ecn_sum += static_cast<float>(p.ecn);
        rate_sum += static_cast<float>(p.rate_bps);
    }

    // 2. Deltas
    float dt = static_cast<float>(std::max(1.0, curr.time_ns - prev.time_ns));
    float w_size = static_cast<float>(window.size());

    // 3. Raw Feature Vector (Float32 cast to avoid memory garbage in from_blob)
    std::vector<float> raw_f = {
        static_cast<float>(curr.rate_bps),                             // curr_rate_bps
        static_cast<float>(curr.rtt_ns),                               // curr_rtt
        static_cast<float>(curr.ecn),                                  // curr_ecn
        rtt_sum / w_size,                                              // rtt_mean
        static_cast<float>(curr.rtt_ns - prev.rtt_ns),                 // rtt_delta
        static_cast<float>(curr.rtt_ns) / GLOBAL_BASE_RTT_NS,          // rtt_ratio
        ecn_sum,                                                       // ecn_sum
        rate_sum / w_size,                                             // rate_bps_mean
        static_cast<float>(curr.rate_bps - prev.rate_bps),             // rate_delta
        dt                                                             // ack_delta
    };

    return raw_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        std::vector<float> features = PrepareFeatures(window);
        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        
        // Note:FEATURES macro should be 10, ensure that in your header!
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, FEATURES}, options).clone();

        auto output = m_impl->m_model.forward({input_tensor}).toTensor();
        double pred_pct = output.item<double>(); // Model outputs [0, 100]

        // Convert percentage of 100Gbps back to bps
        //double capacity_bps = 100e9; 
        //double pred_bps = (static_cast<double>(pred_pct) / 100.0) * capacity_bps;

        return pred_pct;
    } catch (const std::exception& e) {
        return current_rate_bps;
    }
}
#endif
#ifdef MODEL25
bool MlInference::Ready(const std::deque<RawPacketMetrics>& window) const {
    // Window is strictly 8 now to match data_prep_v2.py
    return m_impl->m_loaded && window.size() >= 8;
}

std::vector<float> MlInference::PrepareFeatures(
    const std::deque<RawPacketMetrics>& window
) {
    const auto& curr = window.back();
    const auto& prev = window[window.size() - 2];
    const int32_t GLOBAL_BASE_RTT_NS = 4096; // Updated base

    // 1. Aggregates (using int64_t to match pandas/numpy hardware-style aggregation)
    int64_t rtt_sum = 0;
    int64_t rate_kbps_sum = 0;
    int32_t ecn_sum = 0;
    
    for (const auto& p : window) {
        rtt_sum += static_cast<int64_t>(p.rtt_ns);
        rate_kbps_sum += (static_cast<int64_t>(p.rate_bps) >> 10);
        ecn_sum += static_cast<int32_t>(p.ecn);
    }

    // 2. Hardware-style means (Bitwise shift >> 3 is division by 8)
    int32_t rtt_mean = static_cast<int32_t>(rtt_sum >> 3);
    int32_t rate_kbps_mean = static_cast<int32_t>(rate_kbps_sum >> 3);

    // 3. Current & Previous states converted to target units
    int32_t curr_rate_kbps = static_cast<int32_t>(static_cast<int64_t>(curr.rate_bps) >> 10);
    int32_t prev_rate_kbps = static_cast<int32_t>(static_cast<int64_t>(prev.rate_bps) >> 10);
    
    int32_t curr_rtt = static_cast<int32_t>(curr.rtt_ns);
    int32_t prev_rtt = static_cast<int32_t>(prev.rtt_ns);
    
    int32_t dt = static_cast<int32_t>(std::max(1.0, curr.time_ns - prev.time_ns));

    // 4. Raw Feature Vector (Values are integers but cast to Float32 for LibTorch ingestion)
    std::vector<float> raw_f = {
        static_cast<float>(curr_rate_kbps),                  // curr_rate_kbps
        static_cast<float>(curr_rtt),                        // curr_rtt
        static_cast<float>(curr.ecn),                        // curr_ecn
        static_cast<float>(rtt_mean),                        // rtt_mean
        static_cast<float>(curr_rtt - prev_rtt),             // rtt_dt
        static_cast<float>(curr_rtt - GLOBAL_BASE_RTT_NS),   // rtt_delta_to_base
        static_cast<float>(ecn_sum),                         // ecn_sum
        static_cast<float>(rate_kbps_mean),                  // rate_kbps_mean
        static_cast<float>(curr_rate_kbps - prev_rate_kbps), // rate_dt
        static_cast<float>(dt)                               // ack_delta
    };

    return raw_f;
}

double MlInference::Infer(
    const std::deque<RawPacketMetrics>& window,
    double current_rate_bps
) {
    if (!Ready(window)) return current_rate_bps;

    try {
        std::vector<float> features = PrepareFeatures(window);
        auto options = torch::TensorOptions().dtype(torch::kFloat32);
        
        // FEATURES is 10
        torch::Tensor input_tensor = torch::from_blob(features.data(), {1, 10}, options).clone();

        auto output = m_impl->m_model.forward({input_tensor}).toTensor();
        
        // ExportWrapper in python explicitly multiplies the model's Gbps output by 1e9.
        // Therefore, this is returning raw bps. No percentage math needed.
        double pred_bps = output.item<double>(); 

        return pred_bps;
    } catch (const std::exception& e) {
        return current_rate_bps;
    }
}
#endif