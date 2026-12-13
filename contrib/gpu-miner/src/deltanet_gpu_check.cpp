// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The Gated DeltaNet device kernel against the node's golden values.
//
// The golden case is the node's own pinned vector (src/test/modelprofile_tests.cpp,
// deltanet_golden): the same inputs, the same expected output and state. So the
// device is checked against consensus, not against itself.
//
// The larger cases compare the device with the node's own reference,
// deltanet::DeltaRule (src/model/deltanet.cpp) - the function
// consensus runs - over several shapes, and with the state carried in and
// out.

#include "deltanet_gpu.h"
#include "deltanet_gpu_common.h"

#include <model/deltanet.h>
#include <model/intmodel.h>

#include <memory>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace aperture_gpu_forward {
void LinearOp(const int64_t* in, const int8_t* w, const int64_t* wscale, size_t T, size_t din, size_t dout,
              unsigned group, int64_t qmax, int64_t ws_shift, int64_t* out);
std::vector<int64_t> WeightScales(const std::vector<int64_t>& exponents, int64_t ws_shift);
} // namespace aperture_gpu_forward

namespace {

using deltanet_gpu::ONE;
using deltanet_gpu::RDiv;

bool Check(const char* what, const std::vector<int64_t>& got, const std::vector<int64_t>& want)
{
    if (got == want) return true;
    std::fprintf(stderr, "%s: mismatch\n", what);
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        if (got[i] != want[i]) {
            std::fprintf(stderr, "  at %zu: device %lld, node %lld\n", i,
                         static_cast<long long>(got[i]), static_cast<long long>(want[i]));
            break;
        }
    }
    return false;
}

/** Deterministic pseudo-random values, so the check needs no seed file. */
struct Xorshift {
    uint64_t s{88172645463325252ULL};
    int64_t Next(int64_t bound)
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return static_cast<int64_t>(s % static_cast<uint64_t>(bound));
    }
};

bool RunCase(size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv, bool nonzero_state)
{
    Xorshift rng;
    std::vector<int64_t> q(tokens * k_heads * dk), k(tokens * k_heads * dk),
        v(tokens * v_heads * dv), alpha(tokens * v_heads), beta(tokens * v_heads),
        state(v_heads * dv * dk, 0);
    for (auto& x : q) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : k) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : v) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : alpha) x = ONE - rng.Next(ONE / 4);
    for (auto& x : beta) x = rng.Next(ONE);
    if (nonzero_state) for (auto& x : state) x = rng.Next(2 * ONE) - ONE;

    // The node's own reference, the function consensus runs.
    std::vector<int64_t> host_state = state;
    std::vector<int64_t> host_o(tokens * v_heads * dv, 0);
    deltanet::DeltaRule(q, k, v, alpha, beta, tokens, k_heads, v_heads, dk, dv,
                                  host_state, host_o);

    std::vector<int64_t> dev_state = state;
    std::vector<int64_t> dev_o(tokens * v_heads * dv, 0);
    std::string error;
    if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, tokens, k_heads, v_heads, dk, dv,
                                dev_state, dev_o, error)) {
        std::fprintf(stderr, "device run failed: %s\n", error.c_str());
        return false;
    }
    return Check("o", dev_o, host_o) && Check("state", dev_state, host_state);
}

bool RunBwdCase(size_t tokens, size_t k_heads, size_t v_heads, size_t dk, size_t dv, bool nonzero_state)
{
    Xorshift rng;
    rng.s = 0x9e3779b97f4a7c15ULL;
    const size_t KD = tokens * k_heads * dk, VD = tokens * v_heads * dv, SD = v_heads * dv * dk;
    std::vector<int64_t> q(KD), k(KD), v(VD), alpha(tokens * v_heads), beta(tokens * v_heads),
        d_o(VD), d_state(SD), state0(SD, 0);
    for (auto& x : q) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : k) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : v) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : alpha) x = ONE - rng.Next(ONE / 4);
    for (auto& x : beta) x = rng.Next(ONE);
    for (auto& x : d_o) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : d_state) x = rng.Next(2 * ONE) - ONE;
    if (nonzero_state) for (auto& x : state0) x = rng.Next(2 * ONE) - ONE;

    std::vector<int64_t> h_dq, h_dk, h_dv, h_da, h_db, h_ds;
    deltanet::DeltaRuleBwd(q, k, v, alpha, beta, d_o, d_state, tokens, k_heads, v_heads, dk, dv,
                           state0, h_dq, h_dk, h_dv, h_da, h_db, h_ds);
    std::vector<int64_t> d_dq, d_dk, d_dv, d_da, d_db, d_ds;
    std::string error;
    if (!deltanet_gpu::DeltaRuleBwd(q, k, v, alpha, beta, d_o, d_state, tokens, k_heads, v_heads, dk, dv,
                                   state0, d_dq, d_dk, d_dv, d_da, d_db, d_ds, error)) {
        std::fprintf(stderr, "device backward failed: %s\n", error.c_str());
        return false;
    }
    return Check("dq", d_dq, h_dq) && Check("dk", d_dk, h_dk) && Check("dv", d_dv, h_dv) &&
           Check("dalpha", d_da, h_da) && Check("dbeta", d_db, h_db) && Check("dstate0", d_ds, h_ds);
}

bool RunNormCase(size_t rows, size_t d)
{
    Xorshift rng;
    rng.s = 0x2545f4914f6cdd1dULL;
    std::vector<int64_t> x(rows * d);
    // Spread the magnitudes: the shift in the norm is the range-dependent part.
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.Next(8 * ONE) - 4 * ONE;
    std::vector<int64_t> dev = x;
    std::string error;
    if (!deltanet_gpu::L2NormRows(dev, rows, d, error)) {
        std::fprintf(stderr, "device l2norm failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host = x;
    for (size_t r = 0; r < rows; ++r) {
        std::vector<int64_t> row(host.begin() + r * d, host.begin() + (r + 1) * d);
        deltanet::L2Norm(row);
        std::copy(row.begin(), row.end(), host.begin() + r * d);
    }
    return Check("l2norm", dev, host);
}

bool RunGatesCase(size_t tokens, size_t v_heads)
{
    Xorshift rng;
    rng.s = 0x853c49e6748fea9bULL;
    const size_t n = tokens * v_heads;
    std::vector<int64_t> b(n), a(n), dt(v_heads), a_scale(v_heads);
    for (auto& x : b) x = rng.Next(4 * ONE) - 2 * ONE;
    for (auto& x : a) x = rng.Next(4 * ONE) - 2 * ONE;
    for (auto& x : dt) x = rng.Next(2 * ONE) - ONE;
    for (auto& x : a_scale) x = -(ONE / 4 + rng.Next(ONE));
    std::vector<int64_t> dev_beta, dev_alpha;
    std::string error;
    if (!deltanet_gpu::Gates(b, a, dt, a_scale, tokens, v_heads, dev_beta, dev_alpha, error)) {
        std::fprintf(stderr, "device gates failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host_beta(n), host_alpha(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t h = i % v_heads;
        host_beta[i] = intmodel::Sigmoid(b[i]);
        const int64_t sp = deltanet::Softplus(a[i] + dt[h]);
        host_alpha[i] = intmodel::IExpNeg(intmodel::RDiv(a_scale[h] * sp, ONE));
    }
    return Check("beta", dev_beta, host_beta) && Check("alpha", dev_alpha, host_alpha);
}

/** The projection of h through a weight matmul, on the device. */
bool Project(const apm::Model& model, const std::string& base, const std::vector<int64_t>& h,
             size_t T, size_t din, size_t dout, std::vector<int64_t>& out)
{
    const apm::Tensor* w = model.Get(base + ".q");
    const apm::Tensor* sc = model.Get(base + ".s");
    if (!w || !sc || sc->shape[0] != dout) return false;
    std::vector<int64_t> exps(dout);
    for (size_t i = 0; i < dout; ++i) exps[i] = sc->i64(i);
    const std::vector<int64_t> ws = aperture_gpu_forward::WeightScales(exps, 30);
    out.assign(T * dout, 0);
    aperture_gpu_forward::LinearOp(h.data(), w->i8(), ws.data(), T, din, dout, 256, 95, 30, out.data());
    return true;
}

/**
 * The linear-attention half of a hybrid layer assembled on the device, and
 * compared with the node's LinearAttentionForward.
 */
/** One weight matmul's backward on the device, with the model's weights. */
bool ProjectBwd(const apm::Model& model, const std::string& base, const std::vector<int64_t>& dy,
                const std::vector<int64_t>& m, const std::vector<int64_t>& x, size_t T, size_t din,
                size_t dout, std::vector<int64_t>& dx, std::vector<int64_t>& dw)
{
    const apm::Tensor* w = model.Get(base + ".q");
    const apm::Tensor* sc = model.Get(base + ".s");
    if (!w || !sc || sc->shape[0] != dout) return false;
    std::vector<int8_t> wq(dout * din);
    std::vector<int64_t> exps(dout);
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = w->i8()[i];
    for (size_t i = 0; i < dout; ++i) exps[i] = sc->i64(i);
    std::string error;
    if (!deltanet_gpu::LinearBwd(dy, m, x, wq, exps, T, din, dout, 256, 95, 30, dx, dw, error)) {
        std::fprintf(stderr, "device matmul backward failed: %s\n", error.c_str());
        return false;
    }
    return true;
}

/** The activation scales of a row-major block: the row's max, per group. */
std::vector<int64_t> RowScales(const std::vector<int64_t>& x, size_t rows, size_t cols)
{
    const size_t ng = cols / 256;
    std::vector<int64_t> m(rows * ng, 0);
    for (size_t t = 0; t < rows; ++t) {
        int64_t mx = 0;
        for (size_t i = 0; i < cols; ++i) {
            const int64_t v = x[t * cols + i];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        for (size_t g = 0; g < ng; ++g) m[t * ng + g] = mx;
    }
    return m;
}

/** The quantized gradient, exactly the node's rule. */
void Quantize(const std::vector<int64_t>& raw, size_t rows, size_t cols,
              std::vector<int8_t>& q, std::vector<int64_t>& exps)
{
    exps.assign(rows, 0);
    q.assign(rows * cols, 0);
    for (size_t r = 0; r < rows; ++r) {
        int64_t mx = 0;
        for (size_t c = 0; c < cols; ++c) mx = std::max(mx, std::abs(raw[r * cols + c]));
        int64_t e = 0;
        if (mx > 0) {
            e = 0;
            while ((int64_t{1} << e) < mx) ++e;
        }
        exps[r] = e;
        for (size_t c = 0; c < cols; ++c) {
            q[r * cols + c] = static_cast<int8_t>(intmodel::RDiv(raw[r * cols + c] * 95, int64_t{1} << e));
        }
    }
}

/**
 * The backward of the linear-attention half, assembled from the device
 * kernels, against the node's own LayerBackward - raw values, by name.
 */
bool RunHalfBwdCase()
{
    std::string error;
    auto tensors = std::make_unique<apm::Model>();
    if (!tensors->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    auto owned = std::make_unique<apm::Model>();
    if (!owned->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    intmodel::IntModel node;
    if (!node.Init(std::move(owned), error)) return false;
    const apm::Config& c = node.Config();
    const size_t H = c.hidden_size, NK = c.linear_attention_k_heads, NV = c.linear_attention_v_heads;
    const size_t DK = c.linear_attention_key_dim, DV = c.linear_attention_value_dim;
    const size_t KW = c.linear_attention_conv_kernel;
    const size_t KD = NK * DK, VD = NV * DV, CH = 2 * KD + VD;
    const size_t FF = c.intermediate_size;
    const uint32_t layer = 0;
    const std::string p = "layers.0.";
    const std::vector<uint32_t> ids = node.TokenizeBytes("ApertureCoin");
    const size_t T = ids.size();

    // The forward, keeping every intermediate the backward reads.
    const std::vector<int64_t> x0 = node.Tokens(ids);
    std::vector<int64_t> h(T * H), h_rms(T);
    {
        const apm::Tensor& g = *tensors->Get(p + "input_norm");
        for (size_t t = 0; t < T; ++t) {
            std::copy(&x0[t * H], &x0[t * H] + H, &h[t * H]);
            intmodel::RmsNormRowFwd(&h[t * H], H, g, h_rms[t]);
        }
    }
    std::vector<int64_t> qp, kp, vp, zp, bp, ap;
    if (!Project(*tensors, p + "q_proj", h, T, H, KD, qp) ||
        !Project(*tensors, p + "k_proj", h, T, H, KD, kp) ||
        !Project(*tensors, p + "v_proj", h, T, H, VD, vp) ||
        !Project(*tensors, p + "z_proj", h, T, H, VD, zp) ||
        !Project(*tensors, p + "b_proj", h, T, H, NV, bp) ||
        !Project(*tensors, p + "a_proj", h, T, H, NV, ap)) {
        return false;
    }
    std::vector<int64_t> mixed(T * CH);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < KD; ++i) {
            mixed[t * CH + i] = qp[t * KD + i];
            mixed[t * CH + KD + i] = kp[t * KD + i];
        }
        for (size_t i = 0; i < VD; ++i) mixed[t * CH + 2 * KD + i] = vp[t * VD + i];
    }
    std::vector<int64_t> conv_w(CH * KW), conv_e(CH);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = tensors->Get(p + "conv.q")->i8()[i];
    for (size_t i = 0; i < CH; ++i) conv_e[i] = tensors->Get(p + "conv.s")->i64(i);
    std::vector<int64_t> conv, conv_pre;
    if (!deltanet_gpu::ConvSilu(mixed, T, CH, conv_w, KW, conv_e, conv, error, &conv_pre)) return false;
    std::vector<int64_t> q(T * KD), k(T * KD), v(T * VD);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < KD; ++i) {
            q[t * KD + i] = conv[t * CH + i];
            k[t * KD + i] = conv[t * CH + KD + i];
        }
        for (size_t i = 0; i < VD; ++i) v[t * VD + i] = conv[t * CH + 2 * KD + i];
    }
    std::vector<int64_t> q_den, k_den;
    if (!deltanet_gpu::L2NormRows(q, T * NK, DK, error, &q_den)) return false;
    if (!deltanet_gpu::L2NormRows(k, T * NK, DK, error, &k_den)) return false;
    std::vector<int64_t> dt(NV), a_scale(NV), norm_gain(DV);
    for (size_t i = 0; i < NV; ++i) {
        dt[i] = tensors->Get(p + "dt_bias")->i64(i);
        a_scale[i] = tensors->Get(p + "a_scale")->i64(i);
    }
    for (size_t i = 0; i < DV; ++i) norm_gain[i] = tensors->Get(p + "norm")->i64(i);
    std::vector<int64_t> beta, alpha;
    if (!deltanet_gpu::Gates(bp, ap, dt, a_scale, T, NV, beta, alpha, error)) return false;
    std::vector<int64_t> a_arg(T * NV);
    for (size_t i = 0; i < T * NV; ++i) a_arg[i] = ap[i] + dt[i % NV];
    std::vector<int64_t> state(NV * DV * DK, 0), o;
    if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, T, NK, NV, DK, DV, state, o, error)) return false;
    std::vector<int64_t> on, on_rms;
    if (!deltanet_gpu::GatedNorm(o, zp, norm_gain, T, NV, DV, on, error, &on_rms)) return false;
    std::vector<int64_t> out;
    if (!Project(*tensors, p + "o_proj", on, T, VD, H, out)) return false;

    // The upstream gradient: fixed, so both sides see the same numbers.
    std::vector<int64_t> dx1(T * H);
    for (size_t i = 0; i < dx1.size(); ++i) dx1[i] = static_cast<int64_t>((i * 7919) % (2 * ONE)) - ONE;
    std::vector<int64_t> node_dx;
    const auto node_g = node.LayerBackward(layer, x0, dx1, T, node_dx);

    // The device chain, in the layer's order.
    // The feed-forward block's backward, so the dx1 the linear half sees is
    // the node's: the layer's output gradient flows through the residual and
    // through the post-norm the FFN reads.
    std::vector<int64_t> x1(T * H), dx1_total = dx1;
    {
        for (size_t i = 0; i < x0.size(); ++i) x1[i] = x0[i] + out[i];
        const apm::Tensor& post = *tensors->Get(p + "post_norm");
        std::vector<int64_t> h2(T * H), h2_rms(T);
        for (size_t t = 0; t < T; ++t) {
            std::copy(&x1[t * H], &x1[t * H] + H, &h2[t * H]);
            intmodel::RmsNormRowFwd(&h2[t * H], H, post, h2_rms[t]);
        }
        std::vector<int64_t> g, u;
        if (!Project(*tensors, p + "gate_proj", h2, T, H, FF, g) ||
            !Project(*tensors, p + "up_proj", h2, T, H, FF, u)) return false;
        std::vector<int64_t> gu(T * FF);
        for (size_t i = 0; i < gu.size(); ++i) gu[i] = intmodel::RDiv(intmodel::Silu(g[i]) * u[i], ONE);
        std::vector<int64_t> dn_ffn;
        if (!Project(*tensors, p + "down_proj", gu, T, FF, H, dn_ffn)) return false;
        const std::vector<int64_t> m_h2 = RowScales(h2, T, H), m_gu = RowScales(gu, T, FF);
        std::vector<int64_t> dgu, dw_down;
        if (!ProjectBwd(*tensors, p + "down_proj", dx1, m_gu, gu, T, FF, H, dgu, dw_down)) return false;
        std::vector<int64_t> dg(T * FF), du(T * FF);
        for (size_t i = 0; i < dg.size(); ++i) {
            dg[i] = intmodel::SiluBwd(intmodel::RDiv(dgu[i] * u[i], ONE), g[i]);
            du[i] = intmodel::RDiv(dgu[i] * intmodel::Silu(g[i]), ONE);
        }
        std::vector<int64_t> dh2a, dw_gate, dh2b, dw_up;
        if (!ProjectBwd(*tensors, p + "gate_proj", dg, m_h2, h2, T, H, FF, dh2a, dw_gate)) return false;
        if (!ProjectBwd(*tensors, p + "up_proj", du, m_h2, h2, T, H, FF, dh2b, dw_up)) return false;
        std::vector<int64_t> dh2(T * H), d_x1;
        for (size_t i = 0; i < dh2.size(); ++i) dh2[i] = dh2a[i] + dh2b[i];
        std::vector<int64_t> post_gain(H);
        for (size_t i = 0; i < H; ++i) post_gain[i] = post.i64(i);
        if (!deltanet_gpu::NormRowsBwd(dh2, x1, post_gain, h2_rms, T, H, d_x1, error)) return false;
        for (size_t i = 0; i < dx1_total.size(); ++i) dx1_total[i] += d_x1[i];
        for (const auto& [name, dw] : {std::pair<const char*, const std::vector<int64_t>*>{"gate_proj", &dw_gate},
                                       {"up_proj", &dw_up}, {"down_proj", &dw_down}}) {
            const auto it = node_g.find(p + name);
            if (it == node_g.end()) return false;
            if (!Check((p + name).c_str(), *dw, it->second)) return false;
        }
    }

    std::vector<int64_t> d_on, dw_o;
    {
        const std::vector<int64_t> m_on = RowScales(on, T, VD);
        if (!ProjectBwd(*tensors, p + "o_proj", dx1_total, m_on, on, T, VD, H, d_on, dw_o)) return false;
    }
    std::vector<int64_t> d_rule, dz;
    if (!deltanet_gpu::GatedNormBwd(d_on, o, zp, norm_gain, on_rms, T, NV, DV, d_rule, dz, error)) return false;
    std::vector<int64_t> dq, dk, dv, dalpha, dbeta, d_state0;
    {
        const std::vector<int64_t> dstate(NV * DV * DK, 0);
        // The sequence starts from the zero state, not from the state the
        // forward ended with.
        const std::vector<int64_t> state0(NV * DV * DK, 0);
        if (!deltanet_gpu::DeltaRuleBwd(q, k, v, alpha, beta, d_rule, dstate, T, NK, NV, DK, DV,
                                       state0, dq, dk, dv, dalpha, dbeta, d_state0, error)) return false;
    }
    std::vector<int64_t> da, db;
    if (!deltanet_gpu::GatesBwd(dalpha, dbeta, alpha, beta, a_arg, a_scale, T, NV, da, db, error)) return false;
    std::vector<int64_t> dconv_q, dconv_k;
    // The norm's inputs are the conv's blocks, not the whole conv row.
    std::vector<int64_t> conv_q(T * NK * DK), conv_k(T * NK * DK);
    for (size_t t = 0; t < T; ++t) {
        for (size_t kh = 0; kh < NK; ++kh) {
            for (size_t d = 0; d < DK; ++d) {
                conv_q[(t * NK + kh) * DK + d] = conv[t * CH + kh * DK + d];
                conv_k[(t * NK + kh) * DK + d] = conv[t * CH + KD + kh * DK + d];
            }
        }
    }
    if (!deltanet_gpu::L2NormBwdRows(conv_q, q_den, dq, T * NK, DK, dconv_q, error)) return false;
    if (!deltanet_gpu::L2NormBwdRows(conv_k, k_den, dk, T * NK, DK, dconv_k, error)) return false;
    std::vector<int64_t> dconv(T * CH, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t kh = 0; kh < NK; ++kh) {
            for (size_t d = 0; d < DK; ++d) {
                dconv[t * CH + kh * DK + d] = dconv_q[(t * NK + kh) * DK + d];
                dconv[t * CH + KD + kh * DK + d] = dconv_k[(t * NK + kh) * DK + d];
            }
        }
        for (size_t d = 0; d < VD; ++d) dconv[t * CH + 2 * KD + d] = dv[t * VD + d];
    }
    std::vector<int64_t> dmixed;
    if (!deltanet_gpu::ConvSiluBwd(conv_w, conv_e, conv_pre, dconv, T, CH, KW, dmixed, error)) return false;

    const std::vector<int64_t> mh = RowScales(h, T, H);
    struct Piece { const char* name; size_t dout; std::vector<int64_t> dy; };
    std::vector<int64_t> dqp(T * KD), dkp(T * KD), dvp(T * VD);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < KD; ++i) {
            dqp[t * KD + i] = dmixed[t * CH + i];
            dkp[t * KD + i] = dmixed[t * CH + KD + i];
        }
        for (size_t i = 0; i < VD; ++i) dvp[t * VD + i] = dmixed[t * CH + 2 * KD + i];
    }
    const Piece pieces[6] = {{"q_proj", KD, dqp}, {"k_proj", KD, dkp}, {"v_proj", VD, dvp},
                             {"z_proj", VD, dz}, {"b_proj", NV, db}, {"a_proj", NV, da}};
    for (const Piece& pc : pieces) {
        std::vector<int64_t> dhin, dw;
        if (!ProjectBwd(*tensors, p + pc.name, pc.dy, mh, h, T, H, pc.dout, dhin, dw)) return false;
        const auto it = node_g.find(std::string(p) + pc.name);
        if (it == node_g.end()) return false;
        if (!Check((std::string(p) + pc.name).c_str(), dw, it->second)) return false;
    }
    {
        const auto it = node_g.find(p + "o_proj");
        if (it == node_g.end()) return false;
        if (!Check((p + "o_proj").c_str(), dw_o, it->second)) return false;
    }
    // The input norm, and the whole layer's input gradient against the node's.
    {
        std::vector<int64_t> dh(T * H, 0);
        for (const Piece& pc : pieces) {
            std::vector<int64_t> dhin, dw;
            if (!ProjectBwd(*tensors, p + pc.name, pc.dy, mh, h, T, H, pc.dout, dhin, dw)) return false;
            for (size_t i = 0; i < dh.size(); ++i) dh[i] += dhin[i];
        }
        const apm::Tensor& in_gain_t = *tensors->Get(p + "input_norm");
        std::vector<int64_t> in_gain(H);
        for (size_t i = 0; i < H; ++i) in_gain[i] = in_gain_t.i64(i);
        std::vector<int64_t> d_in;
        if (!deltanet_gpu::NormRowsBwd(dh, x0, in_gain, h_rms, T, H, d_in, error)) return false;
        std::vector<int64_t> dx(T * H);
        for (size_t i = 0; i < dx.size(); ++i) dx[i] = dx1_total[i] + d_in[i];
        if (!Check("layer dx", dx, node_dx)) return false;
    }
    return true;
}

/** The chained device forward (one copy in and out) against the node, timed. */
bool RunChainedCase()
{
    std::string error;
    auto tensors = std::make_unique<apm::Model>();
    if (!tensors->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    auto owned = std::make_unique<apm::Model>();
    if (!owned->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    intmodel::IntModel node;
    if (!node.Init(std::move(owned), error)) return false;
    const apm::Config& c = node.Config();
    const size_t H = c.hidden_size;
    const std::string p = "layers.0.";
    deltanet_gpu::HalfTensors ts;
    ts.hidden = c.hidden_size;
    ts.k_heads = c.linear_attention_k_heads;
    ts.v_heads = c.linear_attention_v_heads;
    ts.key_dim = c.linear_attention_key_dim;
    ts.value_dim = c.linear_attention_value_dim;
    ts.conv_kernel = c.linear_attention_conv_kernel;
    const auto get_weight = [&](const char* name, std::vector<int8_t>& wq, std::vector<int64_t>& ws) {
        const apm::Tensor* w = tensors->Get(p + name + ".q");
        const apm::Tensor* sc = tensors->Get(p + name + ".s");
        wq.assign(w->i8(), w->i8() + w->shape[0] * w->shape[1]);
        std::vector<int64_t> exps(sc->shape[0]);
        for (size_t i = 0; i < exps.size(); ++i) exps[i] = sc->i64(i);
        ws = aperture_gpu_forward::WeightScales(exps, 30);
    };
    get_weight("q_proj", ts.w_q, ts.ws_q);
    get_weight("k_proj", ts.w_k, ts.ws_k);
    get_weight("v_proj", ts.w_v, ts.ws_v);
    get_weight("z_proj", ts.w_z, ts.ws_z);
    get_weight("b_proj", ts.w_b, ts.ws_b);
    get_weight("a_proj", ts.w_a, ts.ws_a);
    get_weight("o_proj", ts.w_o, ts.ws_o);
    {
        const apm::Tensor* cw = tensors->Get(p + "conv.q");
        const apm::Tensor* cs = tensors->Get(p + "conv.s");
        ts.conv_counts.resize(cw->shape[0] * cw->shape[1]);
        for (size_t i = 0; i < ts.conv_counts.size(); ++i) ts.conv_counts[i] = cw->i8()[i];
        ts.conv_exponents.resize(cs->shape[0]);
        for (size_t i = 0; i < ts.conv_exponents.size(); ++i) ts.conv_exponents[i] = cs->i64(i);
        const auto get_vec = [&](const char* name, std::vector<int64_t>& out) {
            const apm::Tensor* t = tensors->Get(p + name);
            out.resize(t->shape[0]);
            for (size_t i = 0; i < out.size(); ++i) out[i] = t->i64(i);
        };
        get_vec("dt_bias", ts.dt_bias);
        get_vec("a_scale", ts.a_scale);
        get_vec("norm", ts.norm_gain);
        get_vec("input_norm", ts.input_norm_gain);
    }

    // A realistic sequence length: the linear half has no position limit,
    // and at 13 tokens the per-call weight upload dominates the timing.
    std::vector<uint32_t> ids = node.TokenizeBytes("ApertureCoin");
    while (ids.size() < 512) ids.push_back(ids[ids.size() % 13]);
    const size_t T = ids.size();
    const std::vector<int64_t> x = node.Tokens(ids);
    std::vector<int64_t> cpu_x = x;
    node.LinearAttentionForward(0, cpu_x, T);
    std::vector<int64_t> gpu_x;
    if (!deltanet_gpu::LinearAttentionHalfChained(ts, x, T, gpu_x, error)) {
        std::fprintf(stderr, "chained half failed: %s\n", error.c_str());
        return false;
    }
    if (!Check("chained half", gpu_x, cpu_x)) return false;

    // The same work through the piecewise path, and the node, timed.
    const int iters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        std::vector<int64_t> xx = x;
        node.LinearAttentionForward(0, xx, T);
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) deltanet_gpu::LinearAttentionHalfChained(ts, x, T, gpu_x, error);
    const auto t2 = std::chrono::steady_clock::now();
    const double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double gpu_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / iters;
    std::printf("linear attention half, %zu tokens: node %.2f ms, chained device %.2f ms (%.2fx)\n",
                T, cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    return true;
}

bool RunLinearBwdCase()
{
    // The hybrid fixture's first op: the weights and their exponents come
    // from the model, and the node's WeightMatmulBackward is the reference.
    std::string error;
    auto tensors = std::make_unique<apm::Model>();
    if (!tensors->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    auto owned = std::make_unique<apm::Model>();
    if (!owned->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    intmodel::IntModel node;
    if (!node.Init(std::move(owned), error)) return false;
    const apm::Config& c = node.Config();
    const size_t H = c.hidden_size;
    const size_t dout = c.linear_attention_k_heads * c.linear_attention_key_dim;
    const size_t T = 9, ng = H / 256;
    Xorshift rng;
    rng.s = 0x510e527fade682d1ULL;
    std::vector<int64_t> dy(T * dout), m(T * ng), x(T * H);
    for (auto& e : dy) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : m) e = ONE / 2 + rng.Next(ONE);
    for (auto& e : x) e = rng.Next(2 * ONE) - ONE;
    std::vector<int64_t> h_dx, h_dw;
    node.WeightMatmulBackward(0, dy, m, x, T, h_dx, h_dw);

    std::vector<int8_t> w(dout * H);
    std::vector<int64_t> exps(dout);
    const apm::Tensor* wq = tensors->Get("layers.0.q_proj.q");
    const apm::Tensor* wsc = tensors->Get("layers.0.q_proj.s");
    for (size_t i = 0; i < w.size(); ++i) w[i] = wq->i8()[i];
    for (size_t i = 0; i < dout; ++i) exps[i] = wsc->i64(i);
    std::vector<int64_t> d_dx, d_dw;
    if (!deltanet_gpu::LinearBwd(dy, m, x, w, exps, T, H, dout, 256, 95, 30, d_dx, d_dw, error)) {
        std::fprintf(stderr, "device matmul backward failed: %s\n", error.c_str());
        return false;
    }
    return Check("matmul bwd dx", d_dx, h_dx) && Check("matmul bwd dw", d_dw, h_dw);
}

bool RunHalfCase()
{
    std::string error;
    auto apm_model = std::make_unique<apm::Model>();
    if (!apm_model->Load(intmodel::BuildTinyHybridModel(1), error)) {
        std::fprintf(stderr, "load failed: %s\n", error.c_str());
        return false;
    }
    auto tensors = std::make_unique<apm::Model>();
    if (!tensors->Load(intmodel::BuildTinyHybridModel(1), error)) return false;
    intmodel::IntModel node;
    if (!node.Init(std::move(apm_model), error)) {
        std::fprintf(stderr, "init failed: %s\n", error.c_str());
        return false;
    }
    const apm::Config& c = node.Config();
    const size_t H = c.hidden_size, NK = c.linear_attention_k_heads, NV = c.linear_attention_v_heads;
    const size_t DK = c.linear_attention_key_dim, DV = c.linear_attention_value_dim;
    const size_t KW = c.linear_attention_conv_kernel;
    const size_t KD = NK * DK, VD = NV * DV, CH = 2 * KD + VD;
    const size_t FF = c.intermediate_size;
    const uint32_t layer = 0;
    const std::string p = "layers.0.";
    const std::vector<uint32_t> ids = node.TokenizeBytes("ApertureCoin");
    const size_t T = ids.size();

    std::vector<int64_t> cpu_x = node.Tokens(ids);
    node.LinearAttentionForward(layer, cpu_x, T);

    // The device assembly: the input norm on the node's row norm, then the
    // kernels in the order the layer runs them.
    std::vector<int64_t> x = node.Tokens(ids);
    std::vector<int64_t> h(T * H);
    {
        const apm::Tensor& g = *tensors->Get(p + "input_norm");
        for (size_t t = 0; t < T; ++t) {
            std::copy(&x[t * H], &x[t * H] + H, &h[t * H]);
            int64_t rms = 0;
            intmodel::RmsNormRowFwd(&h[t * H], H, g, rms);
        }
    }
    std::vector<int64_t> qp, kp, vp, zp, bp, ap;
    if (!Project(*tensors, p + "q_proj", h, T, H, KD, qp) ||
        !Project(*tensors, p + "k_proj", h, T, H, KD, kp) ||
        !Project(*tensors, p + "v_proj", h, T, H, VD, vp) ||
        !Project(*tensors, p + "z_proj", h, T, H, VD, zp) ||
        !Project(*tensors, p + "b_proj", h, T, H, NV, bp) ||
        !Project(*tensors, p + "a_proj", h, T, H, NV, ap)) {
        std::fprintf(stderr, "projection failed\n");
        return false;
    }
    std::vector<int64_t> mixed(T * CH);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < KD; ++i) {
            mixed[t * CH + i] = qp[t * KD + i];
            mixed[t * CH + KD + i] = kp[t * KD + i];
        }
        for (size_t i = 0; i < VD; ++i) mixed[t * CH + 2 * KD + i] = vp[t * VD + i];
    }
    std::vector<int64_t> conv_w(CH * KW), conv_e(CH);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = tensors->Get(p + "conv.q")->i8()[i];
    for (size_t i = 0; i < CH; ++i) conv_e[i] = tensors->Get(p + "conv.s")->i64(i);
    std::vector<int64_t> conv;
    if (!deltanet_gpu::ConvSilu(mixed, T, CH, conv_w, KW, conv_e, conv, error)) return false;
    std::vector<int64_t> q(T * KD), k(T * KD), v(T * VD);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < KD; ++i) {
            q[t * KD + i] = conv[t * CH + i];
            k[t * KD + i] = conv[t * CH + KD + i];
        }
        for (size_t i = 0; i < VD; ++i) v[t * VD + i] = conv[t * CH + 2 * KD + i];
    }
    if (!deltanet_gpu::L2NormRows(q, T * NK, DK, error)) return false;
    if (!deltanet_gpu::L2NormRows(k, T * NK, DK, error)) return false;
    std::vector<int64_t> dt(NV), a_scale(NV);
    for (size_t i = 0; i < NV; ++i) {
        dt[i] = tensors->Get(p + "dt_bias")->i64(i);
        a_scale[i] = tensors->Get(p + "a_scale")->i64(i);
    }
    std::vector<int64_t> beta, alpha;
    if (!deltanet_gpu::Gates(bp, ap, dt, a_scale, T, NV, beta, alpha, error)) return false;
    std::vector<int64_t> state(NV * DV * DK, 0), o;
    if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, T, NK, NV, DK, DV, state, o, error)) return false;
    std::vector<int64_t> norm_gain(DV);
    for (size_t i = 0; i < DV; ++i) norm_gain[i] = tensors->Get(p + "norm")->i64(i);
    std::vector<int64_t> on;
    if (!deltanet_gpu::GatedNorm(o, zp, norm_gain, T, NV, DV, on, error)) return false;
    std::vector<int64_t> out;
    if (!Project(*tensors, p + "o_proj", on, T, VD, H, out)) return false;
    for (size_t i = 0; i < x.size(); ++i) x[i] += out[i];
    return Check("linear attention half", x, cpu_x);
}

apm::Tensor GainTensor(const std::vector<int64_t>& gain)
{
    apm::Tensor t;
    t.dtype = "int64";
    t.shape = {gain.size()};
    t.data = reinterpret_cast<const unsigned char*>(gain.data());
    t.nbytes = gain.size() * sizeof(int64_t);
    return t;
}

bool RunNormBwdCase(size_t rows, size_t d)
{
    Xorshift rng;
    rng.s = 0x6a09e667f3bcc909ULL;
    std::vector<int64_t> x(rows * d), dy(rows * d), den(rows);
    for (auto& e : x) e = rng.Next(8 * ONE) - 4 * ONE;
    for (auto& e : dy) e = rng.Next(8 * ONE) - 4 * ONE;
    for (size_t r = 0; r < rows; ++r) den[r] = r == 0 ? 0 : 4 * ONE;
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::L2NormBwdRows(x, den, dy, rows, d, dev, error)) {
        std::fprintf(stderr, "device l2norm backward failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host(rows * d);
    for (size_t r = 0; r < rows; ++r) {
        std::vector<int64_t> xr(x.begin() + r * d, x.begin() + (r + 1) * d);
        std::vector<int64_t> dy_r(dy.begin() + r * d, dy.begin() + (r + 1) * d);
        std::vector<int64_t> dxr;
        deltanet::L2NormBwd(xr, den[r], dy_r, dxr);
        std::copy(dxr.begin(), dxr.end(), host.begin() + r * d);
    }
    return Check("l2norm bwd", dev, host);
}

bool RunConvBwdCase(size_t tokens, size_t channels, size_t taps)
{
    Xorshift rng;
    rng.s = 0xbb67ae8584caa73bULL;
    std::vector<int64_t> x(tokens * channels), w(taps * channels), exps(channels),
        conv_pre(tokens * channels), dy(tokens * channels);
    for (auto& e : x) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : w) e = rng.Next(2 * 95 + 1) - 95;
    for (auto& e : exps) e = rng.Next(3) - 1;
    for (auto& e : conv_pre) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : dy) e = rng.Next(2 * ONE) - ONE;
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::ConvSiluBwd(w, exps, conv_pre, dy, tokens, channels, taps, dev, error)) {
        std::fprintf(stderr, "device conv backward failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> dpre(tokens * channels);
    for (size_t i = 0; i < dpre.size(); ++i) dpre[i] = intmodel::SiluBwd(dy[i], conv_pre[i]);
    const std::vector<int64_t> host = deltanet::Conv1dCausalBwd(x, tokens, channels, w, taps, dpre, exps);
    return Check("conv bwd", dev, host);
}

bool RunGatesBwdCase(size_t tokens, size_t v_heads)
{
    Xorshift rng;
    rng.s = 0x3c6ef372fe94f82bULL;
    const size_t n = tokens * v_heads;
    std::vector<int64_t> dalpha(n), dbeta(n), alpha(n), beta(n), a_arg(n), a_scale(v_heads);
    for (auto& e : dalpha) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : dbeta) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : alpha) e = rng.Next(ONE) + 1;
    for (auto& e : beta) e = rng.Next(ONE) + 1;
    for (auto& e : a_arg) e = rng.Next(4 * ONE) - 2 * ONE;
    for (auto& e : a_scale) e = -(ONE / 4 + rng.Next(ONE));
    std::vector<int64_t> dev_da, dev_db;
    std::string error;
    if (!deltanet_gpu::GatesBwd(dalpha, dbeta, alpha, beta, a_arg, a_scale, tokens, v_heads,
                               dev_da, dev_db, error)) {
        std::fprintf(stderr, "device gates backward failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host_da(n), host_db(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t h = i % v_heads;
        const int64_t sg = beta[i];
        host_db[i] = intmodel::RDiv(dbeta[i] * intmodel::RDiv(sg * (ONE - sg), ONE), ONE);
        const int64_t dgate = intmodel::RDiv(dalpha[i] * alpha[i], ONE);
        const int64_t dsp = intmodel::RDiv(dgate * a_scale[h], ONE);
        host_da[i] = intmodel::RDiv(dsp * intmodel::Sigmoid(a_arg[i]), ONE);
    }
    return Check("gates bwd da", dev_da, host_da) && Check("gates bwd db", dev_db, host_db);
}

bool RunGatedNormBwdCase(size_t tokens, size_t heads, size_t d)
{
    Xorshift rng;
    rng.s = 0xa54ff53a5f1d36f1ULL;
    const size_t n = tokens * heads * d;
    std::vector<int64_t> dy(n), o(n), z(n), gain(d), rms(tokens * heads);
    for (auto& e : dy) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : o) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : z) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : gain) e = rng.Next(2 * ONE);
    const apm::Tensor gain_t = GainTensor(gain);
    // The forward's rms, from the node's own row norm.
    for (size_t i = 0; i < tokens * heads; ++i) {
        std::vector<int64_t> row(o.begin() + i * d, o.begin() + (i + 1) * d);
        int64_t r = 0;
        intmodel::RmsNormRowFwd(row.data(), d, gain_t, r);
        rms[i] = r;
    }
    std::vector<int64_t> dev_do, dev_dz;
    std::string error;
    if (!deltanet_gpu::GatedNormBwd(dy, o, z, gain, rms, tokens, heads, d, dev_do, dev_dz, error)) {
        std::fprintf(stderr, "device gated norm backward failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host_do(n), host_dz(n);
    for (size_t i = 0; i < tokens * heads; ++i) {
        std::vector<int64_t> orow(o.begin() + i * d, o.begin() + (i + 1) * d);
        std::vector<int64_t> nrow(orow);
        int64_t r = 0;
        intmodel::RmsNormRowFwd(nrow.data(), d, gain_t, r);
        std::vector<int64_t> dn(d);
        for (size_t c = 0; c < d; ++c) {
            const int64_t zc = z[i * d + c];
            dn[c] = intmodel::RDiv(dy[i * d + c] * intmodel::Silu(zc), ONE);
            host_dz[i * d + c] = intmodel::SiluBwd(intmodel::RDiv(dy[i * d + c] * nrow[c], ONE), zc);
        }
        std::vector<int64_t> dout(d);
        intmodel::RmsNormRowBwd(dn.data(), orow.data(), gain_t, d, r, dout.data());
        std::copy(dout.begin(), dout.end(), host_do.begin() + i * d);
    }
    return Check("gated norm bwd do", dev_do, host_do) && Check("gated norm bwd dz", dev_dz, host_dz);
}


bool RunConvCase(size_t tokens, size_t channels, size_t taps)
{
    Xorshift rng;
    rng.s = 0x94d049bb133111ebULL;
    std::vector<int64_t> x(tokens * channels), w(taps * channels), exps(channels);
    for (auto& e : x) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : w) e = rng.Next(2 * 95 + 1) - 95;
    for (auto& e : exps) e = rng.Next(3) - 1;
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::ConvSilu(x, tokens, channels, w, taps, exps, dev, error)) {
        std::fprintf(stderr, "device conv failed: %s\n", error.c_str());
        return false;
    }
    std::vector<int64_t> host = deltanet::Conv1dCausalWeighted(x, tokens, channels, w, taps, exps);
    for (auto& e : host) e = intmodel::Silu(e);
    return Check("conv", dev, host);
}

bool RunGatedNormCase(size_t tokens, size_t heads, size_t d)
{
    Xorshift rng;
    rng.s = 0xd1b54a32d192ed03ULL;
    const size_t n = tokens * heads * d;
    std::vector<int64_t> o(n), z(n), gain(d);
    for (auto& e : o) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : z) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : gain) e = rng.Next(2 * ONE);
    std::vector<int64_t> dev;
    std::string error;
    if (!deltanet_gpu::GatedNorm(o, z, gain, tokens, heads, d, dev, error)) {
        std::fprintf(stderr, "device gated norm failed: %s\n", error.c_str());
        return false;
    }
    // The node's row norm, over a tensor view of the gain, then silu(z).
    const apm::Tensor gain_t = GainTensor(gain);
    std::vector<int64_t> host(n);
    for (size_t i = 0; i < tokens * heads; ++i) {
        std::vector<int64_t> row(o.begin() + i * d, o.begin() + (i + 1) * d);
        int64_t rms = 0;
        intmodel::RmsNormRowFwd(row.data(), d, gain_t, rms);
        for (size_t c = 0; c < d; ++c) {
            host[i * d + c] = intmodel::RDiv(row[c] * intmodel::Silu(z[i * d + c]), ONE);
        }
    }
    return Check("gated norm", dev, host);
}

/** A Felixitas-shaped recurrence, timed end to end (copies included). */
void Benchmark()
{
    const size_t T = 128, NK = 8, NV = 32, DK = 128, DV = 128;
    Xorshift rng;
    std::vector<int64_t> q(T * NK * DK), k(T * NK * DK), v(T * NV * DV), alpha(T * NV), beta(T * NV),
        state(NV * DV * DK, 0), o(T * NV * DV, 0);
    for (auto& e : q) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : k) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : v) e = rng.Next(2 * ONE) - ONE;
    for (auto& e : alpha) e = ONE - rng.Next(ONE / 4);
    for (auto& e : beta) e = rng.Next(ONE);
    std::string error;
    // Warm-up, then time.
    deltanet_gpu::DeltaRule(q, k, v, alpha, beta, T, NK, NV, DK, DV, state, o, error);
    const int iters = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        deltanet_gpu::DeltaRule(q, k, v, alpha, beta, T, NK, NV, DK, DV, state, o, error);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("delta rule: %zu tokens, %zu heads, %zu x %zu state: %.2f ms (%.0f tokens/s)\n",
                T, NV, DV, DK, ms, T / (ms / 1000.0));
}

} // namespace

int main()
{
    if (!deltanet_gpu::Available()) {
        std::fprintf(stderr, "no GPU\n");
        return 77;
    }

    // The node's pinned golden: the same literals as deltanet_golden.
    {
        const std::vector<int64_t> q{65536, 0, 32768, -32768, 32768, 16384, 0, 65536};
        const std::vector<int64_t> k{58618, 29309, 0, 0, 0, 53511, 26755, -26755};
        const std::vector<int64_t> v{131072, -65536, 0, 32768, 65536, 65536, -131072, 0,
                                    0, 196608, 65536, -65536, -32768, 0, 131072, 65536};
        const std::vector<int64_t> alpha{65536, 57344, 32768, 49152};
        const std::vector<int64_t> beta{65536, 32768, 21845, 65536};
        const std::vector<int64_t> want_o{58618, -29309, 0, 14655, 14655, 14655, -29309, 0,
                                         19133, -16254, -2229, 7013, 11130, 7786, -28947, -6688};
        const std::vector<int64_t> want_s{58618, 22796, -3257, 3257, -29309, 42112, 28383, -28383,
                                         0, 17837, 8918, -8918, 14655, -12137, -9732, 9732,
                                         21982, -23092, -17041, 17041, 21982, 3664, -3664, 3664,
                                         -43963, 99696, 60838, -60838, 0, 53511, 26755, -26755};
        std::vector<int64_t> state(2 * 4 * 4, 0), o(16, 0);
        std::string error;
        if (!deltanet_gpu::DeltaRule(q, k, v, alpha, beta, 2, 1, 2, 4, 4, state, o, error)) {
            std::fprintf(stderr, "golden case failed: %s\n", error.c_str());
            return 1;
        }
        if (!Check("golden o", o, want_o) || !Check("golden state", state, want_s)) return 1;
    }

    if (!RunCase(5, 2, 4, 8, 8, false)) return 1;
    if (!RunCase(3, 1, 3, 16, 16, true)) return 1;
    if (!RunCase(7, 4, 8, 4, 4, true)) return 1;
    // The register-resident recurrence's template instantiations.
    if (!RunCase(4, 2, 4, 64, 64, true)) return 1;
    if (!RunCase(2, 1, 2, 128, 128, false)) return 1;

    if (!RunBwdCase(2, 1, 2, 4, 4, true)) return 1;
    if (!RunBwdCase(5, 2, 4, 8, 8, false)) return 1;
    if (!RunBwdCase(3, 1, 3, 16, 16, true)) return 1;

    if (!RunNormCase(5, 8)) return 1;
    if (!RunNormCase(3, 32)) return 1;
    if (!RunGatesCase(4, 2)) return 1;
    if (!RunGatesCase(3, 8)) return 1;
    if (!RunConvCase(6, 12, 4)) return 1;
    if (!RunConvCase(4, 8, 2)) return 1;
    if (!RunGatedNormCase(3, 2, 8)) return 1;
    if (!RunGatedNormCase(2, 3, 16)) return 1;
    if (!RunHalfCase()) return 1;
    if (!RunNormBwdCase(5, 8)) return 1;
    if (!RunNormBwdCase(3, 32)) return 1;
    if (!RunConvBwdCase(6, 12, 4)) return 1;
    if (!RunConvBwdCase(4, 8, 2)) return 1;
    if (!RunGatesBwdCase(4, 2)) return 1;
    if (!RunGatesBwdCase(3, 8)) return 1;
    if (!RunGatedNormBwdCase(3, 2, 8)) return 1;
    if (!RunGatedNormBwdCase(2, 3, 16)) return 1;
    if (!RunLinearBwdCase()) return 1;
    if (!RunChainedCase()) return 1;
    if (!RunHalfBwdCase()) return 1;

    Benchmark();

    std::printf("deltanet GPU: ok\n");
    return 0;
}
