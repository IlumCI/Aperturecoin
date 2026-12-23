// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/intmodel.h>

#include <model/deltanet.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>
#include <crypto/matmulpow_ticket_kernel.h>
#include <tinyformat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <thread>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace intmodel {

#if defined(__x86_64__) || defined(__i386__)
static bool HasAvx2()
{
    static const bool has = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2");
    }();
    return has;
}
// 64-bit dot product of int64 vectors whose values fit signed int32. AVX2
// VPMULDQ multiplies the low 32 bits of each 64-bit lane to 64-bit products;
// the integer sums are the scalar definition's, hence bit-identical.
__attribute__((target("avx2"))) static int64_t DotInt64Avx2(const int64_t* a, const int64_t* b, size_t D)
{
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
    size_t d = 0;
    for (; d + 16 <= D; d += 16) {
        s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d))));
        s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d + 4)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d + 4))));
        s2 = _mm256_add_epi64(s2, _mm256_mul_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d + 8)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d + 8))));
        s3 = _mm256_add_epi64(s3, _mm256_mul_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + d + 12)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + d + 12))));
    }
    __m256i sum = _mm256_add_epi64(_mm256_add_epi64(s0, s1), _mm256_add_epi64(s2, s3));
    __m128i h = _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    int64_t tmp[2];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), h);
    int64_t out = tmp[0] + tmp[1];
    for (; d < D; ++d) out += a[d] * b[d];
    return out;
}
// The attention-weighted sum of v rows for one query row: out[d] =
// RDiv(sum_{b<=a} pr[b] * vbase[b * stride + d], ONE). pr and v fit int32.
__attribute__((target("avx2"))) static void PvRowAvx2(const int64_t* pr, const int64_t* vbase, size_t stride,
                                                     size_t a, size_t D, int64_t* out)
{
    size_t d = 0;
    for (; d + 16 <= D; d += 16) {
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
        for (size_t b = 0; b <= a; ++b) {
            const int64_t* vb = vbase + b * stride + d;
            const __m256i p = _mm256_set1_epi64x(pr[b]);
            s0 = _mm256_add_epi64(s0, _mm256_mul_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vb))));
            s1 = _mm256_add_epi64(s1, _mm256_mul_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vb + 4))));
            s2 = _mm256_add_epi64(s2, _mm256_mul_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vb + 8))));
            s3 = _mm256_add_epi64(s3, _mm256_mul_epi32(p, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vb + 12))));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d), s0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d + 4), s1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d + 8), s2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + d + 12), s3);
    }
    for (; d < D; ++d) {
        int64_t sum = 0;
        for (size_t b = 0; b <= a; ++b) sum += pr[b] * vbase[b * stride + d];
        out[d] = sum;
    }
    for (size_t k = 0; k < D; ++k) out[k] = RDiv(out[k], ONE);
}
#else
static bool HasAvx2() { return false; }
#endif


int BitLen(uint64_t x)
{
    int n = 0;
    while (x) {
        ++n;
        x >>= 1;
    }
    return n;
}

namespace {

constexpr int64_t LN2_Q16 = 45426;
constexpr int64_t EPS_Q32 = 4295;
constexpr int64_t EXP_A_Q16 = 23495;
constexpr int64_t EXP_B_Q16 = 88670;
constexpr int64_t EXP_C_Q16 = 22544;
const char* const PROJ[7] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

using Mat = std::vector<int64_t>; // row-major

/**
 * The weight scale of one output channel.
 *
 * The scale is stored as an exponent and the scale is 2^exponent
 * (doc/protocol-model-v3.md): a power of two is a single bit pattern on every
 * hardware, which is what makes the CPU and the GPU agree bitwise.
 */
int64_t WeightScale(const apm::Tensor& s, size_t o)
{
    const int64_t v = s.i64(o);
    // The stored value is the exponent of the Q30 multiplier, so the
    // multiplier is 2^exp << 30.
    //
    // The shift is by (exp + 30), never by a negative number: `1 << -20` is
    // undefined behaviour in C++, and on the hardware it shifts the other way,
    // which is how a negative exponent used to turn into a zero multiplier
    // and silently zero out the channels that had one.
    const int64_t e = v + WS_SHIFT;
    if (e < 0 || e > 62) return 0;
    return int64_t{1} << e;
}

void RmsNormRow(int64_t* x, size_t d, const apm::Tensor& g)
{
    int64_t mx = 0;
    for (size_t c = 0; c < d; ++c) mx = std::max(mx, x[c] < 0 ? -x[c] : x[c]);
    const int shift = std::max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (size_t c = 0; c < d; ++c) {
        const int64_t xs = x[c] >> shift;
        ss += xs * xs;
    }
    const int64_t mean = ss / static_cast<int64_t>(d);
    int64_t rms = ISqrt(mean + (EPS_Q32 >> std::min(2 * shift, 62)));
    rms = std::max<int64_t>(rms, 1) << shift;
    for (size_t c = 0; c < d; ++c) x[c] = RDiv(x[c] * g.i64(c), rms);
}


/** The linear-attention layer's forward cache (Gated DeltaNet). */
struct LinearCache {
    std::vector<int64_t> q, k, v, z;    //!< post conv, silu and norm
    std::vector<int64_t> conv;          //!< the conv's output before the silu: T x CH
    std::vector<int64_t> beta, alpha;   //!< T x NV
    std::vector<int64_t> sp, a_arg;     //!< softplus(a + dt) and its argument: T x NV
    std::vector<int64_t> o;             //!< the delta rule's output: T x NV*DV
    std::vector<int64_t> on_rms;        //!< the output norm's rms: T * NV
    std::vector<int64_t> q_den, k_den;  //!< the L2 denominators: T * NK
    std::vector<int64_t> y;             //!< the gated norm's output: T x VD
    std::vector<int8_t> qp_q, kp_q, vp_q, zp_q, bp_q, ap_q, o_q;
    std::vector<int64_t> qp_m, kp_m, vp_m, zp_m, bp_m, ap_m, o_m;
};

/**
 * The Gated DeltaNet block, after the projections and before the output
 * projection: the conv, the norms, the gates, the delta rule and the z-gated
 * norm. Shared by the inference forward (IntModel::LinearAttention) and the
 * training forward (LayerFwd), so the two cannot disagree; `cache` is null on
 * the inference path.
 */
void DeltaNetCore(const apm::Model& model, const std::string& p, size_t T,
                  const Mat& qp, const Mat& kp, const Mat& vp, const Mat& zp,
                  const Mat& bp, const Mat& ap, Mat& out, LinearCache* cache)
{
    const apm::Config& c = model.GetConfig();
    const size_t NK = c.linear_attention_k_heads, NV = c.linear_attention_v_heads;
    const size_t DK = c.linear_attention_key_dim, DV = c.linear_attention_value_dim;
    const size_t KW = c.linear_attention_conv_kernel;
    const size_t KD = NK * DK, VD = NV * DV, CH = 2 * KD + VD;

    // The causal conv over [q, k, v], with the weight's per-channel exponent.
    Mat mixed(T * CH);
    for (size_t t = 0; t < T; ++t) {
        for (size_t ch = 0; ch < CH; ++ch) {
            mixed[t * CH + ch] = ch < KD ? qp[t * KD + ch]
                                 : ch < 2 * KD ? kp[t * KD + ch - KD]
                                               : vp[t * VD + ch - 2 * KD];
        }
    }
    const apm::Tensor& cw = *model.Get(p + "conv.q");
    const apm::Tensor& cs = *model.Get(p + "conv.s");
    std::vector<int64_t> w_counts(CH * KW), exponents(CH);
    for (size_t i = 0; i < w_counts.size(); ++i) w_counts[i] = cw.i8()[i];
    for (size_t ch = 0; ch < CH; ++ch) exponents[ch] = cs.i64(ch);
    Mat conv = deltanet::Conv1dCausalWeighted(mixed, T, CH, w_counts, KW, exponents);
    if (cache) cache->conv = conv;
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = Silu(conv[i]);

    // q and k are L2-normalized per k head; v is taken as it is.
    Mat q(T * KD), k(T * KD), v(T * VD);
    if (cache) {
        cache->q_den.assign(T * NK, 0);
        cache->k_den.assign(T * NK, 0);
    }
    for (size_t t = 0; t < T; ++t) {
        for (size_t kh = 0; kh < NK; ++kh) {
            std::vector<int64_t> qr(&conv[t * CH + kh * DK], &conv[t * CH + (kh + 1) * DK]);
            const int64_t qden = deltanet::L2Norm(qr);
            if (cache) cache->q_den[t * NK + kh] = qden;
            std::copy(qr.begin(), qr.end(), &q[t * KD + kh * DK]);
            std::vector<int64_t> kr(&conv[t * CH + KD + kh * DK], &conv[t * CH + KD + (kh + 1) * DK]);
            const int64_t kden = deltanet::L2Norm(kr);
            if (cache) cache->k_den[t * NK + kh] = kden;
            std::copy(kr.begin(), kr.end(), &k[t * KD + kh * DK]);
        }
        for (size_t d = 0; d < VD; ++d) v[t * VD + d] = conv[t * CH + 2 * KD + d];
    }

    // The gates: beta is a sigmoid, and alpha is exp(-A softplus(a + dt))
    // with A >= 0, so the exponent is non-positive and IExpNeg is exact.
    const apm::Tensor& dt = *model.Get(p + "dt_bias");
    const apm::Tensor& as = *model.Get(p + "a_scale");
    Mat alpha(T * NV), beta(T * NV);
    if (cache) {
        cache->sp.assign(T * NV, 0);
        cache->a_arg.assign(T * NV, 0);
    }
    for (size_t t = 0; t < T; ++t) {
        for (size_t hh = 0; hh < NV; ++hh) {
            beta[t * NV + hh] = Sigmoid(bp[t * NV + hh]);
            const int64_t arg = ap[t * NV + hh] + dt.i64(hh);
            const int64_t sp = deltanet::Softplus(arg);
            if (cache) {
                cache->a_arg[t * NV + hh] = arg;
                cache->sp[t * NV + hh] = sp;
            }
            alpha[t * NV + hh] = IExpNeg(RDiv(as.i64(hh) * sp, ONE));
        }
    }
    if (cache) {
        cache->q = q;
        cache->k = k;
        cache->v = v;
        cache->z = zp;
        cache->alpha = alpha;
        cache->beta = beta;
    }

    // The delta rule, then the z-gated norm.
    std::vector<int64_t> state(NV * DV * DK, 0), o;
    deltanet::DeltaRule(q, k, v, alpha, beta, T, NK, NV, DK, DV, state, o);
    if (cache) cache->o = o;
    out.assign(T * VD, 0);
    const apm::Tensor& gain = *model.Get(p + "norm");
    if (cache) cache->on_rms.assign(T * NV, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t hh = 0; hh < NV; ++hh) {
            std::vector<int64_t> orow(&o[(t * NV + hh) * DV], &o[(t * NV + hh + 1) * DV]);
            if (cache) {
                RmsNormRowFwd(orow.data(), DV, gain, cache->on_rms[t * NV + hh]);
            } else {
                RmsNormRow(orow.data(), DV, gain);
            }
            for (size_t d = 0; d < DV; ++d) {
                out[t * VD + hh * DV + d] = RDiv(orow[d] * Silu(zp[t * VD + hh * DV + d]), ONE);
            }
        }
    }
    if (cache) cache->y = out;
}

} // namespace

void RmsNormRowBwd(const int64_t* dy, const int64_t* x, const apm::Tensor& g, size_t d, int64_t rms, int64_t* dx)
{
    // S = sum_i dy_i x_i g_i, in Q32. The product is rounded to Q16 first so
    // that the sum cannot overflow.
    int64_t s = 0;
    for (size_t i = 0; i < d; ++i) s += RDiv(dy[i] * x[i], ONE) * g.i64(i);
    const int64_t b = RDiv(s, rms * static_cast<int64_t>(d));
    for (size_t i = 0; i < d; ++i) {
        const int64_t gi = g.i64(i);
        const int64_t term1 = RDiv(dy[i] * gi, rms);
        const int64_t a = RDiv(RDiv(x[i] * gi, rms) * ONE, rms);
        dx[i] = term1 - RDiv(a * b, ONE);
    }
}

int64_t SiluBwd(int64_t dy, int64_t x)
{
    const int64_t s = Sigmoid(x);
    const int64_t xs = RDiv(x * s, ONE);
    const int64_t term = s + RDiv(xs * (ONE - s), ONE);
    return RDiv(dy * term, ONE);
}

void RmsNormRowFwd(int64_t* x, size_t d, const apm::Tensor& g, int64_t& rms_out)
{
    int64_t mx = 0;
    for (size_t c = 0; c < d; ++c) mx = std::max(mx, x[c] < 0 ? -x[c] : x[c]);
    const int shift = std::max(BitLen(static_cast<uint64_t>(mx)) - 24, 0);
    int64_t ss = 0;
    for (size_t c = 0; c < d; ++c) {
        const int64_t xs = x[c] >> shift;
        ss += xs * xs;
    }
    const int64_t mean = ss / static_cast<int64_t>(d);
    int64_t rms = ISqrt(mean + (EPS_Q32 >> std::min(2 * shift, 62)));
    rms = std::max<int64_t>(rms, 1) << shift;
    for (size_t c = 0; c < d; ++c) x[c] = RDiv(x[c] * g.i64(c), rms);
    rms_out = rms;
}

/**
 * The floor square root, by the digit-by-digit method: the profile has no
 * floating point, so the seed cannot come from std::sqrt. The previous
 * version seeded a double and corrected it, which agreed with the Python
 * reference only because both used the same libm - a coincidence with an
 * expiry date.
 */
int64_t ISqrt(int64_t n)
{
    if (n <= 0) return 0;
    uint64_t x = static_cast<uint64_t>(n);
    uint64_t r = 0;
    uint64_t bit = uint64_t{1} << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return static_cast<int64_t>(r);
}

/**
 * The attention scale: round(ONE / sqrt(head_dim)), in integers.
 *
 * ONE / sqrt(D) is round(sqrt(ONE^2 / D)), so the integer square root gives
 * the floor and one comparison against D * (2r + 1)^2 <= 4 * ONE^2 says
 * whether the remainder reaches a half.
 */
int64_t AttentionScale(uint32_t head_dim)
{
    const int64_t d = static_cast<int64_t>(head_dim);
    if (d <= 0) return 0;
    const int64_t r = ISqrt((ONE * ONE) / d);
    const int64_t twice = 2 * r + 1;
    if (d * twice * twice <= 4 * ONE * ONE) return r + 1;
    return r;
}

int64_t IExpNeg(int64_t z)
{
    const int64_t k = FloorDiv(-z, LN2_Q16);
    if (k >= 62) return 0;
    const int64_t p = z + k * LN2_Q16;
    const int64_t t = p + EXP_B_Q16;
    const int64_t poly = RDiv(EXP_A_Q16 * RDiv(t * t, ONE), ONE) + EXP_C_Q16;
    return poly >> k;
}

int64_t Sigmoid(int64_t x)
{
    const int64_t e = IExpNeg(x < 0 ? x : -x);
    const int64_t s = RDiv(ONE * ONE, ONE + e);
    return x >= 0 ? s : ONE - s;
}

int64_t Silu(int64_t x) { return RDiv(x * Sigmoid(x), ONE); }

uint32_t IntModel::OpsInLayer(const apm::Config& c, uint32_t l)
{
    // The attention half: four matmuls for a softmax layer (five with the
    // output gate: q, the gate, k, v and the output), seven for the
    // linear-attention one (q, k, v, z, b, a and the output).
    const uint32_t attn = c.IsLinearLayer(l) ? 7 : (c.attention_output_gate ? 5 : 4);
    if (c.num_experts <= 1) return attn + 3;
    uint32_t n = attn + 1 + 3 * c.num_experts;
    if (c.shared_expert_intermediate_size > 0) n += c.shared_expert_gate ? 4 : 3;
    return n;
}

uint16_t IntModel::LayerOpBase(const apm::Config& c, uint32_t l)
{
    uint32_t n = 0;
    for (uint32_t i = 0; i < l; ++i) n += OpsInLayer(c, i);
    return static_cast<uint16_t>(n);
}

uint32_t IntModel::OpsPerLayer(const apm::Config& c)
{
    return OpsInLayer(c, 0);
}

bool IntModel::Init(std::unique_ptr<apm::Model> model, std::string& error)
{
    m_model = std::move(model);
    const apm::Config& c = m_model->GetConfig();
    // The profile has per-tensor activation scales and power-of-two weight
    // scales (doc/protocol-model-v3.md), and a node that does not understand
    // it must refuse the file rather than compute the wrong answer.
    if (c.profile != PROFILE_V1 || c.arch != ARCH_DECODE || c.pooling != POOL_DECODE || c.qmax != QMAX) {
        error = "unsupported model profile/arch";
        return false;
    }
    if (c.num_attention_heads == 0 || c.num_key_value_heads == 0 || c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.head_dim % 2 != 0 || c.max_positions == 0) {
        error = "bad model config";
        return false;
    }
    if (c.linear_attention_period > 1 &&
        (c.linear_attention_k_heads == 0 || c.linear_attention_v_heads == 0 ||
         c.linear_attention_v_heads % c.linear_attention_k_heads != 0 ||
         c.linear_attention_key_dim == 0 || c.linear_attention_value_dim == 0 ||
         c.linear_attention_conv_kernel == 0)) {
        error = "bad linear-attention config";
        return false;
    }
    m_ops.clear();
    m_scales.clear();
    m_trainable.clear();
    const uint32_t H = c.hidden_size, FF = c.intermediate_size, QD = c.num_attention_heads * c.head_dim,
                   KD = c.num_key_value_heads * c.head_dim;
    const bool moe = c.num_experts > 1;
    if (moe && (c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.num_experts || c.moe_intermediate_size == 0)) {
        error = "bad mixture-of-experts config";
        return false;
    }
    if (!moe && FF == 0) {
        error = "bad model config";
        return false;
    }
    // One weight matrix: its tensors, its op, its scale, and the trainable
    // view a round edits. The op index is the order they are added in, which
    // is exactly LayerOpBase's layout.
    auto add_matrix = [&](const std::string& base, uint32_t d_in, uint32_t d_out) -> bool {
        const apm::Tensor* q = m_model->Get(base + ".q");
        const apm::Tensor* s = m_model->Get(base + ".s");
        if (!q || !s || q->dtype != "int8" || s->dtype != "int64" || q->shape.size() != 2 ||
            q->shape[0] != d_out || q->shape[1] != d_in || s->shape[0] != d_out || d_in % GROUP != 0) {
            error = "bad tensor " + base;
            return false;
        }
        m_ops.push_back(matmulpow_ticket::Op{d_in, d_out, q->i8()});
        m_scales.push_back(s);
        {
            Matrix t;
            t.name = base;
            t.rows = d_out;
            t.cols = d_in;
            t.w = const_cast<int8_t*>(q->i8());
            t.scale = reinterpret_cast<int64_t*>(m_model->MutableData(*s));
            m_trainable.push_back(std::move(t));
        }
        // The weight scale's exponent has to be inside the range the
        // arithmetic can represent: the multiplier is 2^(exp + 30), the
        // accumulator is at most GROUP * QMAX^2, and their product has to
        // stay inside int64.
        for (uint32_t o = 0; o < s->shape[0]; ++o) {
            const int64_t e = s->i64(o);
            if (e < EXP_MIN || e > EXP_MAX) {
                error = strprintf("weight scale exponent %d out of range in %s", e, base);
                return false;
            }
        }
        return true;
    };
    for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        const std::string p = strprintf("layers.%u.", l);
        if (c.IsLinearLayer(l)) {
            const uint32_t KD = c.linear_attention_k_heads * c.linear_attention_key_dim;
            const uint32_t VD = c.linear_attention_v_heads * c.linear_attention_value_dim;
            if (!add_matrix(p + "q_proj", H, KD) || !add_matrix(p + "k_proj", H, KD) ||
                !add_matrix(p + "v_proj", H, VD) || !add_matrix(p + "z_proj", H, VD) ||
                !add_matrix(p + "b_proj", H, c.linear_attention_v_heads) ||
                !add_matrix(p + "a_proj", H, c.linear_attention_v_heads) ||
                !add_matrix(p + "o_proj", VD, H)) return false;
            // The linear layer's non-matmul tensors: the conv's weights and
            // per-channel exponents, the gate's bias and scale, and the
            // output norm's gain.
            const size_t CH = 2 * KD + VD;
            const apm::Tensor* cw = m_model->Get(p + "conv.q");
            const apm::Tensor* cs = m_model->Get(p + "conv.s");
            const apm::Tensor* dtb = m_model->Get(p + "dt_bias");
            const apm::Tensor* asc = m_model->Get(p + "a_scale");
            const apm::Tensor* ng = m_model->Get(p + "norm");
            if (!cw || !cs || !dtb || !asc || !ng || cw->dtype != "int8" || cs->dtype != "int64" ||
                cw->shape.size() != 2 || cw->shape[0] != c.linear_attention_conv_kernel ||
                cw->shape[1] != CH || cs->shape[0] != CH || dtb->shape[0] != c.linear_attention_v_heads ||
                asc->shape[0] != c.linear_attention_v_heads || ng->shape[0] != c.linear_attention_value_dim) {
                error = "bad linear-attention tensors in " + p;
                return false;
            }
            for (uint32_t ch = 0; ch < CH; ++ch) {
                const int64_t e = cs->i64(ch);
                if (e < EXP_MIN || e > EXP_MAX) {
                    error = strprintf("conv scale exponent %d out of range in %s", e, p + "conv");
                    return false;
                }
            }
        } else {
            if (!add_matrix(p + "q_proj", H, QD)) return false;
            if (c.attention_output_gate && !add_matrix(p + "attn_gate", H, QD)) return false;
            if (!add_matrix(p + "k_proj", H, KD) || !add_matrix(p + "v_proj", H, KD) ||
                !add_matrix(p + "o_proj", QD, H)) return false;
        }
        if (!moe) {
            if (!add_matrix(p + "gate_proj", H, FF) || !add_matrix(p + "up_proj", H, FF) ||
                !add_matrix(p + "down_proj", FF, H)) return false;
        } else {
            if (!add_matrix(p + "router", H, c.num_experts)) return false;
            for (uint32_t e = 0; e < c.num_experts; ++e) {
                const std::string q = strprintf("%sexperts.%u.", p, e);
                if (!add_matrix(q + "gate_proj", H, c.moe_intermediate_size) ||
                    !add_matrix(q + "up_proj", H, c.moe_intermediate_size) ||
                    !add_matrix(q + "down_proj", c.moe_intermediate_size, H)) return false;
            }
            // The shared expert runs on every token beside the routed ones,
            // and its gate (when there is one) weighs it per token.
            if (c.shared_expert_intermediate_size > 0) {
                const uint32_t SEF = c.shared_expert_intermediate_size;
                if (c.shared_expert_gate && !add_matrix(p + "shared_gate", H, 1)) return false;
                if (!add_matrix(p + "shared_expert.gate_proj", H, SEF) ||
                    !add_matrix(p + "shared_expert.up_proj", H, SEF) ||
                    !add_matrix(p + "shared_expert.down_proj", SEF, H)) return false;
            }
        }
    }
    // The op index is a u16 in the trace and in the header's ticket, so a
    // model with more matmuls than it can name is refused rather than
    // wrapped into another op's index.
    if (m_ops.size() > std::numeric_limits<uint16_t>::max()) {
        error = "the model has more weight matmuls than the op index can name";
        return false;
    }
    if (c.qk_norm) {
        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            const std::string p = strprintf("layers.%u.", l);
            if (!c.IsLinearLayer(l) && (!m_model->Get(p + "q_norm") || !m_model->Get(p + "k_norm"))) {
                error = "missing tensor " + p + "q_norm";
                return false;
            }
        }
    }
    for (const char* name : {"embed.q", "embed.s", "norm", "rope.cos", "rope.sin"}) {
        if (!m_model->Get(name)) {
            error = std::string("missing tensor ") + name;
            return false;
        }
    }
    // The decoder head.
    m_head.reset();
    {
        const apm::Tensor* w = m_model->Get("lm_head.weight");
        const apm::Tensor* sc = m_model->Get("lm_head.scale");
        if (!w || !sc || w->dtype != "int8" || sc->dtype != "int64" || w->shape.size() != 2 ||
            w->shape[0] != c.vocab_size || w->shape[1] != c.hidden_size || c.hidden_size % GROUP != 0) {
            error = "bad tensor lm_head";
            return false;
        }
        m_head = std::make_unique<Head>();
        m_head->op = matmulpow_ticket::Op{c.hidden_size, c.vocab_size, w->i8()};
        m_head->scale = sc;
        {
            Matrix t;
            t.name = "lm_head";
            t.rows = c.vocab_size;
            t.cols = c.hidden_size;
            t.w = const_cast<int8_t*>(w->i8());
            t.scale = reinterpret_cast<int64_t*>(m_model->MutableData(*sc));
            m_trainable.push_back(std::move(t));
        }
        for (uint32_t o = 0; o < sc->shape[0]; ++o) {
            const int64_t e = sc->i64(o);
            if (e < EXP_MIN || e > EXP_MAX) {
                error = strprintf("weight scale exponent %d out of range in lm_head", e);
                return false;
            }
        }
    }
    m_isq = AttentionScale(c.head_dim);
    return true;
}

std::vector<uint32_t> IntModel::TokenizeBytes(const std::string& text) const
{
    std::vector<uint32_t> ids;
    for (unsigned char ch : text) ids.push_back(ch);
    ids.push_back(Config().eos_token_id);
    return ids;
}

bool IntModel::ValidInput(const std::vector<uint32_t>& ids) const
{
    const apm::Config& c = Config();
    if (ids.empty() || ids.size() > c.max_positions) return false;
    for (uint32_t id : ids) {
        if (id >= c.vocab_size) return false;
    }
    return true;
}

std::vector<int64_t> IntModel::Tokens(const std::vector<uint32_t>& ids) const
{
    const apm::Config& c = Config();
    const size_t T = ids.size(), H = c.hidden_size;
    const apm::Tensor& eq = *m_model->Get("embed.q");
    const apm::Tensor& es = *m_model->Get("embed.s");
    Mat x(T * H);
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < H; ++k)
            x[t * H + k] = RDiv(int64_t{eq.i8()[static_cast<size_t>(ids[t]) * H + k]} * es.i64(ids[t]), int64_t{1} << (WS_SHIFT - FRAC));

    return x;
}

/** Run fn(0..n-1) on up to GetGemmThreads() threads (the -par budget). */
static void ParallelFor(size_t n, const std::function<void(size_t)>& fn)
{
    const size_t threads = std::min<size_t>(matmulpow_ticket::GetGemmThreads(), n);
    if (threads <= 1) {
        for (size_t k = 0; k < n; ++k) fn(k);
        return;
    }
    std::atomic<size_t> next{0};
    auto worker = [&] {
        for (size_t k = next++; k < n; k = next++) fn(k);
    };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < threads; ++t) pool.emplace_back(worker);
    worker();
    for (std::thread& th : pool) th.join();
}

std::vector<int64_t> IntModel::LinearOp(uint16_t op, const std::vector<int64_t>& in, size_t T,
                                         std::vector<int8_t>* q_out, matmulpow_ticket::Backend backend) const
{
    const matmulpow_ticket::Op& od = m_ops[op];
    const apm::Tensor& ws = *m_scales[op];
    const size_t din = od.d_in, dout = od.d_out, ng = din / GROUP;
    std::vector<int8_t> q(T * din);
    std::vector<int64_t> m(T * ng);
    for (size_t t = 0; t < T; ++t) {
        // The activation scale is per tensor: one scale for the whole input
        // row (doc/protocol-model-v3.md). The accumulator is still per group -
        // the ticket geometry requires it - but the scale that dequantizes
        // the groups is the row's one scale, so the result does not depend on
        // how the matmul was dispatched.
        int64_t mx = 0;
        for (size_t k = 0; k < din; ++k) {
            const int64_t v = in[t * din + k];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        const int64_t safe = mx == 0 ? 1 : mx;
        for (size_t k = 0; k < din; ++k)
            q[t * din + k] = static_cast<int8_t>(RDiv(in[t * din + k] * QMAX, safe));
        for (size_t g = 0; g < ng; ++g) m[t * ng + g] = mx;
    }
    // Exact per-group int8 products (SIMD kernel, bit-identical to the scalar definition).
    std::vector<int32_t> accs(T * dout * ng);
    if (m_products) {
        m_products(q.data(), od.w, T, din, dout, accs.data());
    } else {
        matmulpow_ticket::GemmGroups(backend, q.data(), od.w, T, din, dout, accs.data());
    }
    std::vector<int64_t> out(T * dout, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t o = 0; o < dout; ++o) {
            const int64_t s = WeightScale(ws, o);
            int64_t y = 0;
            for (size_t g = 0; g < ng; ++g) {
                const int64_t tt = RDiv(int64_t{accs[(t * dout + o) * ng + g]} * s, int64_t{1} << WS_SHIFT);
                y += RDiv(tt * m[t * ng + g], QMAX);
            }
            out[t * dout + o] = y;
        }
    }
    if (q_out) *q_out = std::move(q);
    return out;
}

std::vector<int64_t> IntModel::WeightMultipliers(uint16_t op) const
{
    const apm::Tensor& ws = *m_scales[op];
    std::vector<int64_t> out(ws.shape[0]);
    for (size_t o = 0; o < out.size(); ++o) out[o] = WeightScale(ws, o);
    return out;
}

/**
 * The experts a token's router scores choose: the top k, ties to the smaller
 * index (the choice has to be a function), and the softmax over the chosen
 * scores as the mixing weights. Shared by inference and training so the two
 * cannot pick differently.
 */
void ChooseExperts(const std::vector<int64_t>& scores, size_t E, size_t K,
                   std::vector<uint32_t>& chosen, std::vector<int64_t>& weights)
{
    std::vector<uint32_t> order(E);
    for (uint32_t e = 0; e < E; ++e) order[e] = e;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const int64_t sa = scores[a], sb = scores[b];
        return sa != sb ? sa > sb : a < b;
    });
    order.resize(K);
    int64_t mx = INT64_MIN;
    for (uint32_t e : order) mx = std::max(mx, scores[e]);
    int64_t tot = 0;
    weights.assign(K, 0);
    for (size_t j = 0; j < K; ++j) {
        weights[j] = IExpNeg(scores[order[j]] - mx);
        tot += weights[j];
    }
    for (size_t j = 0; j < K; ++j) weights[j] = RDiv(weights[j] * ONE, tot);
    chosen = std::move(order);
}

void IntModel::Layer(uint32_t l, std::vector<int64_t>& x, size_t T, std::vector<OpTrace>* trace,
                      std::vector<std::vector<int64_t>>* op_inputs) const
{
    const apm::Config& c = Config();
    const size_t H = c.hidden_size, NH = c.num_attention_heads, KV = c.num_key_value_heads, D = c.head_dim;
    auto linear = [&](const Mat& in, size_t din, uint16_t op) {
        std::vector<int8_t> q;
        // The rows are the input's, not the sequence's: an expert runs on the
        // tokens routed to it, which are fewer.
        const size_t rows = in.size() / din;
        Mat out = LinearOp(op, in, rows, &q);
        if (trace) trace->push_back(OpTrace{op, static_cast<unsigned int>(rows), static_cast<unsigned int>(din), std::move(q)});
        // The activations the op consumed, for a harness that replays the
        // matmul on another piece of hardware.
        if (op_inputs) op_inputs->push_back(in);
        return out;
    };

    const apm::Tensor& rc = *m_model->Get("rope.cos");
    const apm::Tensor& rs = *m_model->Get("rope.sin");
    const size_t half = D / 2;
    auto rope_norm = [&](Mat& v, size_t heads, const apm::Tensor* g) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < heads; ++h) {
                int64_t* row = &v[(t * heads + h) * D];
                if (g) RmsNormRow(row, D, *g);
                std::vector<int64_t> r(D);
                for (size_t f = 0; f < half; ++f) {
                    const int64_t cs = rc.i64(t * half + f), sn = rs.i64(t * half + f);
                    r[f] = RDiv(row[f] * cs - row[f + half] * sn, ONE);
                    r[f + half] = RDiv(row[f + half] * cs + row[f] * sn, ONE);
                }
                std::copy(r.begin(), r.end(), row);
            }
        }
    };

    const std::string p = strprintf("layers.%u.", l);
    const uint16_t op0 = IntModel::LayerOpBase(c, l);
    Mat h = x;
    for (size_t t = 0; t < T; ++t) RmsNormRow(&h[t * H], H, *m_model->Get(p + "input_norm"));
    if (c.IsLinearLayer(l)) {
        LinearAttention(l, h, T, op0, x, trace, op_inputs);
    } else {
    const uint16_t k_op = c.attention_output_gate ? 2 : 1;
    Mat q = linear(h, H, op0 + 0);
    Mat attn_gate;
    if (c.attention_output_gate) attn_gate = linear(h, H, op0 + 1);
    Mat k = linear(h, H, op0 + k_op), v = linear(h, H, op0 + k_op + 1);
    rope_norm(q, NH, c.qk_norm ? m_model->Get(p + "q_norm") : nullptr);
    rope_norm(k, KV, c.qk_norm ? m_model->Get(p + "k_norm") : nullptr);
    Mat att(T * NH * D, 0);
    // Heads are independent and write disjoint parts of att: run them in
    // parallel (bit-identical to the sequential order).
    ParallelFor(NH, [&](size_t hh) {
        std::vector<int64_t> sc(T), pr(T);
        const size_t kv = hh / (NH / KV);
        for (size_t a = 0; a < T; ++a) {
            int64_t mx = INT64_MIN;
            for (size_t b = 0; b <= a; ++b) {
                int64_t dot = 0;
                for (size_t d = 0; d < D; ++d) dot += q[(a * NH + hh) * D + d] * k[(b * KV + kv) * D + d];
                sc[b] = RDiv(RDiv(dot, ONE) * m_isq, ONE);
                mx = std::max(mx, sc[b]);
            }
            int64_t tot = 0;
            for (size_t b = 0; b <= a; ++b) {
                pr[b] = IExpNeg(sc[b] - mx);
                tot += pr[b];
            }
            for (size_t b = 0; b <= a; ++b) pr[b] = RDiv(pr[b] * ONE, tot);
            for (size_t d = 0; d < D; ++d) {
                int64_t acc = 0;
                for (size_t b = 0; b <= a; ++b) acc += pr[b] * v[(b * KV + kv) * D + d];
                att[(a * NH + hh) * D + d] = RDiv(acc, ONE);
            }
        }
    });
    if (c.attention_output_gate) {
        for (size_t i = 0; i < att.size(); ++i) att[i] = RDiv(att[i] * Sigmoid(attn_gate[i]), ONE);
    }
    const Mat o = linear(att, NH * D, op0 + k_op + 2);
    for (size_t z = 0; z < x.size(); ++z) x[z] += o[z];
    }
    h = x;
    for (size_t t = 0; t < T; ++t) RmsNormRow(&h[t * H], H, *m_model->Get(p + "post_norm"));
    // The feed-forward block's ops follow the attention half's, and the half
    // has a different width per layer kind.
    const uint16_t ffn0 = static_cast<uint16_t>(
        op0 + (c.IsLinearLayer(l) ? 7 : (c.attention_output_gate ? 5 : 4)));
    if (!IsMoE()) {
        const size_t FF = c.intermediate_size;
        Mat g = linear(h, H, ffn0 + 0);
        const Mat u = linear(h, H, ffn0 + 1);
        for (size_t z = 0; z < g.size(); ++z) g[z] = RDiv(Silu(g[z]) * u[z], ONE);
        const Mat dn = linear(g, FF, ffn0 + 2);
        for (size_t z = 0; z < x.size(); ++z) x[z] += dn[z];
        return;
    }

    // The mixture of experts: the router chooses k experts per token, and each
    // expert runs once over the tokens routed to it - so an expert's matmul
    // has the real rows, not a padded one-token-at-a-time pass.
    const uint32_t E = c.num_experts, K = c.num_experts_per_tok;
    const size_t EF = c.moe_intermediate_size;
    const Mat router = linear(h, H, ffn0); // T x E
    std::vector<std::vector<uint32_t>> chosen(T);
    std::vector<std::vector<int64_t>> weight(T);
    for (size_t t = 0; t < T; ++t) {
        const std::vector<int64_t> scores(router.begin() + t * E, router.begin() + (t + 1) * E);
        ChooseExperts(scores, E, K, chosen[t], weight[t]);
    }
    Mat out(T * H, 0);
    for (uint32_t e = 0; e < E; ++e) {
        std::vector<size_t> tokens;
        for (size_t t = 0; t < T; ++t)
            for (size_t j = 0; j < K; ++j)
                if (chosen[t][j] == e) tokens.push_back(t);
        if (tokens.empty()) continue;
        Mat gin(tokens.size() * H);
        for (size_t i = 0; i < tokens.size(); ++i)
            std::copy(&h[tokens[i] * H], &h[tokens[i] * H] + H, &gin[i * H]);
        const uint16_t ebase = static_cast<uint16_t>(ffn0 + 1 + 3 * e);
        Mat g = linear(gin, H, ebase + 0);
        const Mat u = linear(gin, H, ebase + 1);
        for (size_t z = 0; z < g.size(); ++z) g[z] = RDiv(Silu(g[z]) * u[z], ONE);
        const Mat dn = linear(g, EF, ebase + 2);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const size_t t = tokens[i];
            int64_t w = 0;
            for (size_t j = 0; j < K; ++j)
                if (chosen[t][j] == e) w = weight[t][j];
            for (size_t z = 0; z < H; ++z) out[t * H + z] += RDiv(dn[i * H + z] * w, ONE);
        }
    }
    if (c.shared_expert_intermediate_size > 0) {
        // The shared expert: a dense MLP on every token, weighted per token by
        // its gate when the checkpoint has one.
        const size_t SEF = c.shared_expert_intermediate_size;
        uint16_t sbase = static_cast<uint16_t>(ffn0 + 1 + 3 * E);
        std::vector<int64_t> gate_weight(T, ONE);
        if (c.shared_expert_gate) {
            const Mat gs = linear(h, H, sbase++);
            for (size_t t = 0; t < T; ++t) gate_weight[t] = Sigmoid(gs[t]);
        }
        Mat sg = linear(h, H, sbase + 0);
        const Mat su = linear(h, H, sbase + 1);
        for (size_t z = 0; z < sg.size(); ++z) sg[z] = RDiv(Silu(sg[z]) * su[z], ONE);
        const Mat sd = linear(sg, SEF, sbase + 2);
        for (size_t t = 0; t < T; ++t)
            for (size_t z = 0; z < H; ++z) out[t * H + z] += RDiv(sd[t * H + z] * gate_weight[t], ONE);
    }
    for (size_t z = 0; z < x.size(); ++z) x[z] += out[z];
}

void IntModel::LinearAttention(uint32_t l, const Mat& h, size_t T, uint16_t op0, Mat& x,
                               std::vector<OpTrace>* trace,
                               std::vector<std::vector<int64_t>>* op_inputs) const
{
    const apm::Config& c = Config();
    const size_t H = c.hidden_size;
    const size_t VD = c.linear_attention_v_heads * c.linear_attention_value_dim;
    const std::string p = strprintf("layers.%u.", l);
    auto linear = [&](const Mat& in, size_t din, uint16_t op) {
        std::vector<int8_t> q;
        const size_t rows = in.size() / din;
        Mat out = LinearOp(op, in, rows, &q);
        if (trace) trace->push_back(OpTrace{op, static_cast<unsigned int>(rows), static_cast<unsigned int>(din), std::move(q)});
        if (op_inputs) op_inputs->push_back(in);
        return out;
    };

    // The projections. The seven are the layer's whole weight-matmul set, in
    // the order the ops were registered, so a hybrid stack keeps one op
    // layout (doc/protocol-model-v3.md).
    const Mat qp = linear(h, H, op0 + 0);
    const Mat kp = linear(h, H, op0 + 1);
    const Mat vp = linear(h, H, op0 + 2);
    const Mat zp = linear(h, H, op0 + 3);
    const Mat bp = linear(h, H, op0 + 4);
    const Mat ap = linear(h, H, op0 + 5);
    Mat flat;
    DeltaNetCore(*m_model, p, T, qp, kp, vp, zp, bp, ap, flat, nullptr);
    const Mat o = linear(flat, VD, op0 + 6);
    for (size_t z = 0; z < x.size(); ++z) x[z] += o[z];
}

void IntModel::LinearAttentionForward(uint32_t l, Mat& x, size_t T) const
{
    const apm::Config& c = Config();
    const size_t H = c.hidden_size;
    const std::string p = strprintf("layers.%u.", l);
    Mat h = x;
    for (size_t t = 0; t < T; ++t) RmsNormRow(&h[t * H], H, *m_model->Get(p + "input_norm"));
    LinearAttention(l, h, T, IntModel::LayerOpBase(c, l), x, nullptr, nullptr);
}

std::vector<int64_t> IntModel::Logits(std::vector<int64_t> x, size_t T) const
{
    if (!m_head) return {};
    const apm::Config& c = Config();
    const size_t H = c.hidden_size, V = c.vocab_size, ng = H / GROUP;
    // The last token's hidden state, normalized. There is no pooling and no
    // max-abs scaling under the decoder profile: the head consumes the
    // normalized hidden state.
    RmsNormRow(&x[(T - 1) * H], H, *m_model->Get("norm"));
    // (The caller has already run the layers; x is the hidden state.)
    // The same quantization rule as every other weight matmul: group the input
    // row into groups of 256 channels, quantize each group to int8 against its
    // max |x|, and dequantize per group. The head is not ticket-eligible in
    // this cut (doc/protocol-model-v3.md), so it does not report a trace.
    std::vector<int8_t> q(H);
    std::vector<int64_t> m(ng);
    {
        // The activation scale is per tensor: one scale for the whole input
        // row (doc/protocol-model-v3.md). The groups still exist in the
        // accumulator - the ticket geometry requires it - but they share the
        // row's scale, so the result does not depend on how the matmul was
        // dispatched.
        int64_t mx = 0;
        for (size_t k = 0; k < H; ++k) {
            const int64_t v = x[(T - 1) * H + k];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        const int64_t safe = mx == 0 ? 1 : mx;
        for (size_t k = 0; k < H; ++k) {
            q[k] = static_cast<int8_t>(RDiv(x[(T - 1) * H + k] * QMAX, safe));
        }
        std::fill(m.begin(), m.end(), mx);
    }
    std::vector<int32_t> accs(V * ng);
    matmulpow_ticket::GemmGroups(matmulpow_ticket::BestBackend(), q.data(), m_head->op.w, 1, H, V, accs.data());
    const apm::Tensor& ws = *m_head->scale;
    std::vector<int64_t> out(V);
    for (size_t o = 0; o < V; ++o) {
        const int64_t sc = WeightScale(ws, o);
        int64_t y = 0;
        for (size_t g = 0; g < ng; ++g) {
            const int64_t tt = RDiv(int64_t{accs[o * ng + g]} * sc, int64_t{1} << WS_SHIFT);
            y += RDiv(tt * m[g], QMAX);
        }
        out[o] = y;
    }
    return out;
}

void IntModel::RunStack(std::vector<int64_t>& x, size_t rows) const
{
    const apm::Config& c = Config();
    for (uint32_t loop = 0; loop < c.num_loops; ++loop) {
        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) Layer(l, x, rows);
        // The final norm between passes; the head's norm is the last one, so
        // the last pass leaves it to the head (doc/loops.md).
        if (loop + 1 < c.num_loops && !c.skip_loop_final_norm) {
            const apm::Tensor& gain = *m_model->Get("norm");
            for (size_t t = 0; t < rows; ++t) RmsNormRow(&x[t * c.hidden_size], c.hidden_size, gain);
        }
    }
}

uint32_t IntModel::Decode(const std::vector<uint32_t>& ids) const
{
    const apm::Config& c = Config();
    std::vector<int64_t> x = Tokens(ids);
    const size_t T = x.size() / c.hidden_size;
    RunStack(x, T);
    const std::vector<int64_t> logits = Logits(std::move(x), T);
    uint32_t best = 0;
    for (size_t v = 1; v < logits.size(); ++v) {
        if (logits[v] > logits[best]) best = static_cast<uint32_t>(v);
    }
    return best;
}

// The backward pass (doc/protocol-model-v3.md).
//
// The forward pass is the arithmetic every node has to agree on bit for bit;
// the backward pass is the same, run in reverse. It is specified here because
// the chain's rounds train a model: two nodes that re-execute a round have to
// reach the same weights, and the gradients are where they could differ.
//
// The conventions, so that the two implementations cannot drift apart on
// them:
//
// - Every gradient is carried in Q16, in the units of the real value it
//   differentiates. The gradient with respect to a Q16 activation is a Q16
//   quantity; the gradient with respect to an int8 quantized value is a Q16
//   quantity too, because the quantized value stands for the activation one
//   for one.
//
// - The rounding of the quantizer is the only part that is approximated. The
//   straight-through estimator replaces its derivative - zero almost
//   everywhere - with one. The scale factors around it are differentiated
//   exactly, which is what makes the backward's gain per layer equal to the
//   forward's.
//
// - Every sum is an exact int64 accumulation in increasing index order, so
//   the result does not depend on the order the sum was done in. The
//   products in these sums stay below 2^53, so they are exact in float64
//   too, which is what lets the Python reference use BLAS.

namespace {

/** RMSNorm over one row, returning the rms that was used. */

/**
 * The gradient of RMSNorm over one row.
 *
 * y_i = x_i g_i / rms, so
 *
 *     dL/dx_j = dy_j g_j / rms - (x_j g_j / (d rms^3)) sum_i (dy_i x_i g_i)
 *
 * The forward's shift is treated as a constant: it is a function of the row's
 * maximum, and the true derivative of the shifted function is not defined at
 * the points where the shift changes. Everything else is the exact
 * derivative of the real-valued function the forward approximates.
 */

/**
 * The gradient of silu.
 *
 * silu(x) = x s with s = sigmoid(x), so silu'(x) = s + x s (1 - s). The
 * derivative of the sigmoid is taken from the same s the forward computed,
 * so the two agree on the value of the exponential by construction.
 */

/**
 * The softmax's Jacobian applied to dpr: dsc_i = p_i (dp_i - sum_j p_j dp_j).
 *
 * This is the exact Jacobian of the softmax, so it does not depend on the
 * max-subtraction the forward uses to keep the exponentials in range.
 */
void SoftmaxBwd(const int64_t* dpr, const int64_t* pr, size_t n, int64_t* dsc)
{
    // sum_j p_j dp_j is Q32; the mean is taken in Q16 so that it can be
    // subtracted from a Q16 dp_i.
    int64_t p = 0;
    for (size_t j = 0; j < n; ++j) p += pr[j] * dpr[j];
    p = RDiv(p, ONE);
    for (size_t i = 0; i < n; ++i) dsc[i] = RDiv(pr[i] * (dpr[i] - p), ONE);
}

/**
 * The rotary embedding's gradient.
 *
 * The forward is r1 = (x1 c - x2 s), r2 = (x2 c + x1 s), so dr1/dr1 = c,
 * dr1/dr2 = -s, dr2/dr1 = s, dr2/dr2 = c.
 */
void RopeBwd(int64_t* dr, const apm::Tensor& rc, const apm::Tensor& rs, size_t t, size_t half)
{
    for (size_t f = 0; f < half; ++f) {
        const int64_t cs = rc.i64(t * half + f), sn = rs.i64(t * half + f);
        const int64_t d1 = dr[f], d2 = dr[f + half];
        dr[f] = RDiv(d1 * cs + d2 * sn, ONE);
        dr[f + half] = RDiv(-d1 * sn + d2 * cs, ONE);
    }
}

/**
 * One weight matmul, forward: the quantization of the input, the exact
 * per-group int8 products and the dequantization.
 *
 * The activation scale is per tensor under the v1 profile and per group under
 * the v0 profile. The accumulator is per group under both, because the
 * ticket geometry requires it.
 */
void LinearFwd(const int64_t* in, size_t T, size_t din, size_t dout,
               const matmulpow_ticket::Op& op, const apm::Tensor& ws,
               std::vector<int8_t>& q, std::vector<int64_t>& m, std::vector<int64_t>& out,
               IntModel::Products products)
{
    const size_t ng = din / GROUP;
    q.resize(T * din);
    m.resize(T * ng);
    ParallelFor(T, [&](size_t t) {
        // The activation scale is per tensor (doc/protocol-model-v3.md).
        int64_t mx = 0;
        for (size_t k = 0; k < din; ++k) {
            const int64_t v = in[t * din + k];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        const int64_t safe = mx == 0 ? 1 : mx;
        for (size_t k = 0; k < din; ++k)
            q[t * din + k] = static_cast<int8_t>(RDiv(in[t * din + k] * QMAX, safe));
        for (size_t g = 0; g < ng; ++g) m[t * ng + g] = mx;
    });
    // Exact per-group int8 products (SIMD kernel, bit-identical to the scalar definition).
    // Scratch accumulators: the GEMM overwrites every entry, so a reusable
    // uninitialised buffer avoids an mmap/page-fault/zeroing cycle of up to
    // 150 MB on every matmul.
    thread_local std::unique_ptr<int32_t[]> acc_buf;
    thread_local size_t acc_cap = 0;
    const size_t acc_n = T * dout * ng;
    if (acc_n > acc_cap) {
        acc_buf.reset(new int32_t[acc_n]);
        acc_cap = acc_n;
    }
    int32_t* accs = acc_buf.get();
    if (products) {
        products(q.data(), op.w, T, din, dout, accs);
    } else {
        matmulpow_ticket::GemmGroups(matmulpow_ticket::BestBackend(), q.data(), op.w, T, din, dout, accs);
    }
    out.resize(T * dout);
    thread_local std::vector<int64_t> scales_buf;
    scales_buf.resize(dout);
    for (size_t o = 0; o < dout; ++o) scales_buf[o] = WeightScale(ws, o);
    int64_t* const scales = scales_buf.data();
    // Row-major walk: for one row the accumulators (o, g) and the output are
    // all contiguous, where the old (o, t) order jumped a whole row of the
    // 150 MB accumulator for every output channel. Rows are independent, so
    // they run in parallel: same integers, same order per output element.
    ParallelFor(T, [&](size_t t) {
        const int32_t* arow = accs + t * dout * ng;
        const int64_t* mrow = m.data() + t * ng;
        int64_t* orow = out.data() + t * dout;
        for (size_t o = 0; o < dout; ++o) {
            const int64_t s = scales[o];
            const int32_t* ag = arow + o * ng;
            int64_t y = 0;
            for (size_t g = 0; g < ng; ++g) {
                const int64_t tt = RDiv(int64_t{ag[g]} * s, int64_t{1} << WS_SHIFT);
                y += RDiv(tt * mrow[g], QMAX);
            }
            orow[o] = y;
        }
    });
}

/**
 * One weight matmul, backward: (dx, dw_raw).
 *
 * The forward is
 *
 *     acc_g = sum_{k in g} q_k w_ik          (exact int32)
 *     y_i   = sum_g rdiv(rdiv(acc_g * ws_i, 2^30) * m_g, QMAX)
 *
 * so the gradient of y with respect to the accumulator is
 *
 *     dacc_g = rdiv(rdiv(dy_i * ws_i, 2^30) * m_g, QMAX)
 *
 * the gradient with respect to the quantized input is
 * dq_k = sum_i dacc_i w_ik, and the gradient with respect to the activation
 * is
 *
 *     dx_k = dq_k * QMAX / m_g
 *
 * The last step is the quantizer's own scale: q = round(x * QMAX / m), so
 * dq/dx is QMAX/m. The rounding's derivative - zero almost everywhere - is
 * the only part the straight-through estimator replaces, with one.
 *
 * Substituting the three steps, the m cancels:
 *
 *     dx_k = sum_i dy_i * s_i * w_ik
 *
 * so the backward's gain per layer is the forward's gain, s * sum_i w_ik.
 * Leaving the m out of the last step, or multiplying by it instead, would
 * make the backward's gain (m / QMAX) times the forward's, and the gradient
 * would grow by a factor of about 690 per layer rather than tracking the
 * forward.
 */
void LinearBwd(const std::vector<int64_t>& dy, const std::vector<int64_t>& m,
               const std::vector<int64_t>& x,
               const matmulpow_ticket::Op& op, const apm::Tensor& ws,
               size_t T, size_t din, size_t dout,
               std::vector<int64_t>& dx, std::vector<int64_t>& dw_raw)
{
    const size_t ng = din / GROUP;
    dx.assign(T * din, 0);
    for (size_t g = 0; g < ng; ++g) {
        // dacc for this group: [T, dout]
        std::vector<int64_t> dacc(T * dout);
        for (size_t t = 0; t < T; ++t) {
            for (size_t o = 0; o < dout; ++o) {
                const int64_t s = WeightScale(ws, o);
                dacc[t * dout + o] = RDiv(RDiv(dy[t * dout + o] * s, int64_t{1} << WS_SHIFT) * m[t * ng + g], QMAX);
            }
        }
        // dq for this group: [T, GROUP]. The weights are used as they are
        // stored, [d_out, d_in].
        for (size_t t = 0; t < T; ++t) {
            // A row whose scale is zero is a row of zeros: it has no
            // gradient to give, and dividing by its scale would not be one.
            const int64_t mg = m[t * ng + g];
            for (size_t k = 0; k < GROUP; ++k) {
                int64_t acc = 0;
                for (size_t o = 0; o < dout; ++o) acc += dacc[t * dout + o] * op.w[o * din + g * GROUP + k];
                dx[t * din + g * GROUP + k] = mg == 0 ? 0 : RDiv(acc * QMAX, mg);
            }
        }
    }
    // dw_raw[o][k] = sum_t dy_ti x_tk
    dw_raw.assign(dout * din, 0);
    for (size_t o = 0; o < dout; ++o) {
        for (size_t k = 0; k < din; ++k) {
            int64_t acc = 0;
            for (size_t t = 0; t < T; ++t) acc += dy[t * dout + o] * x[t * din + k];
            dw_raw[o * din + k] = acc;
        }
    }
}

/**
 * A gradient tensor -> the int8 values and the per-row scale.
 *
 * Under the v1 profile the scale is a power of two and its exponent is what
 * is stored, exactly as for the weights: the gradient is multiplied by the
 * activation on the hardware as well, and a power-of-two multiplier is what
 * makes the two agree bit for bit (doc/protocol-model-v3.md).
 *
 * The scale is the smallest power of two that is at least the row's largest
 * absolute value, so the quantized row never exceeds QMAX.
 */
void QuantizeGradRows(const std::vector<int64_t>& raw, size_t rows, size_t cols,
                       std::vector<int8_t>& q, std::vector<int64_t>& exps)
{
    exps.assign(rows, 0);
    q.assign(rows * cols, 0);
    for (size_t r = 0; r < rows; ++r) {
        int64_t mx = 0;
        for (size_t c = 0; c < cols; ++c) {
            const int64_t v = raw[r * cols + c];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        int64_t e = 0;
        if (mx > 0) {
            e = BitLen(static_cast<uint64_t>(mx)) - 1;
            if ((int64_t{1} << e) < mx) ++e;
        }
        exps[r] = e;
        const int64_t scale = int64_t{1} << e;
        for (size_t c = 0; c < cols; ++c)
            q[r * cols + c] = static_cast<int8_t>(RDiv(raw[r * cols + c] * QMAX, scale));
    }
}

/** What one layer's backward pass needs from its forward pass. */
struct LayerCache {
    LinearCache dn;             //!< the linear-attention layer, when this layer is one
    std::vector<int64_t> x;      //!< the layer's input
    std::vector<int64_t> h;      //!< the input norm's output
    std::vector<int64_t> h_rms;  //!< the rms of the input norm
    std::vector<int8_t> q_q, q_k, q_v;
    std::vector<int64_t> m_q, m_k, m_v;
    std::vector<int64_t> qn, kn;      //!< the normed q and k
    std::vector<int64_t> qn_rms, kn_rms;
    std::vector<int64_t> qr, kr;      //!< the rope'd q and k
    std::vector<int64_t> pr;          //!< the softmax probabilities: NH * T * T
    std::vector<int64_t> v;           //!< the value projection: T x KV*D
    std::vector<int64_t> att;         //!< the attention output: T x NH*D
    std::vector<int8_t> o_q;
    std::vector<int64_t> o_m;
    std::vector<int64_t> x1, h2, h2_rms;
    std::vector<int64_t> g, u;
    std::vector<int8_t> g_q, u_q;
    std::vector<int64_t> g_m, u_m;
    std::vector<int64_t> gu;
    std::vector<int8_t> dn_q;
    std::vector<int64_t> dn_m;

    // The mixture of experts: the router's quantized input and scores, the
    // choice per token, and one cache per expert over the tokens routed to it.
    std::vector<int8_t> router_q;
    std::vector<int64_t> router_m, router_logits;
    std::vector<std::vector<uint32_t>> moe_chosen;
    std::vector<std::vector<int64_t>> moe_weight;
    struct ExpertCache {
        std::vector<size_t> tokens;
        std::vector<int64_t> h;
        std::vector<int64_t> g, u, gu, dn;
        std::vector<int8_t> g_q, u_q, dn_q;
        std::vector<int64_t> g_m, u_m, dn_m;
    };
    std::vector<ExpertCache> moe_experts;

    // The shared expert (one per layer), and its gate.
    std::vector<int64_t> sh_g, sh_u, sh_gu, sh_dn;
    std::vector<int8_t> sh_g_q, sh_u_q, sh_dn_q;
    std::vector<int64_t> sh_g_m, sh_u_m, sh_dn_m;
    std::vector<int64_t> sh_gate_score, sh_gate_m, sh_gate_weight;
    std::vector<int8_t> sh_gate_q;
};

/** A gradient that has not been quantized yet. */
struct RawGrad {
    std::string name;
    uint32_t rows{0};
    uint32_t cols{0};
    std::vector<int64_t> v;
};

/** Everything the backward pass's helpers need from the model. */
struct BackwardCtx {
    const apm::Model* model{nullptr};
    const std::vector<matmulpow_ticket::Op>* ops{nullptr};
    const std::vector<const apm::Tensor*>* scales{nullptr};
    const matmulpow_ticket::Op* head_op{nullptr};
    const apm::Tensor* head_scale{nullptr};
    int64_t isq{0};
    IntModel::Products products{nullptr};
};

/** One layer, forward, keeping what the backward pass needs. */
void LayerFwd(const BackwardCtx& ctx, uint32_t l, Mat& x, size_t T, LayerCache& c, bool keep)
{
    const apm::Config& cfg = ctx.model->GetConfig();
    const size_t H = cfg.hidden_size, NH = cfg.num_attention_heads, KV = cfg.num_key_value_heads, D = cfg.head_dim;
    const size_t FF = cfg.intermediate_size;
    const std::string p = strprintf("layers.%u.", l);
    const uint16_t op0 = IntModel::LayerOpBase(cfg, l);
    // The feed-forward block's ops follow the attention half's; a hybrid
    // stack's half has a different width. The backward of a linear layer is
    // not implemented yet (Backprop refuses a hybrid model), but the op
    // bases have to be right for the layers it does run.
    const uint16_t ffn0 = static_cast<uint16_t>(op0 + (cfg.IsLinearLayer(l) ? 7 : 4));

    if (keep) c.x = x;
    c.h = x;
    c.h_rms.resize(T);
    for (size_t t = 0; t < T; ++t)
        RmsNormRowFwd(&c.h[t * H], H, *ctx.model->Get(p + "input_norm"), c.h_rms[t]);

    if (cfg.IsLinearLayer(l)) {
        const size_t KD = cfg.linear_attention_k_heads * cfg.linear_attention_key_dim;
        const size_t VD = cfg.linear_attention_v_heads * cfg.linear_attention_value_dim;
        const size_t NV = cfg.linear_attention_v_heads;
        Mat qp, kp, vp, zp, bp, ap;
        LinearFwd(c.h.data(), T, H, KD, (*ctx.ops)[op0 + 0], *(*ctx.scales)[op0 + 0], c.dn.qp_q, c.dn.qp_m, qp, ctx.products);
        LinearFwd(c.h.data(), T, H, KD, (*ctx.ops)[op0 + 1], *(*ctx.scales)[op0 + 1], c.dn.kp_q, c.dn.kp_m, kp, ctx.products);
        LinearFwd(c.h.data(), T, H, VD, (*ctx.ops)[op0 + 2], *(*ctx.scales)[op0 + 2], c.dn.vp_q, c.dn.vp_m, vp, ctx.products);
        LinearFwd(c.h.data(), T, H, VD, (*ctx.ops)[op0 + 3], *(*ctx.scales)[op0 + 3], c.dn.zp_q, c.dn.zp_m, zp, ctx.products);
        LinearFwd(c.h.data(), T, H, NV, (*ctx.ops)[op0 + 4], *(*ctx.scales)[op0 + 4], c.dn.bp_q, c.dn.bp_m, bp, ctx.products);
        LinearFwd(c.h.data(), T, H, NV, (*ctx.ops)[op0 + 5], *(*ctx.scales)[op0 + 5], c.dn.ap_q, c.dn.ap_m, ap, ctx.products);
        Mat flat;
        DeltaNetCore(*ctx.model, p, T, qp, kp, vp, zp, bp, ap, flat, &c.dn);
        Mat o;
        LinearFwd(flat.data(), T, VD, H, (*ctx.ops)[op0 + 6], *(*ctx.scales)[op0 + 6], c.dn.o_q, c.dn.o_m, o, ctx.products);
        if (keep) {
            c.x1.assign(T * H, 0);
            for (size_t i = 0; i < T * H; ++i) c.x1[i] = c.x[i] + o[i];
        } else {
            for (size_t i = 0; i < T * H; ++i) x[i] += o[i];
            c.h2 = x;
        }
    } else {
    Mat q, k, v;
    LinearFwd(c.h.data(), T, H, NH * D, (*ctx.ops)[op0 + 0], *(*ctx.scales)[op0 + 0], c.q_q, c.m_q, q, ctx.products);
    LinearFwd(c.h.data(), T, H, KV * D, (*ctx.ops)[op0 + 1], *(*ctx.scales)[op0 + 1], c.q_k, c.m_k, k, ctx.products);
    LinearFwd(c.h.data(), T, H, KV * D, (*ctx.ops)[op0 + 2], *(*ctx.scales)[op0 + 2], c.q_v, c.m_v, v, ctx.products);

    // The normed q and k: the projections, normalized per head when the
    // model has the norm (some do not - Nanbeige is Llama-shaped).
    const apm::Tensor& rc = *ctx.model->Get("rope.cos");
    const apm::Tensor& rs = *ctx.model->Get("rope.sin");
    const size_t half = D / 2;
    auto rope = [&](Mat& z, size_t heads) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < heads; ++h) {
                int64_t* row = &z[(t * heads + h) * D];
                for (size_t f = 0; f < half; ++f) {
                    const int64_t cs = rc.i64(t * half + f), sn = rs.i64(t * half + f);
                    const int64_t x1 = row[f], x2 = row[f + half];
                    row[f] = RDiv(x1 * cs - x2 * sn, ONE);
                    row[f + half] = RDiv(x2 * cs + x1 * sn, ONE);
                }
            }
        }
    };
    Mat qr_local, kr_local;
    if (keep) {
        c.qn.assign(q.begin(), q.end());
        c.kn.assign(k.begin(), k.end());
        c.qn_rms.resize(T * NH, 0);
        c.kn_rms.resize(T * KV, 0);
        if (cfg.qk_norm) {
            for (size_t t = 0; t < T; ++t) {
                for (size_t hh = 0; hh < NH; ++hh)
                    RmsNormRowFwd(&c.qn[(t * NH + hh) * D], D, *ctx.model->Get(p + "q_norm"), c.qn_rms[t * NH + hh]);
                for (size_t kk = 0; kk < KV; ++kk)
                    RmsNormRowFwd(&c.kn[(t * KV + kk) * D], D, *ctx.model->Get(p + "k_norm"), c.kn_rms[t * KV + kk]);
            }
        }
        c.qr = c.qn;
        c.kr = c.kn;
        rope(c.qr, NH);
        rope(c.kr, KV);
    } else {
        qr_local = std::move(q);
        kr_local = std::move(k);
        if (cfg.qk_norm) {
            std::vector<int64_t> rr(std::max(NH, KV), 0);
            for (size_t t = 0; t < T; ++t) {
                for (size_t hh = 0; hh < NH; ++hh)
                    RmsNormRowFwd(&qr_local[(t * NH + hh) * D], D, *ctx.model->Get(p + "q_norm"), rr[hh]);
                for (size_t kk = 0; kk < KV; ++kk)
                    RmsNormRowFwd(&kr_local[(t * KV + kk) * D], D, *ctx.model->Get(p + "k_norm"), rr[kk]);
            }
        }
        rope(qr_local, NH);
        rope(kr_local, KV);
    }
    const Mat& qr = keep ? c.qr : qr_local;
    const Mat& kr = keep ? c.kr : kr_local;

    if (keep) {
        c.pr.assign(NH * T * T, 0);
        c.v = v;
    }
    if (keep || (D % 8) != 0) c.att.assign(T * NH * D, 0);
    else c.att.resize(T * NH * D);
    std::vector<int64_t> qmax(NH, 0), kmax(KV, 0), vmax(KV, 0);
    for (size_t t = 0; t < T; ++t) {
        for (size_t hh = 0; hh < NH; ++hh)
            for (size_t d = 0; d < D; ++d) {
                const int64_t x = qr[(t * NH + hh) * D + d];
                qmax[hh] = std::max(qmax[hh], x < 0 ? -x : x);
            }
        for (size_t kk = 0; kk < KV; ++kk) {
            for (size_t d = 0; d < D; ++d) {
                const int64_t kx = kr[(t * KV + kk) * D + d];
                const int64_t vx = v[(t * KV + kk) * D + d];
                kmax[kk] = std::max(kmax[kk], kx < 0 ? -kx : kx);
                vmax[kk] = std::max(vmax[kk], vx < 0 ? -vx : vx);
            }
        }
    }
    const bool can_simd = HasAvx2();
    // Heads are independent and write disjoint slices of c.pr and c.att:
    // run them in parallel, bit-identical to the sequential order.
    ParallelFor(NH, [&](size_t hh) {
        const size_t kv = hh / (NH / KV);
        std::vector<int64_t> sc(T), pr(T);
        const bool dot_fast = can_simd && qmax[hh] <= INT32_MAX && kmax[kv] <= INT32_MAX &&
            (static_cast<__int128>(qmax[hh]) * kmax[kv] * static_cast<__int128>(D) <= INT64_MAX);
        const bool pv_fast = can_simd && vmax[kv] <= INT32_MAX &&
            (static_cast<__int128>(ONE) * vmax[kv] * static_cast<__int128>(T) <= INT64_MAX);
        for (size_t a = 0; a < T; ++a) {
            int64_t mx = INT64_MIN;
            const int64_t* const qa = &qr[(a * NH + hh) * D];
            for (size_t b = 0; b <= a; ++b) {
                const int64_t* const kb = &kr[(b * KV + kv) * D];
                int64_t dot;
                if (dot_fast) {
                    dot = DotInt64Avx2(qa, kb, D);
                } else {
                    // Eight independent partial sums: the scalar definition's
                    // int64 sum is associative while it fits, and the dependency
                    // chain of one accumulator made this loop four times slower.
                    int64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0;
                    for (size_t d = 0; d < D; d += 8) {
                        d0 += qa[d + 0] * kb[d + 0]; d1 += qa[d + 1] * kb[d + 1];
                        d2 += qa[d + 2] * kb[d + 2]; d3 += qa[d + 3] * kb[d + 3];
                        d4 += qa[d + 4] * kb[d + 4]; d5 += qa[d + 5] * kb[d + 5];
                        d6 += qa[d + 6] * kb[d + 6]; d7 += qa[d + 7] * kb[d + 7];
                    }
                    dot = ((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7));
                }
                sc[b] = RDiv(RDiv(dot, ONE) * ctx.isq, ONE);
                mx = std::max(mx, sc[b]);
            }
            int64_t tot = 0;
            for (size_t b = 0; b <= a; ++b) {
                pr[b] = IExpNeg(sc[b] - mx);
                tot += pr[b];
            }
            for (size_t b = 0; b <= a; ++b) pr[b] = RDiv(pr[b] * ONE, tot);
            for (size_t b = a + 1; b < T; ++b) pr[b] = 0;
            if (keep) for (size_t b = 0; b < T; ++b) c.pr[(hh * T + a) * T + b] = pr[b];
            if (pv_fast) {
                PvRowAvx2(pr.data(), v.data() + kv * D, KV * D, a, D, &c.att[(a * NH + hh) * D]);
            } else {
                for (size_t d = 0; d < D; d += 8) {
                    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                    for (size_t b = 0; b <= a; ++b) {
                        const int64_t pb = pr[b];
                        const int64_t* const vb = &v[(b * KV + kv) * D + d];
                        a0 += pb * vb[0]; a1 += pb * vb[1]; a2 += pb * vb[2]; a3 += pb * vb[3];
                        a4 += pb * vb[4]; a5 += pb * vb[5]; a6 += pb * vb[6]; a7 += pb * vb[7];
                    }
                    int64_t* const oa = &c.att[(a * NH + hh) * D + d];
                    oa[0] = RDiv(a0, ONE); oa[1] = RDiv(a1, ONE); oa[2] = RDiv(a2, ONE); oa[3] = RDiv(a3, ONE);
                    oa[4] = RDiv(a4, ONE); oa[5] = RDiv(a5, ONE); oa[6] = RDiv(a6, ONE); oa[7] = RDiv(a7, ONE);
                }
            }
        }
    });
    Mat o;
    LinearFwd(c.att.data(), T, NH * D, H, (*ctx.ops)[op0 + 3], *(*ctx.scales)[op0 + 3], c.o_q, c.o_m, o, ctx.products);
    if (keep) {
        c.x1.assign(T * H, 0);
        for (size_t i = 0; i < T * H; ++i) c.x1[i] = c.x[i] + o[i];
    } else {
        for (size_t i = 0; i < T * H; ++i) x[i] += o[i];
    }
    }

    c.h2 = keep ? c.x1 : x;
    c.h2_rms.resize(T);
    for (size_t t = 0; t < T; ++t)
        RmsNormRowFwd(&c.h2[t * H], H, *ctx.model->Get(p + "post_norm"), c.h2_rms[t]);

    if (cfg.num_experts > 1) {
        // The router, the top-k choice, and each expert over its own group.
        const uint32_t E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const size_t EF = cfg.moe_intermediate_size;
        Mat router;
        LinearFwd(c.h2.data(), T, H, E, (*ctx.ops)[ffn0], *(*ctx.scales)[ffn0], c.router_q, c.router_m,
                  router, ctx.products);
        c.router_logits = router;
        c.moe_chosen.assign(T, {});
        c.moe_weight.assign(T, {});
        for (size_t t = 0; t < T; ++t) {
            const std::vector<int64_t> scores(router.begin() + t * E, router.begin() + (t + 1) * E);
            ChooseExperts(scores, E, K, c.moe_chosen[t], c.moe_weight[t]);
        }
        c.moe_experts.assign(E, {});
        Mat mixed(T * H, 0);
        for (uint32_t e = 0; e < E; ++e) {
            LayerCache::ExpertCache& ec = c.moe_experts[e];
            for (size_t t = 0; t < T; ++t)
                for (size_t j = 0; j < K; ++j)
                    if (c.moe_chosen[t][j] == e) ec.tokens.push_back(t);
            const size_t n = ec.tokens.size();
            if (n == 0) continue;
            ec.h.resize(n * H);
            for (size_t i = 0; i < n; ++i)
                std::copy(&c.h2[ec.tokens[i] * H], &c.h2[ec.tokens[i] * H] + H, &ec.h[i * H]);
            const uint16_t ebase = static_cast<uint16_t>(ffn0 + 1 + 3 * e);
            LinearFwd(ec.h.data(), n, H, EF, (*ctx.ops)[ebase + 0], *(*ctx.scales)[ebase + 0], ec.g_q, ec.g_m, ec.g, ctx.products);
            LinearFwd(ec.h.data(), n, H, EF, (*ctx.ops)[ebase + 1], *(*ctx.scales)[ebase + 1], ec.u_q, ec.u_m, ec.u, ctx.products);
            ec.gu.assign(n * EF, 0);
            for (size_t i = 0; i < n * EF; ++i) ec.gu[i] = RDiv(Silu(ec.g[i]) * ec.u[i], ONE);
            LinearFwd(ec.gu.data(), n, EF, H, (*ctx.ops)[ebase + 2], *(*ctx.scales)[ebase + 2], ec.dn_q, ec.dn_m, ec.dn, ctx.products);
            for (size_t i = 0; i < n; ++i) {
                const size_t t = ec.tokens[i];
                int64_t w = 0;
                for (size_t j = 0; j < K; ++j)
                    if (c.moe_chosen[t][j] == e) w = c.moe_weight[t][j];
                for (size_t z = 0; z < H; ++z) mixed[t * H + z] += RDiv(ec.dn[i * H + z] * w, ONE);
            }
        }
        if (cfg.shared_expert_intermediate_size > 0) {
            const size_t SEF = cfg.shared_expert_intermediate_size;
            uint16_t sbase = static_cast<uint16_t>(ffn0 + 1 + 3 * E);
            c.sh_gate_weight.assign(T, ONE);
            if (cfg.shared_expert_gate) {
                Mat gs;
                LinearFwd(c.h2.data(), T, H, 1, (*ctx.ops)[sbase], *(*ctx.scales)[sbase], c.sh_gate_q, c.sh_gate_m, gs, ctx.products);
                c.sh_gate_score = gs;
                for (size_t t = 0; t < T; ++t) c.sh_gate_weight[t] = Sigmoid(gs[t]);
                ++sbase;
            }
            LinearFwd(c.h2.data(), T, H, SEF, (*ctx.ops)[sbase + 0], *(*ctx.scales)[sbase + 0], c.sh_g_q, c.sh_g_m, c.sh_g, ctx.products);
            LinearFwd(c.h2.data(), T, H, SEF, (*ctx.ops)[sbase + 1], *(*ctx.scales)[sbase + 1], c.sh_u_q, c.sh_u_m, c.sh_u, ctx.products);
            c.sh_gu.assign(T * SEF, 0);
            for (size_t i = 0; i < T * SEF; ++i) c.sh_gu[i] = RDiv(Silu(c.sh_g[i]) * c.sh_u[i], ONE);
            LinearFwd(c.sh_gu.data(), T, SEF, H, (*ctx.ops)[sbase + 2], *(*ctx.scales)[sbase + 2], c.sh_dn_q, c.sh_dn_m, c.sh_dn, ctx.products);
            for (size_t t = 0; t < T; ++t)
                for (size_t z = 0; z < H; ++z) mixed[t * H + z] += RDiv(c.sh_dn[t * H + z] * c.sh_gate_weight[t], ONE);
        }
        if (keep) {
            x.assign(T * H, 0);
            for (size_t i = 0; i < T * H; ++i) x[i] = c.x1[i] + mixed[i];
        } else {
            for (size_t i = 0; i < T * H; ++i) x[i] += mixed[i];
        }
        return;
    }

    Mat g, u;
    LinearFwd(c.h2.data(), T, H, FF, (*ctx.ops)[ffn0 + 0], *(*ctx.scales)[ffn0 + 0], c.g_q, c.g_m, g, ctx.products);
    LinearFwd(c.h2.data(), T, H, FF, (*ctx.ops)[ffn0 + 1], *(*ctx.scales)[ffn0 + 1], c.u_q, c.u_m, u, ctx.products);
    if (keep) {
        c.g = g;
        c.u = u;
    }
    Mat gu_local;
    Mat& gu = keep ? c.gu : gu_local;
    gu.resize(T * FF);
    for (size_t i = 0; i < T * FF; ++i) gu[i] = RDiv(Silu(g[i]) * u[i], ONE);

    Mat dn;
    LinearFwd(gu.data(), T, FF, H, (*ctx.ops)[ffn0 + 2], *(*ctx.scales)[ffn0 + 2], c.dn_q, c.dn_m, dn, ctx.products);
    if (keep) {
        x.assign(T * H, 0);
        for (size_t i = 0; i < T * H; ++i) x[i] = c.x1[i] + dn[i];
    } else {
        for (size_t i = 0; i < T * H; ++i) x[i] += dn[i];
    }
}

/** One layer, backward. dx is updated in place; the raw gradients are added. */
void LayerBwd(const BackwardCtx& ctx, uint32_t l, Mat& dx, size_t T, const LayerCache& c,
              std::vector<RawGrad>& raw)
{
    const apm::Config& cfg = ctx.model->GetConfig();
    const size_t H = cfg.hidden_size, NH = cfg.num_attention_heads, KV = cfg.num_key_value_heads, D = cfg.head_dim;
    const size_t FF = cfg.intermediate_size;
    const std::string p = strprintf("layers.%u.", l);
    const uint16_t op0 = IntModel::LayerOpBase(cfg, l);
    // The feed-forward block's ops follow the attention half's; a hybrid
    // stack's half has a different width. The backward of a linear layer is
    // not implemented yet (Backprop refuses a hybrid model), but the op bases
    // have to be right for the layers it does run.
    const uint16_t ffn0 = static_cast<uint16_t>(op0 + (cfg.IsLinearLayer(l) ? 7 : 4));

    // --- the feed-forward part
    Mat dh2(T * H, 0);
    if (cfg.num_experts > 1) {
        const uint32_t E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const size_t EF = cfg.moe_intermediate_size;
        // dx is the gradient of the mixture. Each selected expert gets its
        // share of it, and the mixing weight's gradient is the expert's
        // output dotted with it.
        Mat dlogits(T * E, 0);
        Mat dshared(T * H, 0);
        for (uint32_t e = 0; e < E; ++e) {
            const LayerCache::ExpertCache& ec = c.moe_experts[e];
            const size_t n = ec.tokens.size();
            if (n == 0) continue;
            Mat ddn(n * H);
            for (size_t i = 0; i < n; ++i) {
                const size_t t = ec.tokens[i];
                int64_t w = 0;
                for (size_t j = 0; j < K; ++j)
                    if (c.moe_chosen[t][j] == e) w = c.moe_weight[t][j];
                int64_t dp = 0;
                for (size_t z = 0; z < H; ++z) {
                    ddn[i * H + z] = RDiv(dx[t * H + z] * w, ONE);
                    dp += dx[t * H + z] * ec.dn[i * H + z];
                }
                dlogits[t * E + e] = RDiv(dp, ONE);
            }
            const uint16_t ebase = static_cast<uint16_t>(ffn0 + 1 + 3 * e);
            const std::string ep = strprintf("%sexperts.%u.", p.c_str(), e);
            Mat dgu, ddown;
            LinearBwd(ddn, ec.dn_m, ec.gu, (*ctx.ops)[ebase + 2], *(*ctx.scales)[ebase + 2], n, EF, H, dgu, ddown);
            raw.push_back(RawGrad{ep + "down_proj", static_cast<uint32_t>(H), static_cast<uint32_t>(EF), ddown});
            Mat dg(n * EF), du(n * EF);
            for (size_t i = 0; i < n * EF; ++i) {
                dg[i] = SiluBwd(RDiv(dgu[i] * ec.u[i], ONE), ec.g[i]);
                du[i] = RDiv(dgu[i] * Silu(ec.g[i]), ONE);
            }
            Mat dha, dhb, dgate, dup;
            LinearBwd(dg, ec.g_m, ec.h, (*ctx.ops)[ebase + 0], *(*ctx.scales)[ebase + 0], n, H, EF, dha, dgate);
            LinearBwd(du, ec.u_m, ec.h, (*ctx.ops)[ebase + 1], *(*ctx.scales)[ebase + 1], n, H, EF, dhb, dup);
            raw.push_back(RawGrad{ep + "gate_proj", static_cast<uint32_t>(EF), static_cast<uint32_t>(H), dgate});
            raw.push_back(RawGrad{ep + "up_proj", static_cast<uint32_t>(EF), static_cast<uint32_t>(H), dup});
            for (size_t i = 0; i < n; ++i) {
                const size_t t = ec.tokens[i];
                for (size_t z = 0; z < H; ++z) dshared[t * H + z] += dha[i * H + z] + dhb[i * H + z];
            }
        }
        if (cfg.shared_expert_intermediate_size > 0) {
            // The shared expert's output was weighted per token, so its own
            // gradient is the weight times the mixture's, and the weight's is
            // the output dotted with it.
            const size_t SEF = cfg.shared_expert_intermediate_size;
            // The op order mirrors the forward's exactly: the gate first (if
            // there is one), then the three projections.
            uint16_t sbase = static_cast<uint16_t>(ffn0 + 1 + 3 * E);
            const uint16_t gate_op = sbase;
            if (cfg.shared_expert_gate) ++sbase;
            Mat dsd(T * H);
            std::vector<int64_t> d_gate(T, 0);
            for (size_t t = 0; t < T; ++t) {
                int64_t dot = 0;
                for (size_t z = 0; z < H; ++z) {
                    dsd[t * H + z] = RDiv(dx[t * H + z] * c.sh_gate_weight[t], ONE);
                    dot += dx[t * H + z] * c.sh_dn[t * H + z];
                }
                d_gate[t] = RDiv(dot, ONE);
            }
            Mat dgu, ddown;
            LinearBwd(dsd, c.sh_dn_m, c.sh_gu, (*ctx.ops)[sbase + 2], *(*ctx.scales)[sbase + 2], T, SEF, H, dgu, ddown);
            raw.push_back(RawGrad{p + "shared_expert.down_proj", static_cast<uint32_t>(H), static_cast<uint32_t>(SEF), ddown});
            Mat dg(T * SEF), du(T * SEF);
            for (size_t i = 0; i < T * SEF; ++i) {
                dg[i] = SiluBwd(RDiv(dgu[i] * c.sh_u[i], ONE), c.sh_g[i]);
                du[i] = RDiv(dgu[i] * Silu(c.sh_g[i]), ONE);
            }
            Mat dha, dhb, dgate, dup;
            LinearBwd(dg, c.sh_g_m, c.h2, (*ctx.ops)[sbase + 0], *(*ctx.scales)[sbase + 0], T, H, SEF, dha, dgate);
            LinearBwd(du, c.sh_u_m, c.h2, (*ctx.ops)[sbase + 1], *(*ctx.scales)[sbase + 1], T, H, SEF, dhb, dup);
            raw.push_back(RawGrad{p + "shared_expert.gate_proj", static_cast<uint32_t>(SEF), static_cast<uint32_t>(H), dgate});
            raw.push_back(RawGrad{p + "shared_expert.up_proj", static_cast<uint32_t>(SEF), static_cast<uint32_t>(H), dup});
            for (size_t i = 0; i < T * H; ++i) dshared[i] += dha[i] + dhb[i];
            if (cfg.shared_expert_gate) {
                // sigmoid's derivative: gw * (1 - gw)
                std::vector<int64_t> d_score(T, 0);
                for (size_t t = 0; t < T; ++t) {
                    const int64_t gw = c.sh_gate_weight[t];
                    d_score[t] = RDiv(d_gate[t] * RDiv(gw * (ONE - gw), ONE), ONE);
                }
                Mat dh_gate, d_gate_w;
                LinearBwd(d_score, c.sh_gate_m, c.h2, (*ctx.ops)[gate_op], *(*ctx.scales)[gate_op], T, H, 1,
                          dh_gate, d_gate_w);
                raw.push_back(RawGrad{p + "shared_gate", 1, static_cast<uint32_t>(H), d_gate_w});
                for (size_t i = 0; i < T * H; ++i) dshared[i] += dh_gate[i];
            }
        }
        // The softmax's Jacobian over the chosen scores: the top-k choice is
        // treated as constant (a straight-through estimator), which is the
        // documented approximation of this profile.
        for (size_t t = 0; t < T; ++t) {
            int64_t mean = 0;
            for (size_t j = 0; j < K; ++j) {
                const uint32_t e = c.moe_chosen[t][j];
                mean += RDiv(c.moe_weight[t][j] * dlogits[t * E + e], ONE);
            }
            for (size_t j = 0; j < K; ++j) {
                const uint32_t e = c.moe_chosen[t][j];
                dlogits[t * E + e] = RDiv(c.moe_weight[t][j] * (dlogits[t * E + e] - mean), ONE);
            }
        }
        Mat dh_router, d_router_w;
        LinearBwd(dlogits, c.router_m, c.h2, (*ctx.ops)[ffn0], *(*ctx.scales)[ffn0], T, H, E,
                  dh_router, d_router_w);
        raw.push_back(RawGrad{p + "router", E, static_cast<uint32_t>(H), d_router_w});
        for (size_t i = 0; i < T * H; ++i) dh2[i] = dshared[i] + dh_router[i];
    } else {
    Mat dgu, ddown;
    LinearBwd(dx, c.dn_m, c.gu, (*ctx.ops)[ffn0 + 2], *(*ctx.scales)[ffn0 + 2], T, FF, H, dgu, ddown);
    raw.push_back(RawGrad{p + "down_proj", static_cast<uint32_t>(H), static_cast<uint32_t>(FF), ddown});
    // gu = silu(g) * u
    Mat dg(T * FF), du(T * FF);
    for (size_t i = 0; i < T * FF; ++i) {
        dg[i] = SiluBwd(RDiv(dgu[i] * c.u[i], ONE), c.g[i]);
        du[i] = RDiv(dgu[i] * Silu(c.g[i]), ONE);
    }
    Mat dh2a, dh2b, dgate, dup;
    LinearBwd(dg, c.g_m, c.h2, (*ctx.ops)[ffn0 + 0], *(*ctx.scales)[ffn0 + 0], T, H, FF, dh2a, dgate);
    LinearBwd(du, c.u_m, c.h2, (*ctx.ops)[ffn0 + 1], *(*ctx.scales)[ffn0 + 1], T, H, FF, dh2b, dup);
    raw.push_back(RawGrad{p + "gate_proj", static_cast<uint32_t>(FF), static_cast<uint32_t>(H), dgate});
    raw.push_back(RawGrad{p + "up_proj", static_cast<uint32_t>(FF), static_cast<uint32_t>(H), dup});
    for (size_t i = 0; i < T * H; ++i) dh2[i] = dh2a[i] + dh2b[i];
    }
    // h2 = rmsnorm(x1)
    Mat dx1 = dx;
    for (size_t t = 0; t < T; ++t) {
        std::vector<int64_t> d(H);
        RmsNormRowBwd(&dh2[t * H], &c.x1[t * H], *ctx.model->Get(p + "post_norm"), H, c.h2_rms[t], d.data());
        for (size_t k = 0; k < H; ++k) dx1[t * H + k] += d[k];
    }

    if (cfg.IsLinearLayer(l)) {
        // --- the linear-attention part: the output projection, the z-gated
        // norm, the recurrence, the gates, the L2 norms, the conv and the
        // seven projections. Mirrors the Python _linear_attn_bwd.
        const size_t NK = cfg.linear_attention_k_heads, NV = cfg.linear_attention_v_heads;
        const size_t DK = cfg.linear_attention_key_dim, DV = cfg.linear_attention_value_dim;
        const size_t KD = NK * DK, VD = NV * DV, CH = 2 * KD + VD;
        const LinearCache& dn = c.dn;
        Mat dy, dwo;
        LinearBwd(dx1, dn.o_m, dn.y, (*ctx.ops)[op0 + 6], *(*ctx.scales)[op0 + 6], T, VD, H, dy, dwo);
        raw.push_back(RawGrad{p + "o_proj", static_cast<uint32_t>(H), static_cast<uint32_t>(VD), dwo});

        // The z-gated norm: y = RDiv(rmsnorm(o) * silu(z), ONE).
        const apm::Tensor& gain = *ctx.model->Get(p + "norm");
        Mat do_rule(T * NV * DV, 0), dz(T * VD, 0);
        Mat nrow(DV), dnorm(DV), ds(DV);
        for (size_t t = 0; t < T; ++t) {
            for (size_t hh = 0; hh < NV; ++hh) {
                const int64_t* orow = &dn.o[(t * NV + hh) * DV];
                std::copy(orow, orow + DV, nrow.begin());
                int64_t rms;
                RmsNormRowFwd(nrow.data(), DV, gain, rms);
                for (size_t d = 0; d < DV; ++d) {
                    const int64_t z = dn.z[t * VD + hh * DV + d];
                    const int64_t drow = dy[t * VD + hh * DV + d];
                    dnorm[d] = RDiv(drow * Silu(z), ONE);
                    ds[d] = RDiv(drow * nrow[d], ONE);
                    dz[t * VD + hh * DV + d] = SiluBwd(ds[d], z);
                }
                RmsNormRowBwd(dnorm.data(), orow, gain, DV, rms, &do_rule[(t * NV + hh) * DV]);
            }
        }

        // The recurrence.
        std::vector<int64_t> dq(T * NK * DK, 0), dk(T * NK * DK, 0), dv(T * NV * DV, 0),
            dalpha(T * NV, 0), dbeta(T * NV, 0), dstate0;
        const std::vector<int64_t> state0(NV * DV * DK, 0), dstate(NV * DV * DK, 0);
        deltanet::DeltaRuleBwd(dn.q, dn.k, dn.v, dn.alpha, dn.beta, do_rule, dstate, T, NK, NV, DK, DV,
                               state0, dq, dk, dv, dalpha, dbeta, dstate0);

        // The gates: alpha = exp(gate), gate = a_scale * softplus(a + dt).
        const apm::Tensor& a_scale = *ctx.model->Get(p + "a_scale");
        Mat da(T * NV, 0), db(T * NV, 0);
        for (size_t t = 0; t < T; ++t) {
            for (size_t hh = 0; hh < NV; ++hh) {
                const int64_t dgate = RDiv(dalpha[t * NV + hh] * dn.alpha[t * NV + hh], ONE);
                const int64_t dsp = RDiv(dgate * a_scale.i64(hh), ONE);
                da[t * NV + hh] = RDiv(dsp * Sigmoid(dn.a_arg[t * NV + hh]), ONE);
                const int64_t sg = dn.beta[t * NV + hh];
                db[t * NV + hh] = RDiv(dbeta[t * NV + hh] * RDiv(sg * (ONE - sg), ONE), ONE);
            }
        }

        // The L2 norms, then the silu and the conv.
        Mat dconv(T * CH, 0);
        for (size_t t = 0; t < T; ++t) {
            for (size_t kh = 0; kh < NK; ++kh) {
                Mat xrow(DK), drow(DK);
                for (size_t d = 0; d < DK; ++d) xrow[d] = Silu(dn.conv[t * CH + kh * DK + d]);
                Mat qdy(&dq[(t * NK + kh) * DK], &dq[(t * NK + kh) * DK] + DK);
                deltanet::L2NormBwd(xrow, dn.q_den[t * NK + kh], qdy, drow);
                std::copy(drow.begin(), drow.end(), &dconv[t * CH + kh * DK]);
                for (size_t d = 0; d < DK; ++d) xrow[d] = Silu(dn.conv[t * CH + KD + kh * DK + d]);
                Mat kdy(&dk[(t * NK + kh) * DK], &dk[(t * NK + kh) * DK] + DK);
                deltanet::L2NormBwd(xrow, dn.k_den[t * NK + kh], kdy, drow);
                std::copy(drow.begin(), drow.end(), &dconv[t * CH + KD + kh * DK]);
            }
            for (size_t d = 0; d < VD; ++d) dconv[t * CH + 2 * KD + d] = dv[t * VD + d];
        }
        Mat dscaled(T * CH, 0);
        for (size_t i = 0; i < dscaled.size(); ++i) dscaled[i] = SiluBwd(dconv[i], dn.conv[i]);
        std::vector<int64_t> cw(CH * cfg.linear_attention_conv_kernel), cexps(CH);
        const apm::Tensor& cwt = *ctx.model->Get(p + "conv.q");
        const apm::Tensor& cet = *ctx.model->Get(p + "conv.s");
        for (size_t i = 0; i < cw.size(); ++i) cw[i] = cwt.i8()[i];
        for (size_t ch = 0; ch < CH; ++ch) cexps[ch] = cet.i64(ch);
        const std::vector<int64_t> dmixed = deltanet::Conv1dCausalBwd(
            dn.conv, T, CH, cw, cfg.linear_attention_conv_kernel, dscaled, cexps);

        // The six projections of the block; the output one is done above.
        Mat dqp(T * KD), dkp(T * KD), dvp(T * VD);
        for (size_t t = 0; t < T; ++t) {
            std::copy(&dmixed[t * CH], &dmixed[t * CH] + KD, &dqp[t * KD]);
            std::copy(&dmixed[t * CH + KD], &dmixed[t * CH + 2 * KD], &dkp[t * KD]);
            std::copy(&dmixed[t * CH + 2 * KD], &dmixed[t * CH + CH], &dvp[t * VD]);
        }
        const std::vector<int64_t>* pieces[6] = {&dqp, &dkp, &dvp, &dz, &db, &da};
        const std::vector<int64_t>* scales[6] = {&dn.qp_m, &dn.kp_m, &dn.vp_m, &dn.zp_m, &dn.bp_m, &dn.ap_m};
        const char* names[6] = {"q_proj", "k_proj", "v_proj", "z_proj", "b_proj", "a_proj"};
        const uint32_t douts[6] = {static_cast<uint32_t>(KD), static_cast<uint32_t>(KD),
                                   static_cast<uint32_t>(VD), static_cast<uint32_t>(VD),
                                   static_cast<uint32_t>(NV), static_cast<uint32_t>(NV)};
        Mat dh(T * H, 0);
        for (int j = 0; j < 6; ++j) {
            Mat dhin, dw;
            LinearBwd(*pieces[j], *scales[j], c.h, (*ctx.ops)[op0 + j], *(*ctx.scales)[op0 + j],
                      T, H, douts[j], dhin, dw);
            raw.push_back(RawGrad{p + names[j], douts[j], static_cast<uint32_t>(H), dw});
            for (size_t i = 0; i < dh.size(); ++i) dh[i] += dhin[i];
        }

        Mat dxin(T * H);
        for (size_t t = 0; t < T; ++t) {
            RmsNormRowBwd(&dh[t * H], &c.x[t * H], *ctx.model->Get(p + "input_norm"), H, c.h_rms[t],
                          &dxin[t * H]);
        }
        for (size_t i = 0; i < dx.size(); ++i) dx[i] = dx1[i] + dxin[i];
        return;
    }

    // --- the attention part
    Mat datt, dproj;
    LinearBwd(dx1, c.o_m, c.att, (*ctx.ops)[op0 + 3], *(*ctx.scales)[op0 + 3], T, NH * D, H, datt, dproj);
    raw.push_back(RawGrad{p + "o_proj", static_cast<uint32_t>(H), static_cast<uint32_t>(NH * D), dproj});
    for (size_t i = 0; i < T * H; ++i) dx[i] = dx1[i] + datt[i];

    Mat dqr(T * NH * D, 0), dkr(T * KV * D, 0), dvr(T * KV * D, 0);
    std::vector<int64_t> dpr(T), pr(T), dsc(T), ddot(T * T);
    for (size_t hh = 0; hh < NH; ++hh) {
        const size_t kv = hh / (NH / KV);
        for (size_t a = 0; a < T; ++a) {
            // dpr[b] = sum_d datt[a][d] * v[b][d]
            for (size_t b = 0; b < T; ++b) {
                int64_t acc = 0;
                for (size_t d = 0; d < D; ++d) acc += datt[(a * NH + hh) * D + d] * c.v[(b * KV + kv) * D + d];
                dpr[b] = RDiv(acc, ONE);
            }
            for (size_t b = 0; b < T; ++b) pr[b] = c.pr[(hh * T + a) * T + b];
            SoftmaxBwd(dpr.data(), pr.data(), T, dsc.data());
            // sc = dot * isq
            for (size_t b = 0; b < T; ++b) ddot[a * T + b] = RDiv(dsc[b] * ctx.isq, ONE);
            // dq[a][d] = sum_b ddot[a][b] * k[b][d]
            for (size_t d = 0; d < D; ++d) {
                int64_t acc = 0;
                for (size_t b = 0; b < T; ++b) acc += ddot[a * T + b] * c.kr[(b * KV + kv) * D + d];
                dqr[(a * NH + hh) * D + d] = RDiv(acc, ONE);
            }
        }
        // dk[b][d] = sum_a ddot[a][b] * q[a][d]
        for (size_t b = 0; b < T; ++b) {
            for (size_t d = 0; d < D; ++d) {
                int64_t acc = 0;
                for (size_t a = 0; a < T; ++a) acc += ddot[a * T + b] * c.qr[(a * NH + hh) * D + d];
                dkr[(b * KV + kv) * D + d] += RDiv(acc, ONE);
            }
        }
        // dv[b][d] = sum_a pr[a][b] * datt[a][d]
        for (size_t b = 0; b < T; ++b) {
            for (size_t d = 0; d < D; ++d) {
                int64_t acc = 0;
                for (size_t a = 0; a < T; ++a) acc += c.pr[(hh * T + a) * T + b] * datt[(a * NH + hh) * D + d];
                dvr[(b * KV + kv) * D + d] += RDiv(acc, ONE);
            }
        }
    }

    // the rotary embedding, then the norm in front of it
    const apm::Tensor& rc = *ctx.model->Get("rope.cos");
    const apm::Tensor& rs = *ctx.model->Get("rope.sin");
    const size_t half = D / 2;
    for (size_t t = 0; t < T; ++t) {
        for (size_t hh = 0; hh < NH; ++hh) RopeBwd(&dqr[(t * NH + hh) * D], rc, rs, t, half);
        for (size_t kk = 0; kk < KV; ++kk) RopeBwd(&dkr[(t * KV + kk) * D], rc, rs, t, half);
    }
    for (size_t t = 0; t < T; ++t) {
        for (size_t hh = 0; hh < NH; ++hh)
            if (cfg.qk_norm) RmsNormRowBwd(&dqr[(t * NH + hh) * D], &c.qn[(t * NH + hh) * D], *ctx.model->Get(p + "q_norm"), D,
                          c.qn_rms[t * NH + hh], &dqr[(t * NH + hh) * D]);
        for (size_t kk = 0; kk < KV; ++kk)
            if (cfg.qk_norm) RmsNormRowBwd(&dkr[(t * KV + kk) * D], &c.kn[(t * KV + kk) * D], *ctx.model->Get(p + "k_norm"), D,
                          c.kn_rms[t * KV + kk], &dkr[(t * KV + kk) * D]);
    }

    // the three projections
    Mat dqa(T * NH * D), dka(T * KV * D), dva(T * KV * D);
    Mat dha, dhb, dhc, dqw, dkw, dvw;
    LinearBwd(dqr, c.m_q, c.h, (*ctx.ops)[op0 + 0], *(*ctx.scales)[op0 + 0], T, H, NH * D, dha, dqw);
    LinearBwd(dkr, c.m_k, c.h, (*ctx.ops)[op0 + 1], *(*ctx.scales)[op0 + 1], T, H, KV * D, dhb, dkw);
    LinearBwd(dvr, c.m_v, c.h, (*ctx.ops)[op0 + 2], *(*ctx.scales)[op0 + 2], T, H, KV * D, dhc, dvw);
    raw.push_back(RawGrad{p + "q_proj", static_cast<uint32_t>(NH * D), static_cast<uint32_t>(H), dqw});
    raw.push_back(RawGrad{p + "k_proj", static_cast<uint32_t>(KV * D), static_cast<uint32_t>(H), dkw});
    raw.push_back(RawGrad{p + "v_proj", static_cast<uint32_t>(KV * D), static_cast<uint32_t>(H), dvw});

    Mat dh(T * H);
    for (size_t i = 0; i < T * H; ++i) dh[i] = dha[i] + dhb[i] + dhc[i];
    // h = rmsnorm(x)
    for (size_t t = 0; t < T; ++t) {
        std::vector<int64_t> d(H);
        RmsNormRowBwd(&dh[t * H], &c.x[t * H], *ctx.model->Get(p + "input_norm"), H, c.h_rms[t], d.data());
        for (size_t k = 0; k < H; ++k) dx[t * H + k] += d[k];
    }
}

/**
 * The training forward pass: the layers' caches, and the per-op trace.
 *
 * The trace is the quantized input of every weight matmul, in the model's
 * op order, which is what the proof of work's panel is cut from. It is
 * built here rather than in the caller so that the pass the backward pass
 * differentiates and the pass the panel is cut from are one pass: two
 * implementations of the forward would be two things that could drift.
 */
bool TrainForward(const BackwardCtx& ctx, Mat& x, size_t P, std::vector<LayerCache>& caches,
                  std::vector<OpTrace>* trace, bool keep_caches,
                  const std::vector<uint32_t>* boundaries = nullptr, std::vector<Mat>* blocks = nullptr)
{
    const apm::Config& cfg = ctx.model->GetConfig();
    const size_t H = cfg.hidden_size, QD = cfg.num_attention_heads * cfg.head_dim,
                 FF = cfg.intermediate_size;
    // One cache per layer per pass, when the caller needs them (the backward's
    // caller, or the boundary blocks). A trace-only pass reuses one scratch
    // cache: the stack's caches are several GB on a real model, and each
    // layer's trace is cut immediately after it.
    if (keep_caches) caches.assign(size_t{cfg.num_loops} * cfg.num_hidden_layers, LayerCache{});
    const size_t trace_start = trace ? trace->size() : 0;
    LayerCache scratch;
    for (uint32_t loop = 0; loop < cfg.num_loops; ++loop) {
        // The trace keeps the last pass's activation per op (doc/loops.md):
        // the second pass is computed from the first's output, so it proves it.
        if (trace) trace->resize(trace_start);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        LayerCache& cache = keep_caches ? caches[size_t{loop} * cfg.num_hidden_layers + l] : scratch;
        // A boundary's state is the x entering that layer on the first pass;
        // saving only those rows avoids keeping every layer's cache (several
        // GB on a real model) just to read a handful of boundary blocks.
        if (blocks && boundaries && loop == 0) {
            for (size_t bi = 0; bi < boundaries->size(); ++bi) {
                if ((*boundaries)[bi] == l) {
                    if (blocks->size() < boundaries->size()) blocks->resize(boundaries->size());
                    (*blocks)[bi] = x;
                    break;
                }
            }
        }
        LayerFwd(ctx, l, x, P, cache, keep_caches);
        if (!trace) continue;
        const LayerCache& c = cache;
        const uint16_t op0 = IntModel::LayerOpBase(cfg, l);
        const unsigned int rows = static_cast<unsigned int>(P);
        // The quantized inputs, in forward order: the trace's op is the
        // matmul's index in the model, which is the index the ticket names.
        const uint16_t ffn0 = static_cast<uint16_t>(op0 + (cfg.IsLinearLayer(l) ? 7 : 4));
        if (cfg.IsLinearLayer(l)) {
            // The linear-attention half's seven matmuls, in op order.
            const unsigned int VD = static_cast<unsigned int>(cfg.linear_attention_v_heads *
                                                              cfg.linear_attention_value_dim);
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 0), rows, static_cast<unsigned int>(H), c.dn.qp_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 1), rows, static_cast<unsigned int>(H), c.dn.kp_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 2), rows, static_cast<unsigned int>(H), c.dn.vp_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 3), rows, static_cast<unsigned int>(H), c.dn.zp_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 4), rows, static_cast<unsigned int>(H), c.dn.bp_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 5), rows, static_cast<unsigned int>(H), c.dn.ap_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 6), rows, VD, c.dn.o_q});
        } else {
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 0), rows, static_cast<unsigned int>(H), c.q_q});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 1), rows, static_cast<unsigned int>(H), c.q_k});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 2), rows, static_cast<unsigned int>(H), c.q_v});
            trace->push_back(OpTrace{static_cast<uint16_t>(op0 + 3), rows, static_cast<unsigned int>(QD), c.o_q});
        }
        trace->push_back(OpTrace{static_cast<uint16_t>(ffn0 + 0), rows, static_cast<unsigned int>(H), c.g_q});
        trace->push_back(OpTrace{static_cast<uint16_t>(ffn0 + 1), rows, static_cast<unsigned int>(H), c.u_q});
        trace->push_back(OpTrace{static_cast<uint16_t>(ffn0 + 2), rows, static_cast<unsigned int>(FF), c.dn_q});
        }
        // The final norm between passes; the head's norm is the last one.
        if (loop + 1 < cfg.num_loops && !cfg.skip_loop_final_norm) {
            const apm::Tensor& gain = *ctx.model->Get("norm");
            for (size_t t = 0; t < P; ++t) RmsNormRow(&x[t * H], H, gain);
        }
    }
    if (blocks && boundaries) {
        for (size_t bi = 0; bi < boundaries->size(); ++bi) {
            if ((*boundaries)[bi] == cfg.num_hidden_layers) {
                if (blocks->size() < boundaries->size()) blocks->resize(boundaries->size());
                (*blocks)[bi] = x;
            }
        }
    }
    return true;
}

} // namespace

void IntModel::WeightMatmulBackward(uint16_t op, const Mat& dy, const Mat& m, const Mat& x,
                                    size_t T, Mat& dx, Mat& dw) const
{
    const size_t din = m_ops[op].d_in, dout = m_ops[op].d_out;
    LinearBwd(dy, m, x, m_ops[op], *m_scales[op], T, din, dout, dx, dw);
}

std::map<std::string, std::vector<int64_t>> IntModel::LayerBackward(uint32_t l, const Mat& x,
                                                                   const Mat& dx_in, size_t T,
                                                                   Mat& dx) const
{
    BackwardCtx ctx;
    ctx.model = m_model.get();
    ctx.ops = &m_ops;
    ctx.scales = &m_scales;
    ctx.isq = m_isq;
    ctx.products = m_products;
    if (m_head) {
        ctx.head_op = &m_head->op;
        ctx.head_scale = m_head->scale;
    }
    LayerCache cache;
    Mat xf = x;
    LayerFwd(ctx, l, xf, T, cache, true);
    std::vector<RawGrad> raw;
    dx = dx_in;
    LayerBwd(ctx, l, dx, T, cache, raw);
    std::map<std::string, std::vector<int64_t>> out;
    for (const RawGrad& r : raw) out[r.name] = r.v;
    return out;
}

bool IntModel::TrainingTrace(const std::vector<uint32_t>& ids, std::vector<OpTrace>& trace,
                              std::string& error) const
{
    trace.clear();
    const size_t T = ids.size();
    if (T < 2) {
        error = "the training forward pass needs a sequence of at least two tokens";
        return false;
    }
    if (!ValidInput(ids)) {
        error = "the sequence does not fit the model";
        return false;
    }
    // The last token is only a target: the forward runs on the first T - 1
    // positions, each of which predicts the token that follows it.
    const size_t P = T - 1;
    const std::vector<uint32_t> ids_f(ids.begin(), ids.begin() + P);

    BackwardCtx ctx;
    ctx.model = m_model.get();
    ctx.ops = &m_ops;
    ctx.scales = &m_scales;
    ctx.head_op = &m_head->op;
    ctx.head_scale = m_head->scale;
    ctx.isq = m_isq;
    // The products are the one place the hardware may differ, so the
    // training's forward pass honours the same hook the inference path does.
    // With no hook set this is the portable kernel, which is what the
    // profile defines.
    ctx.products = m_products;

    Mat x = Tokens(ids_f);
    std::vector<LayerCache> caches;
    TrainForward(ctx, x, P, caches, &trace, /*keep_caches=*/false);
    return true;
}

bool IntModel::TrainingTrace(const std::vector<uint32_t>& ids, std::vector<OpTrace>& trace,
                             const std::vector<uint32_t>& boundaries,
                             std::vector<std::vector<int64_t>>& blocks, std::string& error) const
{
    trace.clear();
    blocks.clear();
    const apm::Config& c = Config();
    const size_t T = ids.size();
    if (T < 2) {
        error = "the training forward pass needs a sequence of at least two tokens";
        return false;
    }
    if (!ValidInput(ids)) {
        error = "the sequence does not fit the model";
        return false;
    }
    for (size_t i = 0; i < boundaries.size(); ++i) {
        if (boundaries[i] > c.num_hidden_layers) {
            error = "a boundary is outside the model";
            return false;
        }
        if (i > 0 && boundaries[i] <= boundaries[i - 1]) {
            error = "the boundaries are not in ascending order";
            return false;
        }
    }
    // A looped model visits a boundary inside the stack once per pass, so
    // only the whole stack's ends are unambiguous (doc/loops.md).
    if (c.num_loops > 1 && !boundaries.empty() &&
        boundaries != std::vector<uint32_t>{0, c.num_hidden_layers}) {
        error = "a looped model has no boundary inside the stack";
        return false;
    }
    const size_t P = T - 1;
    const std::vector<uint32_t> ids_f(ids.begin(), ids.begin() + P);

    BackwardCtx ctx;
    ctx.model = m_model.get();
    ctx.ops = &m_ops;
    ctx.scales = &m_scales;
    ctx.head_op = &m_head->op;
    ctx.head_scale = m_head->scale;
    ctx.isq = m_isq;
    ctx.products = m_products;

    Mat x = Tokens(ids_f);
    std::vector<LayerCache> caches;
    blocks.clear();
    TrainForward(ctx, x, P, caches, &trace, /*keep_caches=*/false, &boundaries, &blocks);
    return true;
}

bool IntModel::Backprop(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& targets,
                        std::vector<Gradient>& grads, std::string& error) const
{
    if (!m_head) {
        error = "the backward pass needs the v1 decoder profile";
        return false;
    }
    const apm::Config& c = Config();
    const size_t H = c.hidden_size, V = c.vocab_size;
    const size_t T = ids.size();
    if (T < 2 || targets.size() != T) {
        error = "the backward pass needs a sequence and one target per token";
        return false;
    }
    // The last token is only a target: the forward runs on the first T - 1
    // positions, each of which predicts the token that follows it.
    const size_t P = T - 1;
    const std::vector<uint32_t> ids_f(ids.begin(), ids.begin() + P);

    BackwardCtx ctx;
    ctx.model = m_model.get();
    ctx.ops = &m_ops;
    ctx.scales = &m_scales;
    ctx.head_op = &m_head->op;
    ctx.head_scale = m_head->scale;
    ctx.isq = m_isq;
    // The products are the one place the hardware may differ, so the
    // training's forward pass honours the same hook the inference path does.
    // With no hook set this is the portable kernel, which is what the
    // profile defines.
    ctx.products = m_products;

    // --- the layers, forward: one cache per layer per pass, and the state and
    // rms of each inter-pass norm for its backward.
    Mat x = Tokens(ids_f);
    std::vector<LayerCache> caches(size_t{c.num_loops} * c.num_hidden_layers);
    std::vector<Mat> mid_x;
    std::vector<std::vector<int64_t>> mid_rms;
    for (uint32_t loop = 0; loop < c.num_loops; ++loop) {
        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            LayerFwd(ctx, l, x, P, caches[size_t{loop} * c.num_hidden_layers + l], true);
        }
        if (loop + 1 < c.num_loops && !c.skip_loop_final_norm) {
            mid_x.push_back(x);
            std::vector<int64_t> rms(P);
            for (size_t t = 0; t < P; ++t) RmsNormRowFwd(&x[t * H], H, *m_model->Get("norm"), rms[t]);
            mid_rms.push_back(std::move(rms));
        }
    }

    // --- the head
    Mat hn = x;
    std::vector<int64_t> hn_rms(P);
    for (size_t t = 0; t < P; ++t)
        RmsNormRowFwd(&hn[t * H], H, *m_model->Get("norm"), hn_rms[t]);
    std::vector<int8_t> hq;
    std::vector<int64_t> hm, logits;
    LinearFwd(hn.data(), P, H, V, m_head->op, *m_head->scale, hq, hm, logits, m_products);

    // The loss is the sum of the cross-entropies of the positions that have a
    // target, and the gradient of the logits is p - onehot.
    Mat dlogits(P * V);
    {
        std::vector<int64_t> e(V);
        for (size_t t = 0; t < P; ++t) {
            int64_t mx = INT64_MIN;
            for (size_t v = 0; v < V; ++v) mx = std::max(mx, logits[t * V + v]);
            int64_t tot = 0;
            for (size_t v = 0; v < V; ++v) {
                e[v] = IExpNeg(logits[t * V + v] - mx);
                tot += e[v];
            }
            for (size_t v = 0; v < V; ++v)
                dlogits[t * V + v] = RDiv(e[v] * ONE, tot) - (v == targets[t] ? ONE : 0);
        }
    }

    std::vector<RawGrad> raw;
    Mat dhn, dhead;
    LinearBwd(dlogits, hm, hn, m_head->op, *m_head->scale, P, H, V, dhn, dhead);
    raw.push_back(RawGrad{"lm_head", static_cast<uint32_t>(V), static_cast<uint32_t>(H), dhead});

    // The final norm's backward.
    Mat dx(P * H);
    for (size_t t = 0; t < P; ++t)
        RmsNormRowBwd(&dhn[t * H], &x[t * H], *m_model->Get("norm"), H, hn_rms[t], &dx[t * H]);

    // --- the layers, backward: the passes in reverse, and the inter-pass
    // norm's backward between them
    for (uint32_t loop = c.num_loops; loop-- > 0;) {
        for (uint32_t l = c.num_hidden_layers; l-- > 0;) {
            LayerBwd(ctx, l, dx, P, caches[size_t{loop} * c.num_hidden_layers + l], raw);
        }
        if (loop > 0 && !c.skip_loop_final_norm) {
            Mat norm_dx(P * H);
            for (size_t t = 0; t < P; ++t) {
                RmsNormRowBwd(&dx[t * H], &mid_x[loop - 1][t * H], *m_model->Get("norm"), H,
                              mid_rms[loop - 1][t], &norm_dx[t * H]);
            }
            dx = std::move(norm_dx);
        }
    }

    // --- the embedding's gradient
    // x = rdiv(eq * es, 2^14), so the gradient of eq is dx * es / 2^30.
    Mat demb(V * H, 0);
    {
        const apm::Tensor& es = *m_model->Get("embed.s");
        for (size_t t = 0; t < P; ++t) {
            const int64_t s = es.i64(ids_f[t]);
            for (size_t k = 0; k < H; ++k) {
                const int64_t deq = RDiv(dx[t * H + k] * s, int64_t{1} << WS_SHIFT);
                demb[static_cast<size_t>(ids_f[t]) * H + k] += deq;
            }
        }
    }
    raw.push_back(RawGrad{"embed", static_cast<uint32_t>(V), static_cast<uint32_t>(H), demb});

    // --- the quantization
    // The loop shares the weights, so the passes' raw gradients add first -
    // the same result as differentiating the summed loss, before the
    // (linear) quantization.
    if (c.num_loops > 1) {
        std::map<std::string, size_t> seen;
        std::vector<RawGrad> merged;
        merged.reserve(raw.size());
        for (RawGrad& r : raw) {
            const auto it = seen.find(r.name);
            if (it == seen.end()) {
                seen.emplace(r.name, merged.size());
                merged.push_back(std::move(r));
            } else {
                Mat& into = merged[it->second].v;
                for (size_t k = 0; k < into.size(); ++k) into[k] += r.v[k];
            }
        }
        raw = std::move(merged);
    }
    grads.clear();
    for (const RawGrad& r : raw) {
        Gradient g;
        g.name = r.name;
        g.rows = r.rows;
        g.cols = r.cols;
        QuantizeGradRows(r.v, r.rows, r.cols, g.q, g.exps);
        grads.push_back(std::move(g));
    }
    // The names, in order, so that the caller can compare them.
    std::sort(grads.begin(), grads.end(), [](const Gradient& a, const Gradient& b) { return a.name < b.name; });
    return true;
}

IntModel::StateHash IntModel::HashGradient(const Gradient& g)
{
    static const char TAG[] = "ApertureGrad/v1";
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, TAG, sizeof(TAG) - 1);
    unsigned char b[8];
    WriteLE32(b, g.rows);
    blake3_hasher_update(&h, b, 4);
    WriteLE32(b, g.cols);
    blake3_hasher_update(&h, b, 4);
    blake3_hasher_update(&h, g.name.data(), g.name.size());
    for (int64_t e : g.exps) {
        WriteLE64(b, static_cast<uint64_t>(e));
        blake3_hasher_update(&h, b, 8);
    }
    for (int8_t v : g.q) {
        b[0] = static_cast<unsigned char>(v);
        blake3_hasher_update(&h, b, 1);
    }
    StateHash out;
    blake3_hasher_finalize(&h, out.data(), out.size());
    return out;
}

// ------------------------------------------------------------------ tiny --

namespace {

class Xof {
public:
    explicit Xof(const std::vector<unsigned char>& seed)
    {
        blake3_hasher_init(&m_h);
        blake3_hasher_update(&m_h, seed.data(), seed.size());
    }
    std::vector<unsigned char> Read(size_t n)
    {
        std::vector<unsigned char> out(n);
        blake3_hasher_finalize_seek(&m_h, m_pos, out.data(), n);
        m_pos += n;
        return out;
    }

private:
    blake3_hasher m_h;
    uint64_t m_pos{0};
};

struct RawTensor {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    std::vector<unsigned char> bytes;
};


void PushI64(RawTensor& t, int64_t v)
{
    unsigned char b[8];
    WriteLE64(b, static_cast<uint64_t>(v));
    t.bytes.insert(t.bytes.end(), b, b + 8);
}

} // namespace

namespace {

/**
 * The tiny model's tensors, shared by the two profiles.
 *
 * The profiles differ in three places and nowhere else: the head, the weight
 * scales (powers of two, stored as their exponents, under the v1 profile) and
 * the embedding table's scale, which is an activation scale and stays Q16 in
 * both.
 */
struct TinyTensors {
    std::vector<RawTensor> tensors;
    uint32_t H, L, NH, KV, D, FF, V, MAXPOS;
    // The hybrid fixture's shape: the full-attention period and the linear
    // attention's heads and dims. A period of 0 or 1 is the plain decoder.
    uint32_t LP{0}, NK{0}, NV{0}, DK{0}, DV{0}, CK{0};

    bool IsLinear(uint32_t l) const { return LP > 1 && (l + 1) % LP != 0; }
};

/** The tensors, in the order the .apm header lists them. */
TinyTensors BuildTinyTensors(Xof& xof, uint32_t linear_period, uint32_t qk_norm)
{
    TinyTensors t;
    t.H = 256;
    t.L = 2;
    t.NH = 2;
    t.KV = 1;
    t.D = 128;
    t.FF = 768;
    t.V = 257;
    t.MAXPOS = 64;
    t.LP = linear_period;
    // The linear attention's shape: a small Felixitas. d_v * v_heads has to
    // be a multiple of the profile's group so the output projection is a
    // matmul like the others.
    t.NK = 2;
    t.NV = 4;
    t.DK = 32;
    t.DV = 64;
    t.CK = 4;
    auto& tensors = t.tensors;

    auto weight = [&](const std::string& name, uint32_t dout, uint32_t din, int qmax, bool exponent_scale) {
        RawTensor q{name + ".q", "int8", {dout, din}, xof.Read(static_cast<size_t>(dout) * din)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * qmax + 1)) - qmax));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(dout));
        RawTensor s{name + ".s", "int64", {dout}, {}};
        for (uint32_t k = 0; k < dout; ++k) {
            const uint32_t r = ReadLE32(u.data() + 4 * k);
            // The exponent's range is chosen so that the fixture's
            // activations land in the same place a real model's do: the
            // hidden states at about 2^17 and the logits at about 2^16, which
            // is one Q16 unit. A wider range puts the activations far
            // outside the fixed point's range, and a narrower one makes the
            // attention's softmax so sharp that its probabilities round to
            // one-hot - and a one-hot softmax has a zero Jacobian, so the
            // attention would have no gradient at all and the backward pass
            // would not be exercised.
            PushI64(s, exponent_scale ? static_cast<int64_t>(r % 3) - 14
                                      : static_cast<int64_t>((int64_t{1} << 20) + r % (uint32_t{3} << 20)));
        }
        tensors.push_back(std::move(q));
        tensors.push_back(std::move(s));
    };
    auto norm = [&](const std::string& name, uint32_t d) {
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(d));
        RawTensor t{name, "int64", {d}, {}};
        for (uint32_t k = 0; k < d; ++k) PushI64(t, ONE / 2 + ReadLE32(u.data() + 4 * k) % (3 * ONE / 2));
        tensors.push_back(std::move(t));
    };

    // The embedding table's scale is an activation scale and stays Q16 in both
    // profiles; only the weight matmuls' scales become exponents.
    weight("embed", t.V, t.H, 127, false);
    const uint32_t shapes[7][2] = {{t.NH * t.D, t.H}, {t.KV * t.D, t.H}, {t.KV * t.D, t.H},
                                   {t.H, t.NH * t.D}, {t.FF, t.H}, {t.FF, t.H}, {t.H, t.FF}};
    const uint32_t KD = t.NK * t.DK, VD = t.NV * t.DV, CH = 2 * KD + VD;
    for (uint32_t i = 0; i < t.L; ++i) {
        const std::string p = strprintf("layers.%u.", i);
        norm(p + "input_norm", t.H);
        norm(p + "post_norm", t.H);
        if (t.IsLinear(i)) {
            // The linear-attention layer's seven weight matmuls, in the op
            // order, then its conv, its gates and its norm.
            weight(p + "q_proj", KD, t.H, QMAX, true);
            weight(p + "k_proj", KD, t.H, QMAX, true);
            weight(p + "v_proj", VD, t.H, QMAX, true);
            weight(p + "z_proj", VD, t.H, QMAX, true);
            weight(p + "b_proj", t.NV, t.H, QMAX, true);
            weight(p + "a_proj", t.NV, t.H, QMAX, true);
            weight(p + "o_proj", t.H, VD, QMAX, true);
            {
                RawTensor cq{p + "conv.q", "int8", {t.CK, CH}, xof.Read(static_cast<size_t>(t.CK) * CH)};
                for (auto& b : cq.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * QMAX + 1)) - QMAX));
                const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(CH));
                RawTensor csk{p + "conv.s", "int64", {CH}, {}};
                for (uint32_t ch = 0; ch < CH; ++ch) PushI64(csk, static_cast<int64_t>(ReadLE32(u.data() + 4 * ch) % 3) - 14);
                tensors.push_back(std::move(cq));
                tensors.push_back(std::move(csk));
            }
            {
                const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(t.NV));
                RawTensor d{p + "dt_bias", "int64", {t.NV}, {}};
                RawTensor a{p + "a_scale", "int64", {t.NV}, {}};
                for (uint32_t k = 0; k < t.NV; ++k) {
                    const uint32_t r = ReadLE32(u.data() + 4 * k);
                    PushI64(d, static_cast<int64_t>(r % (2 * ONE)) - ONE);
                    PushI64(a, -static_cast<int64_t>(ONE / 4 + r % (ONE / 2)));
                }
                tensors.push_back(std::move(d));
                tensors.push_back(std::move(a));
            }
            norm(p + "norm", t.DV);
        } else {
            // A Llama-shaped model has no per-head q/k norm, and then the
            // tensors are not there at all.
            if (qk_norm) {
                norm(p + "q_norm", t.D);
                norm(p + "k_norm", t.D);
            }
            for (int pr = 0; pr < 4; ++pr) weight(p + PROJ[pr], shapes[pr][0], shapes[pr][1], QMAX, true);
        }
        weight(p + "gate_proj", t.FF, t.H, QMAX, true);
        weight(p + "up_proj", t.FF, t.H, QMAX, true);
        weight(p + "down_proj", t.H, t.FF, QMAX, true);
    }
    norm("norm", t.H);
    {
        // The decoder head: [vocab_size, hidden_size].
        RawTensor q{"lm_head.weight", "int8", {t.V, t.H}, xof.Read(static_cast<size_t>(t.V) * t.H)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * QMAX + 1)) - QMAX));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(t.V));
        RawTensor sc{"lm_head.scale", "int64", {t.V}, {}};
        for (uint32_t k = 0; k < t.V; ++k) PushI64(sc, static_cast<int64_t>(ReadLE32(u.data() + 4 * k) % 3) - 14);
        tensors.push_back(std::move(q));
        tensors.push_back(std::move(sc));
    }
    RawTensor cs{"rope.cos", "int64", {t.MAXPOS, t.D / 2}, {}}, sn{"rope.sin", "int64", {t.MAXPOS, t.D / 2}, {}};
    for (uint32_t pos = 0; pos < t.MAXPOS; ++pos) {
        for (uint32_t f = 0; f < t.D / 2; ++f) {
            const double inv = 1.0 / std::pow(1e6, static_cast<double>(2 * f) / t.D);
            const double ang = static_cast<double>(pos) * inv;
            PushI64(cs, static_cast<int64_t>(std::nearbyint(std::cos(ang) * ONE)));
            PushI64(sn, static_cast<int64_t>(std::nearbyint(std::sin(ang) * ONE)));
        }
    }
    tensors.push_back(std::move(cs));
    tensors.push_back(std::move(sn));
    return t;
}

/** The .apm image: the header and the tensors. */
std::vector<unsigned char> BuildTinyImage(Xof& xof, uint32_t seed, uint32_t linear_period, uint32_t qk_norm,
                                        uint32_t num_loops = 1)
{
    const TinyTensors t = BuildTinyTensors(xof, linear_period, qk_norm);
    const unsigned char bytes_tok[] = {'b', 'y', 't', 'e', 's'};
    // Canonical JSON header, identical to json.dumps(sort_keys=True, separators=(",", ":")).
    std::string header = "{\"config\":{";
    header += "\"arch\":\"qwen3-decoder\",\"eos_token_id\":256,";
    header += strprintf("\"head_dim\":%u,\"hidden_size\":%u,\"intermediate_size\":%u,", t.D, t.H, t.FF);
    if (linear_period > 1) {
        header += strprintf("\"linear_attention_conv_kernel\":%u,\"linear_attention_k_heads\":%u,"
                            "\"linear_attention_key_dim\":%u,\"linear_attention_period\":%u,"
                            "\"linear_attention_v_heads\":%u,\"linear_attention_value_dim\":%u,",
                            t.CK, t.NK, t.DK, t.LP, t.NV, t.DV);
    }
    header += strprintf("\"max_positions\":%u,", t.MAXPOS);
    header += strprintf("\"num_attention_heads\":%u,\"num_hidden_layers\":%u,\"num_key_value_heads\":%u,", t.NH, t.L, t.KV);
    // Only when not the default: the existing fixtures' ids must not change.
    if (num_loops != 1) header += strprintf("\"num_loops\":%u,", num_loops);
    header += "\"pooling\":\"decoder\",\"profile\":\"aperture-int-v1\",";
    if (!qk_norm) header += "\"qk_norm\":0,";
    header += strprintf("\"qmax\":%d,\"source\":\"%s(seed=%u)\",\"tokenizer\":\"bytes\",", QMAX,
                        linear_period > 1 ? "tiny_hybrid_model" : "tiny_decoder_model", seed);
    header += strprintf("\"tokenizer_blake3\":\"%s\",\"vocab_size\":%u},\"tensors\":[", apm::Blake3Hex(bytes_tok, sizeof(bytes_tok)), t.V);
    uint64_t off = 0;
    for (size_t k = 0; k < t.tensors.size(); ++k) {
        const RawTensor& ten = t.tensors[k];
        std::string shape;
        for (size_t d = 0; d < ten.shape.size(); ++d) shape += (d ? "," : "") + strprintf("%u", ten.shape[d]);
        header += strprintf("%s[\"%s\",\"%s\",[%s],%u,%u]", k ? "," : "", ten.name, ten.dtype, shape, off, ten.bytes.size());
        off += ten.bytes.size() + (64 - ten.bytes.size() % 64) % 64;
    }
    header += "]}";

    std::vector<unsigned char> out{'A', 'P', 'M', 'O', 'D', 'E', 'L', '1'};
    unsigned char hl[4];
    WriteLE32(hl, static_cast<uint32_t>(header.size()));
    out.insert(out.end(), hl, hl + 4);
    out.insert(out.end(), header.begin(), header.end());
    out.resize(out.size() + (64 - out.size() % 64) % 64, 0);
    for (const RawTensor& ten : t.tensors) {
        out.insert(out.end(), ten.bytes.begin(), ten.bytes.end());
        out.resize(out.size() + (64 - ten.bytes.size() % 64) % 64, 0);
    }
    return out;
}

} // namespace

std::vector<unsigned char> BuildTinyMoEModel(uint32_t seed)
{
    // The mixture-of-experts fixture: the decoder's shape, with four experts
    // of width 128 and two chosen per token. The XOF seed matches the Python
    // reference's BLAKE3-XOF("ApertureTinyMoE/v1" || seed as u32 LE), and the
    // tensors are read in the same order on both sides.
    std::vector<unsigned char> xs{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'T', 'i', 'n', 'y', 'M', 'o', 'E', '/', 'v', '1'};
    unsigned char sb[4];
    WriteLE32(sb, seed);
    xs.insert(xs.end(), sb, sb + 4);
    Xof xof(xs);

    const uint32_t H = 256, L = 2, NH = 2, KV = 1, D = 128, V = 257, MAXPOS = 64, E = 4, K = 2, EF = 256;
    std::vector<RawTensor> tensors;
    auto weight = [&](const std::string& name, uint32_t dout, uint32_t din, int qmax, bool exponent_scale) {
        RawTensor q{name + ".q", "int8", {dout, din}, xof.Read(static_cast<size_t>(dout) * din)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * qmax + 1)) - qmax));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(dout));
        RawTensor s{name + ".s", "int64", {dout}, {}};
        for (uint32_t k = 0; k < dout; ++k) {
            const uint32_t r = ReadLE32(u.data() + 4 * k);
            PushI64(s, exponent_scale ? static_cast<int64_t>(r % 3) - 14
                                      : static_cast<int64_t>((int64_t{1} << 20) + r % (uint32_t{3} << 20)));
        }
        tensors.push_back(std::move(q));
        tensors.push_back(std::move(s));
    };
    auto norm = [&](const std::string& name, uint32_t d) {
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(d));
        RawTensor t{name, "int64", {d}, {}};
        for (uint32_t k = 0; k < d; ++k) PushI64(t, ONE / 2 + ReadLE32(u.data() + 4 * k) % (3 * ONE / 2));
        tensors.push_back(std::move(t));
    };
    weight("embed", V, H, 127, false);
    for (uint32_t i = 0; i < L; ++i) {
        const std::string p = strprintf("layers.%u.", i);
        norm(p + "input_norm", H);
        norm(p + "post_norm", H);
        norm(p + "q_norm", D);
        norm(p + "k_norm", D);
        weight(p + "q_proj", NH * D, H, QMAX, true);
        weight(p + "k_proj", KV * D, H, QMAX, true);
        weight(p + "v_proj", KV * D, H, QMAX, true);
        weight(p + "o_proj", H, NH * D, QMAX, true);
        weight(p + "router", E, H, QMAX, true);
        for (uint32_t e = 0; e < E; ++e) {
            const std::string q = strprintf("%sexperts.%u.", p, e);
            weight(q + "gate_proj", EF, H, QMAX, true);
            weight(q + "up_proj", EF, H, QMAX, true);
            weight(q + "down_proj", H, EF, QMAX, true);
        }
        // The shared expert, and its gate, in the profile's op order.
        weight(p + "shared_gate", 1, H, QMAX, true);
        weight(p + "shared_expert.gate_proj", EF, H, QMAX, true);
        weight(p + "shared_expert.up_proj", EF, H, QMAX, true);
        weight(p + "shared_expert.down_proj", H, EF, QMAX, true);
    }
    norm("norm", H);
    {
        RawTensor q{"lm_head.weight", "int8", {V, H}, xof.Read(static_cast<size_t>(V) * H)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * QMAX + 1)) - QMAX));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(V));
        RawTensor sc{"lm_head.scale", "int64", {V}, {}};
        for (uint32_t k = 0; k < V; ++k) PushI64(sc, static_cast<int64_t>(ReadLE32(u.data() + 4 * k) % 3) - 14);
        tensors.push_back(std::move(q));
        tensors.push_back(std::move(sc));
    }
    RawTensor cs{"rope.cos", "int64", {MAXPOS, D / 2}, {}}, sn{"rope.sin", "int64", {MAXPOS, D / 2}, {}};
    for (uint32_t pos = 0; pos < MAXPOS; ++pos) {
        for (uint32_t f = 0; f < D / 2; ++f) {
            const double inv = 1.0 / std::pow(1e6, static_cast<double>(2 * f) / D);
            PushI64(cs, static_cast<int64_t>(std::llround(std::cos(pos * inv) * ONE)));
            PushI64(sn, static_cast<int64_t>(std::llround(std::sin(pos * inv) * ONE)));
        }
    }
    tensors.push_back(std::move(cs));
    tensors.push_back(std::move(sn));

    const unsigned char bytes_tok[] = {'b', 'y', 't', 'e', 's'};
    std::string header = "{\"config\":{";
    header += "\"arch\":\"qwen3-decoder\",\"eos_token_id\":256,";
    header += strprintf("\"head_dim\":%u,\"hidden_size\":%u,\"intermediate_size\":%u,\"max_positions\":%u,", D, H, 0, MAXPOS);
    header += strprintf("\"moe_intermediate_size\":%u,\"num_attention_heads\":%u,\"num_experts\":%u,\"num_experts_per_tok\":%u,", EF, NH, E, K);
    header += strprintf("\"num_hidden_layers\":%u,\"num_key_value_heads\":%u,", L, KV);
    header += "\"pooling\":\"decoder\",\"profile\":\"aperture-int-v1\",";
    header += strprintf("\"qmax\":%d,", QMAX);
    // The shared expert's keys sort between qmax and source.
    header += strprintf("\"shared_expert_gate\":%u,\"shared_expert_intermediate_size\":%u,", 1, EF);
    header += strprintf("\"source\":\"tiny_moe_model(seed=%u)\",\"tokenizer\":\"bytes\",", seed);
    header += strprintf("\"tokenizer_blake3\":\"%s\",\"vocab_size\":%u},\"tensors\":[", apm::Blake3Hex(bytes_tok, sizeof(bytes_tok)), V);
    uint64_t off = 0;
    for (size_t k = 0; k < tensors.size(); ++k) {
        const RawTensor& ten = tensors[k];
        std::string shape;
        for (size_t d = 0; d < ten.shape.size(); ++d) shape += (d ? "," : "") + strprintf("%u", ten.shape[d]);
        header += strprintf("%s[\"%s\",\"%s\",[%s],%u,%u]", k ? "," : "", ten.name, ten.dtype, shape, off, ten.bytes.size());
        off += ten.bytes.size() + (64 - ten.bytes.size() % 64) % 64;
    }
    header += "]}";

    std::vector<unsigned char> out{'A', 'P', 'M', 'O', 'D', 'E', 'L', '1'};
    unsigned char hl[4];
    WriteLE32(hl, static_cast<uint32_t>(header.size()));
    out.insert(out.end(), hl, hl + 4);
    out.insert(out.end(), header.begin(), header.end());
    out.resize(out.size() + (64 - out.size() % 64) % 64, 0);
    for (const RawTensor& ten : tensors) {
        out.insert(out.end(), ten.bytes.begin(), ten.bytes.end());
        out.resize(out.size() + (64 - ten.bytes.size() % 64) % 64, 0);
    }
    return out;
}

std::vector<unsigned char> BuildTinyDecoderModel(uint32_t seed, uint32_t qk_norm, uint32_t num_loops)
{
    // The XOF seed matches the Python reference's
    // BLAKE3-XOF("ApertureTinyDecoder/v1" || seed as u32 LE).
    std::vector<unsigned char> xs{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'T', 'i', 'n', 'y', 'D', 'e', 'c', 'o', 'd', 'e', 'r', '/', 'v', '1'};
    unsigned char sb[4];
    WriteLE32(sb, seed);
    xs.insert(xs.end(), sb, sb + 4);
    Xof xof(xs);
    return BuildTinyImage(xof, seed, 0, qk_norm, num_loops);
}

std::vector<unsigned char> BuildTinyHybridModel(uint32_t seed)
{
    // The hybrid fixture: two layers, the first linear attention and the
    // second full attention (period 2), with the same tensor order in the
    // Python reference.
    std::vector<unsigned char> xs{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'T', 'i', 'n', 'y', 'H', 'y', 'b', 'r', 'i', 'd', '/', 'v', '1'};
    unsigned char sb[4];
    WriteLE32(sb, seed);
    xs.insert(xs.end(), sb, sb + 4);
    Xof xof(xs);
    return BuildTinyImage(xof, seed, 2, 1);
}


} // namespace intmodel
