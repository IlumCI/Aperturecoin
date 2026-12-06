// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/intmodel.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>
#include <crypto/matmulpow_v2_kernel.h>
#include <tinyformat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <thread>

namespace intmodel {
namespace {

constexpr int64_t LN2_Q16 = 45426;
constexpr int64_t EPS_Q32 = 4295;
constexpr int64_t EXP_A_Q16 = 23495;
constexpr int64_t EXP_B_Q16 = 88670;
constexpr int64_t EXP_C_Q16 = 22544;
const char* const PROJ[7] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

int BitLen(uint64_t x)
{
    int n = 0;
    while (x) {
        ++n;
        x >>= 1;
    }
    return n;
}

using Mat = std::vector<int64_t>; // row-major

/**
 * The weight scale of one output channel.
 *
 * Under the v0 profile the scale is stored as a Q16 value. Under the v1
 * profile it is stored as an exponent and the scale is 2^exponent
 * (doc/protocol-model-v3.md): a power of two is a single bit pattern on every
 * hardware, which is what makes the CPU and the GPU agree bitwise.
 */
int64_t WeightScale(const apm::Tensor& s, size_t o, bool exponent_form)
{
    const int64_t v = s.i64(o);
    if (!exponent_form) return v;
    // The stored value is the exponent of the Q30 multiplier, so the
    // multiplier is 2^exp << 30.
    if (v < -30 || v > 30) return 0;
    return (int64_t{1} << v) << WS_SHIFT;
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

} // namespace

int64_t FloorDiv(int64_t a, int64_t b)
{
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

int64_t RDiv(int64_t a, int64_t b) { return FloorDiv(2 * a + b, 2 * b); }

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

bool IntModel::Init(std::unique_ptr<apm::Model> model, std::string& error)
{
    m_model = std::move(model);
    const apm::Config& c = m_model->GetConfig();
    // The profiles are separate, not variants: the decoder profile has
    // per-tensor activation scales and power-of-two weight scales
    // (doc/protocol-model-v3.md), so a node that understands one must refuse
    // the other rather than compute the wrong answer.
    const bool v0 = c.profile == PROFILE_V0 && c.arch == ARCH_EMBED && c.pooling == POOL_LAST;
    const bool v1 = c.profile == PROFILE_V1 && c.arch == ARCH_DECODE && c.pooling == POOL_DECODE;
    if ((!v0 && !v1) || c.qmax != QMAX) {
        error = "unsupported model profile/arch";
        return false;
    }
    m_decoder = v1;
    if (c.num_attention_heads == 0 || c.num_key_value_heads == 0 || c.num_attention_heads % c.num_key_value_heads != 0 ||
        c.head_dim % 2 != 0 || c.max_positions == 0) {
        error = "bad model config";
        return false;
    }
    m_ops.clear();
    m_scales.clear();
    const uint32_t H = c.hidden_size, FF = c.intermediate_size, QD = c.num_attention_heads * c.head_dim,
                   KD = c.num_key_value_heads * c.head_dim;
    const uint32_t shapes[7][2] = {{QD, H}, {KD, H}, {KD, H}, {H, QD}, {FF, H}, {FF, H}, {H, FF}};
    for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
        for (int p = 0; p < 7; ++p) {
            const std::string base = strprintf("layers.%u.%s", l, PROJ[p]);
            const apm::Tensor* q = m_model->Get(base + ".q");
            const apm::Tensor* s = m_model->Get(base + ".s");
            if (!q || !s || q->dtype != "int8" || s->dtype != "int64" || q->shape.size() != 2 ||
                q->shape[0] != shapes[p][0] || q->shape[1] != shapes[p][1] || s->shape[0] != shapes[p][0] ||
                shapes[p][1] % GROUP != 0) {
                error = "bad tensor " + base;
                return false;
            }
            m_ops.push_back(matmulpow_v2::Op{shapes[p][1], shapes[p][0], q->i8()});
            m_scales.push_back(s);
        }
    }
    for (const char* name : {"embed.q", "embed.s", "norm", "rope.cos", "rope.sin"}) {
        if (!m_model->Get(name)) {
            error = std::string("missing tensor ") + name;
            return false;
        }
    }
    // The decoder head, under the v1 profile only: the v0 profile embeds and
    // has no head.
    m_head.reset();
    if (m_decoder) {
        const apm::Tensor* w = m_model->Get("lm_head.weight");
        const apm::Tensor* sc = m_model->Get("lm_head.scale");
        if (!w || !sc || w->dtype != "int8" || sc->dtype != "int64" || w->shape.size() != 2 ||
            w->shape[0] != c.vocab_size || w->shape[1] != c.hidden_size || c.hidden_size % GROUP != 0) {
            error = "bad tensor lm_head";
            return false;
        }
        m_head = std::make_unique<Head>();
        m_head->op = matmulpow_v2::Op{c.hidden_size, c.vocab_size, w->i8()};
        m_head->scale = sc;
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
    const size_t threads = std::min<size_t>(matmulpow_v2::GetGemmThreads(), n);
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

void IntModel::Layer(uint32_t l, std::vector<int64_t>& x, size_t T, std::vector<OpTrace>* trace) const
{
    const apm::Config& c = Config();
    const size_t H = c.hidden_size, NH = c.num_attention_heads, KV = c.num_key_value_heads, D = c.head_dim;
    auto linear = [&](const Mat& in, size_t din, uint16_t op) {
        const matmulpow_v2::Op& od = m_ops[op];
        const apm::Tensor& ws = *m_scales[op];
        const size_t dout = od.d_out, ng = din / GROUP;
        std::vector<int8_t> q(T * din);
        std::vector<int64_t> m(T * ng);
        for (size_t t = 0; t < T; ++t) {
            for (size_t g = 0; g < ng; ++g) {
                int64_t mx = 0;
                for (size_t k = 0; k < GROUP; ++k) {
                    const int64_t v = in[t * din + g * GROUP + k];
                    mx = std::max(mx, v < 0 ? -v : v);
                }
                m[t * ng + g] = mx;
                const int64_t safe = mx == 0 ? 1 : mx;
                for (size_t k = 0; k < GROUP; ++k)
                    q[t * din + g * GROUP + k] = static_cast<int8_t>(RDiv(in[t * din + g * GROUP + k] * QMAX, safe));
            }
        }
        // Exact per-group int8 products (SIMD kernel, bit-identical to the scalar definition).
        std::vector<int32_t> accs(T * dout * ng);
        matmulpow_v2::GemmGroups(matmulpow_v2::BestBackend(), q.data(), od.w, T, din, dout, accs.data());
        Mat out(T * dout, 0);
        for (size_t t = 0; t < T; ++t) {
            for (size_t o = 0; o < dout; ++o) {
                const int64_t s = WeightScale(ws, o, m_decoder);
                int64_t y = 0;
                for (size_t g = 0; g < ng; ++g) {
                    const int64_t tt = RDiv(int64_t{accs[(t * dout + o) * ng + g]} * s, int64_t{1} << WS_SHIFT);
                    y += RDiv(tt * m[t * ng + g], QMAX);
                }
                out[t * dout + o] = y;
            }
        }
        if (trace) trace->push_back(OpTrace{op, static_cast<unsigned int>(T), static_cast<unsigned int>(din), std::move(q)});
        return out;
    };

    const apm::Tensor& rc = *m_model->Get("rope.cos");
    const apm::Tensor& rs = *m_model->Get("rope.sin");
    const size_t half = D / 2;
    auto rope_norm = [&](Mat& v, size_t heads, const apm::Tensor& g) {
        for (size_t t = 0; t < T; ++t) {
            for (size_t h = 0; h < heads; ++h) {
                int64_t* row = &v[(t * heads + h) * D];
                RmsNormRow(row, D, g);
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
    const uint16_t op0 = static_cast<uint16_t>(l * 7);
    Mat h = x;
    for (size_t t = 0; t < T; ++t) RmsNormRow(&h[t * H], H, *m_model->Get(p + "input_norm"));
    Mat q = linear(h, H, op0 + 0), k = linear(h, H, op0 + 1), v = linear(h, H, op0 + 2);
    rope_norm(q, NH, *m_model->Get(p + "q_norm"));
    rope_norm(k, KV, *m_model->Get(p + "k_norm"));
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
    const Mat o = linear(att, NH * D, op0 + 3);
    for (size_t z = 0; z < x.size(); ++z) x[z] += o[z];
    h = x;
    for (size_t t = 0; t < T; ++t) RmsNormRow(&h[t * H], H, *m_model->Get(p + "post_norm"));
    const size_t FF = c.intermediate_size;
    Mat g = linear(h, H, op0 + 4);
    const Mat u = linear(h, H, op0 + 5);
    for (size_t z = 0; z < g.size(); ++z) g[z] = RDiv(Silu(g[z]) * u[z], ONE);
    const Mat dn = linear(g, FF, op0 + 6);
    for (size_t z = 0; z < x.size(); ++z) x[z] += dn[z];
}

std::vector<int8_t> IntModel::Final(std::vector<int64_t> x, size_t T) const
{
    const size_t H = Config().hidden_size;
    int64_t* last = &x[(T - 1) * H];
    RmsNormRow(last, H, *m_model->Get("norm"));
    int64_t mx = 0;
    for (size_t k = 0; k < H; ++k) mx = std::max(mx, last[k] < 0 ? -last[k] : last[k]);
    std::vector<int8_t> out(H);
    for (size_t k = 0; k < H; ++k) out[k] = static_cast<int8_t>(RDiv(last[k] * 127, mx == 0 ? 1 : mx));
    return out;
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
    for (size_t g = 0; g < ng; ++g) {
        int64_t mx = 0;
        for (size_t k = 0; k < GROUP; ++k) {
            const int64_t v = x[(T - 1) * H + g * GROUP + k];
            mx = std::max(mx, v < 0 ? -v : v);
        }
        m[g] = mx;
        const int64_t safe = mx == 0 ? 1 : mx;
        for (size_t k = 0; k < GROUP; ++k) {
            q[g * GROUP + k] = static_cast<int8_t>(RDiv(x[(T - 1) * H + g * GROUP + k] * QMAX, safe));
        }
    }
    std::vector<int32_t> accs(V * ng);
    matmulpow_v2::GemmGroups(matmulpow_v2::BestBackend(), q.data(), m_head->op.w, 1, H, V, accs.data());
    const apm::Tensor& ws = *m_head->scale;
    std::vector<int64_t> out(V);
    for (size_t o = 0; o < V; ++o) {
        const int64_t sc = WeightScale(ws, o, true);
        int64_t y = 0;
        for (size_t g = 0; g < ng; ++g) {
            const int64_t tt = RDiv(int64_t{accs[o * ng + g]} * sc, int64_t{1} << WS_SHIFT);
            y += RDiv(tt * m[g], QMAX);
        }
        out[o] = y;
    }
    return out;
}

uint32_t IntModel::Decode(const std::vector<uint32_t>& ids) const
{
    const apm::Config& c = Config();
    std::vector<int64_t> x = Tokens(ids);
    const size_t T = x.size() / c.hidden_size;
    for (uint32_t l = 0; l < c.num_hidden_layers; ++l) Layer(l, x, T);
    const std::vector<int64_t> logits = Logits(std::move(x), T);
    uint32_t best = 0;
    for (size_t v = 1; v < logits.size(); ++v) {
        if (logits[v] > logits[best]) best = static_cast<uint32_t>(v);
    }
    return best;
}

IntModel::StateHash IntModel::HashState(uint32_t index, const std::vector<int64_t>& x)
{
    static const char TAG[] = "ApertureState/v0";
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, TAG, sizeof(TAG) - 1);
    unsigned char b[8];
    WriteLE32(b, index);
    blake3_hasher_update(&h, b, 4);
    for (int64_t v : x) {
        WriteLE64(b, static_cast<uint64_t>(v));
        blake3_hasher_update(&h, b, 8);
    }
    StateHash out;
    blake3_hasher_finalize(&h, out.data(), out.size());
    return out;
}

std::vector<int8_t> IntModel::Embed(const std::vector<uint32_t>& ids, std::vector<OpTrace>* trace, std::vector<StateHash>* states) const
{
    if (!ValidInput(ids)) return {};
    const size_t T = ids.size();
    std::vector<int64_t> x = Tokens(ids);
    if (states) states->assign(1, HashState(0, x));
    for (uint32_t l = 0; l < Config().num_hidden_layers; ++l) {
        Layer(l, x, T, trace);
        if (states) states->push_back(HashState(l + 1, x));
    }
    return Final(std::move(x), T);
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
};

/** The tensors, in the order the .apm header lists them. */
TinyTensors BuildTinyTensors(Xof& xof, bool decoder)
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
    auto& tensors = t.tensors;

    auto weight = [&](const std::string& name, uint32_t dout, uint32_t din, int qmax, bool exponent_scale) {
        RawTensor q{name + ".q", "int8", {dout, din}, xof.Read(static_cast<size_t>(dout) * din)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * qmax + 1)) - qmax));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(dout));
        RawTensor s{name + ".s", "int64", {dout}, {}};
        for (uint32_t k = 0; k < dout; ++k) {
            const uint32_t r = ReadLE32(u.data() + 4 * k);
            PushI64(s, exponent_scale ? static_cast<int64_t>(r % 41) - 20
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
    for (uint32_t i = 0; i < t.L; ++i) {
        const std::string p = strprintf("layers.%u.", i);
        norm(p + "input_norm", t.H);
        norm(p + "post_norm", t.H);
        norm(p + "q_norm", t.D);
        norm(p + "k_norm", t.D);
        for (int pr = 0; pr < 7; ++pr) weight(p + PROJ[pr], shapes[pr][0], shapes[pr][1], QMAX, decoder);
    }
    norm("norm", t.H);
    if (decoder) {
        // The decoder head: [vocab_size, hidden_size].
        RawTensor q{"lm_head.weight", "int8", {t.V, t.H}, xof.Read(static_cast<size_t>(t.V) * t.H)};
        for (auto& b : q.bytes) b = static_cast<unsigned char>(static_cast<int8_t>(static_cast<int>(b % (2 * QMAX + 1)) - QMAX));
        const std::vector<unsigned char> u = xof.Read(4 * static_cast<size_t>(t.V));
        RawTensor sc{"lm_head.scale", "int64", {t.V}, {}};
        for (uint32_t k = 0; k < t.V; ++k) PushI64(sc, static_cast<int64_t>(ReadLE32(u.data() + 4 * k) % 41) - 20);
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
std::vector<unsigned char> BuildTinyImage(Xof& xof, bool decoder, uint32_t seed)
{
    const TinyTensors t = BuildTinyTensors(xof, decoder);
    const unsigned char bytes_tok[] = {'b', 'y', 't', 'e', 's'};
    // Canonical JSON header, identical to json.dumps(sort_keys=True, separators=(",", ":")).
    std::string header = "{\"config\":{";
    if (decoder) {
        header += "\"arch\":\"qwen3-decoder\",\"eos_token_id\":256,";
    } else {
        header += "\"arch\":\"qwen3-embedding\",\"eos_token_id\":256,";
    }
    header += strprintf("\"head_dim\":%u,\"hidden_size\":%u,\"intermediate_size\":%u,\"max_positions\":%u,", t.D, t.H, t.FF, t.MAXPOS);
    header += strprintf("\"num_attention_heads\":%u,\"num_hidden_layers\":%u,\"num_key_value_heads\":%u,", t.NH, t.L, t.KV);
    if (decoder) {
        header += "\"pooling\":\"decoder\",\"profile\":\"aperture-int-v1\",";
        header += strprintf("\"qmax\":%d,\"source\":\"tiny_decoder_model(seed=%u)\",\"tokenizer\":\"bytes\",", QMAX, seed);
    } else {
        header += "\"pooling\":\"last_token\",\"profile\":\"aperture-int-v0\",";
        header += strprintf("\"qmax\":%d,\"source\":\"tiny_model(seed=%u)\",\"tokenizer\":\"bytes\",", QMAX, seed);
    }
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

std::vector<unsigned char> BuildTinyDecoderModel(uint32_t seed)
{
    // The XOF seed matches the Python reference's
    // BLAKE3-XOF("ApertureTinyDecoder/v1" || seed as u32 LE).
    std::vector<unsigned char> xs{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'T', 'i', 'n', 'y', 'D', 'e', 'c', 'o', 'd', 'e', 'r', '/', 'v', '1'};
    unsigned char sb[4];
    WriteLE32(sb, seed);
    xs.insert(xs.end(), sb, sb + 4);
    Xof xof(xs);
    return BuildTinyImage(xof, true, seed);
}

std::vector<unsigned char> BuildTinyModel(uint32_t seed)
{
    // The XOF seed matches the Python reference's
    // BLAKE3-XOF("ApertureTinyModel/v0" || seed as u32 LE).
    std::vector<unsigned char> xs{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'T', 'i', 'n', 'y', 'M', 'o', 'd', 'e', 'l', '/', 'v', '0'};
    unsigned char sb[4];
    WriteLE32(sb, seed);
    xs.insert(xs.end(), sb, sb + 4);
    Xof xof(xs);
    return BuildTinyImage(xof, false, seed);
}

} // namespace intmodel
