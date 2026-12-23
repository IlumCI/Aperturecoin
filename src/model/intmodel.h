// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_INTMODEL_H
#define BITCOIN_MODEL_INTMODEL_H

#include <crypto/matmulpow_ticket.h>
#include <crypto/matmulpow_ticket_kernel.h>
#include <model/apm.h>

#include <stdint.h>

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

/**
 * The integer decoder profile "aperture-int-v1" (doc/protocol-model-v3.md).
 * This is a line-by-line port of contrib/aperture-model/aperture_model/intops.py
 * and IntModel; the two must agree bit for bit (golden vectors in
 * src/test/modelprofile_tests.cpp and contrib/aperture-model/test).
 */
namespace intmodel {

static constexpr int FRAC = 16;
static constexpr int64_t ONE = int64_t{1} << FRAC;
static constexpr int QMAX = 95;
static constexpr unsigned int GROUP = 256;
static constexpr int WS_SHIFT = 30;

/**
 * The profile: per-tensor activation scales and power-of-two weight scales
 * (doc/protocol-model-v3.md).
 */
static constexpr const char* PROFILE_V1 = "aperture-int-v1";
static constexpr const char* ARCH_DECODE = "qwen3-decoder";
static constexpr const char* POOL_DECODE = "decoder";

/**
 * The weight scale's exponent range, under the v1 profile.
 *
 * The stored value is the exponent of the Q30 multiplier, so the multiplier is
 * 2^(exp + 30). The accumulator of a weight matmul is at most
 * GROUP * QMAX^2 (each product is at most 95*95 and there are GROUP of them),
 * and the accumulator times the multiplier has to stay inside int64:
 *
 *     GROUP * QMAX^2 * 2^(exp + 30) < 2^62   =>   exp <= 9
 *
 * The lower bound is -30 because the multiplier is stored with 30 fractional
 * bits: a scale below 2^-30 is not representable in that form.
 *
 * A model with an exponent outside the range is invalid, and a node refuses
 * to load it rather than compute a different answer from the one the profile
 * describes.
 */
static constexpr int64_t EXP_MIN = -30;
static constexpr int64_t EXP_MAX = 9;

inline int64_t FloorDiv(int64_t a, int64_t b)
{
    const uint64_t ub = static_cast<uint64_t>(b);
    if (b > 0 && (ub & (ub - 1)) == 0) return a >> __builtin_ctzll(ub);
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}
inline int64_t RDiv(int64_t a, int64_t b) //!< round half up, b > 0
{
    const uint64_t ub = static_cast<uint64_t>(b);
    if (b > 0 && (ub & (ub - 1)) == 0) return (a + (b >> 1)) >> __builtin_ctzll(ub);
    return FloorDiv(2 * a + b, 2 * b);
}
int64_t ISqrt(int64_t n);                  //!< floor sqrt, 0 <= n < 2^62
int BitLen(uint64_t x);                   //!< the number of significant bits, 0 for 0
int64_t AttentionScale(uint32_t head_dim); //!< the integer 1/sqrt(d) in Q16
int64_t IExpNeg(int64_t z);                //!< exp(z) Q16 for z <= 0 Q16
/** RMSNorm over one Q16 row, in place, returning the rms it divided by. */
void RmsNormRowFwd(int64_t* x, size_t d, const apm::Tensor& g, int64_t& rms_out);
/** The gradient of RMSNorm over one row, given the forward's rms. */
void RmsNormRowBwd(const int64_t* dy, const int64_t* x, const apm::Tensor& g, size_t d, int64_t rms, int64_t* dx);
int64_t SiluBwd(int64_t dy, int64_t x);     //!< the gradient of silu
int64_t Sigmoid(int64_t x);
int64_t Silu(int64_t x);

/** Quantized input of one weight matmul (the PoW activation operand). */
struct OpTrace {
    uint16_t op;
    unsigned int rows;
    unsigned int d_in;
    std::vector<int8_t> q;   //!< rows x d_in, |q| <= QMAX
};

class IntModel {
public:
    /** Takes ownership of a loaded .apm model (arch "qwen3-decoder"). */
    bool Init(std::unique_ptr<apm::Model> model, std::string& error);

    const apm::Config& Config() const { return m_model->GetConfig(); }
    const apm::Model& Apm() const { return *m_model; }

    /** Weight matmuls in forward order: op = layer * 7 + {q,k,v,o,gate,up,down}. */
    const std::vector<matmulpow_ticket::Op>& Ops() const { return m_ops; }

    using StateHash = std::array<unsigned char, 32>;

    /**
     * The int8 products of one weight matmul, per group.
     *
     * The forward pass's products are the one place where the hardware can
     * differ: the products are exact in int32, but *which* int8 units
     * compute them is the hardware's business. A device that computes them
     * elsewhere has to produce the same accumulators, so the products are
     * behind a function pointer that a test can point at the device.
     *
     * The accumulator is the CPU's layout: acc[(t * dout + o) * ng + g] is
     * the sum of q[t][k] * w[o][k] over the group g.
     */
    using Products = void (*)(const int8_t* q, const int8_t* w, size_t T, size_t din, size_t dout, int32_t* accs);

    /** The products the forward pass uses. The CPU's, unless a test says otherwise. */
    void SetProducts(Products p) { m_products = p; }

    /** True when the layers' MLP is a mixture of experts (sparse activation). */
    bool IsMoE() const { return Config().num_experts > 1; }

    /**
     * The weight matmuls of one layer, in the order Init registers them.
     *
     * A layer's op count depends on its kind: the attention half is four
     * matmuls for a softmax layer and seven for a linear-attention one (the
     * Gated DeltaNet projections), and the feed-forward block is three more,
     * or the mixture of experts'. So the op index a ticket names is a
     * prefix sum over the layers, and this is the one place that decides it.
     */
    static uint32_t OpsInLayer(const apm::Config& c, uint32_t l);

    /** The first op of a layer. */
    static uint16_t LayerOpBase(const apm::Config& c, uint32_t l);

    /** The weight matmuls of a uniform attention layer (the plain decoder). */
    static uint32_t OpsPerLayer(const apm::Config& c);

    /** The forward pass as single steps. x is T x hidden_size, Q16. */
    bool ValidInput(const std::vector<uint32_t>& ids) const;
    std::vector<int64_t> Tokens(const std::vector<uint32_t>& ids) const;
    /**
     * The stack over x: every layer, num_loops times, with the final norm
     * between passes unless the model defers it (doc/loops.md). The decoder
     * head's norm is the last one; this does not run the head.
     */
    void RunStack(std::vector<int64_t>& x, size_t rows) const;

    void Layer(uint32_t l, std::vector<int64_t>& x, size_t T, std::vector<OpTrace>* trace = nullptr,
               std::vector<std::vector<int64_t>>* op_inputs = nullptr) const;

    /**
     * The linear-attention half of a hybrid layer's block, including its
     * projections and output projection, added into x.
     *
     * Exposed for the cross-hardware check: the device implementation in
     * contrib/gpu-miner has to agree with exactly this, and this is the same
     * code the forward runs.
     */
    void LinearAttentionForward(uint32_t l, std::vector<int64_t>& x, size_t T) const;

    /**
     * The backward of one weight matmul, for the cross-hardware check: the
     * gradient of its input and the raw gradient of its weights.
     *
     * `dy` is the output's gradient, `m` the forward's per-group activation
     * scales and `x` the forward's input; `op` names the matmul.
     */
    void WeightMatmulBackward(uint16_t op, const std::vector<int64_t>& dy,
                              const std::vector<int64_t>& m, const std::vector<int64_t>& x,
                              size_t T, std::vector<int64_t>& dx,
                              std::vector<int64_t>& dw) const;

    /**
     * One layer's backward for the cross-hardware check: from the layer's
     * input and the gradient of its output, the raw gradients of its matrices
     * by name (the same values Backprop quantizes), and the gradient of the
     * input in `dx`.
     *
     * The layer's forward cache is rebuilt from `x`, so the check compares the
     * device against exactly the code the round runs.
     */
    std::map<std::string, std::vector<int64_t>> LayerBackward(uint32_t l, const std::vector<int64_t>& x,
                                                             const std::vector<int64_t>& dx_in, size_t T,
                                                             std::vector<int64_t>& dx) const;

    /**
     * The decoder head's logits for the last token, one per vocabulary entry
     * (Q16). The v1 decoder profile only (doc/protocol-model-v3.md).
     */
    std::vector<int64_t> Logits(std::vector<int64_t> x, size_t T) const;

    /**
     * Greedy decode: the token with the largest logit, ties broken by the
     * smaller index. The v1 decoder profile only.
     */
    uint32_t Decode(const std::vector<uint32_t>& ids) const;
    /**
     * One weight matmul of the forward pass: the activation's quantization,
     * the exact int8 products and the dequantization.
     *
     * This is the arithmetic a GPU has to reproduce bit for bit, so it is one
     * function and not inline code: the node's forward pass and the GPU's
     * harness both call it, so neither can drift from the other.
     *
     * `in` is T x d_in, Q16. The result is T x d_out, Q16. If `q_out` is
     * set, it receives the quantized input - the int8 panel the products are
     * taken over - which is what a device kernel is given.
     *
     * The backend selects the int8 kernel. The portable one is the profile's
     * definition; the accelerated ones must agree with it bit for bit, and
     * a test that compares against a device is only meaningful if the
     * reference is the definition rather than whatever the host happens to
     * have.
     */
    std::vector<int64_t> LinearOp(uint16_t op, const std::vector<int64_t>& in, size_t T,
                                  std::vector<int8_t>* q_out = nullptr,
                                  matmulpow_ticket::Backend backend = matmulpow_ticket::BestBackend()) const;

    /**
     * The weight multipliers of one op, as the forward pass uses them.
     *
     * Under the v1 profile the multiplier is a power of two - 2^(exp + 30) -
     * so it is the same bit pattern on every hardware. A device kernel is
     * given these, not the exponents, so that the two sides cannot disagree
     * about the shift.
     */
    std::vector<int64_t> WeightMultipliers(uint16_t op) const;

    /**
     * One gradient tensor: the int8 values and the per-row scale.
     *
     * Under the v1 profile the scale is a power of two and its exponent is
     * what is stored, exactly as for the weights (doc/protocol-model-v3.md).
     */
    struct Gradient {
        std::string name;
        uint32_t rows{0};
        uint32_t cols{0};
        std::vector<int8_t> q;
        std::vector<int64_t> exps;
    };

    /**
     * The backward pass: the gradients of the next-token cross-entropy.
     *
     * ids is the token sequence and targets[t] is the token that follows
     * ids[t]; the last position has no target and is not used, so the loss is
     * the sum of the cross-entropies of the T - 1 positions that do.
     *
     * The v1 decoder profile only: the v0 profile is forward-only, and a
     * backward pass through a pooling head would not be the same shape.
     *
     * The gradients are returned quantized: the int8 values and the per-row
     * scale exponent. Two nodes that re-execute a round have to reach the
     * same weights, and this is the part of the round that has to agree.
     */
    bool Backprop(const std::vector<uint32_t>& ids, const std::vector<uint32_t>& targets,
                  std::vector<Gradient>& grads, std::string& error) const;

    /**
     * The training forward pass: every weight matmul's quantized input.
     *
     * This is the forward pass the backward pass differentiates, so the
     * activations are the ones the training used. The forward runs over the
     * positions that have a target, so the last token of the sequence is a
     * target and not an input.
     *
     * The trace has one entry per weight matmul, in forward order, and the
     * entry's op is the matmul's index in the model - the index the proof of
     * work's ticket names. The decoder head is not among them: it is not
     * ticket-eligible (doc/protocol-model-v3.md).
     *
     * The v1 decoder profile only, like the backward pass.
     */
    bool TrainingTrace(const std::vector<uint32_t>& ids, std::vector<OpTrace>& trace,
                       std::string& error) const;

    /**
     * The training forward pass, plus the hidden state at layer boundaries.
     *
     * `boundaries` are layer indices in ascending order, each in
     * [0, num_hidden_layers]; the index L is the state after the last layer
     * and 0 is the embedding. `blocks` receives one P x H block per boundary,
     * in the same order, where P is the sequence length minus the target token
     * - the same positions the trace covers.
     *
     * This is what a pipeline stage commits to: the block entering a stage's
     * first layer and the block leaving its last one are both boundaries, so
     * a stage-holder can check a stage from the committed input alone
     * (src/model/stage.h, doc/pouw-v3.md "Stages").
     */
    bool TrainingTrace(const std::vector<uint32_t>& ids, std::vector<OpTrace>& trace,
                       const std::vector<uint32_t>& boundaries,
                       std::vector<std::vector<int64_t>>& blocks, std::string& error) const;

    /** BLAKE3("ApertureGrad/v1" || rows u32 LE || cols u32 LE || name || exps || q). */
    static StateHash HashGradient(const Gradient& g);

    /** Byte tokenizer (tiny/regtest model): UTF-8 bytes then EOS. */
    std::vector<uint32_t> TokenizeBytes(const std::string& text) const;

    /** The decoder head: one weight matmul over the last token's hidden state. */
    struct Head {
        matmulpow_ticket::Op op;
        const apm::Tensor* scale{nullptr};
    };

    /**
     * One of the matrices a round trains.
     *
     * The name is the gradient's name, so a gradient and the matrix it
     * belongs to are matched by name rather than by position. The weight's
     * bytes and the row's scale exponents are writable, because a round
     * puts the trained weights back into the model.
     *
     * The embedding is not here: its scale is an activation scale in Q16,
     * not a power of two, so the optimizer's rule - which speaks the weight
     * scale's exponent - does not apply to it. A round trains the
     * transformer matrices and the head, and leaves the embedding alone.
     */
    struct Matrix {
        std::string name;
        uint32_t rows{0};
        uint32_t cols{0};
        int8_t* w{nullptr};      //!< the weights, rows * cols
        int64_t* scale{nullptr}; //!< the per-row scale exponents, rows
    };

    /** The matrices a round trains, in the profile's order. */
    const std::vector<Matrix>& Matrices() const { return m_trainable; }

private:
    /**
     * The linear-attention half of a hybrid layer's block (Gated DeltaNet):
     * the projections, the causal conv, the delta rule and the z-gated norm,
     * added into `x` like the attention block is.
     */
    void LinearAttention(uint32_t l, const std::vector<int64_t>& h, size_t T, uint16_t op0,
                         std::vector<int64_t>& x, std::vector<OpTrace>* trace,
                         std::vector<std::vector<int64_t>>* op_inputs) const;

    std::unique_ptr<apm::Model> m_model;
    std::vector<matmulpow_ticket::Op> m_ops;
    std::vector<const apm::Tensor*> m_scales;
    std::unique_ptr<Head> m_head;
    std::vector<Matrix> m_trainable;
    int64_t m_isq{0};
    Products m_products{nullptr}; //!< the products, or null for the CPU's
};

/** Build the deterministic tiny model image (doc/protocol-model-v3.md, regtest). */

/**
 * Build the deterministic tiny decoder model image, under the v1 profile
 * (doc/protocol-model-v3.md, regtest). The same shape as the v0 tiny model,
 * plus the decoder head, and the weight scales are powers of two.
 */
std::vector<unsigned char> BuildTinyDecoderModel(uint32_t seed, uint32_t qk_norm = 1, uint32_t num_loops = 1);

/**
 * The tiny hybrid fixture: the same decoder, with the first layer linear
 * attention (Gated DeltaNet) and the second full attention.
 *
 * The Python counterpart is `tiny_hybrid_model` in
 * contrib/aperture-model/aperture_model/qwen3.py, and the two have to agree
 * on every tensor, since the forward's golden vectors are shared.
 */
std::vector<unsigned char> BuildTinyHybridModel(uint32_t seed);

/** The mixture-of-experts fixture: four experts, two per token (doc/protocol-model-v3.md). */
std::vector<unsigned char> BuildTinyMoEModel(uint32_t seed);

} // namespace intmodel

#endif // BITCOIN_MODEL_INTMODEL_H
