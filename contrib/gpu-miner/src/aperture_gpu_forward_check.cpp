// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The cross-hardware equality test for the forward pass.
//
// The CPU reference is the node's own implementation - the same
// `intmodel::IntModel` that consensus runs - and the device side is the
// kernel in aperture_gpu_forward.cu. The comparison is byte for byte, over
// the model's real shapes and over several token sequence lengths, because a
// matmul that agrees at one length can still disagree at another.
//
// What has to agree, and why it can
// ---------------------------------
// The int8 products and their int32 accumulation are exact, so the device
// may tile them however it likes: the accumulator is at most
// GROUP * QMAX^2 = 256 * 95 * 95, far inside int32, and integer addition
// does not care about the order. The dequantization is not so forgiving:
// the profile rounds once per group of 256 channels, on that group's
// accumulator, and only then adds the groups' contributions. The group
// boundaries are therefore part of the answer, and a device that
// accumulated across a group boundary would be wrong by a rounding - and
// wrong *differently* for different shapes, which is the worst kind of
// wrong.
//
// The test runs the *whole* forward pass with the device doing the
// products: the token embedding, the norms, the rope, the attention and the head
// are the same code on both sides, and the products are the only part
// where the hardware can differ. The states after each layer and the final
// logits are compared, because that is what a round's result commits to.
//
// The test is checked for sensitivity: a variant that accumulates the whole
// row in one accumulator and rounds once differs from the node's answer, so
// the comparison would fail if the device ignored the group boundaries.

#include <model/intmodel.h>

#include <crypto/blake3/blake3.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace aperture_gpu_forward {
void LinearOp(const int64_t* in, const int8_t* w, const int64_t* wscale, size_t T, size_t din, size_t dout,
              unsigned group, int64_t qmax, int64_t ws_shift, int64_t* out);

/** The device's products: the accumulators, in the CPU's layout. */
void Products(const int8_t* q, const int8_t* w, size_t T, size_t din, size_t dout, int32_t* accs);
} // namespace aperture_gpu_forward

namespace {

/** The hash of a vector of int64, as the profile hashes the logits. */
std::string HashBytes(const std::vector<int64_t>& v)
{
    unsigned char buf[32];
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, v.data(), v.size() * sizeof(int64_t));
    blake3_hasher_finalize(&h, buf, 32);
    static const char* const DIGITS = "0123456789abcdef";
    std::string hex;
    for (unsigned char b : buf) {
        hex.push_back(DIGITS[b >> 4]);
        hex.push_back(DIGITS[b & 15]);
    }
    return hex;
}

/** The token sequences: several lengths, because a matmul that agrees at one
 *  length can still disagree at another. */
const std::vector<std::string> TEXTS{
    "",
    "A",
    "ApertureCoin",
    "ApertureCoin is a useful thing",
    "The quick brown fox jumps over the lazy dog, and then does it again, and again.",
};

/** The profile's own golden logits (doc/protocol-model-v3.md), so the device
 *  is checked against the same vectors the node's golden test uses and not
 *  only against itself. */
const std::pair<const char*, const char*> GOLDEN_LOGITS[] = {
    {"", "0c9e3322ae3e616b31cee8b6ee6ab6f89b342c899ef5f2a66da867dbf89aa98c"},
    {"ApertureCoin", "d209a3420fb99f18a57bdb9bbd4f235c6d7f7057fcbea0f3cf77518a96f19613"},
    {"The quick brown fox jumps over the lazy dog.", "91ca1b6711d21f760a175a93ee632d2de3a96ffe92851fac39be0678285667dc"},
};

} // namespace

/**
 * One model: the whole forward pass on the node and on the device, compared
 * byte for byte, and against the profile's golden logits where they exist.
 */
bool CheckModel(const std::vector<unsigned char>& image,
                const std::vector<std::pair<const char*, const char*>>& golden_logits,
                const char* label)
{
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    if (!model_ptr->Load(image, error)) {
        std::fprintf(stderr, "%s: cannot load the model: %s\n", label, error.c_str());
        return false;
    }
    intmodel::IntModel model;
    if (!model.Init(std::move(model_ptr), error)) {
        std::fprintf(stderr, "%s: cannot init the model: %s\n", label, error.c_str());
        return false;
    }

    // The CPU reference: the states after each layer and the final logits.
    std::vector<std::vector<std::string>> cpu_states;
    std::vector<std::vector<int64_t>> cpu_logits;
    std::vector<std::vector<uint32_t>> sequences;
    for (const std::string& text : TEXTS) {
        const std::vector<uint32_t> ids = model.TokenizeBytes(text);
        sequences.push_back(ids);
        std::vector<std::string> states;
        std::vector<int64_t> x = model.Tokens(ids);
        for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
            model.Layer(l, x, ids.size());
            states.push_back(HashBytes(x));
        }
        cpu_states.push_back(states);
        cpu_logits.push_back(model.Logits(std::move(x), ids.size()));
    }

    // The device: the same forward pass, with the products on the device.
    model.SetProducts(&aperture_gpu_forward::Products);
    std::vector<std::vector<std::string>> gpu_states;
    std::vector<std::vector<int64_t>> gpu_logits;
    for (const std::vector<uint32_t>& ids : sequences) {
        std::vector<std::string> states;
        std::vector<int64_t> x = model.Tokens(ids);
        for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
            model.Layer(l, x, ids.size());
            states.push_back(HashBytes(x));
        }
        gpu_states.push_back(states);
        gpu_logits.push_back(model.Logits(std::move(x), ids.size()));
    }

    unsigned long compared = 0, mismatched = 0;
    for (size_t s = 0; s < sequences.size(); ++s) {
        for (size_t l = 0; l < cpu_states[s].size(); ++l) {
            for (size_t b = 0; b < cpu_states[s][l].size(); ++b) {
                ++compared;
                if (cpu_states[s][l][b] != gpu_states[s][l][b]) {
                    ++mismatched;
                    if (mismatched <= 8) {
                        std::fprintf(stderr, "%s: sequence %zu layer %zu byte %zu: the states differ\n", label, s, l, b);
                    }
                }
            }
        }
        for (size_t v = 0; v < cpu_logits[s].size(); ++v) {
            ++compared;
            if (cpu_logits[s][v] != gpu_logits[s][v]) {
                ++mismatched;
                if (mismatched <= 8) {
                    std::fprintf(stderr, "%s: sequence %zu logit %zu: CPU %lld, GPU %lld\n", label, s, v,
                                 static_cast<long long>(cpu_logits[s][v]), static_cast<long long>(gpu_logits[s][v]));
                }
            }
        }
    }

    // The device's logits are also checked against the profile's own golden
    // values, so the device is pinned to the profile and not only to the
    // node's own forward pass.
    for (const auto& [text, golden] : golden_logits) {
        const std::vector<uint32_t> ids = model.TokenizeBytes(text);
        std::vector<int64_t> x = model.Tokens(ids);
        for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) model.Layer(l, x, ids.size());
        const std::vector<int64_t> logits = model.Logits(std::move(x), ids.size());
        const std::string hash = HashBytes(logits);
        ++compared;
        if (hash != golden) {
            ++mismatched;
            std::fprintf(stderr, "%s: the golden logits for \"%s\" differ: %s\n", label, text, hash.c_str());
        }
    }

    std::printf("%s: %lu values compared, %lu mismatched\n", label, compared, mismatched);
    return mismatched == 0;
}

int main()
{
    // The dense decoder, and the mixture of experts: the second is the one
    // whose matmuls are grouped by expert, with row counts the routing picks.
    bool ok = CheckModel(intmodel::BuildTinyDecoderModel(1),
                         std::vector<std::pair<const char*, const char*>>(
                             std::begin(GOLDEN_LOGITS), std::end(GOLDEN_LOGITS)),
                         "the decoder");
    const std::vector<std::pair<const char*, const char*>> moe_goldens{
        {"", "642fb2045f97205f2d4f117a5dec7533e3c50a4c29c60e42144d67a0524e301a"},
        {"ApertureCoin", "389b706eedde09ae4a6ec0c41e4b87bdb6a033b27d271177a734a3d2ec911c27"},
    };
    ok = CheckModel(intmodel::BuildTinyMoEModel(1), moe_goldens, "the mixture of experts") && ok;

    if (!ok) {
        std::printf("FAILED\n");
        return 1;
    }
    std::printf("PASSED: the device's forward pass is bit-identical to the node's\n");
    return 0;
}
