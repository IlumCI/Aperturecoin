// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// The cross-hardware equality test for the forward pass.
//
// The CPU reference is the node's own implementation - the same
// `intmodel::IntModel::LinearOp` that consensus runs - and the device side
// is the kernel in aperture_gpu_forward.cu. The comparison is byte for byte,
// over the model's real shapes and over several token sequences and lengths,
// because a matmul that agrees at one length can still disagree at another.
//
// What has to agree, and why it can
// ---------------------------------
// The int8 products and their int32 accumulation are exact, so the device
// may tile them however it likes. The dequantization is not: the profile
// rounds once per group of 256 channels, on that group's accumulator, and
// only then adds the groups' contributions. The group boundaries are
// therefore part of the answer, and a device that accumulated across a
// group boundary would be wrong by a rounding - and wrong *differently* for
// different shapes, which is the worst kind of wrong.
//
// Everything else in the forward pass - the norms, the rope, the attention,
// the head - is scalar integer arithmetic, which every implementation of
// the profile reproduces exactly. The matmul is the only part where the
// hardware can differ, so it is the part that is compared.
//
// The v1 profile is what makes this interesting: its activation scale is per
// tensor rather than per group, and its weight scale is a power of two. Both
// are the same bit pattern on every hardware - which is the property the
// power-of-two scale exists for.

#include <model/intmodel.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace aperture_gpu_forward {
void LinearOp(const int64_t* in, const int8_t* w, const int64_t* wscale, size_t T, size_t din, size_t dout,
              unsigned group, int64_t qmax, int64_t ws_shift, int64_t* out);
} // namespace aperture_gpu_forward

int main()
{
    // The tiny decoder model, under the v1 profile.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    if (!model_ptr->Load(image, error)) {
        std::fprintf(stderr, "cannot load the model: %s\n", error.c_str());
        return 1;
    }
    intmodel::IntModel model;
    if (!model.Init(std::move(model_ptr), error)) {
        std::fprintf(stderr, "cannot init the model: %s\n", error.c_str());
        return 1;
    }
    if (!model.IsDecoder()) {
        std::fprintf(stderr, "the model is not the v1 decoder profile\n");
        return 1;
    }

    // The token sequences: several lengths, because a matmul that agrees at
    // one length can still disagree at another.
    const std::vector<std::string> texts{
        "A",
        "ApertureCoin",
        "ApertureCoin is a useful thing",
        "The quick brown fox jumps over the lazy dog, and then does it again, and again.",
    };

    unsigned long compared = 0, mismatched = 0;
    // The sensitivity check: the profile rounds once per group of 256
    // channels, so a device that accumulated the whole row in one
    // accumulator and rounded once would be wrong - but only for the ops
    // whose input is more than one group wide, and only sometimes. If that
    // variant turned out to agree with the node everywhere, the comparison
    // above would be insensitive and would prove nothing.
    unsigned long blind_compared = 0, blind_differing = 0;
    for (const std::string& text : texts) {
        const std::vector<uint32_t> ids = model.TokenizeBytes(text);
        const size_t T = ids.size();
        // The forward pass, run layer by layer, recording the activations
        // each weight matmul consumed - so the comparison is over the
        // numbers the model really sees, not over noise.
        std::vector<int64_t> x = model.Tokens(ids);
        std::vector<std::vector<int64_t>> op_inputs;
        std::vector<intmodel::OpTrace> trace;
        for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
            model.Layer(l, x, T, &trace, &op_inputs);
        }

        // The trace and the recorded inputs are in the same order: the trace
        // holds the quantized panel of each matmul, and the inputs the
        // activations it came from.
        if (trace.size() != op_inputs.size()) {
            std::fprintf(stderr, "the trace and the inputs disagree in length\n");
            return 1;
        }
        for (size_t k = 0; k < trace.size(); ++k) {
            const uint16_t op = trace[k].op;
            const size_t din = trace[k].d_in;
            const size_t dout = model.Ops()[op].d_out;
            const std::vector<int64_t>& in = op_inputs[k];
            if (in.size() != T * din) {
                std::fprintf(stderr, "the recorded input has the wrong shape\n");
                return 1;
            }

            const std::vector<int64_t> cpu = model.LinearOp(op, in, T);
            std::vector<int64_t> gpu(T * dout, 0);
            const std::vector<int64_t> mult = model.WeightMultipliers(op);
            aperture_gpu_forward::LinearOp(in.data(), model.Ops()[op].w, mult.data(), T, din, dout,
                                           intmodel::GROUP, intmodel::QMAX, intmodel::WS_SHIFT, gpu.data());
            for (size_t i = 0; i < cpu.size(); ++i) {
                ++compared;
                if (cpu[i] != gpu[i]) {
                    ++mismatched;
                    if (mismatched <= 8) {
                        std::fprintf(stderr, "op %u index %zu: CPU %lld, GPU %lld\n", op, i,
                                     static_cast<long long>(cpu[i]), static_cast<long long>(gpu[i]));
                    }
                }
            }

            // The blind variant: one accumulator for the whole row, rounded
            // once. It is what a device that ignored the group boundaries
            // would compute, and it has to differ from the node's answer
            // somewhere - otherwise the comparison is not sensitive to the
            // thing it is testing.
            if (din > intmodel::GROUP) {
                const std::vector<int64_t> mult = model.WeightMultipliers(op);
                for (size_t t = 0; t < T; ++t) {
                    int64_t mx = 0;
                    for (size_t k = 0; k < din; ++k) {
                        const int64_t v = in[t * din + k];
                        mx = std::max(mx, v < 0 ? -v : v);
                    }
                    const int64_t safe = mx == 0 ? 1 : mx;
                    std::vector<int8_t> q(din);
                    for (size_t k = 0; k < din; ++k) {
                        q[k] = static_cast<int8_t>(intmodel::RDiv(in[t * din + k] * intmodel::QMAX, safe));
                    }
                    for (size_t o = 0; o < dout; ++o) {
                        int64_t acc = 0;
                        for (size_t k = 0; k < din; ++k) {
                            acc += static_cast<int64_t>(q[k]) * model.Ops()[op].w[o * din + k];
                        }
                        const int64_t blind = intmodel::RDiv(intmodel::RDiv(acc * mult[o], int64_t{1} << intmodel::WS_SHIFT) * mx,
                                                                   intmodel::QMAX);
                        ++blind_compared;
                        if (blind != cpu[t * dout + o]) ++blind_differing;
                    }
                }
            }
        }
    }

    std::printf("%lu values compared, %lu mismatched\n", compared, mismatched);
    std::printf("%lu values in the blind variant, %lu of them differ from the node's\n", blind_compared, blind_differing);
    if (mismatched != 0) {
        std::printf("FAILED\n");
        return 1;
    }
    if (blind_differing == 0) {
        // The comparison would pass even if the device ignored the group
        // boundaries, so it proves nothing.
        std::printf("FAILED: the comparison is not sensitive to the group boundaries\n");
        return 1;
    }
    std::printf("PASSED: the device's matmul is bit-identical to the node's\n");
    return 0;
}
