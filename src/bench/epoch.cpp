// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <bench/bench.h>
#include <model/apm.h>
#include <model/intmodel.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// The epoch's per-block cost (doc/pouw-v3.md): every node runs the training's
// forward pass over the block's batch before it accepts the block, so the
// size of the epoch's student is bounded by the block interval, not by
// ambition. These benchmarks measure that pass for candidate sizes.
//
// One iteration is one block's batch: eight sequences of sixteen tokens (a
// small corpus window). The rate printed is blocks/s, so its inverse is the
// seconds one block costs a node - the number the 120 s interval has to hold.

namespace {

/** One weight matrix: int8 values and an exponent per row, in the profile's range. */
void PushMatrix(std::vector<std::pair<std::string, std::vector<unsigned char>>>& out, int64_t& state,
                const std::string& name, uint32_t rows, uint32_t cols, bool activation_scale)
{
    auto next = [&]() { state = state * 6364136223846793005ULL + 1442695040888963407ULL; return static_cast<uint32_t>(state >> 33); };
    std::vector<int8_t> q(static_cast<size_t>(rows) * cols);
    for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(next() % 191) - 95);
    std::vector<int64_t> s(rows);
    for (auto& v : s) v = activation_scale ? (int64_t{1} << 20) + next() % (uint32_t{3} << 20) : static_cast<int64_t>(next() % 3) - 14;
    // The tensors are stored little-endian; the machine is too.
    std::vector<unsigned char> qb(q.size());
    for (size_t i = 0; i < q.size(); ++i) qb[i] = static_cast<unsigned char>(q[i]);
    std::vector<unsigned char> sb(s.size() * sizeof(int64_t));
    std::memcpy(sb.data(), s.data(), sb.size());
    out.emplace_back(name + ".q", std::move(qb));
    out.emplace_back(name + ".s", std::move(sb));
}

/** A decoder .apm image of the given shape, with deterministic weights. */
std::vector<unsigned char> BuildModel(uint32_t H, uint32_t L, uint32_t NH, uint32_t KV, uint32_t D, uint32_t FF,
                                     uint32_t V, uint32_t MAXPOS)
{
    std::vector<std::pair<std::string, std::vector<unsigned char>>> tensors;
    int64_t state = 1;
    auto norm = [&](const std::string& name, uint32_t d) {
        std::vector<int64_t> g(d, int64_t{1} << 16);
        std::vector<unsigned char> b(g.size() * sizeof(int64_t));
        std::memcpy(b.data(), g.data(), b.size());
        tensors.emplace_back(name, std::move(b));
    };
    PushMatrix(tensors, state, "embed", V, H, true);
    const uint32_t shapes[7][2] = {{NH * D, H}, {KV * D, H}, {KV * D, H}, {H, NH * D}, {FF, H}, {FF, H}, {H, FF}};
    const char* const PROJ[7] = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};
    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = strprintf("layers.%u.", l);
        norm(p + "input_norm", H);
        norm(p + "post_norm", H);
        norm(p + "q_norm", D);
        norm(p + "k_norm", D);
        for (int k = 0; k < 7; ++k) PushMatrix(tensors, state, p + PROJ[k], shapes[k][0], shapes[k][1], false);
    }
    norm("norm", H);
    PushMatrix(tensors, state, "lm_head", V, H, false);
    // The head's tensors are named differently from the layers' (intmodel.cpp, Init).
    tensors[tensors.size() - 2].name = "lm_head.weight";
    tensors[tensors.size() - 1].name = "lm_head.scale";
    std::vector<int64_t> cos(static_cast<size_t>(MAXPOS) * (D / 2), int64_t{1} << 16), sin(static_cast<size_t>(MAXPOS) * (D / 2), 0);
    std::vector<unsigned char> cb(cos.size() * 8), sbk(sin.size() * 8);
    std::memcpy(cb.data(), cos.data(), cb.size());
    std::memcpy(sbk.data(), sin.data(), sbk.size());
    tensors.emplace_back("rope.cos", std::move(cb));
    tensors.emplace_back("rope.sin", std::move(sbk));

    std::string header = "{\"config\":{";
    header += "\"arch\":\"qwen3-decoder\",\"eos_token_id\":0,";
    header += strprintf("\"head_dim\":%u,\"hidden_size\":%u,\"intermediate_size\":%u,\"max_positions\":%u,", D, H, FF, MAXPOS);
    header += strprintf("\"num_attention_heads\":%u,\"num_hidden_layers\":%u,\"num_key_value_heads\":%u,", NH, L, KV);
    header += "\"pooling\":\"decoder\",\"profile\":\"aperture-int-v1\",";
    header += "\"qmax\":95,\"source\":\"bench\",\"tokenizer\":\"bytes\",";
    header += strprintf("\"tokenizer_blake3\":\"%s\",\"vocab_size\":%u},\"tensors\":[", apm::Blake3Hex(reinterpret_cast<const unsigned char*>("bytes"), 5), V);
    uint64_t off = 0;
    for (size_t k = 0; k < tensors.size(); ++k) {
        const auto& [name, bytes] = tensors[k];
        header += strprintf("%s[\"%s\",\"%s\",[%u],%u,%u]", k ? "," : "", name,
                            name.size() > 2 && name.substr(name.size() - 2) == ".q" ? "int8" : "int64",
                            1, off, bytes.size());
        off += bytes.size() + (64 - bytes.size() % 64) % 64;
    }
    header += "]}";

    std::vector<unsigned char> out{'A', 'P', 'M', 'O', 'D', 'E', 'L', '1'};
    unsigned char hl[4];
    hl[0] = header.size() & 0xff; hl[1] = (header.size() >> 8) & 0xff;
    hl[2] = (header.size() >> 16) & 0xff; hl[3] = (header.size() >> 24) & 0xff;
    out.insert(out.end(), hl, hl + 4);
    out.insert(out.end(), header.begin(), header.end());
    out.resize(out.size() + (64 - out.size() % 64) % 64, 0);
    for (const auto& [name, bytes] : tensors) {
        out.insert(out.end(), bytes.begin(), bytes.end());
        out.resize(out.size() + (64 - bytes.size() % 64) % 64, 0);
    }
    return out;
}

std::unique_ptr<intmodel::IntModel> LoadModel(const std::vector<unsigned char>& image)
{
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    if (!apm_model->Load(image, error)) throw std::runtime_error(error);
    auto model = std::make_unique<intmodel::IntModel>();
    if (!model->Init(std::move(apm_model), error)) throw std::runtime_error(error);
    return model;
}

/** One block's batch: eight sequences of sixteen tokens, through the training's forward. */
void BlockForward(benchmark::Bench& bench, uint32_t H, uint32_t L, uint32_t NH, uint32_t KV, uint32_t D, uint32_t FF)
{
    const auto model = LoadModel(BuildModel(H, L, NH, KV, D, FF, 4096, 16));
    std::vector<std::vector<uint32_t>> batch(8);
    for (size_t s = 0; s < batch.size(); ++s) {
        for (uint32_t t = 0; t < 16; ++t) batch[s].push_back((s * 7 + t * 13) % 32000);
    }
    std::string error;
    std::vector<intmodel::OpTrace> trace;
    bench.unit("block").run([&] {
        for (const auto& seq : batch) {
            if (!model->TrainingTrace(seq, trace, error)) throw std::runtime_error(error);
        }
        ankerl::nanobench::doNotOptimizeAway(trace.size());
    });
}

} // namespace

// About 0.1B: 12 layers of 768.
void EpochForward100M(benchmark::Bench& bench) { BlockForward(bench, 768, 12, 12, 4, 64, 2048); }
// About 0.25B: 16 layers of 1024.
void EpochForward250M(benchmark::Bench& bench) { BlockForward(bench, 1024, 16, 16, 4, 64, 2816); }
// About 0.5B: 20 layers of 1280.
void EpochForward500M(benchmark::Bench& bench) { BlockForward(bench, 1280, 20, 20, 5, 64, 3584); }

BENCHMARK(EpochForward100M, 1);
BENCHMARK(EpochForward250M, 1);
BENCHMARK(EpochForward500M, 1);
