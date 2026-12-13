// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// A mutation fuzzer for the chain's untrusted parsers, built with
// AddressSanitizer and UndefinedBehaviorSanitizer: the point is that a
// malformed batch, stage record, settlement, model image or header is caught
// by a sanitizer instead of by a node in production.
//
// It is the project's own harness (contrib/gpu-miner is where the chain's
// C++ is built outside autotools); the build line is in the README.
//
// Not part of the node: no file here is linked into bitcoind.

#include <model/apm.h>
#include <model/powv3.h>
#include <model/round.h>
#include <primitives/block.h>
#include <research/attestation.h>
#include <research/evaluator.h>
#include <research/settlement.h>
#include <streams.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Rng {
    uint64_t s{0x9e3779b97f4a7c15ULL};
    uint64_t next()
    {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
};

/** One mutation of `seed`: a truncation, a bit flip, or a byte insert. */
std::vector<unsigned char> Mutate(Rng& rng, const std::vector<unsigned char>& seed)
{
    std::vector<unsigned char> m = seed;
    if (m.empty()) return m;
    switch (rng.next() % 4) {
    case 0: {
        m.resize(static_cast<size_t>(rng.next() % m.size()));
        break;
    }
    case 1: {
        m[static_cast<size_t>(rng.next() % m.size())] ^= static_cast<unsigned char>(1 + rng.next() % 255);
        break;
    }
    case 2: {
        const size_t at = static_cast<size_t>(rng.next() % m.size());
        m.insert(m.begin() + at, static_cast<unsigned char>(rng.next()));
        break;
    }
    default: {
        const size_t at = static_cast<size_t>(rng.next() % m.size());
        m.erase(m.begin() + at);
        break;
    }
    }
    return m;
}

std::vector<unsigned char> HexBytes(const char* hex)
{
    std::vector<unsigned char> out;
    for (size_t i = 0; hex[i] && hex[i + 1]; i += 2) {
        unsigned v = 0;
        std::sscanf(hex + i, "%2x", &v);
        out.push_back(static_cast<unsigned char>(v));
    }
    return out;
}

} // namespace

int main(int argc, char** argv)
{
    const long iters = argc > 1 ? std::atol(argv[1]) : 200000;
    Rng rng;

    // Seeds that start each parser from a valid input, so the mutations reach
    // the deep paths instead of stopping at the tag.
    intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    const std::vector<unsigned char> corpus_bytes = corpus.Encode();
    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }
    const std::vector<unsigned char> batch_bytes = batch.Encode();
    intmodel::PoWStage stage;
    stage.index = 1;
    stage.input_root.assign(32, 0x11);
    stage.output_root.assign(32, 0x22);
    const std::vector<unsigned char> stage_bytes = stage.Encode();
    intmodel::RoundInputs inputs;
    inputs.corpus_root = corpus.Commitment();
    inputs.seed.assign(32, 7);
    inputs.incumbent_root.assign(32, 8);
    inputs.incumbent_result.assign(32, 0);
    inputs.knobs.lr_q16 = 4096;
    inputs.knobs.beta1_q16 = 58982;
    inputs.knobs.beta2_q16 = 58982;
    inputs.knobs.eps_q16 = 1;
    inputs.repetitions = 1;
    inputs.margin_q16 = 1;
    const std::vector<unsigned char> inputs_bytes = inputs.Encode();
    research::Settlement settlement;
    settlement.family = 0;
    settlement.att.round_id = 7;
    settlement.att.result_root = uint256(HexBytes("0102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f20"));
    settlement.att.score_q16 = -12345;
    settlement.att.heldout_hash = uint256(HexBytes("2122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f40"));
    settlement.att.seed = uint256(HexBytes("4142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f60"));
    settlement.sigs = {std::vector<unsigned char>(64, 0x33)};
    settlement.submitter = std::vector<unsigned char>(34, 0x51);
    settlement.committee = std::vector<unsigned char>(34, 0x52);
    const CScript settlement_script = research::MakeSettlementScript(settlement);
    const std::vector<unsigned char> settlement_bytes(settlement_script.begin(), settlement_script.end());

    const std::vector<unsigned char> apm_bytes = intmodel::BuildTinyDecoderModel(1);

    for (long it = 0; it < iters; ++it) {
        {
            const std::vector<unsigned char> m = Mutate(rng, batch_bytes);
            intmodel::PoWBatch out;
            intmodel::PoWBatch::Decode(m, out);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, stage_bytes);
            intmodel::PoWStage out;
            intmodel::PoWStage::Decode(m, out);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, corpus_bytes);
            intmodel::Corpus out;
            intmodel::Corpus::Decode(m, out);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, inputs_bytes);
            intmodel::RoundInputs out;
            intmodel::RoundInputs::Decode(m, out);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, settlement_bytes);
            research::Settlement out;
            research::ParseSettlementScript(CScript(m.begin(), m.end()), out);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, apm_bytes);
            apm::Model out;
            std::string error;
            out.Load(m, error);
        }
        {
            const std::vector<unsigned char> m = Mutate(rng, batch_bytes);
            CBlockHeader hdr;
            hdr.nVersion = CBlockHeader::VERSION_POWV3;
            try {
                CDataStream s(m, SER_NETWORK, PROTOCOL_VERSION);
                s >> hdr;
            } catch (const std::exception&) {
            }
        }
    }
    std::printf("fuzz: %ld iterations, no sanitizer report\n", iters);
    return 0;
}
