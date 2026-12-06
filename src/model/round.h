// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_ROUND_H
#define BITCOIN_MODEL_ROUND_H

#include <stdint.h>

#include <string>
#include <vector>

/**
 * A research round's inputs (doc/research-market.md, "The round's own
 * determinism").
 *
 * The committee does not trust the submitter's numbers: it re-executes the
 * round and reproduces the candidate's weights. For that to be a byte
 * comparison rather than a judgement call, everything the round's result
 * depends on has to be pinned and committed - the corpus, the incumbent, the
 * optimizer's knobs, the seed, the number of repetitions and the significance
 * margin. That set is the round's inputs, and its commitment is what goes on
 * chain.
 *
 * The gradients are deliberately *not* part of this. A verifier re-executes
 * the round, so it recomputes the gradients; committing them would put on
 * chain data that nobody needs and everybody would have to download.
 */
namespace intmodel {

/** The optimizer's constants. The round's hyperparameters, not the profile's. */
struct RoundKnobs {
    int64_t lr_q16{0};    //!< the learning rate
    int64_t beta1_q16{0}; //!< the first moment's decay
    int64_t beta2_q16{0}; //!< the second moment's decay
    int64_t eps_q16{0};   //!< the relative epsilon
};

/** Everything a round's result depends on. */
struct RoundInputs {
    std::vector<unsigned char> corpus_root;    //!< 32 bytes: the corpus's commitment
    std::vector<unsigned char> seed;           //!< 32 bytes: the round's seed
    std::vector<unsigned char> incumbent_root; //!< 32 bytes: the model the round starts from
    RoundKnobs knobs;
    uint32_t repetitions{0};   //!< how many times the round's steps are repeated
    int64_t margin_q16{0};      //!< the significance margin, fixed point

    /** The canonical encoding: the bytes the commitment is a hash of. */
    std::vector<unsigned char> Encode() const;

    /** The commitment: BLAKE3("ApertureRound/v1" || the canonical encoding). */
    std::vector<unsigned char> Commitment() const;

    /** Whether the inputs are well formed. */
    bool Valid() const;
};

/**
 * The hash of a round's result: the weights the round produced.
 *
 * BLAKE3("ApertureWeights/v1" || the profile || the rows || the columns ||
 * the per-row scale exponents || the int8 weights).
 */
std::vector<unsigned char> HashWeights(const std::string& profile,
                                       const std::vector<int8_t>& q,
                                       const std::vector<int64_t>& exps,
                                       uint32_t rows, uint32_t cols);

} // namespace intmodel

#endif // BITCOIN_MODEL_ROUND_H
