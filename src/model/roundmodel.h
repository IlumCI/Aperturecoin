// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_ROUNDMODEL_H
#define BITCOIN_MODEL_ROUNDMODEL_H

#include <model/intmodel.h>
#include <model/round.h>

#include <string>
#include <vector>

/**
 * The round's model: the student the chain trains (doc/pouw-v3.md).
 *
 * The chain holds it beside the market's embedding model, because the
 * market's model serves embedding requests and the round's model is what
 * the training and the proof of work run on. The two are separate models
 * with separate commitments, and the proof of work's spec names the round's
 * one, so a node with the wrong model refuses the block instead of
 * recomputing a panel from a model the spec does not name.
 *
 * The model's weight matmuls are the ones the v3 proof of work's tickets
 * name, so they are registered with the kernel under the round's own rank.
 */
namespace roundmodel {

/**
 * Load the round's model: `path` if non-empty, otherwise the built-in
 * tiny student when `expected_weights_root` names it. Registers the weight
 * matmuls with the kernel for the v3 proof of work. Returns false with an
 * error message on failure.
 */
bool LoadRoundModel(const std::string& path, const std::string& expected_weights_root, unsigned int rank,
                    bool allow_override, std::string& error);

void UnloadRoundModel();

/** The round's model, or nullptr if none is loaded. */
const intmodel::IntModel* GetRoundModel();

/**
 * The round's model's weight commitment, as hex.
 *
 * Empty if no model is loaded.
 */
std::string RoundModelWeightsRoot();

/**
 * Re-execute a round and report what it produces.
 *
 * The committee does not trust a submitter's numbers: it re-executes the
 * round and compares the weights it gets with the ones the submitter claims.
 * The re-execution is exact because the round is integer-only arithmetic,
 * and because the inputs pin the corpus, the incumbent, the knobs, the seed
 * and the number of repetitions.
 *
 * This is that re-execution, done by the node: the round's inputs are given
 * as bytes, the corpus is fetched by the root the inputs name, and the
 * result's root and commitment come back.
 *
 * The incumbent is the round model the node holds: the inputs name it, and a
 * round that names a different one is refused rather than run against the
 * wrong weights.
 */
struct RoundReplay {
    //! The inputs' commitment: what the round was committed to.
    std::vector<unsigned char> inputs_commitment;
    //! The result's root: the hash of the trained matrices.
    std::vector<unsigned char> result_root;
    //! The result's commitment: the inputs' commitment bound to the result.
    std::vector<unsigned char> result_commitment;
    //! How many optimizer steps were run: the corpus's sequences, times the
    //! repetitions.
    uint64_t steps{0};
};

/**
 * Re-execute a round from the round model the node holds.
 *
 * `inputs` are the round's inputs, read from their canonical encoding.
 * `corpus` is the corpus the inputs name; the caller has checked it against
 * the inputs' corpus root.
 */
bool ReplayRound(const intmodel::RoundInputs& inputs, const intmodel::Corpus& corpus, RoundReplay& out,
                 std::string& error);

} // namespace roundmodel

#endif // BITCOIN_MODEL_ROUNDMODEL_H
