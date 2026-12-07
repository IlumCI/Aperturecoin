// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_ROUNDMODEL_H
#define BITCOIN_MODEL_ROUNDMODEL_H

#include <model/intmodel.h>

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

} // namespace roundmodel

#endif // BITCOIN_MODEL_ROUNDMODEL_H
