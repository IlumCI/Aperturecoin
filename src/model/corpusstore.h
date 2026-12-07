// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_CORPUSSTORE_H
#define BITCOIN_MODEL_CORPUSSTORE_H

#include <model/round.h>

#include <cstdint>
#include <string>
#include <vector>

/**
 * The epoch's corpus, on the miner's disk (doc/pouw-v3.md).
 *
 * The corpus is content-addressed by its Merkle root, and it is off chain:
 * the miner fetches it by that root and keeps it locally. The node does not
 * need it: the block carries the window's sequences with their membership
 * proofs, and the node checks those proofs against the root the spec names.
 *
 * So the store is the miner's side of the corpus, and it is only read.
 */
namespace corpusstore {

/**
 * Load the corpus from its canonical encoding.
 *
 * The root is checked against `expected_root`, so a miner that fetched the
 * wrong corpus knows before it mines.
 */
bool Load(const std::vector<unsigned char>& encoding, const std::string& expected_root, std::string& error);

/** Load the corpus from a file. */
bool LoadFile(const std::string& path, const std::string& expected_root, std::string& error);

/**
 * Load the built-in tiny corpus.
 *
 * The real corpus is off chain and fetched by its root, so a test network
 * needs one to exist: this is the built-in one, and it is the corpus the
 * regtest epoch pins.
 */
bool LoadBuiltIn(const std::string& expected_root, std::string& error);

/** The corpus, or nullptr if none is loaded. */
const intmodel::Corpus* Get();

/** The corpus's Merkle root, as hex. Empty if no corpus is loaded. */
std::string Root();

/** The sequence at the index, empty if the index is outside the corpus. */
std::vector<uint32_t> SequenceAt(uint64_t index);

/** The membership proof of the sequence at the index. */
std::vector<std::vector<unsigned char>> ProofAt(uint64_t index);

} // namespace corpusstore

#endif // BITCOIN_MODEL_CORPUSSTORE_H
