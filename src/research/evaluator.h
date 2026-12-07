// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_EVALUATOR_H
#define BITCOIN_RESEARCH_EVALUATOR_H

#include <primitives/transaction.h>
#include <research/attestation.h>
#include <script/script.h>
#include <serialize.h>
#include <uint256.h>

#include <cstdint>
#include <string>
#include <vector>

/**
 * The evaluator registry (doc/autoresearch.md, doc/research-market.md,
 * "Evaluator registry").
 *
 * An evaluator registers by paying a bond and declaring the hardware classes
 * it can run. The registry is the set of registrations, and the committee is
 * sampled from it in proportion to vested bond. The bond itself is a separate
 * question (how it is seized); this is the record and the sampling.
 */
namespace research {

/** The tag of the registration's marker. */
extern const char* const EVALUATOR_TAG;

/** What an evaluator declares when it registers. */
struct Evaluator {
    MemberKey key;
    /** The hardware classes it declares, one bit each. */
    uint16_t classes{0};
    /** The output of the registration transaction that holds the bond. */
    uint16_t bond_vout{0};
};

/**
 * The marker: `OP_RETURN "APEV" <key 32> <classes u16 LE> <bond vout u16 LE>`.
 *
 * Provably unspendable, so the declaration cannot be spent back into the
 * chain's data. The bond is the registration transaction's output at
 * `bond_vout` - named rather than guessed, so there is exactly one reading of
 * which output is the bond.
 */
CScript MakeRegistrationScript(const Evaluator& evaluator);

/** Read the marker. Returns false if the script is not exactly one of ours. */
bool ParseRegistrationScript(const CScript& script, Evaluator& out);

/** An evaluator is samplable only after its bond has vested this many blocks. */
static constexpr int VESTING_BLOCKS = 4032;

/** One registration: the evaluator, the bond behind it, and when it was made. */
struct Entry {
    Evaluator evaluator;
    COutPoint bond;
    int height{0};
    /** The bond's value, in satoshis, as the chain saw it at registration. */
    uint64_t bond_value{0};

    SERIALIZE_METHODS(Entry, obj)
    {
        READWRITE(obj.evaluator.key, obj.evaluator.classes, obj.bond, obj.height, obj.bond_value);
    }

    bool operator==(const Entry& other) const
    {
        return evaluator.key == other.evaluator.key && evaluator.classes == other.evaluator.classes &&
               bond == other.bond && height == other.height && bond_value == other.bond_value;
    }
};

/** Whether the entry may be sampled at `height`: its bond has vested. */
bool IsVested(const Entry& entry, int height);

/**
 * Sample `k` evaluators from a registry snapshot, weighted by vested bond.
 *
 * The unvested entries get no weight, so they are never drawn, and the draw
 * itself is SampleCommittee's - the same slot method the settlement's key set
 * comes from, so the committee that signs is the one the sampling rule names.
 */
std::vector<size_t> SampleFromRegistry(const uint256& seed, const std::vector<Entry>& entries, int height, size_t k);

} // namespace research

#endif // BITCOIN_RESEARCH_EVALUATOR_H
