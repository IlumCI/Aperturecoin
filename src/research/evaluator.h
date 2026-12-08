// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_EVALUATOR_H
#define BITCOIN_RESEARCH_EVALUATOR_H

#include <amount.h>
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
    /**
     * The script the bond returns to when the evaluator unbonds. The chain
     * pays it, not the evaluator's signature, because the bond's script
     * defers to consensus (see BondScript).
     */
    std::vector<unsigned char> owner;
};

/**
 * The bond output's script: P2WSH over `OP_TRUE`.
 *
 * The bond cannot be locked by a script that decides its own fate, because
 * the two things that may happen to it - the owner unbonding after the
 * vesting period, and the chain slashing it - are chainstate, not script
 * facts. So the script permits any spend, and ConnectBlock validates every
 * spend of a registered bond against the registry: the owner's after
 * vesting, or a slash's with proof. A bond is only as safe as that rule,
 * which is why the rule is the piece that is tested.
 */
CScript BondScript();

/** The witness script of BondScript(), which its spenders have to provide. */
CScript BondWitnessScript();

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

/** One registration: the evaluator, the bond behind it, and when it was made. */
struct Entry {
    Evaluator evaluator;
    COutPoint bond;
    int height{0};
    /** The bond's value, in satoshis, as the chain saw it at registration. */
    uint64_t bond_value{0};

    SERIALIZE_METHODS(Entry, obj)
    {
        READWRITE(obj.evaluator.key, obj.evaluator.classes, obj.evaluator.owner, obj.bond, obj.height, obj.bond_value);
    }

    bool operator==(const Entry& other) const
    {
        return evaluator.key == other.evaluator.key && evaluator.classes == other.evaluator.classes &&
               evaluator.owner == other.evaluator.owner && bond == other.bond && height == other.height &&
               bond_value == other.bond_value;
    }
};

/** Whether the entry may be sampled at `height`: its bond has vested. */
bool IsVested(const Entry& entry, int height, int vesting_blocks);

/** The most a bond's return to its owner may lose to the fee, in satoshis. */
static constexpr CAmount BOND_FEE_CAP = 10000;

/** The share of a slashed bond that has to be burned, in basis points. */
static constexpr int64_t SLASH_BURN_BPS = 5000;

/**
 * What a transaction spending the bond `entry.bond` may do, and nothing else:
 *
 * - a slash, if it carries evidence that the bond's holder equivocated (two
 *   conflicting attestations for one round, both signed by it): it has to
 *   burn at least half the bond, and the rest is the slasher's bounty;
 * - an unbond, after the vesting period: it has to pay the owner back, less a
 *   fee of at most BOND_FEE_CAP.
 *
 * Every other spend of a bond is refused, and the bond's script cannot refuse
 * it: the script is OP_TRUE on purpose, because these two outcomes are
 * chainstate, and the chain is the authority.
 */
/** What a bond's spend turned out to be. */
enum class BondSpend { INVALID, UNBOND, SLASH };

BondSpend CheckBondSpend(const CTransaction& tx, const Entry& entry, int height, int vesting_blocks, std::string& why);

/**
 * Sample `k` evaluators from a registry snapshot, weighted by vested bond.
 *
 * The unvested entries get no weight, so they are never drawn, and the draw
 * itself is SampleCommittee's - the same slot method the settlement's key set
 * comes from, so the committee that signs is the one the sampling rule names.
 */
std::vector<size_t> SampleFromRegistry(const uint256& seed, const std::vector<Entry>& entries, int height, size_t k,
                                      int vesting_blocks);

} // namespace research

#endif // BITCOIN_RESEARCH_EVALUATOR_H
