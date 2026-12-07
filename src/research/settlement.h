// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_SETTLEMENT_H
#define BITCOIN_RESEARCH_SETTLEMENT_H

#include <research/attestation.h>
#include <script/script.h>
#include <serialize.h>
#include <uint256.h>

#include <cstdint>
#include <string>
#include <vector>

/**
 * A round's settlement: the statement on chain and the registry's record
 * (doc/autoresearch.md, doc/research-market.md, "Settlement validity").
 *
 * The settlement carries the committee's attestation as a provably
 * unspendable marker, so the statement cannot be spent back into the chain's
 * data, and the record it updates is the family's best result so far. A
 * settlement is valid when enough of the sampled committee signed the
 * attestation and the attestation beats the record by the family's margin -
 * never when it merely differs from it, because a difference the evaluation
 * cannot distinguish from noise is not an improvement.
 */
namespace research {

/** A family is a long-running benchmark with a persistent record. */
using FamilyId = uint32_t;

/** The tag of the settlement's marker. */
extern const char* const SETTLEMENT_TAG;

/** Which way the family's metric improves. */
enum class Metric { LOWER_IS_BETTER, HIGHER_IS_BETTER };

/** A family's record: its best settled result so far. */
struct Record {
    bool exists{false};
    uint64_t round_id{0};
    uint256 result_root;
    int64_t score_q16{0};
    uint256 heldout_hash;

    SERIALIZE_METHODS(Record, obj)
    {
        READWRITE(obj.exists, obj.round_id, obj.result_root, obj.score_q16, obj.heldout_hash);
    }

    bool operator==(const Record& other) const
    {
        if (!exists || !other.exists) return exists == other.exists;
        return round_id == other.round_id && result_root == other.result_root &&
               score_q16 == other.score_q16 && heldout_hash == other.heldout_hash;
    }
};

/** A settlement's statement: the family, and the attestation the committee signed. */
struct Settlement {
    FamilyId family{0};
    Attestation att;
};

/**
 * The marker: `OP_RETURN "APSS" <family u32 LE> <attestation encoding>`.
 *
 * Everything after the OP_RETURN is a push, so the output is provably
 * unspendable.
 */
CScript MakeSettlementScript(const Settlement& settlement);

/** Read the marker. Returns false if the script is not exactly one of ours. */
bool ParseSettlementScript(const CScript& script, Settlement& out);

/**
 * Whether a score beats a record by the family's margin.
 *
 * A record that does not exist is beaten by any score. Otherwise the
 * improvement, in the metric's own direction, has to be at least the margin:
 * a margin of zero would promote noise, and the family's margin is set from
 * the evaluators' repeat variance.
 */
bool BeatsRecord(const Record& record, int64_t score_q16, Metric metric, int64_t margin_q16);

/**
 * The whole rule, composed: the committee's threshold over the attestation,
 * and the attestation's score beating the record by the margin.
 *
 * `why` says which rule failed, because a settlement refused for the wrong
 * reason is a bug that a string can catch.
 */
bool CheckSettlement(const Settlement& settlement, const std::vector<SignedAttestation>& sigs,
                     const std::vector<MemberKey>& committee, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why);

} // namespace research

#endif // BITCOIN_RESEARCH_SETTLEMENT_H
