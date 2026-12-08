// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_SETTLEMENT_H
#define BITCOIN_RESEARCH_SETTLEMENT_H

#include <research/attestation.h>
#include <research/evaluator.h>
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

    SERIALIZE_METHODS(Settlement, obj) { READWRITE(obj.family, obj.att); }
};

/**
 * The marker: `OP_RETURN "APSS" <family u32 LE> <attestation encoding>`.
 *
 * Everything after the OP_RETURN is a push, so the output is provably
 * unspendable.
 */
CScript MakeSettlementScript(const Settlement& settlement);

/**
 * Whether the script is a settlement marker, by its prefix alone. The policy
 * uses it to exempt the marker from the data-carrier limit: a settlement is
 * the market's statement, and it has to be relayable.
 */
bool IsSettlementScript(const CScript& script);

/** The largest settlement marker the policy relays. */
static constexpr unsigned int MAX_STANDARD_SETTLEMENT_SIZE = 256;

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
 * The members of `committee` that did not attest.
 *
 * A sampled member is *designated*: it is the one the chain expects to do the
 * work, and the verifier's dilemma is exactly that a designated checker who
 * can stay silent has no reason to check (doc/autoresearch.md, "The bond").
 * So silence is not free: it is a fault with a price.
 */
std::vector<MemberKey> AbsentMembers(const std::vector<MemberKey>& committee,
                                     const std::vector<SignedAttestation>& sigs);

/** The fraction of a stake a missed attestation costs, in basis points. */
static constexpr int64_t DILIGENCE_SLASH_BPS = 1000;

/** The family's default margin: the 5% convention, in Q16. */
static constexpr int64_t DEFAULT_MARGIN_Q16 = 3277;

/** The committee's share of a round's reward, in basis points. */
static constexpr int64_t COMMITTEE_SHARE_BPS = 1000;

/** The junior tranche's risk premium over the senior, in basis points. */
static constexpr int64_t JUNIOR_PREMIUM_BPS = 2000;

/** How a slash falls on the two tranches. */
struct TrancheSplit {
    uint64_t junior_lost{0};
    uint64_t senior_lost{0};
};

/**
 * The loss of a slash: the junior tranche takes the first loss, the senior
 * the rest. That order is the whole point of tranching - the capital closest
 * to the operator's decisions pays for them first, and senior capital is only
 * exposed once the junior is gone.
 */
TrancheSplit SplitSlash(uint64_t junior, uint64_t senior, uint64_t slash);

/** How a round's fee share falls on the two tranches. */
struct TrancheFees {
    uint64_t junior{0};
    uint64_t senior{0};
};

/**
 * The fee split: proportional to capital, with the junior's risk premium
 * moved from the senior's part to the junior's. The junior is paid for being
 * first in the loss queue; the senior is paid for being last.
 */
TrancheFees SplitFees(uint64_t fees, uint64_t junior, uint64_t senior, int64_t junior_premium_bps);

/** The diligence penalty on a stake: `bps` of it, rounded down. */
int64_t DiligenceSlash(uint64_t stake, int64_t bps = DILIGENCE_SLASH_BPS);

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

/** The evaluator registry as a verifier of a settlement sees it. */
struct RegistrySnapshot {
    std::vector<Entry> evaluators;
    int height{0};
};

/**
 * The chain-level rule: the committee is sampled from the snapshot with the
 * attestation's own seed, and then the committee's threshold and the record's
 * margin apply.
 *
 * The seed is inside the signed statement, so anyone who has the snapshot can
 * reproduce the draw: the committee that signed is the one the rule names, and
 * neither the submitter nor the members choose it.
 */
bool CheckSettlement(const Settlement& settlement, const std::vector<SignedAttestation>& sigs,
                     const RegistrySnapshot& snapshot, size_t k, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why);

} // namespace research

#endif // BITCOIN_RESEARCH_SETTLEMENT_H
