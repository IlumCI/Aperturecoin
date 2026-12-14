// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_SETTLEMENT_H
#define BITCOIN_RESEARCH_SETTLEMENT_H

#include <research/attestation.h>
#include <research/evaluator.h>
#include <research/metric.h>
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

/** The tag of a round's commit marker. */
extern const char* const COMMIT_TAG;

/** The tag of a slash's evidence marker. */
extern const char* const SLASH_TAG;

/** The tag of a dispute's marker. */
extern const char* const DISPUTE_TAG;

/** The tag of a resolution's marker. */
extern const char* const RESOLUTION_TAG;

/**
 * The blocks a settlement may be disputed in, and the blocks a dispute may
 * be resolved in (doc/research-market.md, "Round lifecycle").
 */
static constexpr int DISPUTE_WINDOW = 144;
static constexpr int RESOLUTION_WINDOW = 288;

/** The resolution's committee is this many times the settlement's. */
static constexpr size_t DISPUTE_COMMITTEE_MULTIPLIER = 3;

/**
 * A dispute: someone with a bond at stake says the settlement is wrong.
 *
 * `OP_RETURN "APSD" <round id u64> <bond vout u16>` - the bond is the
 * disputer's own, an output of the same transaction, and it is what pays if
 * the dispute fails. The disputer is thereby an evaluator with something to
 * lose, not a signature over a claim.
 */
struct Dispute {
    uint64_t round_id{0};
    uint16_t bond_vout{0};

    SERIALIZE_METHODS(Dispute, obj) { READWRITE(obj.round_id, obj.bond_vout); }
};

CScript MakeDisputeScript(const Dispute& dispute);
bool ParseDisputeScript(const CScript& script, Dispute& out);

/**
 * A resolution: the re-sampled committee's statement about the disputed round.
 *
 * `OP_RETURN "APSR" <round id u64> <attestation> <count u8> <sig 64>...` -
 * the same attestation form the settlement uses, over the result the second
 * committee reached, with its signatures.
 */
struct Resolution {
    uint64_t round_id{0};
    Attestation att;
    std::vector<MemberSig> sigs;

    SERIALIZE_METHODS(Resolution, obj) { READWRITE(obj.round_id, obj.att, obj.sigs); }
};

CScript MakeResolutionScript(const Resolution& resolution);
bool ParseResolutionScript(const CScript& script, Resolution& out);

/** Whether the script is a resolution's marker, by its prefix alone. */
bool IsResolutionScript(const CScript& script);

/**
 * A round's commit: the plan's commitment, before the round runs.
 *
 * The submitter commits `OP_RETURN "APSC" <round_id u64 LE> <family u32 LE>
 * <inputs commitment>`.
 * Everything after the OP_RETURN is a push, so the output is provably
 * unspendable - an output that could be spent would let the commitment be put
 * back into the chain's data, which would make the commit meaningless.
 */
struct RoundCommit {
    uint64_t round_id{0};
    uint256 inputs_commitment;
    /**
     * The research family the round is for. It is committed with the plan,
     * before the result is known, so a submitter cannot settle a round under
     * whichever family's record turns out to be the weakest.
     */
    uint32_t family{0};

    SERIALIZE_METHODS(RoundCommit, obj) { READWRITE(obj.round_id, obj.inputs_commitment, obj.family); }
};

CScript MakeCommitScript(const RoundCommit& commit);

/** Read a commit marker. Returns false if the script is not exactly one of ours. */
bool ParseCommitScript(const CScript& script, RoundCommit& out);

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

/** A settlement's statement: the family, the attestation, and the committee's signatures. */
struct Settlement {
    FamilyId family{0};
    Attestation att;
    /**
     * The committee's signatures over the attestation's commitment. The
     * signers are not named: the committee is drawn from the registry, so a
     * verifier matches each signature to the drawn members.
     */
    std::vector<MemberSig> sigs;
    /**
     * The scripts the reward is paid to. They are not signed - the attestation
     * carries their hashes - but the rule refuses any script that does not
     * hash to what the committee signed, so they cannot be redirected.
     */
    std::vector<unsigned char> submitter;
    std::vector<unsigned char> committee;

    SERIALIZE_METHODS(Settlement, obj) { READWRITE(obj.family, obj.att, obj.sigs, obj.submitter, obj.committee); }
};

/**
 * The marker: `OP_RETURN "APSS" <family u32 LE> <attestation> <count u8> <sig 64>...`.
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

/** Whether the script is a slash's evidence marker, by its prefix alone. */
bool IsSlashScript(const CScript& script);

/** The largest research marker the policy relays: the settlement's signatures, or the slash's evidence. */
static constexpr unsigned int MAX_STANDARD_RESEARCH_MARKER_SIZE = 4096;

/**
 * The blocks between a round's commit and its reveal deadline
 * (doc/research-market.md, "Round lifecycle"). The committee's registry
 * snapshot is taken at the reveal deadline, so this number is what decides
 * which registered evaluators a round can draw from.
 */
static constexpr int REVEAL_WINDOW = 100;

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

/** The diligence penalty on a stake: `bps` of it, rounded down. */
int64_t DiligenceSlash(uint64_t stake, int64_t bps = DILIGENCE_SLASH_BPS);

/**
 * The evidence of equivocation: two conflicting attestations for one round,
 * each signed by the same member.
 *
 * The chain can prove this one fault completely - two signatures by one key
 * over two different statements about the same round - which is why it is the
 * fault a bond is seized for first.
 */
struct SlashEvidence {
    Attestation a, b;
    MemberSig sig_a, sig_b;

    SERIALIZE_METHODS(SlashEvidence, obj) { READWRITE(obj.a, obj.b, obj.sig_a, obj.sig_b); }
};

/** The evidence marker: `OP_RETURN "APSL" <att a> <sig a> <att b> <sig b>`. */
CScript MakeSlashScript(const SlashEvidence& evidence);
bool ParseSlashScript(const CScript& script, SlashEvidence& out);

/**
 * Whether the evidence proves that `key` equivocated: the two attestations
 * are for the same round, they differ, and both signatures are the key's.
 * `why` says which part failed.
 */
bool CheckEquivocation(const MemberKey& key, const SlashEvidence& evidence, std::string& why);

/** Pair each signature with the committee member that made it. */
bool MatchSignatures(const Attestation& att, const std::vector<MemberSig>& sigs,
                     const std::vector<MemberKey>& committee, std::vector<SignedAttestation>& out);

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
    /** The vesting period the chain enforces at that height. */
    int vesting_blocks{4032};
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
bool CheckSettlement(const Settlement& settlement,
                     const RegistrySnapshot& snapshot, size_t k, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why,
                     std::vector<MemberKey>* absent = nullptr);

} // namespace research

#endif // BITCOIN_RESEARCH_SETTLEMENT_H
