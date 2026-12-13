// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_REGISTRY_H
#define BITCOIN_RESEARCH_REGISTRY_H

#include <primitives/transaction.h>
#include <research/evaluator.h>
#include <research/settlement.h>
#include <serialize.h>
#include <uint256.h>

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

/**
 * The research registry: the chain's record of registered evaluators and
 * accepted rounds (doc/autoresearch.md).
 *
 * The registry is a fold over the chain, not a mutable database with its own
 * undo path. Each block contributes a Delta - the registrations, the bonds
 * spent and the settlements it contains - and the registry at a height is
 * the genesis registry with every delta up to that height applied in order.
 * That makes it reorg-safe by construction: a block's delta is keyed by the
 * block's hash, so a reorg simply changes which deltas the fold reads, and
 * there is no separate state that can drift from the chain.
 *
 * The per-block deltas are stored in the block index database
 * (CBlockTreeDB::WriteResearchDelta), and the tip's registry is cached in
 * memory and rebuilt from the chain when the cache is stale.
 */
namespace research {

/** A dispute as the chain records it: the round, the disputer's bond and when. */
struct DisputeRecord {
    uint64_t round_id{0};
    COutPoint bond;
    int height{0};

    SERIALIZE_METHODS(DisputeRecord, obj) { READWRITE(obj.round_id, obj.bond, obj.height); }
};

/** A resolution as the chain records it: the re-sampled committee's statement. */
struct ResolutionRecord {
    uint64_t round_id{0};
    Attestation att;
    int height{0};

    SERIALIZE_METHODS(ResolutionRecord, obj) { READWRITE(obj.round_id, obj.att, obj.height); }
};

/**
 * What a block's research content does to the registry: the bonds slashed,
 * the disputes posted and the resolutions reached. ConnectBlock fills it while
 * it validates, and ConnectTip stores it as the block's delta.
 */
struct Outcome {
    std::vector<COutPoint> slashed;
    std::vector<DisputeRecord> disputes;
    std::vector<ResolutionRecord> resolutions;
    /**
     * What the block's settlements paid out of the pool, in satoshis. It is
     * the pool's spend record: without it the balance never falls and the
     * epoch budget keeps paying from a pool that has already spent.
     */
    CAmount paid{0};
};

/** One block's contribution to the registry. */
struct Delta {
    /** The block's height, which the round records need. */
    int height{0};
    /** Evaluator registrations, with the bond's value read from the block. */
    std::vector<Entry> added;
    /** Bonds spent in this block: the entry leaves the registry. */
    std::vector<COutPoint> removed;
    /** Round commits in this block, in block order. */
    std::vector<RoundCommit> committed;
    /** Settlements in this block, in block order. */
    std::vector<Settlement> settled;
    /** Bonds whose holders were slashed in this block. */
    std::vector<COutPoint> slashed;
    /** Disputes posted in this block. */
    std::vector<DisputeRecord> disputes;
    /** Resolutions posted in this block. */
    std::vector<ResolutionRecord> resolutions;
    /** The pool this block paid out, in satoshis. */
    CAmount paid{0};

    SERIALIZE_METHODS(Delta, obj)
    {
        READWRITE(obj.height, obj.added, obj.removed, obj.committed, obj.settled, obj.slashed,
                  obj.disputes, obj.resolutions, obj.paid);
    }

    bool operator==(const Delta& other) const
    {
        return height == other.height && added == other.added && removed == other.removed &&
               committed.size() == other.committed.size() && settled.size() == other.settled.size() &&
               slashed == other.slashed;
    }
};

/** A round's record: its commit, and its settlement once it has one. */
struct RoundRecord {
    /** The round's id, which the record is keyed by. */
    uint64_t round_id{0};
    bool committed{false};
    RoundCommit commit;
    int commit_height{0};
    bool settled{false};
    int settle_height{0};
    uint256 result_root;
    bool disputed{false};
    int dispute_height{0};
    COutPoint dispute_bond;
    bool resolved{false};
    bool overturned{false};

    SERIALIZE_METHODS(RoundRecord, obj)
    {
        READWRITE(obj.round_id, obj.committed, obj.commit, obj.commit_height, obj.settled, obj.settle_height,
                  obj.result_root, obj.disputed, obj.dispute_height, obj.dispute_bond, obj.resolved, obj.overturned);
    }
};

/** The registry at a height: registered evaluators, and the rounds settled. */
class Registry
{
public:
    /**
     * Apply one block's delta.
     *
     * A settlement settles a round once: the first settlement of a round id
     * is the round's result, and a second one for the same round with a
     * different result is a conflict the caller has to refuse before it gets
     * here (the settlement rule checks it). The registry keeps the first.
     */
    void Apply(const Delta& delta);

    /** The result a round settled to, or nullptr if it has not settled. */
    const uint256* RoundResult(uint64_t round_id) const;

    /** A round's record, or nullptr if the round was never committed. */
    const RoundRecord* Round(uint64_t round_id) const;

    /** The settlements of one family, in chain order. */
    const std::vector<Settlement>* Settlements(FamilyId family) const;

    /** The registered evaluators at the height. */
    const std::map<COutPoint, Entry>& Evaluators() const { return m_evaluators; }

    /** The bonds that were slashed: a slashed bond can never register again. */
    const std::set<COutPoint>& Slashed() const { return m_slashed; }

    /** Every round seen so far, by id. */
    const std::map<uint64_t, RoundRecord>& Rounds() const { return m_rounds; }

    /** Every family's settlements, in chain order. */
    const std::map<FamilyId, std::vector<Settlement>>& Families() const { return m_families; }

    size_t RoundsSettled() const { return m_rounds.size(); }

    /** What the pool has paid out so far: its budget is a function of it. */
    CAmount Paid() const { return m_paid; }

private:
    std::map<COutPoint, Entry> m_evaluators;
    std::set<COutPoint> m_slashed;
    std::map<uint64_t, RoundRecord> m_rounds;
    std::map<FamilyId, std::vector<Settlement>> m_families;
    CAmount m_paid{0};
};

/**
 * Fold a chain's deltas into a registry.
 *
 * `read` is given a block hash and fills the block's delta; it returns false
 * if the delta is missing, and a missing delta is a failure, not an empty
 * block: a registry that silently skipped a block would record the wrong
 * result for a round.
 */
bool Replay(const std::vector<uint256>& hashes, const std::function<bool(const uint256&, Delta&)>& read, Registry& out);

/**
 * Whether the epoch's student is the round's accepted result.
 *
 * Round zero is the chain's first epoch: no round produced it, so its
 * student is pinned directly and nothing is checked. Any other epoch names a
 * round, and the student's weights root has to be that round's settled
 * result - the registry is what makes the epoch's student a fact rather than
 * a declaration.
 */
bool CheckEpochStudent(uint64_t round_id, const uint256& weights_root, const Registry& registry, std::string& why);

/**
 * Whether a settlement may be recorded against a round's record.
 *
 * Two rules, both of which a record that is only appended to could get wrong:
 * the round has to have been committed (a settlement of a round nobody
 * planned is a settlement of nothing), and it may settle once (a second
 * settlement would pay twice, and a second one with another result is an
 * equivocation). `round` is the record the registry has, or null.
 *
 * This is not the committee's check: it is what can be decided from the
 * chain's own record. The signatures are the settlement rule's.
 */
bool CheckRoundSettlement(const Settlement& settlement, const RoundRecord* round, std::string& why);

/**
 * Whether a dispute may be posted: the round settled, it has not been
 * disputed, and the dispute is inside the dispute window.
 */
bool CheckDispute(const Dispute& dispute, const RoundRecord* round, int height, std::string& why);

/**
 * Whether a resolution may be recorded: the round is disputed and unresolved,
 * the statement is about that round, and the re-sampled committee - drawn with
 * the dispute's seed, from the snapshot, without the first committee - reaches
 * two thirds over it.
 *
 * `first_committee` is the committee that settled, excluded from the re-sample:
 * a dispute that could re-draw its own judges would be no dispute.
 */
bool CheckResolution(const Resolution& resolution, const RoundRecord* round, const RegistrySnapshot& snapshot,
                     const uint256& dispute_seed, const std::vector<MemberKey>& first_committee,
                     size_t committee_size, size_t resolved_threshold, std::string& why);

/**
 * A family's record: the best settled result so far, under the family's
 * metric and margin. A history with nothing in it is a record that does not
 * exist, which any score beats.
 */
Record BestRecord(const std::vector<Settlement>* history, Metric metric, int64_t margin_q16);

} // namespace research

#endif // BITCOIN_RESEARCH_REGISTRY_H
