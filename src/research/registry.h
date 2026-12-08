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

/** One block's contribution to the registry. */
struct Delta {
    /** Evaluator registrations, with the bond's value read from the block. */
    std::vector<Entry> added;
    /** Bonds spent in this block: the entry leaves the registry. */
    std::vector<COutPoint> removed;
    /** Settlements in this block, in block order. */
    std::vector<Settlement> settled;

    SERIALIZE_METHODS(Delta, obj)
    {
        READWRITE(obj.added, obj.removed, obj.settled);
    }

    bool operator==(const Delta& other) const
    {
        return added == other.added && removed == other.removed &&
               settled.size() == other.settled.size();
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

    /** The settlements of one family, in chain order. */
    const std::vector<Settlement>* Settlements(FamilyId family) const;

    /** The registered evaluators at the height. */
    const std::map<COutPoint, Entry>& Evaluators() const { return m_evaluators; }

    /** Every round settled so far, by id. */
    const std::map<uint64_t, uint256>& Rounds() const { return m_rounds; }

    /** Every family's settlements, in chain order. */
    const std::map<FamilyId, std::vector<Settlement>>& Families() const { return m_families; }

    size_t RoundsSettled() const { return m_rounds.size(); }

private:
    std::map<COutPoint, Entry> m_evaluators;
    std::map<uint64_t, uint256> m_rounds;
    std::map<FamilyId, std::vector<Settlement>> m_families;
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

} // namespace research

#endif // BITCOIN_RESEARCH_REGISTRY_H
