// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/registry.h>

#include <tinyformat.h>

namespace research {

void Registry::Apply(const Delta& delta)
{
    for (const COutPoint& bond : delta.slashed) {
        // A slashed bond is out for good: it can neither be sampled nor
        // registered again.
        m_slashed.insert(bond);
        m_evaluators.erase(bond);
    }
    for (const Entry& entry : delta.added) {
        if (m_slashed.count(entry.bond)) continue;
        m_evaluators[entry.bond] = entry;
    }
    for (const COutPoint& bond : delta.removed) {
        m_evaluators.erase(bond);
    }
    for (const RoundCommit& commit : delta.committed) {
        RoundRecord& record = m_rounds[commit.round_id];
        // The first commit of a round is the round's plan: a second commit with
        // another plan would be a second reading of the same round.
        if (!record.committed) {
            record.committed = true;
            record.commit = commit;
            record.commit_height = delta.height;
        }
    }
    for (const Settlement& settlement : delta.settled) {
        m_families[settlement.family].push_back(settlement);
        RoundRecord& record = m_rounds[settlement.att.round_id];
        // The first settlement of a round is its result; a conflict is
        // refused by the settlement rule before it reaches the registry.
        if (!record.settled) {
            record.settled = true;
            record.result_root = settlement.att.result_root;
        }
    }
}

const uint256* Registry::RoundResult(uint64_t round_id) const
{
    const auto it = m_rounds.find(round_id);
    if (it == m_rounds.end() || !it->second.settled) return nullptr;
    return &it->second.result_root;
}

const RoundRecord* Registry::Round(uint64_t round_id) const
{
    const auto it = m_rounds.find(round_id);
    return it == m_rounds.end() ? nullptr : &it->second;
}

const std::vector<Settlement>* Registry::Settlements(FamilyId family) const
{
    const auto it = m_families.find(family);
    return it == m_families.end() ? nullptr : &it->second;
}

bool Replay(const std::vector<uint256>& hashes, const std::function<bool(const uint256&, Delta&)>& read, Registry& out)
{
    out = Registry();
    for (const uint256& hash : hashes) {
        Delta delta;
        if (!read(hash, delta)) return false;
        out.Apply(delta);
    }
    return true;
}

bool CheckRoundSettlement(const Settlement& settlement, const RoundRecord* round, std::string& why)
{
    if (!round || !round->committed) {
        why = strprintf("round %u was not committed", settlement.att.round_id);
        return false;
    }
    if (round->settled) {
        why = round->result_root == settlement.att.result_root
            ? strprintf("round %u has already settled", settlement.att.round_id)
            : strprintf("round %u settled to another result", settlement.att.round_id);
        return false;
    }
    why.clear();
    return true;
}

Record BestRecord(const std::vector<Settlement>* history, Metric metric, int64_t margin_q16)
{
    Record best;
    if (!history) return best;
    for (const Settlement& settlement : *history) {
        if (!BeatsRecord(best, settlement.att.score_q16, metric, margin_q16)) continue;
        best.exists = true;
        best.round_id = settlement.att.round_id;
        best.result_root = settlement.att.result_root;
        best.score_q16 = settlement.att.score_q16;
        best.heldout_hash = settlement.att.heldout_hash;
    }
    return best;
}

bool CheckEpochStudent(uint64_t round_id, const uint256& weights_root, const Registry& registry, std::string& why)
{
    if (round_id == 0) {
        why = "the first epoch is pinned directly";
        return true;
    }
    const uint256* result = registry.RoundResult(round_id);
    if (!result) {
        why = strprintf("round %u has not settled", round_id);
        return false;
    }
    if (*result != weights_root) {
        why = strprintf("the epoch's student %s is not round %u's result %s",
                        weights_root.GetHex(), round_id, result->GetHex());
        return false;
    }
    why.clear();
    return true;
}

} // namespace research
