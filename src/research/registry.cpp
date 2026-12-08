// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/registry.h>

#include <tinyformat.h>

namespace research {

void Registry::Apply(const Delta& delta)
{
    for (const Entry& entry : delta.added) {
        m_evaluators[entry.bond] = entry;
    }
    for (const COutPoint& bond : delta.removed) {
        m_evaluators.erase(bond);
    }
    for (const Settlement& settlement : delta.settled) {
        m_families[settlement.family].push_back(settlement);
        // The first settlement of a round is its result; a conflict is
        // refused by the settlement rule before it reaches the registry.
        m_rounds.emplace(settlement.att.round_id, settlement.att.result_root);
    }
}

const uint256* Registry::RoundResult(uint64_t round_id) const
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
