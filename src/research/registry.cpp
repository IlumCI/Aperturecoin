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
    m_paid += delta.paid;
    for (const RoundCommit& commit : delta.committed) {
        RoundRecord& record = m_rounds[commit.round_id];
        record.round_id = commit.round_id;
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
        record.round_id = settlement.att.round_id;
        // The first settlement of a round is its result; a conflict is
        // refused by the settlement rule before it reaches the registry.
        if (!record.settled) {
            record.settled = true;
            record.settle_height = delta.height;
            record.result_root = settlement.att.result_root;
        }
    }
    for (const DisputeRecord& dispute : delta.disputes) {
        RoundRecord& record = m_rounds[dispute.round_id];
        record.round_id = dispute.round_id;
        // One dispute per round: the first one names the bond at stake.
        if (!record.disputed) {
            record.disputed = true;
            record.dispute_height = dispute.height;
            record.dispute_bond = dispute.bond;
        }
    }
    for (const ResolutionRecord& resolution : delta.resolutions) {
        RoundRecord& record = m_rounds[resolution.round_id];
        record.round_id = resolution.round_id;
        if (record.resolved) continue;
        record.resolved = true;
        // Overturned when the re-sampled committee reached a different result;
        // the record then becomes theirs.
        record.overturned = resolution.att.result_root != record.result_root;
        if (record.overturned) record.result_root = resolution.att.result_root;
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
    if (settlement.family != round->commit.family) {
        why = strprintf("round %u was committed for family %u, not %u", settlement.att.round_id,
                        round->commit.family, settlement.family);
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

bool CheckDispute(const Dispute& dispute, const RoundRecord* round, int height, std::string& why)
{
    if (!round || !round->settled) {
        why = strprintf("round %u has not settled", dispute.round_id);
        return false;
    }
    if (round->disputed) {
        why = strprintf("round %u is already disputed", dispute.round_id);
        return false;
    }
    if (height <= round->settle_height || height > round->settle_height + DISPUTE_WINDOW) {
        why = strprintf("the dispute is outside round %u's window", dispute.round_id);
        return false;
    }
    why.clear();
    return true;
}

bool CheckResolution(const Resolution& resolution, const RoundRecord* round, const RegistrySnapshot& snapshot,
                     const uint256& dispute_seed, const std::vector<MemberKey>& first_committee,
                     size_t committee_size, size_t resolved_threshold, std::string& why)
{
    if (!round || !round->disputed) {
        why = "the round is not disputed";
        return false;
    }
    if (round->resolved) {
        why = "the round is already resolved";
        return false;
    }
    if (resolution.round_id != round->round_id || resolution.att.round_id != resolution.round_id) {
        why = "the statement is for another round";
        return false;
    }
    // The re-sample: the same slot method, with the first committee's weight
    // removed, so a dispute cannot re-draw its own judges.
    std::vector<uint64_t> bonds;
    for (const Entry& entry : snapshot.evaluators) {
        const bool excluded = std::find(first_committee.begin(), first_committee.end(), entry.evaluator.key)
                              != first_committee.end();
        bonds.push_back(!excluded && IsVested(entry, snapshot.height, snapshot.vesting_blocks) ? entry.bond_value : 0);
    }
    const std::vector<size_t> drawn = SampleCommittee(dispute_seed, bonds, committee_size);
    if (drawn.size() < resolved_threshold) {
        why = "the registry cannot supply a committee of the resolution's size";
        return false;
    }
    std::vector<MemberKey> committee;
    for (size_t i : drawn) committee.push_back(snapshot.evaluators[i].evaluator.key);
    std::vector<SignedAttestation> matched;
    if (!MatchSignatures(resolution.att, resolution.sigs, committee, matched)) {
        why = "a signature matches no drawn member";
        return false;
    }
    if (matched.size() < resolved_threshold) {
        why = "the re-sampled committee's threshold is not met";
        return false;
    }
    why.clear();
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
