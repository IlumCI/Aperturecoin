// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/pool.h>

#include <algorithm>

#include <crypto/blake3/blake3.h>

namespace research {

namespace {

/** The subsidy at a height: the same rule as GetBlockSubsidy in validation.cpp. */
CAmount SubsidyAt(int height, const Consensus::Params& params)
{
    const int halvings = height / params.nSubsidyHalvingInterval;
    if (halvings >= 64) return 0;
    CAmount subsidy = 50 * COIN;
    subsidy >>= halvings;
    return subsidy;
}

} // namespace

CAmount ResearchShare(CAmount subsidy, int64_t research_bps)
{
    if (research_bps <= 0 || subsidy <= 0) return 0;
    const __int128 share = __int128{subsidy} * research_bps / 10000;
    return static_cast<CAmount>(share);
}

CAmount AccruedTo(int height, const Consensus::Params& params)
{
    if (height < 1 || params.nResearchBasisPoints <= 0) return 0;
    // Sum the subsidy era by era rather than block by block: the subsidy is
    // constant inside a halving era, so each era contributes one product.
    CAmount total = 0;
    int from = 1;
    while (from <= height) {
        const int era = from / params.nSubsidyHalvingInterval;
        const int era_end = std::min<int64_t>(height, int64_t{era + 1} * params.nSubsidyHalvingInterval - 1);
        const int blocks = era_end - from + 1;
        total += ResearchShare(SubsidyAt(from, params), params.nResearchBasisPoints) * blocks;
        from = era_end + 1;
    }
    return total;
}

CAmount PoolBalance(int height, const Consensus::Params& params, CAmount paid)
{
    return std::max<CAmount>(0, AccruedTo(height, params) - paid);
}

CAmount EpochBudget(int height, const Consensus::Params& params, CAmount paid)
{
    const CAmount balance = PoolBalance(height, params, paid);
    if (balance <= 0) return 0;
    const CAmount previous_epoch = AccruedTo(height, params) - AccruedTo(std::max(0, height - EPOCH_BLOCKS), params);
    const __int128 by_balance = __int128{balance} * EPOCH_SPEND_BPS / 10000;
    const __int128 by_accrual = __int128{previous_epoch} * 2;
    return static_cast<CAmount>(std::min(by_balance, by_accrual));
}

int64_t RelativeImprovement(int64_t record_q16, int64_t score_q16, Metric metric)
{
    if (record_q16 == 0) return 0;
    const int64_t gain = metric == Metric::LOWER_IS_BETTER ? record_q16 - score_q16 : score_q16 - record_q16;
    if (gain <= 0) return 0;
    // Relative to the record's magnitude, so a negative record still improves
    // "upwards" by the right fraction.
    const int64_t magnitude = record_q16 < 0 ? -record_q16 : record_q16;
    return gain * int64_t{1 << 16} / magnitude;
}

CAmount RoundReward(CAmount budget, int64_t family_weight_bps, int64_t delta_q16, int64_t delta_ref_q16)
{
    if (budget <= 0 || family_weight_bps <= 0 || delta_ref_q16 <= 0 || delta_q16 <= 0) return 0;
    const __int128 cap = __int128{budget} * family_weight_bps / 10000;
    const __int128 scaled = cap * delta_q16 / delta_ref_q16;
    return static_cast<CAmount>(std::min(cap, scaled));
}

CAmount CommitteeShare(CAmount reward, int64_t committee_bps)
{
    if (reward <= 0 || committee_bps <= 0) return 0;
    return static_cast<CAmount>(__int128{reward} * committee_bps / 10000);
}

uint256 HashScript(const std::vector<unsigned char>& script)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, script.data(), script.size());
    uint256 out;
    blake3_hasher_finalize(&h, out.begin(), out.size());
    return out;
}

bool ComputePayout(const Settlement& settlement, const Record& record, CAmount budget,
                   const PayoutRules& rules, Payout& out, std::string& why)
{
    out = Payout();
    const uint256 submitter_hash = HashScript(settlement.submitter);
    const uint256 committee_hash = HashScript(settlement.committee);
    if (submitter_hash != settlement.att.submitter_hash || committee_hash != settlement.att.committee_hash) {
        why = "the payout scripts are not the ones the committee signed";
        return false;
    }
    const int64_t improvement = RelativeImprovement(record.score_q16, settlement.att.score_q16, rules.metric);
    const CAmount reward = RoundReward(budget, rules.family_weight_bps, improvement, rules.delta_ref_q16);
    const CAmount committee = CommitteeShare(reward, rules.committee_bps);
    const CAmount submitter = reward - committee;
    if (submitter > 0) out.outputs.emplace_back(settlement.submitter, submitter);
    if (committee > 0) out.outputs.emplace_back(settlement.committee, committee);
    out.total = reward;
    why.clear();
    return true;
}

} // namespace research
