// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_POOL_H
#define BITCOIN_RESEARCH_POOL_H

#include <amount.h>
#include <consensus/params.h>
#include <research/metric.h>
#include <research/settlement.h>

#include <cstdint>

/**
 * The research pool: the part of the subsidy the market's rounds are paid
 * from (doc/research-market.md, "Research Pool", doc/revenue.md).
 *
 * The pool is a balance the chain tracks, not a UTXO: every block's research
 * share accrues to it, and a settlement disburses from it. The balance is
 * therefore a function of the height and of what the settlements paid - no
 * coin can be spent early, and nothing has to be kept in sync with the coins
 * database.
 */
namespace research {

/** The blocks in a settlement epoch: the difficulty's 2,016-block window. */
static constexpr int EPOCH_BLOCKS = 2016;

/** The share of the pool one epoch may spend, in basis points (20%). */
static constexpr int64_t EPOCH_SPEND_BPS = 2000;

/** The research share of one block's subsidy, in satoshis. */
CAmount ResearchShare(CAmount subsidy, int64_t research_bps);

/**
 * The pool's accrual up to a height, inclusive: every block's research share,
 * summed. It is a closed form over the halving eras, and a test pins it to
 * the sum of GetBlockSubsidy's shares so the two cannot drift.
 */
CAmount AccruedTo(int height, const Consensus::Params& params);

/** The pool's balance: what accrued, minus what the settlements paid. */
CAmount PoolBalance(int height, const Consensus::Params& params, CAmount paid);

/**
 * The most one epoch may pay: min(20% of the balance, twice the previous
 * epoch's accrual).
 *
 * The first term stops a payout from being a step function of the balance;
 * the second stops a pool from being drained the moment it is worth
 * draining, and it is the one that binds early, when the pool is young.
 */
CAmount EpochBudget(int height, const Consensus::Params& params, CAmount paid);

/**
 * The relative improvement of a score over a record, Q16.
 *
 * Improvement is in the metric's own direction, and it is relative to the
 * record, so a round that improves a good model by the same absolute amount
 * as a weak one earns less - the reward is for the gain, not for the noise
 * floor.
 */
int64_t RelativeImprovement(int64_t record_q16, int64_t score_q16, Metric metric);

/**
 * A settlement's reward: `min(budget * w, budget * w * delta / delta_ref)`,
 * with `w` the family's weight in basis points.
 *
 * A gain at or past the reference earns the family's whole cap; a smaller one
 * earns proportionally. The committee's share is split off by the caller
 * (COMMITTEE_SHARE_BPS).
 */
CAmount RoundReward(CAmount budget, int64_t family_weight_bps, int64_t delta_q16, int64_t delta_ref_q16);

/** The committee's part of a reward, in satoshis. */
CAmount CommitteeShare(CAmount reward, int64_t committee_bps);

/** BLAKE3 of a script, as the attestation commits to it. */
uint256 HashScript(const std::vector<unsigned char>& script);

/** The family's numbers, as the payout uses them. */
struct PayoutRules {
    int64_t family_weight_bps{10000};
    int64_t delta_ref_q16{1 << 16};
    int64_t committee_bps{1000};
    Metric metric{Metric::LOWER_IS_BETTER};
};

/** What one settlement pays, and to whom. */
struct Payout {
    std::vector<std::pair<std::vector<unsigned char>, CAmount>> outputs;
    CAmount total{0};
};

/**
 * A settlement's payout, from the record it beats and the epoch's budget.
 *
 * The scripts the settlement carries have to be the ones the committee signed
 * (their hashes are in the attestation), the reward is the family's share of
 * the budget scaled by the relative improvement, and it is split between the
 * submitter and the committee. The miner builds its coinbase from this, and
 * the validator checks the coinbase against it - one function, so the two
 * cannot disagree about what a settlement pays.
 */
bool ComputePayout(const Settlement& settlement, const Record& record, CAmount budget,
                   const PayoutRules& rules, Payout& out, std::string& why);

} // namespace research

#endif // BITCOIN_RESEARCH_POOL_H
