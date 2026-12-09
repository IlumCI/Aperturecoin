// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/pool.h>

#include <chainparams.h>
#include <consensus/validation.h>
#include <test/util/setup_common.h>
#include <validation.h>

#include <boost/test/unit_test.hpp>

BOOST_FIXTURE_TEST_SUITE(research_pool_tests, TestingSetup)

BOOST_AUTO_TEST_CASE(the_share_is_the_subsidy_s_share)
{
    using namespace research;
    BOOST_CHECK_EQUAL(ResearchShare(50 * COIN, 0), 0);
    BOOST_CHECK_EQUAL(ResearchShare(50 * COIN, 1000), 5 * COIN);
    BOOST_CHECK_EQUAL(ResearchShare(50 * COIN, 1500), 75 * COIN / 10);
    BOOST_CHECK_EQUAL(ResearchShare(50 * COIN, 10000), 50 * COIN);
}

BOOST_AUTO_TEST_CASE(the_accrual_is_the_node_s_subsidy)
{
    // The pool's closed form has to equal the sum of the shares the node
    // actually pays, or the pool's balance and the coinbase's cap would
    // disagree about how much was set aside.
    Consensus::Params params = Params().GetConsensus();
    params.nResearchBasisPoints = 1000;
    for (int height : {1, 100, 2016, params.nSubsidyHalvingInterval, params.nSubsidyHalvingInterval + 1}) {
        CAmount expected = 0;
        for (int h = 1; h <= height; ++h) {
            expected += research::ResearchShare(GetBlockSubsidy(h, params), params.nResearchBasisPoints);
        }
        BOOST_CHECK_EQUAL(research::AccruedTo(height, params), expected);
    }
    // And it is zero where the pool is off.
    Consensus::Params off = Params().GetConsensus();
    off.nResearchBasisPoints = 0;
    BOOST_CHECK_EQUAL(research::AccruedTo(1000, off), 0);
}

BOOST_AUTO_TEST_CASE(the_budget_is_the_minimum_of_two)
{
    using namespace research;
    Consensus::Params params = Params().GetConsensus();
    params.nResearchBasisPoints = 1000;

    // The accrual, summed block by block - an independent implementation of
    // the pool's closed form, so the two have to agree.
    auto accrued = [&](int h) {
        CAmount total = 0;
        for (int k = 1; k <= h; ++k) total += ResearchShare(GetBlockSubsidy(k, params), params.nResearchBasisPoints);
        return total;
    };

    // At 50,000 blocks the accrual term binds: the balance is more than ten
    // epochs' worth, so the cap that matters is twice the last epoch. A test
    // that only looked at an early height would pass with the min removed.
    const int height = 50000;
    const CAmount balance_term = accrued(height) * 2000 / 10000;
    const CAmount accrual_term = 2 * (accrued(height) - accrued(height - EPOCH_BLOCKS));
    BOOST_CHECK(accrual_term < balance_term);
    BOOST_CHECK_EQUAL(EpochBudget(height, params, 0), accrual_term);

    // Once a lot has been paid out, the balance term binds instead.
    const CAmount almost_all = accrued(height) - 1000 * COIN;
    const CAmount expected_balance = (accrued(height) - almost_all) * 2000 / 10000;
    BOOST_CHECK(expected_balance < accrual_term);
    BOOST_CHECK_EQUAL(EpochBudget(height, params, almost_all), expected_balance);

    // Nothing left, nothing to spend.
    BOOST_CHECK_EQUAL(EpochBudget(height, params, accrued(height)), 0);
}

BOOST_AUTO_TEST_CASE(the_relative_improvement)
{
    using namespace research;
    using research::Metric;
    // Lower is better: from 100 to 50 is half the record, in the good direction.
    BOOST_CHECK_EQUAL(RelativeImprovement(100, 50, Metric::LOWER_IS_BETTER), 1 << 15);
    // Worse is zero, not negative.
    BOOST_CHECK_EQUAL(RelativeImprovement(100, 150, Metric::LOWER_IS_BETTER), 0);
    // Higher is better reverses the direction.
    BOOST_CHECK_EQUAL(RelativeImprovement(100, 150, Metric::HIGHER_IS_BETTER), 1 << 15);
    // A negative record improves by the fraction of its magnitude.
    BOOST_CHECK_EQUAL(RelativeImprovement(-100, -50, Metric::HIGHER_IS_BETTER), 1 << 15);
}

BOOST_AUTO_TEST_CASE(the_reward_is_capped_and_proportional)
{
    using namespace research;
    const CAmount budget = 1000 * COIN;
    const int64_t weight = 2000;      // the family gets 20% of the budget
    const int64_t ref = 1 << 16;      // a 100% relative gain is the reference
    // A gain at the reference earns the whole cap.
    BOOST_CHECK_EQUAL(RoundReward(budget, weight, ref, ref), 200 * COIN);
    // A gain past it earns no more.
    BOOST_CHECK_EQUAL(RoundReward(budget, weight, 2 * ref, ref), 200 * COIN);
    // Half of it earns half.
    BOOST_CHECK_EQUAL(RoundReward(budget, weight, ref / 2, ref), 100 * COIN);
    // No gain, no reward.
    BOOST_CHECK_EQUAL(RoundReward(budget, weight, 0, ref), 0);
    // The committee's part is a share of the reward, and the two add up.
    const CAmount reward = 200 * COIN;
    BOOST_CHECK_EQUAL(CommitteeShare(reward, 1000), 20 * COIN);
    BOOST_CHECK_EQUAL(CommitteeShare(reward, 0), 0);
}

BOOST_AUTO_TEST_SUITE_END()
