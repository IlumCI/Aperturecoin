// Copyright (c) 2009-2010 Satoshi Nakamoto
// Copyright (c) 2009-2019 The Bitcoin Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_CONSENSUS_PARAMS_H
#define BITCOIN_CONSENSUS_PARAMS_H

#include <uint256.h>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace Consensus {

enum DeploymentPos
{
    DEPLOYMENT_TESTDUMMY,
    DEPLOYMENT_TAPROOT, // Deployment of Schnorr/Taproot (BIPs 340-342)
    // NOTE: Also add new deployments to VersionBitsDeploymentInfo in versionbits.cpp
    MAX_VERSION_BITS_DEPLOYMENTS
};

/**
 * Struct for each individual consensus rule change using BIP9.
 */
struct BIP9Deployment {
    /** Bit position to select the particular bit in nVersion. */
    int bit;
    /** Start MedianTime for version bits miner confirmation. Can be a date in the past */
    int64_t nStartTime = 0;
    /** Timeout/expiry MedianTime for the deployment attempt. */
    int64_t nTimeout = 0;
    /** Start block height for version bits miner confirmation. Should be a retarget block, can be in the past */
    int64_t nStartHeight = 0;
    /** Timeout/expiry block height for the deployment attempt. Should be a retarget block. */
    int64_t nTimeoutHeight = 0;

    /** Constant for nTimeout very far in the future. */
    static constexpr int64_t NO_TIMEOUT = std::numeric_limits<int64_t>::max();

    /** Special value for nStartTime indicating that the deployment is always active.
     *  This is useful for testing, as it means tests don't need to deal with the activation
     *  process (which takes at least 3 BIP9 intervals). Only tests that specifically test the
     *  behaviour during activation cannot use this. */
    static constexpr int64_t ALWAYS_ACTIVE = -1;

    /** Special value for nStartTime indicating that the deployment is never active.
     *  This is useful for integrating the code changes for a new feature
     *  prior to deploying it on some or all networks. */
    static constexpr int64_t NEVER_ACTIVE = -2;
};

/**
 * Parameters that influence chain consensus.
 */
struct Params {
    uint256 hashGenesisBlock;
    int nSubsidyHalvingInterval;
    /** Block height at which BIP16 becomes active */
    int BIP16Height;
    /** Block height and hash at which BIP34 becomes active */
    int BIP34Height;
    uint256 BIP34Hash;
    /** Block height at which BIP65 becomes active */
    int BIP65Height;
    /** Block height at which BIP66 becomes active */
    int BIP66Height;
    /** Block height at which CSV (BIP68, BIP112 and BIP113) becomes active */
    int CSVHeight;
    /** Block height at which Segwit (BIP141, BIP143 and BIP147) becomes active.
     * Note that segwit v0 script rules are enforced on all blocks except the
     * BIP 16 exception blocks. */
    int SegwitHeight;
    /** Don't warn about unknown BIP 9 activations below this height.
     * This prevents us from warning about the CSV and segwit activations. */
    int MinBIP9WarningHeight;
    /**
     * Minimum blocks including miner confirmation of the total of 2016 blocks in a retargeting period,
     * (nPowTargetTimespan / nPowTargetSpacing) which is also used for BIP9 deployments.
     * Examples: 1916 for 95%, 1512 for testchains.
     */
    uint32_t nRuleChangeActivationThreshold;
    uint32_t nMinerConfirmationWindow;
    BIP9Deployment vDeployments[MAX_VERSION_BITS_DEPLOYMENTS];
    /** Proof of work parameters */
    uint256 powLimit;
    bool fPowAllowMinDifficultyBlocks;
    bool fPowNoRetargeting;
    int64_t nPowTargetSpacing;
    int64_t nPowTargetTimespan;
    int64_t DifficultyAdjustmentInterval() const { return nPowTargetTimespan / nPowTargetSpacing; }
    /** ASERT difficulty adjustment half-life in seconds */
    int64_t nASERTHalfLife;
    /** ApertureMatMul proof-of-work matrix dimension (see doc/matmulpow.md) */
    unsigned int nMatMulDim;
    /**
     * The subsidy's share that accrues to the research pool, in basis points
     * (doc/research-market.md, "Research Pool"). Zero until the payout rule
     * exists: a share that nothing can spend would be a burn of the issuance,
     * not a pool.
     */
    int64_t nResearchBasisPoints{0};
    /**
     * One research family's numbers (doc/research-market.md). A settlement
     * for a family the chain does not name is invalid: a family is a rule the
     * chain carries, not a number a submitter picks.
     */
    struct FamilyRule {
        /** The improvement a candidate needs over the record, Q16. */
        int64_t margin_q16{3277};
        /** The family's share of an epoch's pool, in basis points. */
        int64_t weight_bps{10000};
        /** The relative improvement that earns its whole share, Q16. */
        int64_t delta_ref_q16{1 << 16};
        /** Which way its metric improves. */
        bool lower_is_better{true};
    };
    std::map<uint32_t, FamilyRule> researchFamilies;
    /**
     * The committee's size and the number of signatures a settlement needs
     * (doc/autoresearch.md). They are chain parameters because the
     * committee is the settlement's trust base: changing either changes the
     * chain's security assumption, so it is a release's decision, not a
     * node's.
     */
    uint32_t nCommitteeSize{7};
    uint32_t nCommitteeThreshold{5};
    /**
     * The blocks an evaluator's bond vests over before it can be sampled, and
     * the unbonding period. It is what stops a committee from being drawn from
     * identities that have not backed their claim.
     */
    uint32_t nEvaluatorVesting{4032};
    /**
     * The research round whose accepted result is the epoch's student
     * (doc/autoresearch.md, "How a promotion happens"). Zero is the chain's
     * first epoch, which no round produced: its student is pinned directly.
     * When it is not zero, the node checks that the round settled to the
     * epoch's weights root before the epoch activates.
     */
    uint64_t powV3RoundId{0};
    /**
     * ApertureMatMul v3 (doc/pouw-v3.md): from this height every header
     * carries the epoch's spec and a ticket over the recomputed activation
     * panel, and every block carries the batch of corpus sequences the miner
     * computed over. INT_MAX = disabled.
     */
    int nPowV3Height{std::numeric_limits<int>::max()};
    /**
     * The noise rank of the v3 tickets: the panel is r by r, so the rank is
     * the shape of the panel the block carries. It is the round model's rank,
     * not the market's: the v3 proof of work runs on the round's model.
     */
    unsigned int nPowV3Rank{32};
    /**
     * The epoch's corpus: its Merkle root (hex) and how many sequences it
     * has. The batch's membership proofs are checked against the root.
     */
    std::string powV3CorpusRoot;
    uint64_t powV3CorpusLen{0};
    /**
     * The epoch's student: the pinned model's weights commitment (hex). The
     * spec names it, so a node that holds a different model computes a
     * different panel and rejects the block. The node checks its own copy
     * against this at startup.
     */
    std::string powV3WeightsRoot;
    /**
     * How many corpus sequences a block's batch has. The epoch's blocks walk
     * the corpus in order, so the window is derived from the height.
     */
    uint32_t powV3BatchSize{0};
    /**
     * The epoch's pipeline: how many contiguous layer ranges the model is
     * split into. The plan is the balanced split of the model's layers, and
     * the heights walk it in order - the stage a block publishes is derived
     * from the height, exactly as its batch is.
     *
     * One stage is the whole model, which is the single-stage case an earlier
     * chain ran; more stages are how a model larger than a node's RAM is
     * trained and verified (doc/pouw-v3.md, "Stages").
     */
    uint32_t powV3StageCount{1};
    /**
     * The epoch's seed (hex) and the optimizer's constants, which the round's
     * knobs fix.
     */
    std::string powV3Seed;
    int64_t powV3LrQ16{0};
    int64_t powV3Beta1Q16{0};
    int64_t powV3Beta2Q16{0};
    int64_t powV3EpsQ16{0};
    /**
     * Development fund: every coinbase below nDevFundEndHeight must pay at
     * least nDevFundBasisPoints / 10000 of the block subsidy (fees excluded) to
     * devFundScript.
     */
    std::vector<uint8_t> devFundScript;
    int nDevFundBasisPoints{0};
    int nDevFundEndHeight{0};
    /**
     * The treasury's share of each block's transaction fees, in basis points
     * (doc/token-tax.md, "Gas"). The coinbase pays it to treasuryScript, inside
     * the reward cap. 0, or an empty script, disables it.
     */
    int64_t nTreasuryFeeBasisPoints{0};
    std::vector<uint8_t> treasuryScript;
    /**
     * The genesis toll: each token category a transaction creates pays
     * nTokenTollAmount satoshis to treasuryScript (doc/token-tax.md, A).
     * 0, or an empty script, disables it.
     */
    int64_t nTokenTollAmount{0};
    /** The best chain should have at least this much work */
    uint256 nMinimumChainWork;
    /** By default assume that the signatures in ancestors of this block are valid */
    uint256 defaultAssumeValid;

    /**
     * If true, witness commitments contain a payload equal to a Bitcoin Script solution
     * to the signet challenge. See BIP325.
     */
    bool signet_blocks{false};
    std::vector<uint8_t> signet_challenge;
};
} // namespace Consensus

#endif // BITCOIN_CONSENSUS_PARAMS_H
