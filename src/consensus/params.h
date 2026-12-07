// Copyright (c) 2009-2010 Satoshi Nakamoto
// Copyright (c) 2009-2019 The Bitcoin Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_CONSENSUS_PARAMS_H
#define BITCOIN_CONSENSUS_PARAMS_H

#include <uint256.h>
#include <limits>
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
     * ApertureMatMul v2 (doc/pouw-v2.md): from this height every header carries
     * the useful-work ticket and every block serves its embedding requests
     * with the protocol model identified by powV2ModelId. INT_MAX = disabled.
     */
    int nPowV2Height{std::numeric_limits<int>::max()};
    unsigned int nPowV2Rank{32};
    std::string powV2ModelId;
    /**
     * Optimistic verification: blocks are accepted without recomputing their
     * embedding results; wrong results are proven by fraud claims, which
     * forfeit the offending block's coinbase (doc/pouw-v2.md, "Fraud proofs").
     */
    bool fPowV2Optimistic{false};
    /** Maximum embedding requests served per block. */
    unsigned int nMaxEmbedRequests{32};
    /**
     * Maximum model input tokens (protocol EOS included) served per block. It
     * bounds the cost of fully verifying a block's results.
     */
    unsigned int nMaxEmbedTokens{std::numeric_limits<unsigned int>::max()};
    /**
     * Minimum fee, in satoshis per model input token (EOS included), that a
     * transaction must pay for its embedding requests from nPowV2Height on.
     * It prices the compute every validating node spends on a request; the
     * fee market sets the price above it.
     */
    int64_t nMinRequestFeePerToken{0};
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
     * The epoch's seed (hex) and the optimizer's constants, which the round's
     * knobs fix.
     */
    std::string powV3Seed;
    int64_t powV3LrQ16{0};
    int64_t powV3Beta1Q16{0};
    int64_t powV3Beta2Q16{0};
    int64_t powV3EpsQ16{0};
    /**
     * The epoch's round: the round whose result the epoch's student is.
     *
     * The student is not a declaration: it is the result of the round the
     * chain accepted. The chain's record of the accepted rounds is the
     * registry, and the epoch names the round it runs on, so a node can
     * check that the epoch's weights root is the accepted round's result.
     */
    uint64_t powV3RoundId{0};
    /**
     * Development fund: every coinbase below nDevFundEndHeight must pay at
     * least nDevFundBasisPoints / 10000 of the block subsidy (fees excluded) to
     * devFundScript.
     */
    std::vector<uint8_t> devFundScript;
    int nDevFundBasisPoints{0};
    int nDevFundEndHeight{0};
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
