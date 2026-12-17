// Copyright (c) 2010 Satoshi Nakamoto
// Copyright (c) 2009-2020 The Bitcoin Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <chainparams.h>

#include <chainparamsseeds.h>
#include <consensus/merkle.h>
#include <crypto/matmulpow.h>
#include <crypto/sha256.h>
#include <hash.h> // for signet block challenge hash
#include <tinyformat.h>
#include <util/system.h>
#include <util/strencodings.h>
#include <versionbitsinfo.h>

#include <assert.h>

#include <boost/algorithm/string/classification.hpp>
#include <boost/algorithm/string/split.hpp>

static CBlock CreateGenesisBlock(const char* pszTimestamp, const CScript& genesisOutputScript, uint32_t nTime, uint32_t nNonce, uint32_t nBits, int32_t nVersion, const CAmount& genesisReward)
{
    CMutableTransaction txNew;
    txNew.nVersion = 1;
    txNew.vin.resize(1);
    txNew.vout.resize(1);
    txNew.vin[0].scriptSig = CScript() << 486604799 << CScriptNum(4) << std::vector<unsigned char>((const unsigned char*)pszTimestamp, (const unsigned char*)pszTimestamp + strlen(pszTimestamp));
    txNew.vout[0].nValue = genesisReward;
    txNew.vout[0].scriptPubKey = genesisOutputScript;

    CBlock genesis;
    genesis.nTime    = nTime;
    genesis.nBits    = nBits;
    genesis.nNonce   = nNonce;
    genesis.nVersion = nVersion;
    genesis.vtx.push_back(MakeTransactionRef(std::move(txNew)));
    genesis.hashPrevBlock.SetNull();
    genesis.hashMerkleRoot = BlockMerkleRoot(genesis);
    return genesis;
}

/**
 * Build the genesis block. Note that the output of its generation
 * transaction cannot be spent since it did not originally exist in the
 * database.
 *
 * The output is a provably unspendable OP_RETURN "SCIENCE". Genesis blocks are
 * mined with contrib/genesis/mine_genesis.py.
 */
static CBlock CreateGenesisBlock(uint32_t nTime, uint32_t nNonce, uint32_t nBits, int32_t nVersion, const CAmount& genesisReward)
{
    const char* pszTimestamp = "29/Sep/2026 arXiv:2504.09971 Proofs of Useful Work from Arbitrary Matrix Multiplication";
    const CScript genesisOutputScript = CScript() << OP_RETURN << std::vector<unsigned char>{'S', 'C', 'I', 'E', 'N', 'C', 'E'};
    return CreateGenesisBlock(pszTimestamp, genesisOutputScript, nTime, nNonce, nBits, nVersion, genesisReward);
}

/** Mainnet/testnet development fund script placeholder: provably unspendable.
 *  Must be replaced with the published multisig P2WSH before launch. */
static std::vector<uint8_t> DevFundPlaceholderScript()
{
    const CScript script = CScript() << OP_RETURN << std::vector<unsigned char>{'D', 'E', 'V', 'F', 'U', 'N', 'D'};
    return std::vector<uint8_t>(script.begin(), script.end());
}

/** Regtest development fund script: P2WSH(OP_TRUE), spendable by tests. */
static std::vector<uint8_t> DevFundRegTestScript()
{
    const CScript witness_script = CScript() << OP_TRUE;
    uint256 hash;
    CSHA256().Write(witness_script.data(), witness_script.size()).Finalize(hash.begin());
    const CScript script = CScript() << OP_0 << std::vector<unsigned char>(hash.begin(), hash.end());
    return std::vector<uint8_t>(script.begin(), script.end());
}

/** Regtest treasury script: P2WSH(OP_2), distinct from the development fund's. */
static std::vector<uint8_t> TreasuryRegTestScript()
{
    const CScript witness_script = CScript() << OP_2;
    uint256 hash;
    CSHA256().Write(witness_script.data(), witness_script.size()).Finalize(hash.begin());
    const CScript script = CScript() << OP_0 << std::vector<unsigned char>(hash.begin(), hash.end());
    return std::vector<uint8_t>(script.begin(), script.end());
}

/**
 * Main network
 */
class CMainParams : public CChainParams {
public:
    CMainParams() {
        strNetworkID = CBaseChainParams::MAIN;
        consensus.signet_blocks = false;
        consensus.signet_challenge.clear();
        consensus.nSubsidyHalvingInterval = 1051200; // ~4 years at 120 s
        // All soft forks are enforced from the start of the chain.
        consensus.BIP16Height = 0;
        consensus.BIP34Height = 1;
        consensus.BIP34Hash = uint256();
        consensus.BIP65Height = 1;
        consensus.BIP66Height = 1;
        consensus.CSVHeight = 1;
        consensus.SegwitHeight = 0;
        consensus.MinBIP9WarningHeight = 0;
        consensus.powLimit = uint256S("000fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
        consensus.nPowTargetTimespan = 14 * 24 * 60 * 60; // two weeks; versionbits and hashrate estimates only
        consensus.nPowTargetSpacing = 2 * 60;
        consensus.fPowAllowMinDifficultyBlocks = false;
        consensus.fPowNoRetargeting = false;
        consensus.nASERTHalfLife = 2 * 24 * 60 * 60; // two days
        consensus.nMatMulDim = 512;
        // ApertureMatMul v3 (useful work) from block 1: the proof of work is
        // the training (doc/pouw-v3.md). The epoch's corpus and the epoch's
        // student are set when the epoch is announced, and the genesis is
        // re-mined then; until then a node on this network refuses to start,
        // because it cannot compute an epoch it does not have.
        consensus.nPowV3Height = 1;
        consensus.nPowV3Rank = 32;
        // The epoch's corpus: the teacher's outputs on the agency prompt set
        // (contrib/aperture-model/prompts/agency.txt), tokenized with the
        // student's tokenizer - 36 sequences, 274-302 tokens. The file is
        // /home/lummy/models/RexZar/corpus.bin.
        consensus.powV3CorpusRoot = "e1297269540d8d960e5eaef87dbaa9f245f292c235d42001b8286fe9b9c98b0b";
        consensus.powV3CorpusLen = 36;
        // The student, RexZar final (ApertureInstitute/RexZar), converted to
        // the profile: the .apm is 4,213,310,464 bytes, model id
        // 4a5fe0ce90fd8aa49d1ab5029142095002aa84a8662847511dd8d1afbc11e638.
        // The corpus is the other half; until it exists the node refuses to
        // start (init.cpp).
        consensus.powV3WeightsRoot = "43eab56ca71b4309ae6d89c8bafa3296df88daad8dfb590d7cbb4b5f21e4ebbe";
        consensus.powV3BatchSize = 8;
        consensus.powV3Seed = "57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee";
        consensus.powV3LrQ16 = 4096;
        consensus.powV3Beta1Q16 = 58982;
        consensus.powV3Beta2Q16 = 58982;
        consensus.powV3EpsQ16 = 1;
        // The research families the chain carries (doc/research-market.md):
        // M1, training the student, scored in bits per byte; M2, compression,
        // also bits per byte; M3, the flagship's task score, higher is better.
        consensus.researchFamilies[0] = {3277, 4000, 1 << 16, true};
        consensus.researchFamilies[1] = {3277, 3000, 1 << 16, true};
        consensus.researchFamilies[2] = {3277, 3000, 1 << 16, false};
        consensus.nRuleChangeActivationThreshold = 9072; // 90% of 10080
        consensus.nMinerConfirmationWindow = 10080; // nPowTargetTimespan / nPowTargetSpacing
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].bit = 28;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nStartTime = Consensus::BIP9Deployment::NEVER_ACTIVE;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        // Taproot (BIPs 340-342) is active from genesis.
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].bit = 2;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nStartTime = Consensus::BIP9Deployment::ALWAYS_ACTIVE;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        consensus.nMinimumChainWork = uint256{};
        consensus.defaultAssumeValid = uint256{};

        // Development fund: 1.5% of the subsidy until the first halving,
        // paid to a 2-of-3 P2WSH multisig
        // (wsh(multi(2,...))#2064jj6x, doc/devfund.md). The placeholder is
        // gone: an unspendable script would burn the fund.
        consensus.devFundScript = ParseHex("00207b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6");
        consensus.nDevFundBasisPoints = 150;
        consensus.nDevFundEndHeight = consensus.nSubsidyHalvingInterval;
        // The research pool: 2.5% of the subsidy, paid out only through
        // settled research rounds (doc/economics.md). -researchbps overrides
        // it for a test network.
        consensus.nResearchBasisPoints = 250;
        // The treasury's share of fees (doc/token-tax.md, "Gas"): 10%, and the
        // genesis toll (A): 0.05 SCIENCE per category. Both pay
        // treasuryScript, which is the development fund's 2-of-3 multisig for
        // now (the owner's decision, 2026-12-16) - the research money and the
        // development fund share one account until they are separated.
        consensus.nTreasuryFeeBasisPoints = 1000;
        consensus.treasuryScript = consensus.devFundScript;
        // The genesis toll (doc/token-tax.md, A): 0.05 SCIENCE per category
        // created, to the same treasury.
        consensus.nTokenTollAmount = 5 * COIN / 100;

        /**
         * The message start string is designed to be unlikely to occur in normal data.
         * The characters are rarely used upper ASCII, not valid as UTF-8, and produce
         * a large 32-bit integer with any alignment.
         */
        pchMessageStart[0] = 0xa9;
        pchMessageStart[1] = 0xc3;
        pchMessageStart[2] = 0xe1;
        pchMessageStart[3] = 0xd7;
        nDefaultPort = 9433;
        nPruneAfterHeight = 100000;
        m_assumed_blockchain_size = 1;
        m_assumed_chain_state_size = 1;

        genesis = CreateGenesisBlock(1798156800, 2426, 0x1f0fffff, 1, 50 * COIN);
        consensus.hashGenesisBlock = genesis.GetHash();
        assert(consensus.hashGenesisBlock == uint256S("0x15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074"));
        assert(genesis.hashMerkleRoot == uint256S("0x96d0d20442ee84e71f6b072b9c141f93503ded31e9249ae020cc8c497d8ec718"));

        // DNS seeds are operated by the community (doc/seeder-runbook.md) and
        // added here once at least three independent operators are live.
        vSeeds.clear();
        // Fixed seeds are generated by contrib/seeds/generate-seeds.py. The
        // pointer form accepts an empty (zero-length) list.
        vFixedSeeds = std::vector<uint8_t>(chainparams_seed_main, chainparams_seed_main + sizeof(chainparams_seed_main));

        base58Prefixes[PUBKEY_ADDRESS] = std::vector<unsigned char>(1,23);  // 'A'
        base58Prefixes[SCRIPT_ADDRESS] = std::vector<unsigned char>(1,83);  // 'a'
        base58Prefixes[SCRIPT_ADDRESS2] = std::vector<unsigned char>(1,83);
        base58Prefixes[SECRET_KEY] =     std::vector<unsigned char>(1,151);
        base58Prefixes[EXT_PUBLIC_KEY] = {0x04, 0x88, 0xB2, 0x1E};
        base58Prefixes[EXT_SECRET_KEY] = {0x04, 0x88, 0xAD, 0xE4};

        bech32_hrp = "sci";

        fDefaultConsistencyChecks = false;
        fRequireStandard = true;
        m_is_test_chain = false;
        m_is_mockable_chain = false;

        checkpointData = {
            {
                {0, consensus.hashGenesisBlock},
            }
        };

        chainTxData = ChainTxData{
            0,
            0,
            0
        };
    }
};

/**
 * Testnet (v1)
 */
class CTestNetParams : public CChainParams {
public:
    CTestNetParams() {
        strNetworkID = CBaseChainParams::TESTNET;
        consensus.signet_blocks = false;
        consensus.signet_challenge.clear();
        consensus.nSubsidyHalvingInterval = 1051200;
        consensus.BIP16Height = 0;
        consensus.BIP34Height = 1;
        consensus.BIP34Hash = uint256();
        consensus.BIP65Height = 1;
        consensus.BIP66Height = 1;
        consensus.CSVHeight = 1;
        consensus.SegwitHeight = 0;
        consensus.MinBIP9WarningHeight = 0;
        consensus.powLimit = uint256S("000fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
        consensus.nPowTargetTimespan = 14 * 24 * 60 * 60;
        consensus.nPowTargetSpacing = 2 * 60;
        consensus.fPowAllowMinDifficultyBlocks = true;
        consensus.fPowNoRetargeting = false;
        consensus.nASERTHalfLife = 60 * 60; // one hour
        consensus.nMatMulDim = 512;
        // ApertureMatMul v3 (useful work) from block 1: the proof of work is
        // the training (doc/pouw-v3.md). The epoch's corpus and the epoch's
        // student are set when the epoch is announced, and the genesis is
        // re-mined then; until then a node on this network refuses to start,
        // because it cannot compute an epoch it does not have.
        consensus.nPowV3Height = 1;
        consensus.nPowV3Rank = 32;
        // The epoch's corpus: the teacher's outputs on the agency prompt set
        // (contrib/aperture-model/prompts/agency.txt), tokenized with the
        // student's tokenizer - 36 sequences, 274-302 tokens. The file is
        // /home/lummy/models/RexZar/corpus.bin.
        consensus.powV3CorpusRoot = "e1297269540d8d960e5eaef87dbaa9f245f292c235d42001b8286fe9b9c98b0b";
        consensus.powV3CorpusLen = 36;
        // The student, RexZar final (ApertureInstitute/RexZar), converted to
        // the profile: the .apm is 4,213,310,464 bytes, model id
        // 4a5fe0ce90fd8aa49d1ab5029142095002aa84a8662847511dd8d1afbc11e638.
        // The corpus is the other half; until it exists the node refuses to
        // start (init.cpp).
        consensus.powV3WeightsRoot = "43eab56ca71b4309ae6d89c8bafa3296df88daad8dfb590d7cbb4b5f21e4ebbe";
        consensus.powV3BatchSize = 8;
        consensus.powV3Seed = "57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee";
        consensus.powV3LrQ16 = 4096;
        consensus.powV3Beta1Q16 = 58982;
        consensus.powV3Beta2Q16 = 58982;
        consensus.powV3EpsQ16 = 1;
        consensus.researchFamilies[0] = {3277, 4000, 1 << 16, true};
        consensus.researchFamilies[1] = {3277, 3000, 1 << 16, true};
        consensus.researchFamilies[2] = {3277, 3000, 1 << 16, false};
        consensus.nRuleChangeActivationThreshold = 1512; // 75% for testchains
        consensus.nMinerConfirmationWindow = 2016;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].bit = 28;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nStartTime = Consensus::BIP9Deployment::NEVER_ACTIVE;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].bit = 2;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nStartTime = Consensus::BIP9Deployment::ALWAYS_ACTIVE;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        consensus.nMinimumChainWork = uint256{};
        consensus.defaultAssumeValid = uint256{};

        consensus.devFundScript = DevFundPlaceholderScript();
        consensus.nDevFundBasisPoints = 150;
        consensus.nDevFundEndHeight = consensus.nSubsidyHalvingInterval;
        consensus.nResearchBasisPoints = 250;
        consensus.nTreasuryFeeBasisPoints = 1000;
        consensus.nTokenTollAmount = 5 * COIN / 100;

        pchMessageStart[0] = 0xb3;
        pchMessageStart[1] = 0xd5;
        pchMessageStart[2] = 0xf7;
        pchMessageStart[3] = 0xc9;
        nDefaultPort = 19435;
        nPruneAfterHeight = 1000;
        m_assumed_blockchain_size = 1;
        m_assumed_chain_state_size = 1;

        genesis = CreateGenesisBlock(1798156801, 12491, 0x1f0fffff, 1, 50 * COIN);
        consensus.hashGenesisBlock = genesis.GetHash();
        assert(consensus.hashGenesisBlock == uint256S("0x3599131113ab9a3b78b21e9abb1b47fe11ced745f96f04dc1e8f1ac37a5323dd"));
        assert(genesis.hashMerkleRoot == uint256S("0x96d0d20442ee84e71f6b072b9c141f93503ded31e9249ae020cc8c497d8ec718"));

        vSeeds.clear();
        vFixedSeeds = std::vector<uint8_t>(chainparams_seed_test, chainparams_seed_test + sizeof(chainparams_seed_test));

        base58Prefixes[PUBKEY_ADDRESS] = std::vector<unsigned char>(1,111);
        base58Prefixes[SCRIPT_ADDRESS] = std::vector<unsigned char>(1,196);
        base58Prefixes[SCRIPT_ADDRESS2] = std::vector<unsigned char>(1,58);
        base58Prefixes[SECRET_KEY] =     std::vector<unsigned char>(1,239);
        base58Prefixes[EXT_PUBLIC_KEY] = {0x04, 0x35, 0x87, 0xCF};
        base58Prefixes[EXT_SECRET_KEY] = {0x04, 0x35, 0x83, 0x94};

        bech32_hrp = "tsci";

        fDefaultConsistencyChecks = false;
        fRequireStandard = false;
        m_is_test_chain = true;
        m_is_mockable_chain = false;

        checkpointData = {
            {
                {0, consensus.hashGenesisBlock},
            }
        };

        chainTxData = ChainTxData{
            0,
            0,
            0
        };
    }
};

/**
 * Regression test
 */
class CRegTestParams : public CChainParams {
public:
    explicit CRegTestParams(const ArgsManager& args) {
        strNetworkID =  CBaseChainParams::REGTEST;
        consensus.signet_blocks = false;
        consensus.signet_challenge.clear();
        consensus.nSubsidyHalvingInterval = 150;
        consensus.BIP16Height = 0;
        consensus.BIP34Height = 500; // BIP34 activated on regtest (Used in functional tests)
        consensus.BIP34Hash = uint256();
        consensus.BIP65Height = 1351; // BIP65 activated on regtest (Used in functional tests)
        consensus.BIP66Height = 1251; // BIP66 activated on regtest (Used in functional tests)
        consensus.CSVHeight = 432; // CSV activated on regtest (Used in rpc activation tests)
        consensus.SegwitHeight = 0; // SEGWIT is always activated on regtest unless overridden
        consensus.MinBIP9WarningHeight = 0;
        consensus.powLimit = uint256S("7fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
        consensus.nPowTargetTimespan = 14 * 24 * 60 * 60;
        consensus.nPowTargetSpacing = 2 * 60;
        consensus.fPowAllowMinDifficultyBlocks = true;
        consensus.fPowNoRetargeting = true;
        consensus.nASERTHalfLife = 2 * 24 * 60 * 60;
        consensus.nMatMulDim = 32;
        // ApertureMatMul v3 (doc/pouw-v3.md) is off by default on regtest;
        // see -powv3height. The epoch's spec is fixed here: the corpus's
        // Merkle root, the student's weights root, the seed and the
        // optimizer's constants.
        consensus.nPowV3Rank = 8;
        consensus.powV3CorpusRoot = "a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c"; // tiny_corpus()
        consensus.powV3CorpusLen = 8;
        consensus.powV3WeightsRoot = "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6"; // tiny_decoder_model(seed=1)
        consensus.powV3BatchSize = 2;
        // Two stages: the tiny decoder's two layers, one per stage, so the
        // heights alternate between them. The count is in the epoch's spec,
        // so the node and the test derive the same plan and the same walk.
        consensus.powV3StageCount = 2;
        consensus.powV3Seed = "57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee";
        consensus.powV3LrQ16 = 4096;
        consensus.powV3Beta1Q16 = 58982;
        consensus.powV3Beta2Q16 = 58982;
        consensus.powV3EpsQ16 = 1;
        // Regtest carries M1 only; see -powv3committee and the family table.
        consensus.researchFamilies[0] = {3277, 10000, 1 << 16, true};
        consensus.nRuleChangeActivationThreshold = 108; // 75% for testchains
        consensus.nMinerConfirmationWindow = 144; // Faster than normal for regtest (144 instead of 2016)

        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].bit = 28;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nStartTime = 0;
        consensus.vDeployments[Consensus::DEPLOYMENT_TESTDUMMY].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].bit = 2;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nStartTime = Consensus::BIP9Deployment::ALWAYS_ACTIVE;
        consensus.vDeployments[Consensus::DEPLOYMENT_TAPROOT].nTimeout = Consensus::BIP9Deployment::NO_TIMEOUT;

        consensus.nMinimumChainWork = uint256{};
        consensus.defaultAssumeValid = uint256{};
        // Development fund is off by default on regtest; see -devfundendheight.
        consensus.devFundScript = DevFundRegTestScript();
        consensus.nDevFundBasisPoints = 150;
        consensus.nDevFundEndHeight = 0;
        // The treasury's taxes are off by default on regtest; see
        // -treasuryfee and -tokentoll.
        consensus.treasuryScript = TreasuryRegTestScript();
        consensus.nTreasuryFeeBasisPoints = 0;
        consensus.nTokenTollAmount = 0;
        pchMessageStart[0] = 0xa1;
        pchMessageStart[1] = 0xc5;
        pchMessageStart[2] = 0xe9;
        pchMessageStart[3] = 0xfd;
        nDefaultPort = 19544;
        nPruneAfterHeight = 1000;
        m_assumed_blockchain_size = 0;
        m_assumed_chain_state_size = 0;

        UpdateActivationParametersFromArgs(args);

        genesis = CreateGenesisBlock(1296688602, 2, 0x207fffff, 1, 50 * COIN);
        consensus.hashGenesisBlock = genesis.GetHash();
        assert(consensus.hashGenesisBlock == uint256S("0x024281fa7509233ccc032a09dddd410f5538d19e572101280c7f1a2577ea42dd"));
        assert(genesis.hashMerkleRoot == uint256S("0x96d0d20442ee84e71f6b072b9c141f93503ded31e9249ae020cc8c497d8ec718"));

        vFixedSeeds.clear(); //!< Regtest mode doesn't have any fixed seeds.
        vSeeds.clear();      //!< Regtest mode doesn't have any DNS seeds.

        fDefaultConsistencyChecks = true;
        fRequireStandard = true;
        m_is_test_chain = true;
        m_is_mockable_chain = true;

        checkpointData = {
            {
                {0, uint256S("024281fa7509233ccc032a09dddd410f5538d19e572101280c7f1a2577ea42dd")},
            }
        };

        chainTxData = ChainTxData{
            0,
            0,
            0
        };

        base58Prefixes[PUBKEY_ADDRESS] = std::vector<unsigned char>(1,111);
        base58Prefixes[SCRIPT_ADDRESS] = std::vector<unsigned char>(1,196);
        base58Prefixes[SCRIPT_ADDRESS2] = std::vector<unsigned char>(1,58);
        base58Prefixes[SECRET_KEY] =     std::vector<unsigned char>(1,239);
        base58Prefixes[EXT_PUBLIC_KEY] = {0x04, 0x35, 0x87, 0xCF};
        base58Prefixes[EXT_SECRET_KEY] = {0x04, 0x35, 0x83, 0x94};

        bech32_hrp = "rsci";
    }

    /**
     * Allows modifying the Version Bits regtest parameters.
     */
    void UpdateVersionBitsParameters(Consensus::DeploymentPos d, int64_t nStartTime, int64_t nTimeout, int64_t nStartHeight, int64_t nTimeoutHeight)
    {
        consensus.vDeployments[d].nStartTime = nStartTime;
        consensus.vDeployments[d].nTimeout = nTimeout;
        consensus.vDeployments[d].nStartHeight = nStartHeight;
        consensus.vDeployments[d].nTimeoutHeight = nTimeoutHeight;
    }
    void UpdateActivationParametersFromArgs(const ArgsManager& args);
};

void CRegTestParams::UpdateActivationParametersFromArgs(const ArgsManager& args)
{
    if (args.IsArgSet("-segwitheight")) {
        int64_t height = args.GetArg("-segwitheight", consensus.SegwitHeight);
        if (height < -1 || height >= std::numeric_limits<int>::max()) {
            throw std::runtime_error(strprintf("Activation height %ld for segwit is out of valid range. Use -1 to disable segwit.", height));
        } else if (height == -1) {
            LogPrintf("Segwit disabled for testing\n");
            height = std::numeric_limits<int>::max();
        }
        consensus.SegwitHeight = static_cast<int>(height);
    }

    if (args.IsArgSet("-devfundscript")) {
        const std::string hex = args.GetArg("-devfundscript", "");
        if (hex.empty() || !IsHex(hex)) throw std::runtime_error("-devfundscript must be a non-empty hex script");
        consensus.devFundScript = ParseHex(hex);
    }

    if (args.IsArgSet("-treasuryscript")) {
        const std::string hex = args.GetArg("-treasuryscript", "");
        if (hex.empty() || !IsHex(hex)) throw std::runtime_error("-treasuryscript must be a non-empty hex script");
        consensus.treasuryScript = ParseHex(hex);
    }

    if (args.IsArgSet("-treasuryfee")) {
        const int64_t bps = args.GetArg("-treasuryfee", consensus.nTreasuryFeeBasisPoints);
        if (bps < 0 || bps > 10000) throw std::runtime_error(strprintf("The treasury fee share %ld is out of range.", bps));
        consensus.nTreasuryFeeBasisPoints = bps;
    }

    if (args.IsArgSet("-tokentoll")) {
        const int64_t amount = args.GetArg("-tokentoll", consensus.nTokenTollAmount);
        if (amount < 0 || amount > MAX_MONEY) throw std::runtime_error(strprintf("The token toll %ld is out of range.", amount));
        consensus.nTokenTollAmount = amount;
    }

    if (args.IsArgSet("-devfundendheight")) {
        const int64_t height = args.GetArg("-devfundendheight", consensus.nDevFundEndHeight);
        if (height < 0 || height >= std::numeric_limits<int>::max()) {
            throw std::runtime_error(strprintf("Development fund end height %ld is out of valid range.", height));
        }
        consensus.nDevFundEndHeight = static_cast<int>(height);
    }

    if (args.IsArgSet("-powv3height")) {
        const int64_t height = args.GetArg("-powv3height", consensus.nPowV3Height);
        if (height < 1 || height >= std::numeric_limits<int>::max()) {
            throw std::runtime_error(strprintf("ApertureMatMul v3 activation height %ld is out of valid range.", height));
        }
        consensus.nPowV3Height = static_cast<int>(height);
    }

    if (args.IsArgSet("-powv3committee")) {
        const int64_t size = args.GetArg("-powv3committee", consensus.nCommitteeSize);
        if (size < 1 || size > 64) throw std::runtime_error(strprintf("Committee size %ld is out of range.", size));
        consensus.nCommitteeSize = static_cast<uint32_t>(size);
    }

    if (args.IsArgSet("-powv3threshold")) {
        const int64_t threshold = args.GetArg("-powv3threshold", consensus.nCommitteeThreshold);
        if (threshold < 1 || threshold > static_cast<int64_t>(consensus.nCommitteeSize)) {
            throw std::runtime_error(strprintf("Committee threshold %ld is out of range.", threshold));
        }
        consensus.nCommitteeThreshold = static_cast<uint32_t>(threshold);
    }

    if (args.IsArgSet("-researchbps")) {
        const int64_t bps = args.GetArg("-researchbps", consensus.nResearchBasisPoints);
        if (bps < 0 || bps > 10000) throw std::runtime_error(strprintf("The research share %ld is out of range.", bps));
        consensus.nResearchBasisPoints = bps;
    }

    if (args.IsArgSet("-powv3vesting")) {
        const int64_t vesting = args.GetArg("-powv3vesting", consensus.nEvaluatorVesting);
        if (vesting < 0 || vesting > std::numeric_limits<int>::max()) {
            throw std::runtime_error(strprintf("Evaluator vesting %ld is out of range.", vesting));
        }
        consensus.nEvaluatorVesting = static_cast<uint32_t>(vesting);
    }

    if (args.IsArgSet("-powv3roundid")) {
        const int64_t round = args.GetArg("-powv3roundid", 0);
        if (round < 0) throw std::runtime_error(strprintf("ApertureMatMul v3 round id %ld is out of valid range.", round));
        consensus.powV3RoundId = static_cast<uint64_t>(round);
    }

    if (!args.IsArgSet("-vbparams")) return;

    for (const std::string& strDeployment : args.GetArgs("-vbparams")) {
        std::vector<std::string> vDeploymentParams;
        boost::split(vDeploymentParams, strDeployment, boost::is_any_of(":"));
        if (vDeploymentParams.size() < 3 || 5 < vDeploymentParams.size()) {
            throw std::runtime_error("Version bits parameters malformed, expecting deployment:start:end[:heightstart:heightend]");
        }
        int64_t nStartTime, nTimeout, nStartHeight, nTimeoutHeight;
        if (!ParseInt64(vDeploymentParams[1], &nStartTime)) {
            throw std::runtime_error(strprintf("Invalid nStartTime (%s)", vDeploymentParams[1]));
        }
        if (!ParseInt64(vDeploymentParams[2], &nTimeout)) {
            throw std::runtime_error(strprintf("Invalid nTimeout (%s)", vDeploymentParams[2]));
        }
        if (vDeploymentParams.size() > 3 && !ParseInt64(vDeploymentParams[3], &nStartHeight)) {
            throw std::runtime_error(strprintf("Invalid nStartHeight (%s)", vDeploymentParams[3]));
        }
        if (vDeploymentParams.size() > 4 && !ParseInt64(vDeploymentParams[4], &nTimeoutHeight)) {
            throw std::runtime_error(strprintf("Invalid nTimeoutHeight (%s)", vDeploymentParams[4]));
        }
        bool found = false;
        for (int j=0; j < (int)Consensus::MAX_VERSION_BITS_DEPLOYMENTS; ++j) {
            if (vDeploymentParams[0] == VersionBitsDeploymentInfo[j].name) {
                UpdateVersionBitsParameters(Consensus::DeploymentPos(j), nStartTime, nTimeout, nStartHeight, nTimeoutHeight);
                found = true;
                LogPrintf("Setting version bits activation parameters for %s to start=%ld, timeout=%ld, start_height=%d, timeout_height=%d\n", vDeploymentParams[0], nStartTime, nTimeout, nStartHeight, nTimeoutHeight);
                break;
            }
        }
        if (!found) {
            throw std::runtime_error(strprintf("Invalid deployment (%s)", vDeploymentParams[0]));
        }
    }
}

static std::unique_ptr<const CChainParams> globalChainParams;

const CChainParams &Params() {
    assert(globalChainParams);
    return *globalChainParams;
}

std::unique_ptr<const CChainParams> CreateChainParams(const ArgsManager& args, const std::string& chain)
{
    if (chain == CBaseChainParams::MAIN) {
        return std::unique_ptr<CChainParams>(new CMainParams());
    } else if (chain == CBaseChainParams::TESTNET) {
        return std::unique_ptr<CChainParams>(new CTestNetParams());
    } else if (chain == CBaseChainParams::SIGNET) {
        return std::unique_ptr<CChainParams>(new CTestNetParams()); // TODO: Support SigNet
    } else if (chain == CBaseChainParams::REGTEST) {
        return std::unique_ptr<CChainParams>(new CRegTestParams(args));
    }
    throw std::runtime_error(strprintf("%s: Unknown chain %s.", __func__, chain));
}

void SelectParams(const std::string& network)
{
    SelectBaseParams(network);
    globalChainParams = CreateChainParams(gArgs, network);
    matmulpow::SetDefaultDim(globalChainParams->GetConsensus().nMatMulDim);
}
