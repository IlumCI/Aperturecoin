// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/attestation.h>

#include <test/util/setup_common.h>
#include <util/strencodings.h>

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

BOOST_FIXTURE_TEST_SUITE(research_attestation_tests, BasicTestingSetup)

namespace {

template <size_t N>
std::array<unsigned char, N> Fixed(const std::string& hex)
{
    const std::vector<unsigned char> bytes = ParseHex(hex);
    BOOST_REQUIRE_EQUAL(bytes.size(), N);
    std::array<unsigned char, N> out;
    std::copy(bytes.begin(), bytes.end(), out.begin());
    return out;
}

research::MemberKey Key(const std::string& hex)
{
    const std::vector<unsigned char> bytes = ParseHex(hex);
    BOOST_REQUIRE_EQUAL(bytes.size(), 32);
    uint256 key;
    std::copy(bytes.begin(), bytes.end(), key.begin());
    return key;
}
research::MemberSig Sig(const std::string& hex) { return Fixed<64>(hex); }

/**
 * Seven members' x-only public keys and their BIP340 signatures over the
 * attestation below. The secret keys are bytes 1..7 repeated 32 times, and the
 * signatures are made by the Python reference
 * (`test/functional/test_framework/key.py`, `sign_schnorr`), so this test is
 * also the C++ verifier checked against the second implementation.
 */
const char* const MEMBER_KEYS[7] = {
    "1b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f",
    "4d4b6cd1361032ca9bd2aeb9d900aa4d45d9ead80ac9423374c451a7254d0766",
    "531fe6068134503d2723133227c867ac8fa6c83c537e9a44c3c5bdbdcb1fe337",
    "462779ad4aad39514614751a71085f2f10e1c7a593e4e030efb5b8721ce55b0b",
    "62c0a046dacce86ddd0343c6d3c7c79c2208ba0d9c9cf24a6d046d21d21f90f7",
    "f006a18d5653c4edf5391ff23a61f03ff83d237e880ee61187fa9f379a028e0a",
    "989c0b76cb563971fdc9bef31ec06c3560f3249d6ee9e5d83c57625596e05f6f",
};

const char* const MEMBER_SIGS[7] = {
    "0e43f1b2162d266178810ad2d2fb77525fb20e1703b506add1941aeb4379d66b0e8d9acc6c4447f4ee15a95fa5ac436a978d42bab962ab9d84326b462da90b3d",
    "1a7a3afd01854b0ba5c707cb3d81aa834138ac34cb1dc5b0a6247f6ad96fc345a692aecf1d40a4a1c876ca059b4f1bc36df65c81841456061faf34328f4df289",
    "2927a41604e2a9a429a73052c21a1352b65ad730060c8850071bb16a2ccd06271e8a9bb08c7d59042c9e6b4cc443cf3e70ddca8f6db5f706f892ae4ea13bbb48",
    "c7de14bc7f1f0917bf73755c67c18185eed968a071475297b5d854336b280313011590fcf2519972211db8b2816871e4539a47a16de605db2f681fd09f964732",
    "eba384fa1b51b58d1431a58560991dc2bfe481b2e64aaab5717afccdd3971a7eac1d35d1c82cda09b6b85a60f291e863c9f31213491e8ff9b1b3934d52604216",
    "37eea7de7d0ed74bc9627e516d638728cdaaa815d69e5e6c51413d4a7a4f29857e72ac462967152b4491a82b36617f1b125386293ff9793a2e3d789aa6556d63",
    "752e305233f14d3d09f8bc0802ce7f15581be6963ae34572e023bd04903924e19b53676c07b795f1d3c8709b04d93853d4293fccffd60884dc211c1b9e399b63",
};

research::Attestation Example()
{
    research::Attestation att;
    att.round_id = 7;
    for (size_t i = 0; i < 32; ++i) {
        att.result_root.begin()[i] = i;
        att.heldout_hash.begin()[i] = 32 + i;
    }
    att.score_q16 = -123456789; // signed: the encoding is not a magnitude
    return att;
}

std::vector<research::MemberKey> Committee()
{
    std::vector<research::MemberKey> committee;
    for (const char* hex : MEMBER_KEYS) committee.push_back(Key(hex));
    return committee;
}

} // namespace

BOOST_AUTO_TEST_CASE(the_encoding_is_canonical)
{
    // Fixed width throughout, so the encoding has exactly one reading: the
    // tag, the round, the result, the score and the held-out set.
    const std::vector<unsigned char> bytes = research::Encode(Example());
    BOOST_CHECK_EQUAL(HexStr(bytes),
                      "41706572747572654174746573746174696f6e2f7631"
                      "0700000000000000"
                      "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
                      "eb32a4f8ffffffff"
                      "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f");
    BOOST_CHECK_EQUAL(bytes.size(), 22 + 8 + 32 + 8 + 32);
    // The commitment is BLAKE3 of exactly those bytes, printed in the order the
    // encoding is in (not uint256's display order).
    BOOST_CHECK_EQUAL(HexStr(research::Commitment(Example())),
                      "e877d821e83b9fa277054d0f4d22c5f0d5f921abc9e66dfc0f851562bb0c7724");
}

BOOST_AUTO_TEST_CASE(a_threshold_of_distinct_members)
{
    const research::Attestation att = Example();
    const std::vector<research::MemberKey> committee = Committee();

    std::vector<research::SignedAttestation> sigs;
    for (size_t i = 0; i < 5; ++i) sigs.push_back({committee[i], Sig(MEMBER_SIGS[i])});
    BOOST_CHECK(research::CheckThreshold(att, sigs, committee, 5));
    BOOST_CHECK(!research::CheckThreshold(att, sigs, committee, 6));

    // A duplicated signature is one member, not two.
    sigs.push_back(sigs[0]);
    BOOST_CHECK(!research::CheckThreshold(att, sigs, committee, 6));

    // A signature over another statement does not count.
    research::Attestation other = att;
    other.round_id = 8;
    std::vector<research::SignedAttestation> wrong{{committee[5], Sig(MEMBER_SIGS[5])}};
    BOOST_CHECK(!research::CheckThreshold(other, wrong, committee, 1));
    BOOST_CHECK(research::CheckThreshold(att, wrong, committee, 1));

    // A key outside the committee is refused, not skipped.
    std::vector<research::SignedAttestation> junk{sigs[0], {Key(std::string(64, '1')), Sig(MEMBER_SIGS[1])}};
    BOOST_CHECK(!research::CheckThreshold(att, junk, committee, 2));

    // A corrupted signature is refused too.
    research::SignedAttestation bad = sigs[1];
    bad.sig[0] ^= 1;
    BOOST_CHECK(!research::CheckThreshold(att, {sigs[0], bad}, committee, 2));
}

BOOST_AUTO_TEST_CASE(the_committee_is_weighted_and_distinct)
{
    const uint256 seed = uint256S("0x00000000000000000000000000000000000000000000000000000000000000aa");
    const std::vector<uint64_t> bonds{1, 1, 1, 1, 100};
    const std::vector<size_t> committee = research::SampleCommittee(seed, bonds, 3);
    BOOST_REQUIRE_EQUAL(committee.size(), 3);
    // Distinct, in range and sorted.
    BOOST_CHECK(std::adjacent_find(committee.begin(), committee.end()) == committee.end());
    BOOST_CHECK(std::all_of(committee.begin(), committee.end(), [](size_t i) { return i < 5; }));
    BOOST_CHECK(std::is_sorted(committee.begin(), committee.end()));
    // Deterministic: the same seed and bonds give the same committee.
    BOOST_CHECK(research::SampleCommittee(seed, bonds, 3) == committee);

    // The heavily bonded evaluator is drawn far more often than the others:
    // over many seeds, its count is near 100/104 of the draws.
    size_t heavy = 0, total = 0;
    for (uint32_t n = 0; n < 200; ++n) {
        uint256 s;
        s.begin()[0] = n & 0xff;
        s.begin()[1] = (n >> 8) & 0xff;
        for (size_t i : research::SampleCommittee(s, bonds, 1)) {
            total++;
            if (i == 4) heavy++;
        }
    }
    BOOST_CHECK(heavy * 100 > total * 90);

    // Zero bonds are never drawn, and asking for more than exist gives all.
    BOOST_CHECK(research::SampleCommittee(seed, {0, 5, 0, 2}, 5) == std::vector<size_t>({1, 3}));
}

BOOST_AUTO_TEST_SUITE_END()
