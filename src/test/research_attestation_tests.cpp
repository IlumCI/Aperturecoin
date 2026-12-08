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
research::MemberSig Sig(const std::string& hex) { return ParseHex(hex); }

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
    "74521270ee5d288bda6dd55fd3ebbbe86d02b0a1254c6c427a2d508cf8c93f34d3525bd165516d58f781c5c299850a08e9a1313d34b01df42887e9906972cc9b",
    "8eab543ebdd7582781cd6053cb1bf56f4c0438a663ef0a05dcb57baaa3491a518dcf19228396dd751f16606e73f0a4bb492ad94970e77ea372f01620f13a6f67",
    "98a7612d2da74efafa4b97938ba4bfe72fb09efbe784949b0659cdec071068f66cb17c1641469b2104919f9e07eee70c51f61d4860fac6de73eca053ddaa7a65",
    "450c1ac1cba41eab60a1decd6e106ab4ff86cace1eaf37921ca70ab2c5f2a440dde7ffe055012be429f6d6772933664f1155ebd967e994c67a56ca9819b812d9",
    "ab311ffd98199b1c644680408df2f2f5850573fdfc340ce103240cfcd67ec9dabe4132e4c15000279bbd6ff3ea1ad4778fd8ed308fc8114f3ce7f0166ab949f0",
    "b64934e1a935f2ba605bcca8401e61ab122a598027d5b6ca77851fcc1457b3e6c1550c05a6b5eee1093a959af5640866a5ca937067ad516eaabb3a334cdcbe42",
    "cb9ce1246e09190f9b79f97f7e1d84c2b1f475d033b09d912aef25df853654a144a3833d9026d69a4a9e1678bf7b890f21486fa82815947e8e16142e40f3551a",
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
                      "41706572747572654174746573746174696f6e2f76330700000000000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1feb32a4f8ffffffff202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
    BOOST_CHECK_EQUAL(bytes.size(), 22 + 8 + 32 + 8 + 32 + 32 + 32 + 32);
    // The commitment is BLAKE3 of exactly those bytes, printed in the order the
    // encoding is in (not uint256's display order).
    BOOST_CHECK_EQUAL(HexStr(research::Commitment(Example())),
                      "e3c3e94610aebb27e6f2591d5e9bdd2bd5c89cd482d30ba99eb02d14d589a1e2");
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

BOOST_AUTO_TEST_CASE(the_draw_matches_the_sdk)
{
    // The same inputs as the SDK's sample_committee golden
    // (contrib/aperture-sdk): the two implementations have to agree, or two
    // nodes would disagree about who the committee is.
    uint256 seed;
    seed.begin()[31] = 0xaa;
    BOOST_CHECK(research::SampleCommittee(seed, {1, 1, 1, 1, 100}, 3) == std::vector<size_t>({0, 1, 4}));
    BOOST_CHECK(research::SampleCommittee(seed, {1, 1, 1, 1, 100}, 1) == std::vector<size_t>({4}));
    BOOST_CHECK(research::SampleCommittee(uint256(), std::vector<uint64_t>(8, 10), 6) ==
                std::vector<size_t>({0, 2, 3, 4, 5, 6}));
    // Excluding members is zeroing their weight.
    BOOST_CHECK(research::SampleCommittee(uint256(), {10, 10, 0, 10, 10, 10, 10, 10}, 6) ==
                std::vector<size_t>({0, 1, 3, 4, 6, 7}));
}

BOOST_AUTO_TEST_SUITE_END()
