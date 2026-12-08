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
    "7e0e7425bc5fc30d1ac08950e3dd35a18cd390e4a1a2f1bf4c20d1892e5af7ae36db82b0a62df0b2e9c01bfd8b1cd268e2f64acec50a7ae9023fbae4510109ec",
    "65779f6684e6ee5591813272b71bafe95f793ff5b0495acfc73cee4314a5a59af6e5108af16b7c234db4d64171edd584df59a08abb8f3bc90d8288d8dce7b5a5",
    "9c33f24cdb903b47f0e12b956dad41dba14a79b005a30af93bb5412d02837bea22596fb1d2d8d0c2f748facdb56368930ac6e53a2d618738d086ee7cd57a495e",
    "c33f5b3964f06c416486403a48bdc2efcbba1b7c90d64b7a8d6622314609c62e0e8148f0bb47c061ada791c6d0e0dbf307ebc09d57a19427e4c1c0199afa61ac",
    "842781b72001b56bf1a662e61592d9b431fda37df2a5e378e3943e6d149b9a9fe3d1a420979c9ef1de611a10a58868643f535162f94ce40ee79fc21074177503",
    "131c4f69a5a432d892e2b8e35334b4d7d8c38b0873843c620e27cad079dd3644ecb82c2e9b8db2a6d98d4ab06b3bbe2766ddbc996e14fcad7cfe292397e3d402",
    "4aed696d0f992465fbfa05e57d3a850528b652e22597b2ec4463c0068cc73b364eafe8b8e6d2f359bba1ae0c0990f0fa9443981d1f5e04716e4db7dfeb7833c8",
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
                      "41706572747572654174746573746174696f6e2f7632"
                      "0700000000000000"
                      "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
                      "eb32a4f8ffffffff"
                      "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"
                      "0000000000000000000000000000000000000000000000000000000000000000");
    BOOST_CHECK_EQUAL(bytes.size(), 22 + 8 + 32 + 8 + 32 + 32);
    // The commitment is BLAKE3 of exactly those bytes, printed in the order the
    // encoding is in (not uint256's display order).
    BOOST_CHECK_EQUAL(HexStr(research::Commitment(Example())),
                      "9eecd030c67316c2c2ed16d6e002f5c3af23632150babeaa2c1388c0e82533d7");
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
