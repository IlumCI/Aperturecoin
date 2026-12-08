// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/evaluator.h>

#include <streams.h>
#include <test/util/setup_common.h>
#include <util/strencodings.h>

#include <boost/test/unit_test.hpp>

#include <cstring>
#include <set>
#include <vector>

BOOST_FIXTURE_TEST_SUITE(research_evaluator_tests, BasicTestingSetup)

namespace {

research::Evaluator Example()
{
    research::Evaluator e;
    const std::vector<unsigned char> key = ParseHex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
    std::copy(key.begin(), key.end(), e.key.begin());
    e.classes = 0x0005; // two hardware classes
    e.owner = std::vector<unsigned char>{0x51}; // OP_TRUE, a stand-in for a payout script
    return e;
}

research::Entry EntryAt(uint64_t bond, int height)
{
    research::Entry entry;
    entry.evaluator = Example();
    entry.bond = COutPoint{uint256S("0x0000000000000000000000000000000000000000000000000000000000000001"), 0};
    entry.height = height;
    entry.bond_value = bond;
    return entry;
}

} // namespace

BOOST_AUTO_TEST_CASE(the_registration_round_trips)
{
    const research::Evaluator evaluator = Example();
    const CScript script = research::MakeRegistrationScript(evaluator);
    BOOST_CHECK_EQUAL(static_cast<int>(*script.begin()), static_cast<int>(OP_RETURN));
    research::Evaluator parsed;
    BOOST_REQUIRE(research::ParseRegistrationScript(script, parsed));
    BOOST_CHECK(parsed.key == evaluator.key);
    BOOST_CHECK_EQUAL(parsed.classes, evaluator.classes);
    BOOST_CHECK_EQUAL(parsed.bond_vout, evaluator.bond_vout);
    BOOST_CHECK(parsed.owner == evaluator.owner);

    // A trailing byte is a second reading, so it is refused.
    CScript trailing = script;
    trailing << std::vector<unsigned char>{0};
    BOOST_CHECK(!research::ParseRegistrationScript(trailing, parsed));

    // Another tag is not ours.
    const CScript other = CScript() << OP_RETURN << std::vector<unsigned char>{'A', 'P', 'E', 'X'}
                                   << std::vector<unsigned char>(32, 1) << std::vector<unsigned char>{0, 0};
    BOOST_CHECK(!research::ParseRegistrationScript(other, parsed));
}

BOOST_AUTO_TEST_CASE(the_bond_vests)
{
    const research::Entry entry = EntryAt(1000, 100);
    BOOST_CHECK(!research::IsVested(entry, 100, 4032));
    BOOST_CHECK(!research::IsVested(entry, 100 + 4032 - 1, 4032));
    BOOST_CHECK(research::IsVested(entry, 100 + 4032, 4032));
}

BOOST_AUTO_TEST_CASE(an_unvested_bond_is_never_sampled)
{
    const uint256 seed = uint256S("0x00000000000000000000000000000000000000000000000000000000000000aa");
    const std::vector<research::Entry> entries{EntryAt(1000, 0), EntryAt(1000, 0), EntryAt(1000, 0)};
    // At height 0 nothing has vested, so the sample is empty rather than a
    // committee of unbacked identities.
    BOOST_CHECK(research::SampleFromRegistry(seed, entries, 0, 2, 4032).empty());
    // After the vesting period all three are eligible.
    const std::vector<size_t> committee = research::SampleFromRegistry(seed, entries, 4032, 2, 4032);
    BOOST_REQUIRE_EQUAL(committee.size(), 2);
    BOOST_CHECK(std::adjacent_find(committee.begin(), committee.end()) == committee.end());
    // Deterministic.
    BOOST_CHECK(research::SampleFromRegistry(seed, entries, 4032, 2, 4032) == committee);
}

BOOST_AUTO_TEST_CASE(the_entry_serializes)
{
    // The registry is chainstate, so the entry has a canonical serialization
    // that a node reads back.
    const research::Entry entry = EntryAt(12345, 678);
    CDataStream ss(SER_DISK, PROTOCOL_VERSION);
    ss << entry;
    research::Entry back;
    ss >> back;
    BOOST_CHECK_EQUAL(back.bond_value, entry.bond_value);
    BOOST_CHECK_EQUAL(back.height, entry.height);
    BOOST_CHECK(back.evaluator.key == entry.evaluator.key);
    BOOST_CHECK_EQUAL(back.evaluator.classes, entry.evaluator.classes);
    BOOST_CHECK(back.bond == entry.bond);
    BOOST_CHECK(ss.empty());
}

BOOST_AUTO_TEST_SUITE_END()
