// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/registry.h>

#include <test/util/setup_common.h>
#include <util/strencodings.h>

#include <boost/test/unit_test.hpp>

#include <map>
#include <vector>

BOOST_FIXTURE_TEST_SUITE(research_registry_tests, BasicTestingSetup)

namespace {

uint256 Hash(uint8_t n)
{
    uint256 h;
    h.begin()[0] = n;
    return h;
}

research::Entry EntryAt(const COutPoint& bond, uint64_t value, int height)
{
    research::Entry entry;
    entry.bond = bond;
    entry.bond_value = value;
    entry.height = height;
    entry.evaluator.classes = 1;
    return entry;
}

// The pinned member and its signature over `Example()`, from the attestation
// tests (the key is secret bytes 1 repeated 32 times, the signature is the
// Python reference's).
const char* const MEMBER_SIG = "74521270ee5d288bda6dd55fd3ebbbe86d02b0a1254c6c427a2d508cf8c93f34d3525bd165516d58f781c5c299850a08e9a1313d34b01df42887e9906972cc9b";

research::MemberKey Key()
{
    const std::vector<unsigned char> bytes = ParseHex("1b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f");
    uint256 key;
    std::copy(bytes.begin(), bytes.end(), key.begin());
    return key;
}

research::Attestation Example()
{
    research::Attestation att;
    att.round_id = 7;
    for (size_t i = 0; i < 32; ++i) {
        att.result_root.begin()[i] = i;
        att.heldout_hash.begin()[i] = 32 + i;
    }
    att.score_q16 = -123456789;
    return att;
}

research::Settlement SettlementAt(uint64_t round_id, const uint256& result, int64_t score,
                                 uint32_t family = 0)
{
    research::Settlement st;
    st.family = family;
    st.att.round_id = round_id;
    st.att.result_root = result;
    st.att.score_q16 = score;
    return st;
}

} // namespace

BOOST_AUTO_TEST_CASE(the_fold_applies_in_order)
{
    const COutPoint bond{Hash(1), 0};
    std::map<uint256, research::Delta> deltas;

    research::Delta add;
    add.height = 10;
    add.added.push_back(EntryAt(bond, 1000, 10));
    deltas[Hash(10)] = add;

    research::Delta settle;
    settle.height = 11;
    research::RoundCommit commit;
    commit.round_id = 7;
    commit.inputs_commitment = Hash(77);
    settle.committed.push_back(commit);
    settle.settled.push_back(SettlementAt(7, Hash(42), -5));
    deltas[Hash(11)] = settle;

    research::Delta spend;
    spend.height = 12;
    spend.removed.push_back(bond);
    deltas[Hash(12)] = spend;

    const std::vector<uint256> chain{Hash(10), Hash(11), Hash(12)};
    research::Registry registry;
    BOOST_REQUIRE(research::Replay(chain, [&](const uint256& h, research::Delta& d) {
        const auto it = deltas.find(h);
        if (it == deltas.end()) return false;
        d = it->second;
        return true;
    }, registry));

    // The evaluator was registered, then its bond was spent: it is gone.
    BOOST_CHECK(registry.Evaluators().empty());
    // The round settled to its result, and the family kept the settlement.
    BOOST_REQUIRE(registry.RoundResult(7));
    BOOST_CHECK(*registry.RoundResult(7) == Hash(42));
    BOOST_REQUIRE(registry.Settlements(0));
    BOOST_CHECK_EQUAL(registry.Settlements(0)->size(), 1U);
    BOOST_CHECK(registry.Settlements(1) == nullptr);
    // The round's record keeps the plan it was committed to, and its height.
    BOOST_REQUIRE(registry.Round(7));
    BOOST_CHECK(registry.Round(7)->committed);
    BOOST_CHECK(registry.Round(7)->commit.inputs_commitment == Hash(77));
    BOOST_CHECK_EQUAL(registry.Round(7)->commit_height, 11);
    BOOST_CHECK(registry.Round(8) == nullptr);
}

BOOST_AUTO_TEST_CASE(the_first_settlement_of_a_round_is_its_result)
{
    research::Delta d;
    d.height = 1;
    d.settled.push_back(SettlementAt(3, Hash(1), 0));
    d.settled.push_back(SettlementAt(3, Hash(2), 0)); // a conflict the rule refuses upstream
    research::Registry registry;
    registry.Apply(d);
    BOOST_REQUIRE(registry.RoundResult(3));
    BOOST_CHECK(*registry.RoundResult(3) == Hash(1));
    BOOST_CHECK_EQUAL(registry.RoundsSettled(), 1U);
}

BOOST_AUTO_TEST_CASE(a_missing_delta_is_a_failure)
{
    // A registry that silently skipped a block would record the wrong result
    // for a round, so a missing delta fails the fold.
    research::Registry registry;
    BOOST_CHECK(!research::Replay({Hash(1)}, [](const uint256&, research::Delta&) { return false; }, registry));
}

BOOST_AUTO_TEST_CASE(the_epoch_student_is_the_round_result)
{
    research::Delta d;
    d.settled.push_back(SettlementAt(7, Hash(42), 0));
    research::Registry registry;
    registry.Apply(d);
    std::string why;
    // The first epoch is pinned directly: no round produced it.
    BOOST_CHECK(research::CheckEpochStudent(0, Hash(99), registry, why));
    // A named round has to have settled to the epoch's weights root.
    BOOST_CHECK(research::CheckEpochStudent(7, Hash(42), registry, why));
    BOOST_CHECK(!research::CheckEpochStudent(7, Hash(43), registry, why));
    BOOST_CHECK(why.find("is not round") != std::string::npos);
    // And a round that has not settled cannot be the epoch's student.
    BOOST_CHECK(!research::CheckEpochStudent(8, Hash(42), registry, why));
    BOOST_CHECK(why.find("has not settled") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(a_settlement_needs_a_committed_round_and_settles_once)
{
    research::Registry registry;
    research::Delta d;
    d.height = 5;
    research::RoundCommit commit;
    commit.round_id = 7;
    d.committed.push_back(commit);
    registry.Apply(d);
    std::string why;

    // Committed and unsettled: it may settle.
    BOOST_CHECK(research::CheckRoundSettlement(SettlementAt(7, Hash(1), 0), registry.Round(7), why));
    // A round nobody committed cannot settle.
    BOOST_CHECK(!research::CheckRoundSettlement(SettlementAt(8, Hash(1), 0), registry.Round(8), why));
    BOOST_CHECK(why.find("was not committed") != std::string::npos);
    // The family is the commit's: a round committed for family 0 cannot be
    // settled under another family's record.
    BOOST_CHECK(!research::CheckRoundSettlement(SettlementAt(7, Hash(1), 0, 1), registry.Round(7), why));
    BOOST_CHECK(why.find("committed for family") != std::string::npos);
    // And a commit for another family settles under that one.
    research::Delta other;
    other.height = 5;
    research::RoundCommit commit2;
    commit2.round_id = 9;
    commit2.family = 2;
    other.committed.push_back(commit2);
    registry.Apply(other);
    BOOST_CHECK(research::CheckRoundSettlement(SettlementAt(9, Hash(3), 0, 2), registry.Round(9), why));
    BOOST_CHECK(!research::CheckRoundSettlement(SettlementAt(9, Hash(3), 0, 3), registry.Round(9), why));

    research::Delta settle;
    settle.height = 6;
    settle.settled.push_back(SettlementAt(7, Hash(1), 0));
    registry.Apply(settle);
    // Settled once: a second settlement is refused, the same result or not.
    BOOST_CHECK(!research::CheckRoundSettlement(SettlementAt(7, Hash(1), 0), registry.Round(7), why));
    BOOST_CHECK(why.find("already settled") != std::string::npos);
    BOOST_CHECK(!research::CheckRoundSettlement(SettlementAt(7, Hash(2), 0), registry.Round(7), why));
    BOOST_CHECK(why.find("another result") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(a_slashed_bond_is_out_for_good)
{
    const COutPoint bond{Hash(1), 0};
    research::Registry registry;
    research::Delta add;
    add.height = 1;
    add.added.push_back(EntryAt(bond, 1000, 1));
    registry.Apply(add);
    BOOST_CHECK_EQUAL(registry.Evaluators().size(), 1U);

    research::Delta slash;
    slash.height = 2;
    slash.slashed.push_back(bond);
    registry.Apply(slash);
    // Slashed: out of the registry, and remembered.
    BOOST_CHECK(registry.Evaluators().empty());
    BOOST_CHECK(registry.Slashed().count(bond));

    // And it cannot come back by registering again.
    research::Delta again;
    again.height = 3;
    again.added.push_back(EntryAt(bond, 1000, 3));
    registry.Apply(again);
    BOOST_CHECK(registry.Evaluators().empty());
}

BOOST_AUTO_TEST_CASE(a_dispute_needs_a_settled_round_and_its_window)
{
    research::Registry registry;
    std::string why;
    research::Dispute dispute;
    dispute.round_id = 7;
    BOOST_CHECK(!research::CheckDispute(dispute, registry.Round(7), 10, why));
    BOOST_CHECK(why.find("has not settled") != std::string::npos);

    research::Delta settled;
    settled.height = 100;
    settled.settled.push_back(SettlementAt(7, Hash(1), 0));
    registry.Apply(settled);

    // The window is (settle height, settle height + 144].
    BOOST_CHECK(!research::CheckDispute(dispute, registry.Round(7), 100, why));
    BOOST_CHECK(research::CheckDispute(dispute, registry.Round(7), 101, why));
    BOOST_CHECK(research::CheckDispute(dispute, registry.Round(7), 100 + research::DISPUTE_WINDOW, why));
    BOOST_CHECK(!research::CheckDispute(dispute, registry.Round(7), 100 + research::DISPUTE_WINDOW + 1, why));

    research::Delta disputed;
    disputed.height = 101;
    disputed.disputes.push_back({7, COutPoint{Hash(9), 0}, 101});
    registry.Apply(disputed);
    BOOST_CHECK(!research::CheckDispute(dispute, registry.Round(7), 102, why));
    BOOST_CHECK(why.find("already disputed") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(the_resample_excludes_the_first_committee)
{
    // The pinned member is the only registered evaluator.
    research::Entry entry;
    entry.evaluator.key = Key();
    entry.bond = COutPoint{Hash(1), 0};
    entry.height = 0;
    entry.bond_value = 1000;
    research::RegistrySnapshot snapshot{{entry}, 4032, 4032};

    research::Resolution resolution;
    resolution.round_id = 7;
    resolution.att = Example();
    resolution.sigs.push_back(ParseHex(MEMBER_SIG));
    const uint256 seed = Hash(77);
    std::string why;

    research::Registry registry;
    BOOST_CHECK(!research::CheckResolution(resolution, registry.Round(7), snapshot, seed, {}, 1, 1, why));
    BOOST_CHECK(why.find("not disputed") != std::string::npos);

    research::Delta settled;
    settled.height = 100;
    settled.settled.push_back(SettlementAt(7, Hash(1), 0));
    registry.Apply(settled);
    research::Delta disputed;
    disputed.height = 101;
    disputed.disputes.push_back({7, COutPoint{Hash(9), 0}, 101});
    registry.Apply(disputed);

    // The first committee was the pinned member: excluded, no one is left.
    BOOST_CHECK(!research::CheckResolution(resolution, registry.Round(7), snapshot, seed, std::vector<research::MemberKey>{Key()}, 1, 1, why));
    BOOST_CHECK(why.find("cannot supply") != std::string::npos);
    // With the first committee someone else, the pinned member is drawn and signs.
    uint256 other = Key();
    other.begin()[0] ^= 1;
    BOOST_CHECK(research::CheckResolution(resolution, registry.Round(7), snapshot, seed, std::vector<research::MemberKey>{other}, 1, 1, why));

    // A resolution of another round is refused.
    research::Resolution wrong = resolution;
    wrong.round_id = 8;
    wrong.att.round_id = 8;
    BOOST_CHECK(!research::CheckResolution(wrong, registry.Round(7), snapshot, seed, std::vector<research::MemberKey>{other}, 1, 1, why));
    BOOST_CHECK(why.find("another round") != std::string::npos);
}

BOOST_AUTO_TEST_CASE(a_resolution_overturns_or_upholds)
{
    research::Registry registry;
    research::Delta settled;
    settled.height = 100;
    settled.settled.push_back(SettlementAt(7, Hash(1), 0));
    registry.Apply(settled);
    research::Delta disputed;
    disputed.height = 101;
    disputed.disputes.push_back({7, COutPoint{Hash(9), 0}, 101});
    registry.Apply(disputed);

    // The re-sampled committee reached the same result: upheld.
    research::Delta upheld;
    upheld.height = 110;
    upheld.resolutions.push_back({7, SettlementAt(7, Hash(1), 0).att, 110});
    registry.Apply(upheld);
    BOOST_CHECK(registry.Round(7)->resolved);
    BOOST_CHECK(!registry.Round(7)->overturned);
    BOOST_CHECK(*registry.RoundResult(7) == Hash(1));

    // A second round, overturned: the record becomes the new result.
    research::Registry second;
    second.Apply(settled);
    second.Apply(disputed);
    research::Delta overturned;
    overturned.height = 110;
    overturned.resolutions.push_back({7, SettlementAt(7, Hash(2), 0).att, 110});
    second.Apply(overturned);
    BOOST_CHECK(second.Round(7)->overturned);
    BOOST_CHECK(*second.RoundResult(7) == Hash(2));
}

BOOST_AUTO_TEST_CASE(the_pool_records_what_it_paid)
{
    // The registry's paid is the pool's spend record, and the epoch budget
    // is a function of it: a block's delta that did not carry it would leave
    // the balance untouched and the budget paying out of a spent pool.
    research::Registry registry;
    research::Delta delta;
    delta.paid = 1234;
    registry.Apply(delta);
    BOOST_CHECK_EQUAL(registry.Paid(), 1234);
    registry.Apply(delta);
    BOOST_CHECK_EQUAL(registry.Paid(), 2468);
}

BOOST_AUTO_TEST_SUITE_END()
