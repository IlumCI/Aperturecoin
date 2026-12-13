// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/settlement.h>

#include <test/util/setup_common.h>
#include <util/strencodings.h>

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <string>
#include <vector>

BOOST_FIXTURE_TEST_SUITE(research_settlement_tests, BasicTestingSetup)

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

/**
 * The same attestation and the same member the attestation tests pin
 * (src/test/research_attestation_tests.cpp): round 7, result bytes 0..31,
 * score -123456789, held-out bytes 32..63, signed by the first member.
 */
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

const char* const MEMBER_KEY = "1b84c5567b126440995d3ed5aaba0565d71e1834604819ff9c17f5e9d5dd078f";
const char* const MEMBER_SIG = "74521270ee5d288bda6dd55fd3ebbbe86d02b0a1254c6c427a2d508cf8c93f34d3525bd165516d58f781c5c299850a08e9a1313d34b01df42887e9906972cc9b";
    const char* const SIG_A = "74521270ee5d288bda6dd55fd3ebbbe86d02b0a1254c6c427a2d508cf8c93f34d3525bd165516d58f781c5c299850a08e9a1313d34b01df42887e9906972cc9b";
    const char* const SIG_B = "f95746454e7f03e4ff7518367a2a15ca18bffb0b17b8979b176b000f4ad5f86ce787c262760111ca9042aafc84b27772096e8795784722916de1dd302eebc4df";

research::MemberKey Key()
{
    const std::vector<unsigned char> bytes = ParseHex(MEMBER_KEY);
    BOOST_REQUIRE_EQUAL(bytes.size(), 32);
    uint256 key;
    std::copy(bytes.begin(), bytes.end(), key.begin());
    return key;
}

research::SignedAttestation Signed()
{
    return {Key(), ParseHex(MEMBER_SIG)};
}

std::vector<research::MemberKey> Committee()
{
    return {Key()};
}

} // namespace

BOOST_AUTO_TEST_CASE(the_marker_is_an_op_return)
{
    research::Settlement settlement;
    settlement.family = 3;
    settlement.att = Example();
    const CScript script = research::MakeSettlementScript(settlement);
    // The first opcode is OP_RETURN and everything after it is a push, so the
    // output is provably unspendable: the statement cannot be spent back into
    // the chain's data.
    BOOST_CHECK_EQUAL(static_cast<int>(*script.begin()), static_cast<int>(OP_RETURN));
    // The exact bytes, shared with the SDK's twin (aperture_sdk.round):
    // the two implementations have to agree on what the statement is.
    BOOST_CHECK_EQUAL(HexStr(script),
                                            "6a044150535304030000004cc641706572747572654174746573746174696f6e2f76330700000000"
                      "000000000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1feb32a4f8ff"
                      "ffffff202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f0000000000"
                      "00000000000000000000000000000000000000000000000000000000000000000000000000000000"
                      "00000000000000000000000000000000000000000000000000000000000000000000000000000000"
                      "000000000000000000000001000000");
}

BOOST_AUTO_TEST_CASE(the_marker_round_trips)
{
    research::Settlement settlement;
    settlement.family = 3;
    settlement.att = Example();
    research::Settlement parsed;
    BOOST_REQUIRE(research::ParseSettlementScript(research::MakeSettlementScript(settlement), parsed));
    BOOST_CHECK_EQUAL(parsed.family, 3U);
    BOOST_CHECK_EQUAL(parsed.att.round_id, settlement.att.round_id);
    BOOST_CHECK(parsed.att.result_root == settlement.att.result_root);
    BOOST_CHECK_EQUAL(parsed.att.score_q16, settlement.att.score_q16);
    BOOST_CHECK(parsed.att.heldout_hash == settlement.att.heldout_hash);
}

BOOST_AUTO_TEST_CASE(mutations_have_one_reading_or_none)
{
    // A deterministic mutation sweep of the marker: no mutation may crash the
    // parser, and one that parses must re-encode to the same bytes. The
    // encoding has one reading, and a byte string with two would be a
    // forgery surface - the chain records one reading and a signer may have
    // seen another.
    research::Settlement settlement;
    settlement.family = 3;
    settlement.att = Example();
    const CScript script = research::MakeSettlementScript(settlement);
    const std::vector<unsigned char> bytes(script.begin(), script.end());
    uint64_t rng = 88172645463325252ULL;
    size_t parsed = 0;
    for (int it = 0; it < 5000; ++it) {
        std::vector<unsigned char> m = bytes;
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        if (rng % 3 == 0) {
            m.resize(static_cast<size_t>(rng % m.size()));
        } else {
            m[static_cast<size_t>(rng % m.size())] ^= static_cast<unsigned char>(1 + (rng >> 8) % 255);
        }
        research::Settlement out;
        if (!research::ParseSettlementScript(CScript(m.begin(), m.end()), out)) continue;
        ++parsed;
        BOOST_CHECK(HexStr(research::MakeSettlementScript(out)) == HexStr(m));
    }
    // The sweep is not vacuous: the mutations that touch only carried bytes
    // (a signature, a script) still parse.
    BOOST_CHECK_GT(parsed, 0U);
}

BOOST_AUTO_TEST_CASE(a_second_reading_is_refused)
{
    research::Settlement settlement;
    settlement.family = 1;
    settlement.att = Example();
    const CScript good = research::MakeSettlementScript(settlement);

    // A trailing push is a second reading of the same statement.
    CScript trailing = good;
    trailing << std::vector<unsigned char>{0};
    research::Settlement out;
    BOOST_CHECK(!research::ParseSettlementScript(trailing, out));

    // Another tag is not ours.
    CScript other = CScript() << OP_RETURN << std::vector<unsigned char>{'A', 'P', 'S', 'X'} << std::vector<unsigned char>{1, 2, 3, 4}
                              << research::Encode(settlement.att);
    BOOST_CHECK(!research::ParseSettlementScript(other, out));

    // A truncated attestation is refused rather than read short.
    std::vector<unsigned char> short_att = research::Encode(settlement.att);
    short_att.pop_back();
    CScript truncated = CScript() << OP_RETURN << std::vector<unsigned char>{'A', 'P', 'S', 'S'} << std::vector<unsigned char>{1, 2, 3, 4}
                                  << short_att;
    BOOST_CHECK(!research::ParseSettlementScript(truncated, out));
}

BOOST_AUTO_TEST_CASE(beats_record_respects_the_direction_and_the_margin)
{
    using research::Metric;
    research::Record none;
    BOOST_CHECK(research::BeatsRecord(none, 0, Metric::LOWER_IS_BETTER, 1));

    research::Record record;
    record.exists = true;
    record.score_q16 = 1000;
    // Lower is better: 980 is 20 better, 990 is 10 better, 1000 is not.
    BOOST_CHECK(research::BeatsRecord(record, 980, Metric::LOWER_IS_BETTER, 20));
    BOOST_CHECK(!research::BeatsRecord(record, 990, Metric::LOWER_IS_BETTER, 20));
    BOOST_CHECK(!research::BeatsRecord(record, 1000, Metric::LOWER_IS_BETTER, 1));
    BOOST_CHECK(!research::BeatsRecord(record, 1100, Metric::LOWER_IS_BETTER, 1));
    // Higher is better reverses it.
    BOOST_CHECK(research::BeatsRecord(record, 1020, Metric::HIGHER_IS_BETTER, 20));
    BOOST_CHECK(!research::BeatsRecord(record, 980, Metric::HIGHER_IS_BETTER, 20));
    // A margin of zero promotes noise, so it never beats anything.
    BOOST_CHECK(!research::BeatsRecord(record, 0, Metric::LOWER_IS_BETTER, 0));
}

BOOST_AUTO_TEST_CASE(the_settlement_composes_the_rules)
{
    using research::Metric;
    research::Settlement settlement;
    settlement.family = 0;
    settlement.att = Example();
    const std::vector<research::MemberKey> committee = Committee();
    std::string why;

    // The first settlement of a family needs no record, only the committee.
    research::Record none;
    BOOST_CHECK(research::CheckSettlement(settlement, {Signed()}, committee, 1, none, Metric::LOWER_IS_BETTER, 1, why));

    // A record that is already better refuses it, before the signatures are looked at.
    research::Record better;
    better.exists = true;
    better.round_id = 6;
    better.score_q16 = settlement.att.score_q16 - 10;
    BOOST_CHECK(!research::CheckSettlement(settlement, {Signed()}, committee, 1, better, Metric::LOWER_IS_BETTER, 5, why));
    BOOST_CHECK_EQUAL(why, "the score does not beat the record by the margin");

    // A round that is not newer is refused.
    research::Record newer_round;
    newer_round.exists = true;
    newer_round.round_id = 7;
    newer_round.score_q16 = settlement.att.score_q16 + 100;
    BOOST_CHECK(!research::CheckSettlement(settlement, {Signed()}, committee, 1, newer_round, Metric::LOWER_IS_BETTER, 5, why));
    BOOST_CHECK_EQUAL(why, "the round is not newer than the record");

    // Without enough signatures the rule refuses, and says why.
    research::Record beaten;
    beaten.exists = true;
    beaten.round_id = 6;
    beaten.score_q16 = settlement.att.score_q16 + 100;
    BOOST_CHECK(!research::CheckSettlement(settlement, {}, committee, 1, beaten, Metric::LOWER_IS_BETTER, 5, why));
    BOOST_CHECK_EQUAL(why, "the committee's threshold is not met");
}

BOOST_AUTO_TEST_CASE(silence_is_priced)
{
    // A designated checker that can stay silent for free has no reason to
    // check (the verifier's dilemma), so a missed attestation is a fault.
    const research::MemberKey a = Key();
    research::MemberKey b = a;
    b.begin()[0] ^= 1;
    research::MemberKey c = a;
    c.begin()[1] ^= 1;
    const std::vector<research::MemberKey> committee{a, b, c};
    const std::vector<research::SignedAttestation> sigs{Signed()}; // a attested

    const std::vector<research::MemberKey> absent = research::AbsentMembers(committee, sigs);
    BOOST_REQUIRE_EQUAL(absent.size(), 2U);
    BOOST_CHECK(absent[0] == b);
    BOOST_CHECK(absent[1] == c);
    BOOST_CHECK(research::AbsentMembers(committee, {}).size() == 3U);

    // The penalty is a fixed fraction of the stake, and it never rounds up.
    BOOST_CHECK_EQUAL(research::DiligenceSlash(1000), 100);
    BOOST_CHECK_EQUAL(research::DiligenceSlash(999), 99);
    BOOST_CHECK_EQUAL(research::DiligenceSlash(1000, 0), 0);
    BOOST_CHECK_EQUAL(research::DiligenceSlash(1000, 10000), 1000);
}

BOOST_AUTO_TEST_CASE(the_registry_marker_from_the_chain_parses)
{
    // The exact output the functional test put in a block: family 0, the
    // attestation of round 7, no signatures.
    const std::vector<unsigned char> bytes = ParseHex(
        "6a044150535304000000004cc641706572747572654174746573746174696f6e2f76330700000000"
        "0000007ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6eb32a4f8ff"
        "ffffff202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f0000000000"
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000001000000");
    research::Settlement out;
    BOOST_REQUIRE(research::ParseSettlementScript(CScript(bytes.begin(), bytes.end()), out));
    BOOST_CHECK_EQUAL(out.family, 0U);
    BOOST_CHECK_EQUAL(out.att.round_id, 7U);
    BOOST_CHECK(out.sigs.empty());
}

BOOST_AUTO_TEST_CASE(the_committee_is_drawn_from_the_registry)
{
    // The snapshot: one evaluator, vested, with a bond.
    research::Entry entry;
    entry.evaluator.key = Key();
    entry.bond = COutPoint{uint256S("0x0000000000000000000000000000000000000000000000000000000000000001"), 0};
    entry.height = 0;
    entry.bond_value = 1000;

    research::Settlement settlement;
    settlement.family = 0;
    settlement.att = Example();
    settlement.sigs.push_back(ParseHex(MEMBER_SIG));

    std::string why;
    research::Record none;
    // The attestation's seed (all zeroes in Example) draws the committee from
    // the snapshot, and the member that signed it is the one drawn.
    const research::RegistrySnapshot vested{{entry}, 4032, 4032};
    BOOST_CHECK(research::CheckSettlement(settlement, vested, 1, 1, none,
                                          research::Metric::LOWER_IS_BETTER, 1, why));
    // An unvested bond cannot form the committee, so there is no one to sign.
    const research::RegistrySnapshot unvested{{entry}, 0, 4032};
    BOOST_CHECK(!research::CheckSettlement(settlement, unvested, 1, 1, none,
                                           research::Metric::LOWER_IS_BETTER, 1, why));
    BOOST_CHECK_EQUAL(why, "the registry cannot supply a committee of the threshold's size");
    // A signature from a key that is not the drawn one does not count: the
    // member cannot add itself by signing.
    research::Settlement outsider = settlement;
    outsider.sigs[0][0] ^= 1;
    BOOST_CHECK(!research::CheckSettlement(outsider, vested, 1, 1, none,
                                           research::Metric::LOWER_IS_BETTER, 1, why));
}

BOOST_AUTO_TEST_CASE(the_equivocation_is_proven)
{
    // Two attestations for round 7 that differ only in the score, each signed
    // by the first member (the Python reference makes the signatures).
    research::SlashEvidence evidence;
    evidence.a = Example();
    evidence.b = Example();
    evidence.b.score_q16 += 1;
    evidence.sig_a = ParseHex(SIG_A);
    evidence.sig_b = ParseHex(SIG_B);
    std::string why;
    BOOST_CHECK(research::CheckEquivocation(Key(), evidence, why));

    // The marker round-trips.
    research::SlashEvidence parsed;
    BOOST_REQUIRE(research::ParseSlashScript(research::MakeSlashScript(evidence), parsed));
    BOOST_CHECK(research::CheckEquivocation(Key(), parsed, why));
    // A trailing byte is a second reading.
    CScript trailing = research::MakeSlashScript(evidence);
    trailing << std::vector<unsigned char>{0};
    BOOST_CHECK(!research::ParseSlashScript(trailing, parsed));

    // The same statement twice is not equivocation.
    research::SlashEvidence same = evidence;
    same.b = same.a;
    BOOST_CHECK(!research::CheckEquivocation(Key(), same, why));
    BOOST_CHECK_EQUAL(why, "the attestations are the same statement");
    // Different rounds are not either.
    research::SlashEvidence other_round = evidence;
    other_round.b.round_id = 8;
    BOOST_CHECK(!research::CheckEquivocation(Key(), other_round, why));
    BOOST_CHECK_EQUAL(why, "the attestations are for different rounds");
    // And a signature that is not the member's is refused.
    research::SlashEvidence forged = evidence;
    forged.sig_b[0] ^= 1;
    BOOST_CHECK(!research::CheckEquivocation(Key(), forged, why));
    BOOST_CHECK_EQUAL(why, "the second signature is not the member's");
}

BOOST_AUTO_TEST_CASE(the_bond_s_spend_is_the_rule)
{
    using research::BondSpend;
    research::Entry entry;
    entry.evaluator.key = Key();
    entry.evaluator.owner = std::vector<unsigned char>{0x51}; // OP_TRUE, a stand-in for a payout script
    entry.bond = COutPoint{uint256S("0x0000000000000000000000000000000000000000000000000000000000000001"), 0};
    entry.height = 100;
    entry.bond_value = 100000;
    const int vesting = 10;
    std::string why;

    // CTransaction's outputs are immutable, so a spend is built mutable first.
    auto make = [](const std::vector<std::pair<CAmount, CScript>>& outs) {
        CMutableTransaction m;
        for (const auto& [value, script] : outs) m.vout.emplace_back(value, script);
        return CTransaction(m);
    };

    // An unbond after vesting, paid back to the owner.
    const CTransaction unbond = make({{99000, CScript() << OP_TRUE}});
    BOOST_CHECK(research::CheckBondSpend(unbond, entry, 110, vesting, why) == BondSpend::UNBOND);
    // Before vesting, no.
    BOOST_CHECK(research::CheckBondSpend(unbond, entry, 109, vesting, why) == BondSpend::INVALID);
    BOOST_CHECK_EQUAL(why, "the bond has not vested");
    // Paying someone else, no.
    const CTransaction other = make({{99000, CScript() << OP_FALSE}});
    BOOST_CHECK(research::CheckBondSpend(other, entry, 110, vesting, why) == BondSpend::INVALID);
    BOOST_CHECK_EQUAL(why, "the bond is not paid back to its owner");
    // The fee cap is real: one satoshi past it is refused.
    const CTransaction cheap = make({{100000 - research::BOND_FEE_CAP - 1, CScript() << OP_TRUE}});
    BOOST_CHECK(research::CheckBondSpend(cheap, entry, 110, vesting, why) == BondSpend::INVALID);

    // A slash with valid evidence, burning half the bond.
    research::SlashEvidence evidence;
    evidence.a = Example();
    evidence.b = Example();
    evidence.b.score_q16 += 1;
    evidence.sig_a = ParseHex(SIG_A);
    evidence.sig_b = ParseHex(SIG_B);
    const CTransaction slash = make({{50000, research::MakeSlashScript(evidence)}});
    BOOST_CHECK(research::CheckBondSpend(slash, entry, 105, vesting, why) == BondSpend::SLASH);
    // Burning less than half is not a slash.
    const CTransaction weak = make({{49999, research::MakeSlashScript(evidence)}});
    BOOST_CHECK(research::CheckBondSpend(weak, entry, 105, vesting, why) == BondSpend::INVALID);
    BOOST_CHECK_EQUAL(why, "a slash has to burn at least half the bond");
    // And forged evidence is refused.
    research::SlashEvidence forged = evidence;
    forged.sig_b[0] ^= 1;
    const CTransaction bad = make({{50000, research::MakeSlashScript(forged)}});
    BOOST_CHECK(research::CheckBondSpend(bad, entry, 105, vesting, why) == BondSpend::INVALID);
}

BOOST_AUTO_TEST_SUITE_END()
