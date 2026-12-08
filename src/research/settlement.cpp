// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/settlement.h>

#include <crypto/common.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace research {

const char* const SETTLEMENT_TAG = "APSS";

CScript MakeSettlementScript(const Settlement& settlement)
{
    const std::vector<unsigned char> att = Encode(settlement.att);
    std::vector<unsigned char> family(4);
    WriteLE32(family.data(), settlement.family);
    return CScript() << OP_RETURN << std::vector<unsigned char>(SETTLEMENT_TAG, SETTLEMENT_TAG + std::strlen(SETTLEMENT_TAG))
                     << family << att;
}

bool IsSettlementScript(const CScript& script)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    return script.GetOp(pc, opcode, data) && opcode == data.size() &&
           data.size() == std::strlen(SETTLEMENT_TAG) &&
           std::memcmp(data.data(), SETTLEMENT_TAG, data.size()) == 0;
}

bool ParseSettlementScript(const CScript& script, Settlement& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(SETTLEMENT_TAG) ||
        std::memcmp(data.data(), SETTLEMENT_TAG, data.size()) != 0) {
        return false;
    }
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4 || data.size() != 4) return false;
    out.family = ReadLE32(data.data());
    // The attestation is longer than 75 bytes, so it is a PUSHDATA push: the
    // opcode is the push's form, not its length.
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4) return false;
    // The attestation's encoding is fixed width, so its length is the reading's shape and a
    // different length is a different statement, not a different encoding of the same one.
    const std::vector<unsigned char> canonical = Encode(out.att);
    if (data.size() != canonical.size()) return false;
    if (pc != script.end()) return false;
    // Decode the fixed-width fields from the encoding, and refuse anything whose tag or layout
    // is not the canonical one: a parser that accepted a second reading would let two nodes
    // disagree about what was signed.
    static const char* const TAG = "ApertureAttestation/v2";
    const size_t tag_len = std::strlen(TAG);
    if (data.size() != tag_len + 8 + 32 + 8 + 32 + 32 || std::memcmp(data.data(), TAG, tag_len) != 0) return false;
    const unsigned char* p = data.data() + tag_len;
    out.att.round_id = ReadLE64(p); p += 8;
    std::copy(p, p + 32, out.att.result_root.begin()); p += 32;
    out.att.score_q16 = static_cast<int64_t>(ReadLE64(p)); p += 8;
    std::copy(p, p + 32, out.att.heldout_hash.begin()); p += 32;
    std::copy(p, p + 32, out.att.seed.begin());
    // The re-encoding is the check that nothing was dropped or reordered.
    return Encode(out.att) == data;
}

bool BeatsRecord(const Record& record, int64_t score_q16, Metric metric, int64_t margin_q16)
{
    if (!record.exists) return true;
    if (margin_q16 <= 0) return false;
    const int64_t improvement = metric == Metric::LOWER_IS_BETTER
        ? record.score_q16 - score_q16
        : score_q16 - record.score_q16;
    return improvement >= margin_q16;
}

std::vector<MemberKey> AbsentMembers(const std::vector<MemberKey>& committee,
                                     const std::vector<SignedAttestation>& sigs)
{
    std::vector<MemberKey> absent;
    for (const MemberKey& member : committee) {
        const bool attested = std::any_of(sigs.begin(), sigs.end(), [&](const SignedAttestation& s) {
            return s.key == member;
        });
        if (!attested) absent.push_back(member);
    }
    return absent;
}

int64_t DiligenceSlash(uint64_t stake, int64_t bps)
{
    return static_cast<int64_t>((__uint128_t{stake} * static_cast<uint64_t>(bps)) / 10000);
}

TrancheSplit SplitSlash(uint64_t junior, uint64_t senior, uint64_t slash)
{
    TrancheSplit out;
    out.junior_lost = std::min(junior, slash);
    out.senior_lost = std::min(senior, slash - out.junior_lost);
    return out;
}

TrancheFees SplitFees(uint64_t fees, uint64_t junior, uint64_t senior, int64_t junior_premium_bps)
{
    TrancheFees out;
    const uint64_t total = junior + senior;
    if (total == 0) return out;
    // The junior's fraction is its capital share scaled by the premium,
    // capped at the whole fee (a premium larger than the pool cannot make the
    // junior's share exceed 100%). The senior takes the rest, so the split
    // never creates or destroys a satoshi.
    const __uint128_t weighted = __uint128_t{junior} * uint64_t(10000 + std::max<int64_t>(0, junior_premium_bps));
    const __uint128_t bps = std::min<__uint128_t>(weighted * 10000 / (__uint128_t{total} * 10000), 10000);
    out.junior = fees * static_cast<uint64_t>(bps) / 10000;
    out.senior = fees - out.junior;
    return out;
}

bool CheckSettlement(const Settlement& settlement, const std::vector<SignedAttestation>& sigs,
                     const std::vector<MemberKey>& committee, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why)
{
    if (settlement.att.round_id <= record.round_id && record.exists) {
        why = "the round is not newer than the record";
        return false;
    }
    if (!BeatsRecord(record, settlement.att.score_q16, metric, margin_q16)) {
        why = "the score does not beat the record by the margin";
        return false;
    }
    if (!CheckThreshold(settlement.att, sigs, committee, threshold)) {
        why = "the committee's threshold is not met";
        return false;
    }
    why.clear();
    return true;
}

bool CheckSettlement(const Settlement& settlement, const std::vector<SignedAttestation>& sigs,
                     const RegistrySnapshot& snapshot, size_t k, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why)
{
    // The committee is a function of the signed statement and the registry,
    // not of the signatures: a member cannot add itself by signing.
    const std::vector<size_t> drawn = SampleFromRegistry(settlement.att.seed, snapshot.evaluators, snapshot.height, k);
    if (drawn.size() < threshold) {
        why = "the registry cannot supply a committee of the threshold's size";
        return false;
    }
    std::vector<MemberKey> committee;
    for (size_t i : drawn) committee.push_back(snapshot.evaluators[i].evaluator.key);
    return CheckSettlement(settlement, sigs, committee, threshold, record, metric, margin_q16, why);
}

} // namespace research
