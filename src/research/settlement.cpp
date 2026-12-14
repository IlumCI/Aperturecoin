// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/settlement.h>

#include <crypto/common.h>

#include <algorithm>
#include <set>
#include <cstring>
#include <string>

namespace research {

const char* const SETTLEMENT_TAG = "APSS";
const char* const COMMIT_TAG = "APSC";
const char* const SLASH_TAG = "APSL";
const char* const DISPUTE_TAG = "APSD";
const char* const RESOLUTION_TAG = "APSR";

CScript MakeCommitScript(const RoundCommit& commit)
{
    std::vector<unsigned char> round(8), family(4);
    WriteLE64(round.data(), commit.round_id);
    WriteLE32(family.data(), commit.family);
    return CScript() << OP_RETURN << std::vector<unsigned char>(COMMIT_TAG, COMMIT_TAG + std::strlen(COMMIT_TAG))
                     << round << family
                     << std::vector<unsigned char>(commit.inputs_commitment.begin(), commit.inputs_commitment.end());
}

bool ParseCommitScript(const CScript& script, RoundCommit& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(COMMIT_TAG) ||
        std::memcmp(data.data(), COMMIT_TAG, data.size()) != 0) {
        return false;
    }
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 8) return false;
    out.round_id = ReadLE64(data.data());
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 4) return false;
    out.family = ReadLE32(data.data());
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 32) return false;
    std::copy(data.begin(), data.end(), out.inputs_commitment.begin());
    return pc == script.end();
}

CScript MakeSettlementScript(const Settlement& settlement)
{
    const std::vector<unsigned char> att = Encode(settlement.att);
    std::vector<unsigned char> family(4);
    WriteLE32(family.data(), settlement.family);
    CScript script = CScript() << OP_RETURN
                               << std::vector<unsigned char>(SETTLEMENT_TAG, SETTLEMENT_TAG + std::strlen(SETTLEMENT_TAG))
                               << family << att
                               << std::vector<unsigned char>{static_cast<unsigned char>(settlement.sigs.size())};
    for (const MemberSig& sig : settlement.sigs) script << sig;
    script << settlement.submitter << settlement.committee;
    return script;
}

CScript MakeSlashScript(const SlashEvidence& evidence)
{
    return CScript() << OP_RETURN
                     << std::vector<unsigned char>(SLASH_TAG, SLASH_TAG + std::strlen(SLASH_TAG))
                     << Encode(evidence.a) << evidence.sig_a
                     << Encode(evidence.b) << evidence.sig_b;
}

namespace {

/** Read one attestation from a fixed-width push, and refuse a second reading. */
bool ReadAttestation(CScript::const_iterator& pc, const CScript& script, Attestation& out)
{
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4) return false;
    const std::vector<unsigned char> canonical = Encode(out);
    if (data.size() != canonical.size()) return false;
    static const char* const TAG = "ApertureAttestation/v3";
    const size_t tag_len = std::strlen(TAG);
    if (std::memcmp(data.data(), TAG, tag_len) != 0) return false;
    const unsigned char* p = data.data() + tag_len;
    out.round_id = ReadLE64(p); p += 8;
    std::copy(p, p + 32, out.result_root.begin()); p += 32;
    out.score_q16 = static_cast<int64_t>(ReadLE64(p)); p += 8;
    std::copy(p, p + 32, out.heldout_hash.begin()); p += 32;
    std::copy(p, p + 32, out.seed.begin());
    return Encode(out) == data;
}

bool ReadSig(CScript::const_iterator& pc, const CScript& script, MemberSig& out)
{
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4 || data.size() != 64) return false;
    out = data;
    return true;
}

} // namespace

CScript MakeDisputeScript(const Dispute& dispute)
{
    std::vector<unsigned char> round(8), bond(2);
    WriteLE64(round.data(), dispute.round_id);
    WriteLE16(bond.data(), dispute.bond_vout);
    return CScript() << OP_RETURN << std::vector<unsigned char>(DISPUTE_TAG, DISPUTE_TAG + std::strlen(DISPUTE_TAG))
                     << round << bond;
}

bool ParseDisputeScript(const CScript& script, Dispute& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(DISPUTE_TAG) ||
        std::memcmp(data.data(), DISPUTE_TAG, data.size()) != 0) {
        return false;
    }
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 8) return false;
    out.round_id = ReadLE64(data.data());
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 2) return false;
    out.bond_vout = ReadLE16(data.data());
    return pc == script.end();
}

CScript MakeResolutionScript(const Resolution& resolution)
{
    std::vector<unsigned char> round(8);
    WriteLE64(round.data(), resolution.round_id);
    CScript script = CScript() << OP_RETURN
                               << std::vector<unsigned char>(RESOLUTION_TAG, RESOLUTION_TAG + std::strlen(RESOLUTION_TAG))
                               << round << Encode(resolution.att)
                               << std::vector<unsigned char>{static_cast<unsigned char>(resolution.sigs.size())};
    for (const MemberSig& sig : resolution.sigs) script << sig;
    return script;
}

bool ParseResolutionScript(const CScript& script, Resolution& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(RESOLUTION_TAG) ||
        std::memcmp(data.data(), RESOLUTION_TAG, data.size()) != 0) {
        return false;
    }
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 8) return false;
    out.round_id = ReadLE64(data.data());
    if (!ReadAttestation(pc, script, out.att)) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 1) return false;
    const size_t count = data[0];
    out.sigs.clear();
    for (size_t i = 0; i < count; ++i) {
        if (!ReadSig(pc, script, data)) return false;
        out.sigs.push_back(data);
    }
    return pc == script.end();
}

bool IsResolutionScript(const CScript& script)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    return script.GetOp(pc, opcode, data) && opcode == data.size() &&
           data.size() == std::strlen(RESOLUTION_TAG) &&
           std::memcmp(data.data(), RESOLUTION_TAG, data.size()) == 0;
}

bool IsSlashScript(const CScript& script)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    return script.GetOp(pc, opcode, data) && opcode == data.size() &&
           data.size() == std::strlen(SLASH_TAG) &&
           std::memcmp(data.data(), SLASH_TAG, data.size()) == 0;
}

bool ParseSlashScript(const CScript& script, SlashEvidence& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(SLASH_TAG) ||
        std::memcmp(data.data(), SLASH_TAG, data.size()) != 0) {
        return false;
    }
    if (!ReadAttestation(pc, script, out.a) || !ReadSig(pc, script, out.sig_a)) return false;
    if (!ReadAttestation(pc, script, out.b) || !ReadSig(pc, script, out.sig_b)) return false;
    return pc == script.end();
}

bool CheckEquivocation(const MemberKey& key, const SlashEvidence& evidence, std::string& why)
{
    if (evidence.a.round_id != evidence.b.round_id) {
        why = "the attestations are for different rounds";
        return false;
    }
    if (Commitment(evidence.a) == Commitment(evidence.b)) {
        why = "the attestations are the same statement";
        return false;
    }
    if (!VerifyMember(key, Commitment(evidence.a), evidence.sig_a)) {
        why = "the first signature is not the member's";
        return false;
    }
    if (!VerifyMember(key, Commitment(evidence.b), evidence.sig_b)) {
        why = "the second signature is not the member's";
        return false;
    }
    why.clear();
    return true;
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
    // Decode the fixed-width fields from the encoding, and refuse anything whose tag or layout
    // is not the canonical one: a parser that accepted a second reading would let two nodes
    // disagree about what was signed.
    static const char* const TAG = "ApertureAttestation/v3";
    const size_t tag_len = std::strlen(TAG);
    if (data.size() != tag_len + 8 + 32 + 8 + 32 + 32 + 32 + 32 || std::memcmp(data.data(), TAG, tag_len) != 0) return false;
    const unsigned char* p = data.data() + tag_len;
    out.att.round_id = ReadLE64(p); p += 8;
    std::copy(p, p + 32, out.att.result_root.begin()); p += 32;
    out.att.score_q16 = static_cast<int64_t>(ReadLE64(p)); p += 8;
    std::copy(p, p + 32, out.att.heldout_hash.begin()); p += 32;
    std::copy(p, p + 32, out.att.seed.begin()); p += 32;
    std::copy(p, p + 32, out.att.submitter_hash.begin()); p += 32;
    std::copy(p, p + 32, out.att.committee_hash.begin());
    // The re-encoding is the check that nothing was dropped or reordered.
    if (Encode(out.att) != data) return false;
    // The signatures: a count, then that many 64-byte pushes, and nothing else.
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 1) return false;
    const size_t count = data[0];
    out.sigs.clear();
    for (size_t i = 0; i < count; ++i) {
        if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 64) return false;
        out.sigs.push_back(data);
    }
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4) return false;
    out.submitter = data;
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4) return false;
    out.committee = data;
    return pc == script.end();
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

bool MatchSignatures(const Attestation& att, const std::vector<MemberSig>& sigs,
                     const std::vector<MemberKey>& committee, std::vector<SignedAttestation>& out)
{
    out.clear();
    const uint256 msg = Commitment(att);
    std::set<MemberKey> counted;
    for (const MemberSig& sig : sigs) {
        bool matched = false;
        for (const MemberKey& key : committee) {
            if (counted.count(key)) continue;
            if (VerifyMember(key, msg, sig)) {
                counted.insert(key);
                out.push_back(SignedAttestation{key, sig});
                matched = true;
                break;
            }
        }
        // A signature that matches no drawn member is malformed: the committee
        // is a function of the registry and the seed, so there is no one else
        // it could be.
        if (!matched) return false;
    }
    return true;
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

bool CheckSettlement(const Settlement& settlement,
                     const RegistrySnapshot& snapshot, size_t k, size_t threshold,
                     const Record& record, Metric metric, int64_t margin_q16, std::string& why,
                     std::vector<MemberKey>* absent)
{
    // The committee is a function of the signed statement and the registry,
    // not of the signatures: a member cannot add itself by signing. The
    // snapshot's order is the registry's, which every node agrees on.
    const std::vector<size_t> drawn = SampleFromRegistry(settlement.att.seed, snapshot.evaluators, snapshot.height, k,
                                                         snapshot.vesting_blocks);
    if (drawn.size() < threshold) {
        why = "the registry cannot supply a committee of the threshold's size";
        return false;
    }
    std::vector<MemberKey> committee;
    for (size_t i : drawn) committee.push_back(snapshot.evaluators[i].evaluator.key);
    std::vector<SignedAttestation> matched;
    if (!MatchSignatures(settlement.att, settlement.sigs, committee, matched)) {
        why = "a signature matches no drawn member";
        return false;
    }
    const bool ok = CheckSettlement(settlement, matched, committee, threshold, record, metric, margin_q16, why);
    // The drawn members that did not answer. They are reported even when the
    // settlement is valid: their silence is a fault with a price.
    if (absent) *absent = AbsentMembers(committee, matched);
    return ok;
}

} // namespace research
