// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/attestation.h>

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>

#include <algorithm>
#include <cstring>
#include <set>
#include <string>

namespace research {

namespace {

const char* const ATTESTATION_TAG = "ApertureAttestation/v3";
const char* const COMMITTEE_TAG = "ApertureCommittee/v1";

void PushU64(std::vector<unsigned char>& out, uint64_t v)
{
    unsigned char b[8];
    WriteLE64(b, v);
    out.insert(out.end(), b, b + 8);
}

/** One 64-bit draw of the committee's stream: BLAKE3(tag || seed || counter). */
uint64_t Draw(const uint256& seed, uint32_t counter)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, COMMITTEE_TAG, std::char_traits<char>::length(COMMITTEE_TAG));
    blake3_hasher_update(&h, seed.begin(), seed.size());
    unsigned char b[4];
    WriteLE32(b, counter);
    blake3_hasher_update(&h, b, 4);
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    return ReadLE64(out);
}

} // namespace

std::vector<unsigned char> Encode(const Attestation& att)
{
    std::vector<unsigned char> out;
    out.insert(out.end(), ATTESTATION_TAG, ATTESTATION_TAG + std::char_traits<char>::length(ATTESTATION_TAG));
    PushU64(out, att.round_id);
    out.insert(out.end(), att.result_root.begin(), att.result_root.end());
    PushU64(out, static_cast<uint64_t>(att.score_q16));
    out.insert(out.end(), att.heldout_hash.begin(), att.heldout_hash.end());
    out.insert(out.end(), att.seed.begin(), att.seed.end());
    out.insert(out.end(), att.submitter_hash.begin(), att.submitter_hash.end());
    out.insert(out.end(), att.committee_hash.begin(), att.committee_hash.end());
    return out;
}

uint256 Commitment(const Attestation& att)
{
    const std::vector<unsigned char> bytes = Encode(att);
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, bytes.data(), bytes.size());
    uint256 out;
    blake3_hasher_finalize(&h, out.begin(), out.size());
    return out;
}

bool VerifyMember(const MemberKey& key, const uint256& msg, const MemberSig& sig)
{
    const XOnlyPubKey pubkey{Span<const unsigned char>(key.begin(), key.end())};
    return pubkey.VerifySchnorr(msg, sig);
}

bool CheckThreshold(const Attestation& att, const std::vector<SignedAttestation>& sigs,
                    const std::vector<MemberKey>& committee, size_t threshold)
{
    if (threshold == 0 || sigs.size() < threshold) return false;
    const uint256 msg = Commitment(att);
    std::set<MemberKey> members(committee.begin(), committee.end());
    std::set<MemberKey> counted;
    for (const SignedAttestation& s : sigs) {
        // Junk is not skipped: a settlement that carries a signature from
        // outside the committee, or one that does not verify, is malformed.
        if (members.count(s.key) == 0) return false;
        if (!VerifyMember(s.key, msg, s.sig)) return false;
        counted.insert(s.key);
    }
    return counted.size() >= threshold;
}

std::vector<size_t> SampleCommittee(const uint256& seed, const std::vector<uint64_t>& bonds, size_t k)
{
    std::vector<size_t> chosen;
    std::vector<size_t> eligible;
    uint64_t total = 0;
    for (size_t i = 0; i < bonds.size(); ++i) {
        if (bonds[i] == 0) continue;
        eligible.push_back(i);
        total += bonds[i];
    }
    if (k >= eligible.size()) return eligible;
    std::vector<bool> taken(bonds.size(), false);
    uint32_t counter = 0;
    // The redraw bound: a draw can repeat an owner, but every redraw has
    // fewer unchosen slots to hit, so the loop terminates with probability
    // one; the bound makes it terminate in all cases, and the fallback is
    // the first unchosen eligible evaluator in order.
    const uint32_t max_draws = 64 * static_cast<uint32_t>(k) + 64;
    for (uint32_t draws = 0; chosen.size() < k && draws < max_draws; ++draws) {
        const uint64_t slot = Draw(seed, counter++) % total;
        uint64_t upto = 0;
        for (size_t i : eligible) {
            upto += bonds[i];
            if (slot < upto) {
                if (!taken[i]) {
                    taken[i] = true;
                    chosen.push_back(i);
                }
                break;
            }
        }
    }
    for (size_t i : eligible) {
        if (chosen.size() >= k) break;
        if (!taken[i]) {
            taken[i] = true;
            chosen.push_back(i);
        }
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

} // namespace research
