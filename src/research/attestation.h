// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_RESEARCH_ATTESTATION_H
#define BITCOIN_RESEARCH_ATTESTATION_H

#include <pubkey.h>
#include <uint256.h>

#include <array>
#include <cstdint>
#include <vector>

/**
 * A round's settlement, the cryptographic core (doc/autoresearch.md,
 * doc/research-market.md, "Settlement validity").
 *
 * The committee does not settle by trusting a submitter's summary: each
 * sampled evaluator attests to the same small statement - the round, the
 * result it accepted, the score it measured and the held-out set the score was
 * on - and the settlement is valid when enough distinct committee members have
 * signed it. The statement is one canonical encoding, so its commitment has
 * exactly one reading, and the signatures are BIP340 over that commitment.
 *
 * Nothing here touches the chainstate: it is the arithmetic the settlement's
 * consensus rule is built from, and the rule itself (the marker, the payout,
 * the pool limit, the dispute window) is the next layer.
 */
namespace research {

/** A committee member's x-only public key, in the byte order it is serialized in. */
using MemberKey = uint256;

/** A member's BIP340 signature: 64 bytes, which every reader of it enforces. */
using MemberSig = std::vector<unsigned char>;

/** What every committee member signs. */
struct Attestation {
    uint64_t round_id{0};
    /** The result the committee accepted: the winning candidate's root. */
    uint256 result_root;
    /** The winning score, Q16 (bits per byte, scaled). */
    int64_t score_q16{0};
    /** The held-out set the score was measured on. */
    uint256 heldout_hash;
    /**
     * The round's seed. The committee is sampled from the registry with it,
     * so a verifier can reproduce the draw from the signed statement alone.
     */
    uint256 seed;
    /**
     * The payout commitments: BLAKE3 of the script the submitter and the
     * committee are paid to. The scripts themselves travel with the
     * settlement (they are not signed), so a settlement cannot pay anyone
     * the committee did not agree to - the rule hashes what it pays.
     */
    uint256 submitter_hash;
    uint256 committee_hash;

    SERIALIZE_METHODS(Attestation, obj)
    {
        READWRITE(obj.round_id, obj.result_root, obj.score_q16, obj.heldout_hash, obj.seed,
                  obj.submitter_hash, obj.committee_hash);
    }
};

/** The canonical encoding: the tag, then every field, fixed width. */
std::vector<unsigned char> Encode(const Attestation& att);

/** The commitment the members sign: BLAKE3 of the encoding. */
uint256 Commitment(const Attestation& att);

/** One member's signature, with the key that claims to have made it. */
struct SignedAttestation {
    MemberKey key;
    MemberSig sig;
};

/**
 * Whether at least `threshold` distinct members of `committee` have signed
 * `att`.
 *
 * The rules, and each is a way the check could be wrong:
 *
 * - a signature counts only if its key is in `committee` - otherwise anyone
 *   could settle a round by signing it themselves;
 * - a signature counts only if it verifies against the commitment - a
 *   member's key is not a member's agreement;
 * - a key counts once, however many signatures carry it - a duplicated
 *   signature is one member, not two;
 * - a malformed entry (a key that is not a committee member, a signature
 *   that does not verify) makes the whole check fail rather than being
 *   skipped, so a settlement cannot be padded with junk.
 */
bool CheckThreshold(const Attestation& att, const std::vector<SignedAttestation>& sigs,
                    const std::vector<MemberKey>& committee, size_t threshold);

/**
 * Deterministically sample `k` distinct evaluators from a registry snapshot.
 *
 * `bonds` are the evaluators' vested bonds, and the sampling is proportional
 * to them (doc/research-market.md, "Evaluator registry"): an evaluator with
 * twice the bond is twice as likely to be drawn. The method is a weighted
 * draw without replacement over slots - the bond in whole units is how many
 * slots an evaluator holds, one slot is drawn uniformly from the seed's
 * stream, and a repeated owner is redrawn - so influence is proportional to
 * bond and splitting a bond across outputs changes nothing.
 *
 * The result is the chosen indices, in increasing order, so the committee is
 * one set rather than one sequence. If fewer than `k` evaluators have a
 * positive bond, all of them are returned.
 */
std::vector<size_t> SampleCommittee(const uint256& seed, const std::vector<uint64_t>& bonds, size_t k);

/**
 * BIP340-verify one signature (the single-signature form of the batch the
 * settlement checks).
 */
bool VerifyMember(const MemberKey& key, const uint256& msg, const MemberSig& sig);

} // namespace research

#endif // BITCOIN_RESEARCH_ATTESTATION_H
