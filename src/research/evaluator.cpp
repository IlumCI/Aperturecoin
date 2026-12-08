// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/evaluator.h>
#include <research/settlement.h>

#include <crypto/common.h>
#include <crypto/sha256.h>

#include <cstring>
#include <string>

namespace research {

const char* const EVALUATOR_TAG = "APEV";

CScript MakeRegistrationScript(const Evaluator& evaluator)
{
    std::vector<unsigned char> key(evaluator.key.begin(), evaluator.key.end());
    std::vector<unsigned char> classes(2), bond(2);
    WriteLE16(classes.data(), evaluator.classes);
    WriteLE16(bond.data(), evaluator.bond_vout);
    return CScript() << OP_RETURN
                     << std::vector<unsigned char>(EVALUATOR_TAG, EVALUATOR_TAG + std::strlen(EVALUATOR_TAG))
                     << key << classes << bond << evaluator.owner;
}

bool ParseRegistrationScript(const CScript& script, Evaluator& out)
{
    CScript::const_iterator pc = script.begin();
    opcodetype opcode;
    std::vector<unsigned char> data;
    if (!script.GetOp(pc, opcode, data) || opcode != OP_RETURN) return false;
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != std::strlen(EVALUATOR_TAG) ||
        std::memcmp(data.data(), EVALUATOR_TAG, data.size()) != 0) {
        return false;
    }
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 32) return false;
    std::copy(data.begin(), data.end(), out.key.begin());
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 2) return false;
    out.classes = ReadLE16(data.data());
    if (!script.GetOp(pc, opcode, data) || opcode != data.size() || data.size() != 2) return false;
    out.bond_vout = ReadLE16(data.data());
    if (!script.GetOp(pc, opcode, data) || opcode > OP_PUSHDATA4 || data.empty()) return false;
    out.owner = data;
    // Exactly one reading: nothing after the declaration.
    return pc == script.end();
}

CScript BondWitnessScript()
{
    return CScript() << OP_TRUE;
}

CScript BondScript()
{
    const CScript witness = BondWitnessScript();
    unsigned char hash[CSHA256::OUTPUT_SIZE];
    CSHA256().Write(witness.data(), witness.size()).Finalize(hash);
    return CScript() << OP_0 << std::vector<unsigned char>(hash, hash + CSHA256::OUTPUT_SIZE);
}

bool IsVested(const Entry& entry, int height, int vesting_blocks)
{
    return height >= entry.height + vesting_blocks;
}

BondSpend CheckBondSpend(const CTransaction& tx, const Entry& entry, int height, int vesting_blocks, std::string& why)
{
    // A slash first: it is the one spend that does not need the vesting.
    SlashEvidence evidence;
    bool is_slash = false;
    for (const CTxOut& out : tx.vout) {
        if (ParseSlashScript(out.scriptPubKey, evidence)) {
            is_slash = true;
            break;
        }
    }
    if (is_slash) {
        if (!CheckEquivocation(entry.evaluator.key, evidence, why)) return BondSpend::INVALID;
        CAmount burned = 0;
        for (const CTxOut& out : tx.vout) {
            if (out.scriptPubKey.size() > 0 && out.scriptPubKey[0] == OP_RETURN) burned += out.nValue;
        }
        if (burned < entry.bond_value * SLASH_BURN_BPS / 10000) {
            why = "a slash has to burn at least half the bond";
            return BondSpend::INVALID;
        }
        why.clear();
        return BondSpend::SLASH;
    }

    // Otherwise it is an unbond: after vesting, back to the owner.
    if (height < entry.height + vesting_blocks) {
        why = "the bond has not vested";
        return BondSpend::INVALID;
    }
    CAmount paid = 0;
    const CScript owner(entry.evaluator.owner.begin(), entry.evaluator.owner.end());
    for (const CTxOut& out : tx.vout) {
        if (out.scriptPubKey == owner) paid += out.nValue;
    }
    if (paid < entry.bond_value - BOND_FEE_CAP) {
        why = "the bond is not paid back to its owner";
        return BondSpend::INVALID;
    }
    why.clear();
    return BondSpend::UNBOND;
}

std::vector<size_t> SampleFromRegistry(const uint256& seed, const std::vector<Entry>& entries, int height, size_t k,
                                      int vesting_blocks)
{
    std::vector<uint64_t> bonds(entries.size(), 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        if (IsVested(entries[i], height, vesting_blocks)) bonds[i] = entries[i].bond_value;
    }
    return SampleCommittee(seed, bonds, k);
}

} // namespace research
