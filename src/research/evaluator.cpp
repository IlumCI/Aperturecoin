// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <research/evaluator.h>

#include <crypto/common.h>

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
                     << key << classes << bond;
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
    // Exactly one reading: nothing after the declaration.
    return pc == script.end();
}

bool IsVested(const Entry& entry, int height, int vesting_blocks)
{
    return height >= entry.height + vesting_blocks;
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
