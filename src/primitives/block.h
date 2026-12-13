// Copyright (c) 2009-2010 Satoshi Nakamoto
// Copyright (c) 2009-2018 The Bitcoin Core developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_PRIMITIVES_BLOCK_H
#define BITCOIN_PRIMITIVES_BLOCK_H

#include <primitives/transaction.h>
#include <serialize.h>
#include <uint256.h>

/** Nodes collect new transactions into a block, hash them into a hash tree,
 * and scan through nonce values to make the block's hash satisfy proof-of-work
 * requirements.  When they solve the proof-of-work, they broadcast the block
 * to everyone and the block is added to the block chain.  The first transaction
 * in the block is a special one that creates a new coin owned by the creator
 * of the block.
 */
/**
 * ApertureMatMul v3 header extension (doc/pouw-v3.md). Present, and covered by
 * the block hash, only when nVersion has VERSION_POWV3 set.
 *
 * The v3 header names the epoch's *spec* rather than the block's requests:
 * the spec pins the corpus, the weights, the knobs and the seed, so the
 * block's data is a function of the spec and the height. The panel is
 * recomputed from that data, so a miner that never ran the forward pass
 * cannot produce a valid ticket.
 */
struct PowV3Proof {
    uint256 spec_root;          //!< commitment to the epoch's spec
    uint16_t op{0};             //!< weight matmul index in the protocol model
    uint16_t tile_i{0};         //!< activation row tile
    uint16_t tile_j{0};         //!< output column tile
    uint16_t span_s{0};         //!< K-block of width r
    std::vector<int8_t> panel;  //!< r x r int8 activation panel of the ticket

    /** The panel is r x r with r at most 32. */
    static constexpr uint64_t MAX_PANEL = 32 * 32;

    SERIALIZE_METHODS(PowV3Proof, obj)
    {
        READWRITE(obj.spec_root, obj.op, obj.tile_i, obj.tile_j, obj.span_s);
        // The panel's length is read and bounded before the allocation. A
        // header is untrusted input, and a vector's own length is unbounded:
        // a header claiming a gigabyte would be an allocation the sender
        // chooses.
        if constexpr (ser_action.ForRead()) {
            uint64_t n = 0;
            READWRITE(COMPACTSIZE(n));
            if (n > MAX_PANEL) throw std::ios_base::failure("powv3 panel is too large");
            obj.panel.assign(static_cast<size_t>(n), 0);
            for (size_t i = 0; i < obj.panel.size(); ++i) {
                uint8_t b = 0;
                READWRITE(b);
                obj.panel[i] = static_cast<int8_t>(b);
            }
        } else {
            uint64_t n = obj.panel.size();
            READWRITE(COMPACTSIZE(n));
            for (const int8_t b : obj.panel) {
                uint8_t u = static_cast<uint8_t>(b);
                READWRITE(u);
            }
        }
    }

    void SetNull()
    {
        spec_root.SetNull();
        op = tile_i = tile_j = span_s = 0;
        panel.clear();
    }
};

class CBlockHeader
{
public:
    static constexpr int32_t VERSION_POWV3 = 1 << 8;

    // header
    int32_t nVersion;
    uint256 hashPrevBlock;
    uint256 hashMerkleRoot;
    uint32_t nTime;
    uint32_t nBits;
    uint32_t nNonce;
    PowV3Proof powv3;

    CBlockHeader()
    {
        SetNull();
    }

    SERIALIZE_METHODS(CBlockHeader, obj)
    {
        READWRITE(obj.nVersion, obj.hashPrevBlock, obj.hashMerkleRoot, obj.nTime, obj.nBits, obj.nNonce);
        if (obj.nVersion & VERSION_POWV3) READWRITE(obj.powv3);
    }

    bool IsPowV3() const { return (nVersion & VERSION_POWV3) != 0; }

    /** sigma input: the 80 v1 bytes followed by spec_root (doc/pouw-v3.md). */
    void SerializeSeedInputV3(unsigned char out[112]) const;

    void SetNull()
    {
        nVersion = 0;
        hashPrevBlock.SetNull();
        hashMerkleRoot.SetNull();
        nTime = 0;
        nBits = 0;
        nNonce = 0;
        powv3.SetNull();
    }

    bool IsNull() const
    {
        return (nBits == 0);
    }

    uint256 GetHash() const;

    /** ApertureMatMul proof-of-work hash (cached; see doc/matmulpow.md). */
    uint256 GetPoWHash() const;

    /** ApertureMatMul proof-of-work hash for matrix dimension dim, bypassing the cache. */
    uint256 GetUncachedPoWHash(unsigned int dim) const;

    /** Write the 80-byte consensus serialization of the header. */
    void SerializeHeader(unsigned char out[80]) const;

    int64_t GetBlockTime() const
    {
        return (int64_t)nTime;
    }
};


class CBlock : public CBlockHeader
{
public:
    // network and disk
    std::vector<CTransactionRef> vtx;

    // memory only
    mutable bool fChecked;

    CBlock()
    {
        SetNull();
    }

    CBlock(const CBlockHeader &header)
    {
        SetNull();
        *(static_cast<CBlockHeader*>(this)) = header;
    }

    SERIALIZE_METHODS(CBlock, obj)
    {
        READWRITEAS(CBlockHeader, obj);
        READWRITE(obj.vtx);
    }

    void SetNull()
    {
        CBlockHeader::SetNull();
        vtx.clear();
        fChecked = false;
    }

    CBlockHeader GetBlockHeader() const
    {
        CBlockHeader block;
        block.nVersion       = nVersion;
        block.hashPrevBlock  = hashPrevBlock;
        block.hashMerkleRoot = hashMerkleRoot;
        block.nTime          = nTime;
        block.nBits          = nBits;
        block.nNonce         = nNonce;
        block.powv3          = powv3;
        return block;
    }

    std::string ToString() const;
};

/** Describes a place in the block chain to another node such that if the
 * other node doesn't have the same branch, it can find a recent common trunk.
 * The further back it is, the further before the fork it may be.
 */
struct CBlockLocator
{
    std::vector<uint256> vHave;

    CBlockLocator() {}

    explicit CBlockLocator(const std::vector<uint256>& vHaveIn) : vHave(vHaveIn) {}

    SERIALIZE_METHODS(CBlockLocator, obj)
    {
        int nVersion = s.GetVersion();
        if (!(s.GetType() & SER_GETHASH))
            READWRITE(nVersion);
        READWRITE(obj.vHave);
    }

    void SetNull()
    {
        vHave.clear();
    }

    bool IsNull() const
    {
        return vHave.empty();
    }
};

#endif // BITCOIN_PRIMITIVES_BLOCK_H
