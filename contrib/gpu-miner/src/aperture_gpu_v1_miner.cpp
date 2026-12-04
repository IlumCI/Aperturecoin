// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.
//
// aperture-gpu-v1-miner: a solo miner for ApertureMatMul v1.
//
// The proof of work is computed on the GPU. One nonce of the v1 proof of work
// is a 512x512x512 int8 matrix product plus a tree hash of its result, and
// all of it runs on the device (contrib/gpu-miner/src/aperture_gpu_v1.cu):
// the device produces the same 32-byte hash the node's CPU reference
// produces, bit for bit, which the selftest checks at every dimension.
//
// What is left for the miner is the part that is not the proof of work:
// fetching the work, assembling the block, and submitting it. The work comes
// from the node's getblocktemplate, the same template every solo miner uses,
// and the block goes back through submitblock.
//
// The coinbase transaction, the merkle root and the witness commitment are
// built here from the template, with the node's own transaction and merkle
// code, so the block is the block the node would have assembled itself.
//
// Usage:
//   aperture-gpu-v1-miner --rpcuser=<user> --rpcpassword=<password>
//                         [--rpcconnect=127.0.0.1] [--rpcport=9432]
//                         [--address=<address> | --payout=<scriptPubKey hex>]
//                         [--dim=512] [--device=0] [--max-blocks=N]
//
// The dimension is the consensus parameter of the proof of work: 512 on
// mainnet and testnet, 32 on regtest.

#include "aperture_gpu_v1.h"

#include <consensus/merkle.h>
#include <hash.h>
#include <primitives/transaction.h>
#include <script/script.h>
#include <serialize.h>
#include <streams.h>
#include <uint256.h>
#include <univalue.h>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// A minimal JSON-RPC client.
//
// The node's JSON-RPC is HTTP with basic authentication, so the client is a
// socket, a request and a response. It is deliberately small: the miner
// needs three calls.
// ---------------------------------------------------------------------------

std::string Base64(const std::string& in)
{
    static const char* table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i + 2 < in.size()) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8) |
                           static_cast<uint8_t>(in[i + 2]);
        out.push_back(table[(v >> 18) & 0x3f]);
        out.push_back(table[(v >> 12) & 0x3f]);
        out.push_back(table[(v >> 6) & 0x3f]);
        out.push_back(table[v & 0x3f]);
        i += 3;
    }
    if (i + 1 == in.size()) {
        const uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        out.push_back(table[(v >> 18) & 0x3f]);
        out.push_back(table[(v >> 12) & 0x3f]);
        out.push_back('=');
        out.push_back('=');
    } else if (i + 2 == in.size()) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8);
        out.push_back(table[(v >> 18) & 0x3f]);
        out.push_back(table[(v >> 12) & 0x3f]);
        out.push_back(table[(v >> 6) & 0x3f]);
        out.push_back('=');
    }
    return out;
}

class Rpc {
public:
    Rpc(std::string host, uint16_t port, std::string user, std::string password)
        : m_host(std::move(host)), m_port(port)
    {
        m_auth = "Basic " + Base64(user + ":" + password);
    }

    /**
     * Call a method and return the "result" field.
     *
     * A node that is restarting answers with a connection error rather than a
     * refusal, so the call is retried a few times before the miner gives up.
     */
    UniValue Call(const char* method, const UniValue& params)
    {
        std::string last;
        for (int attempt = 0; attempt < 5; ++attempt) {
            try {
                return CallOnce(method, params);
            } catch (const std::exception& e) {
                last = e.what();
                std::this_thread::sleep_for(std::chrono::milliseconds(500 * (attempt + 1)));
            }
        }
        throw std::runtime_error(std::string("the node did not answer ") + method + ": " + last);
    }

private:
    UniValue CallOnce(const char* method, const UniValue& params)
    {
        UniValue request(UniValue::VOBJ);
        request.pushKV("jsonrpc", "1.0");
        request.pushKV("id", "aperture-gpu-v1-miner");
        request.pushKV("method", method);
        request.pushKV("params", params);
        const std::string body = request.write();

        const std::string response = Post(body);
        UniValue parsed;
        if (!parsed.read(response)) throw std::runtime_error("the node's reply is not JSON");
        if (parsed.isObject() && parsed.exists("error") && !parsed["error"].isNull()) {
            const UniValue& error = parsed["error"];
            const std::string message = error.isObject() && error.exists("message") ? error["message"].get_str()
                                                                                     : error.get_str();
            throw std::runtime_error(std::string("the node refused ") + method + ": " + message);
        }
        return parsed["result"];
    }

    std::string Post(const std::string& body)
    {
        addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* list = nullptr;
        const std::string port = std::to_string(m_port);
        if (getaddrinfo(m_host.c_str(), port.c_str(), &hints, &list) != 0 || list == nullptr) {
            throw std::runtime_error("cannot resolve " + m_host);
        }
        int sock = -1;
        for (addrinfo* it = list; it != nullptr; it = it->ai_next) {
            sock = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
            if (sock < 0) continue;
            if (connect(sock, it->ai_addr, it->ai_addrlen) == 0) break;
            close(sock);
            sock = -1;
        }
        freeaddrinfo(list);
        if (sock < 0) throw std::runtime_error("cannot connect to " + m_host + ":" + port);

        const std::string request = "POST / HTTP/1.1\r\nHost: " + m_host + ":" + port +
                                    "\r\nAuthorization: " + m_auth +
                                    "\r\nContent-Type: application/json\r\nContent-Length: " +
                                    std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < request.size()) {
            const ssize_t n = send(sock, request.data() + sent, request.size() - sent, 0);
            if (n <= 0) {
                close(sock);
                throw std::runtime_error("the connection to the node broke while sending");
            }
            sent += static_cast<size_t>(n);
        }

        std::string response;
        char buffer[8192];
        for (;;) {
            const ssize_t n = recv(sock, buffer, sizeof(buffer), 0);
            if (n <= 0) break;
            response.append(buffer, static_cast<size_t>(n));
        }
        close(sock);

        const size_t body_at = response.find("\r\n\r\n");
        if (body_at == std::string::npos) throw std::runtime_error("the node's reply has no body");
        return response.substr(body_at + 4);
    }

    std::string m_host;
    uint16_t m_port;
    std::string m_auth;
};

// ---------------------------------------------------------------------------
// The template.
// ---------------------------------------------------------------------------

struct Template {
    int32_t version{0};
    uint256 prev;
    uint32_t height{0};
    int64_t coinbase_value{0};
    uint256 target;
    uint32_t mintime{0};
    uint32_t curtime{0};
    uint32_t bits{0};
    bool has_devfund{false};
    std::vector<uint8_t> devfund_script;
    int64_t devfund_amount{0};
    bool has_witness{false};
    std::vector<std::string> tx_hexes;  //!< the transactions, in block order
    std::vector<uint256> txids;         //!< their ids
    std::vector<uint256> wtxids;        //!< their witness ids
};

uint256 FromHex(const std::string& hex)
{
    uint256 out;
    out.SetHex(hex);
    return out;
}

/** Parse the node's getblocktemplate reply. */
Template ParseTemplate(const UniValue& t)
{
    Template out;
    out.version = static_cast<int32_t>(t["version"].get_int());
    out.prev = FromHex(t["previousblockhash"].get_str());
    out.height = static_cast<uint32_t>(t["height"].get_int64());
    out.coinbase_value = t["coinbasevalue"].get_int64();
    out.target = FromHex(t["target"].get_str());
    out.mintime = static_cast<uint32_t>(t["mintime"].get_int64());
    out.curtime = static_cast<uint32_t>(t["curtime"].get_int64());
    out.bits = static_cast<uint32_t>(strtoul(t["bits"].get_str().c_str(), nullptr, 16));

    if (t.exists("devfund") && !t["devfund"].isNull()) {
        out.has_devfund = true;
        out.devfund_amount = t["devfund"]["amount"].get_int64();
        const std::string script = t["devfund"]["script"].get_str();
        out.devfund_script.resize(script.size() / 2);
        for (size_t i = 0; i < out.devfund_script.size(); ++i) {
            out.devfund_script[i] = static_cast<uint8_t>(strtoul(script.substr(2 * i, 2).c_str(), nullptr, 16));
        }
    }

    if (t.exists("default_witness_commitment")) {
        out.has_witness = true;
    }

    const UniValue txs = t["transactions"];
    for (size_t i = 0; i < txs.size(); ++i) {
        const UniValue& entry = txs[i];
        out.tx_hexes.push_back(entry["data"].get_str());
        out.txids.push_back(FromHex(entry["txid"].get_str()));
        out.wtxids.push_back(FromHex(entry["hash"].get_str()));
    }
    return out;
}

// ---------------------------------------------------------------------------
// The block.
//
// The coinbase transaction, the merkle root and the witness commitment are
// the node's own logic, reproduced with the node's own code: the height in
// the coinbase's script input (BIP34), the merkle root over the transaction
// ids, and the witness commitment over the witness ids with the reserved
// value of all zeroes.
// ---------------------------------------------------------------------------

/** The coinbase transaction of the template. */
CMutableTransaction BuildCoinbase(const Template& t, const std::vector<uint8_t>& payout, uint64_t extranonce)
{
    CMutableTransaction cb;
    cb.nVersion = CTransaction::CURRENT_VERSION;
    cb.vin.resize(1);
    cb.vin[0].prevout.SetNull();
    cb.vin[0].nSequence = 0xffffffff;

    // BIP34: the height first, then the extra nonce.
    CScript script_sig;
    script_sig << static_cast<int64_t>(t.height);
    std::vector<uint8_t> extra(8);
    for (int i = 0; i < 8; ++i) extra[i] = static_cast<uint8_t>((extranonce >> (8 * i)) & 0xff);
    script_sig << extra;
    cb.vin[0].scriptSig = script_sig;

    // The reward, less the development fund, which the node requires.
    int64_t value = t.coinbase_value;
    if (t.has_devfund) value -= t.devfund_amount;
    cb.vout.emplace_back(static_cast<CAmount>(value), CScript(payout.begin(), payout.end()));
    if (t.has_devfund) {
        cb.vout.emplace_back(static_cast<CAmount>(t.devfund_amount), CScript(t.devfund_script.begin(), t.devfund_script.end()));
    }

    if (t.has_witness) {
        // The witness commitment output, and the reserved value in the
        // coinbase's witness.
        std::vector<uint256> leaves;
        leaves.push_back(uint256());  // the coinbase's witness id is not committed to
        for (const uint256& wtxid : t.wtxids) leaves.push_back(wtxid);
        const uint256 witness_root = ComputeMerkleRoot(leaves);

        uint256 commitment;
        CHash256().Write(witness_root).Write(std::vector<unsigned char>(32, 0)).Finalize(commitment);

        CTxOut out;
        out.nValue = 0;
        out.scriptPubKey.resize(38);
        out.scriptPubKey[0] = OP_RETURN;
        out.scriptPubKey[1] = 0x24;
        out.scriptPubKey[2] = 0xaa;
        out.scriptPubKey[3] = 0x21;
        out.scriptPubKey[4] = 0xa9;
        out.scriptPubKey[5] = 0xed;
        memcpy(out.scriptPubKey.data() + 6, commitment.begin(), 32);
        cb.vout.push_back(out);

        cb.vin[0].scriptWitness.stack.emplace_back(32, 0);
    }
    return cb;
}

/** The 80-byte header of the block. */
void BuildHeader(unsigned char header[80], int32_t version, const uint256& prev, const uint256& merkle_root,
                 uint32_t time, uint32_t bits, uint32_t nonce)
{
    memcpy(header, &version, 4);
    memcpy(header + 4, prev.begin(), 32);
    memcpy(header + 36, merkle_root.begin(), 32);
    memcpy(header + 68, &time, 4);
    memcpy(header + 72, &bits, 4);
    memcpy(header + 76, &nonce, 4);
}

/** The proof-of-work hash, as the node's uint256: little endian. */
bool HashUnderTarget(const unsigned char pow[32], const uint256& target)
{
    // Both are little endian, so the most significant byte is the last one.
    for (int i = 31; i >= 0; --i) {
        if (pow[i] != target.begin()[i]) return pow[i] < target.begin()[i];
    }
    return true;
}

/** The block, as the node's submitblock wants it. */
std::string BuildBlock(const unsigned char header[80], const CMutableTransaction& coinbase, const Template& t)
{
    std::vector<unsigned char> bytes(header, header + 80);
    CVectorWriter w(0, PROTOCOL_VERSION, bytes, bytes.size());
    // The transaction count is a compact size, not a fixed width integer.
    WriteCompactSize(w, t.tx_hexes.size() + 1);
    std::vector<unsigned char> coinbase_bytes;
    CVectorWriter cw(0, PROTOCOL_VERSION, coinbase_bytes, 0);
    cw << coinbase;
    w.write(reinterpret_cast<const char*>(coinbase_bytes.data()), coinbase_bytes.size());
    for (const std::string& hex : t.tx_hexes) {
        std::vector<uint8_t> raw(hex.size() / 2);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = static_cast<uint8_t>(strtoul(hex.substr(2 * i, 2).c_str(), nullptr, 16));
        }
        w.write(reinterpret_cast<const char*>(raw.data()), raw.size());
    }
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const uint8_t b : bytes) {
        out.push_back(digits[b >> 4]);
        out.push_back(digits[b & 0xf]);
    }
    return out;
}

std::vector<uint8_t> ParseHexBytes(const std::string& hex)
{
    std::vector<uint8_t> out(hex.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(strtoul(hex.substr(2 * i, 2).c_str(), nullptr, 16));
    }
    return out;
}

// ---------------------------------------------------------------------------
// The miner.
// ---------------------------------------------------------------------------

struct Options {
    std::string rpcconnect{"127.0.0.1"};
    uint16_t rpcport{9432};
    std::string rpcuser;
    std::string rpcpassword;
    std::string address;
    std::string payout;
    unsigned int dim{512};
    int device{0};
    int max_blocks{0};
};

void Usage()
{
    std::fprintf(stderr,
                 "usage: aperture-gpu-v1-miner --rpcuser=<user> --rpcpassword=<password>\n"
                 "                            [--rpcconnect=127.0.0.1] [--rpcport=9432]\n"
                 "                            [--address=<address> | --payout=<scriptPubKey hex>]\n"
                 "                            [--dim=512] [--device=0] [--max-blocks=N]\n"
                 "\n"
                 "  --dim        the ApertureMatMul matrix dimension: 512 (main/test), 32 (regtest)\n"
                 "  --address    the address the reward is paid to; the node resolves it\n"
                 "  --payout     the scriptPubKey of the reward, as hex\n");
}

} // namespace

int main(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg{argv[i]};
        const size_t eq = arg.find('=');
        const std::string key = arg.substr(0, eq);
        const std::string val = (eq == std::string::npos) ? "" : arg.substr(eq + 1);
        if (key == "--rpcconnect") {
            opt.rpcconnect = val;
        } else if (key == "--rpcport") {
            opt.rpcport = static_cast<uint16_t>(strtoul(val.c_str(), nullptr, 10));
        } else if (key == "--rpcuser") {
            opt.rpcuser = val;
        } else if (key == "--rpcpassword") {
            opt.rpcpassword = val;
        } else if (key == "--address") {
            opt.address = val;
        } else if (key == "--payout") {
            opt.payout = val;
        } else if (key == "--dim") {
            opt.dim = static_cast<unsigned int>(strtoul(val.c_str(), nullptr, 10));
        } else if (key == "--device") {
            opt.device = static_cast<int>(strtol(val.c_str(), nullptr, 10));
        } else if (key == "--max-blocks") {
            opt.max_blocks = static_cast<int>(strtol(val.c_str(), nullptr, 10));
        } else if (key == "--help" || key == "-h") {
            Usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", key.c_str());
            Usage();
            return 1;
        }
    }
    if (opt.rpcuser.empty() || opt.rpcpassword.empty()) {
        std::fprintf(stderr, "the node's RPC user and password are required\n");
        Usage();
        return 1;
    }
    if (opt.dim == 0 || opt.dim % 16 != 0 || opt.dim > 4096) {
        std::fprintf(stderr, "invalid matrix dimension %u\n", opt.dim);
        return 1;
    }

    // The device.
    std::string error;
    const auto devices = aperture_gpu_v1::Devices(&error);
    if (devices.empty()) {
        std::fprintf(stderr, "no GPU device available (%s)\n", error.empty() ? "none found" : error.c_str());
        return 77;
    }
    if (opt.device < 0 || opt.device >= static_cast<int>(devices.size())) {
        std::fprintf(stderr, "no GPU device %d\n", opt.device);
        return 1;
    }
    std::printf("device %d: %s (sm_%d%d)\n", devices[opt.device].index, devices[opt.device].name.c_str(),
                devices[opt.device].compute_major, devices[opt.device].compute_minor);

    try {
        Rpc rpc(opt.rpcconnect, opt.rpcport, opt.rpcuser, opt.rpcpassword);

        // The payout script.
        std::vector<uint8_t> payout;
        if (!opt.payout.empty()) {
            payout = ParseHexBytes(opt.payout);
        } else if (!opt.address.empty()) {
            UniValue params(UniValue::VARR);
            params.push_back(opt.address);
            const UniValue info = rpc.Call("validateaddress", params);
            if (!info.exists("scriptPubKey") || info["scriptPubKey"].empty()) {
                std::fprintf(stderr, "the node does not know the address %s\n", opt.address.c_str());
                return 1;
            }
            payout = ParseHexBytes(info["scriptPubKey"].get_str());
        } else {
            std::fprintf(stderr, "either --address or --payout is required\n");
            Usage();
            return 1;
        }

        std::unique_ptr<aperture_gpu_v1::Miner> miner;
        try {
            miner = std::make_unique<aperture_gpu_v1::Miner>(devices[opt.device].index, opt.dim);
            // The int8 tensor cores, where the device and the dimension have
            // them; the product is the same either way.
            miner->SetTensorCores(true);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "the device could not be prepared: %s\n", e.what());
            return 1;
        }

        int found_blocks = 0;
        int submitted = 0;
        uint64_t hashes = 0;
        double last_report = 0;
        const auto started = std::chrono::steady_clock::now();

        // The coinbase's extra nonce. Bumping it changes the merkle root and
        // with it the whole nonce space, which is how a miner gets fresh work:
        // the header's 32-bit nonce alone is a space of four billion hashes,
        // which at the device's rate is weeks.
        uint64_t extranonce = 1;

        for (;;) {
            // The node insists on the segwit rule set.
            UniValue rules(UniValue::VARR);
            rules.push_back("segwit");
            UniValue request(UniValue::VOBJ);
            request.pushKV("rules", rules);
            UniValue params(UniValue::VARR);
            params.push_back(request);
            const Template t = ParseTemplate(rpc.Call("getblocktemplate", params));

            const CMutableTransaction coinbase = BuildCoinbase(t, payout, extranonce);

            std::vector<uint256> leaves;
            leaves.push_back(CTransaction(coinbase).GetHash());
            for (const uint256& txid : t.txids) leaves.push_back(txid);
            const uint256 merkle_root = ComputeMerkleRoot(leaves);

            const uint32_t time = std::max(t.curtime, t.mintime);
            unsigned char header[80];

            // A round is one extra nonce: the nonce space of one merkle
            // root. It is bounded by time, not by the nonce field.
            const auto round_start = std::chrono::steady_clock::now();
            for (uint32_t nonce = 0; nonce != 0xffffffffu; ++nonce) {
                if ((nonce & 0xffff) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                         round_start)
                                                .count() > 60.0) {
                    break;  // a new extra nonce, and with it a new nonce space
                }
                BuildHeader(header, t.version, t.prev, merkle_root, time, t.bits, nonce);
                unsigned char pow[32];
                miner->Hash(header, pow);
                ++hashes;
                if (!HashUnderTarget(pow, t.target)) continue;

                // The tip may have moved while the nonce was being searched;
                // a block on the old tip would only be rejected.
                const UniValue tip = rpc.Call("getbestblockhash", UniValue(UniValue::VARR));
                if (tip.get_str() != t.prev.GetHex()) {
                    std::printf("the tip moved while mining; the solution is stale\n");
                    break;
                }

                const std::string block = BuildBlock(header, coinbase, t);
                UniValue submit_params(UniValue::VARR);
                submit_params.push_back(block);
                const UniValue result = rpc.Call("submitblock", submit_params);
                const std::string verdict = result.isNull() ? "accepted" : result.get_str();
                std::printf("found block %s at height %u, nonce %u (%s)\n", t.prev.GetHex().c_str(), t.height, nonce,
                            verdict.c_str());
                if (verdict == "accepted") ++found_blocks;
                ++submitted;
                if (opt.max_blocks > 0 && found_blocks >= opt.max_blocks) break;
                break;  // a new template for the next block
            }

            if (opt.max_blocks > 0 && found_blocks >= opt.max_blocks) break;

            ++extranonce;

            // The rate is reported every half minute, not every block: at the
            // real difficulty a block takes hours, and the RPC round trips
            // dominate on regtest.
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (seconds - last_report >= 30) {
                last_report = seconds;
                std::printf("%d block(s) accepted, %llu hashes (%.1f hashes/s)\n", found_blocks,
                            static_cast<unsigned long long>(hashes), hashes / seconds);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }

        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::printf("%d block(s) accepted, %d submitted, %llu hashes in %.1f s (%.1f hashes/s)\n", found_blocks, submitted,
                    static_cast<unsigned long long>(hashes), seconds, hashes / seconds);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
