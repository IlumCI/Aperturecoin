// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/apm.h>

#ifndef WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <crypto/blake3/blake3.h>
#include <crypto/common.h>
#include <univalue.h>

#include <cstring>
#include <fstream>
#include <iterator>

namespace apm {
namespace {

const unsigned char MAGIC[8] = {'A', 'P', 'M', 'O', 'D', 'E', 'L', '1'};
constexpr uint64_t ALIGN = 64;

uint64_t Pad(uint64_t n) { return (ALIGN - n % ALIGN) % ALIGN; }

uint64_t DtypeSize(const std::string& dt)
{
    if (dt == "int8") return 1;
    if (dt == "int32") return 4;
    if (dt == "int64") return 8;
    return 0;
}

} // namespace

std::string Blake3Hex(const unsigned char* data, size_t len)
{
    blake3_hasher h;
    blake3_hasher_init(&h);
    blake3_hasher_update(&h, data, len);
    unsigned char out[32];
    blake3_hasher_finalize(&h, out, 32);
    static const char* const DIGITS = "0123456789abcdef";
    std::string hex;
    for (unsigned char b : out) {
        hex.push_back(DIGITS[b >> 4]);
        hex.push_back(DIGITS[b & 15]);
    }
    return hex;
}

int64_t Tensor::i64(uint64_t k) const { return static_cast<int64_t>(ReadLE64(data + 8 * k)); }

/** A mapped .apm file: the bytes, and the mapping that owns them. */
struct Model::Mapping {
    void* base{nullptr};
    size_t size{0};
    ~Mapping()
    {
#ifndef WIN32
        if (base) munmap(base, size);
#endif
    }
};

Model::Model() = default;
Model::~Model() = default;

bool Model::LoadFile(const std::string& path, std::string& error)
{
#ifdef WIN32
    // No mapping on this platform: read the file, as before.
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        error = "cannot open " + path;
        return false;
    }
    const std::streamoff size = f.tellg();
    if (size < 0) {
        error = "cannot read " + path;
        return false;
    }
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), size)) {
        error = "cannot read " + path;
        return false;
    }
    return Load(std::move(bytes), error);
#else
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        error = "cannot open " + path;
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 12) {
        close(fd);
        error = "cannot read " + path;
        return false;
    }
    // MAP_PRIVATE with PROT_WRITE: the file itself is never written, and the
    // round's writes to trained weights land in copy-on-write pages.
    void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        error = "cannot map " + path;
        return false;
    }
    // The scan is planned: hint the kernel once, by whether the model fits.
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    const uint64_t available = pages > 0 && page_size > 0 ? uint64_t(pages) * uint64_t(page_size) : 0;
    madvise(base, static_cast<size_t>(st.st_size),
            MappingHint(static_cast<uint64_t>(st.st_size), available) == Hint::WILLNEED ? MADV_WILLNEED : MADV_SEQUENTIAL);
    auto mapping = std::make_unique<Mapping>();
    mapping->base = base;
    mapping->size = static_cast<size_t>(st.st_size);
    m_owned.clear();
    m_map = std::move(mapping);
    m_data = static_cast<const unsigned char*>(m_map->base);
    m_size = m_map->size;
    return Parse(error);
#endif
}

Model::Hint Model::MappingHint(uint64_t model_size, uint64_t available)
{
    // The page cache keeps what fits: with room, warm it and keep it; without,
    // a cyclic scan can never reuse a page, so read ahead and let pages go.
    return available > model_size ? Hint::WILLNEED : Hint::SEQUENTIAL;
}

bool Model::Load(std::vector<unsigned char> bytes, std::string& error)
{
    m_map.reset();
    m_owned = std::move(bytes);
    m_data = m_owned.data();
    m_size = m_owned.size();
    return Parse(error);
}

bool Model::Parse(std::string& error)
{
    m_tensors.clear();
    if (m_size < 12 || memcmp(m_data, MAGIC, 8) != 0) {
        error = "not an .apm file";
        return false;
    }
    const uint32_t hlen = ReadLE32(m_data + 8);
    if (12 + static_cast<uint64_t>(hlen) > m_size) {
        error = "truncated header";
        return false;
    }
    UniValue header;
    if (!header.read(std::string(m_data + 12, m_data + 12 + hlen)) || !header.isObject()) {
        error = "bad header json";
        return false;
    }
    const uint64_t base = 12 + hlen + Pad(12 + hlen);
    const UniValue& cfg = header["config"];
    const UniValue& tensors = header["tensors"];
    if (!cfg.isObject() || !tensors.isArray()) {
        error = "bad header layout";
        return false;
    }
    auto num = [&](const char* k) -> uint32_t { return cfg[k].isNum() ? static_cast<uint32_t>(cfg[k].get_int64()) : 0; };
    auto str = [&](const char* k) -> std::string { return cfg[k].isStr() ? cfg[k].get_str() : std::string(); };
    m_config.profile = str("profile");
    m_config.arch = str("arch");
    m_config.pooling = str("pooling");
    m_config.tokenizer = str("tokenizer");
    m_config.hidden_size = num("hidden_size");
    m_config.intermediate_size = num("intermediate_size");
    m_config.num_experts = num("num_experts");
    m_config.num_experts_per_tok = num("num_experts_per_tok");
    m_config.moe_intermediate_size = num("moe_intermediate_size");
    m_config.shared_expert_intermediate_size = num("shared_expert_intermediate_size");
    m_config.shared_expert_gate = num("shared_expert_gate");
    m_config.linear_attention_period = num("linear_attention_period");
    m_config.linear_attention_k_heads = num("linear_attention_k_heads");
    m_config.linear_attention_v_heads = num("linear_attention_v_heads");
    m_config.linear_attention_key_dim = num("linear_attention_key_dim");
    m_config.linear_attention_value_dim = num("linear_attention_value_dim");
    m_config.linear_attention_conv_kernel = num("linear_attention_conv_kernel");
    m_config.attention_output_gate = num("attention_output_gate");
    // Absent means on: every model before this field had the q/k norm.
    m_config.qk_norm = cfg["qk_norm"].isNum() ? num("qk_norm") : 1;
    // Absent means one pass: every model before this field ran once.
    m_config.num_loops = cfg["num_loops"].isNum() ? num("num_loops") : 1;
    m_config.skip_loop_final_norm = num("skip_loop_final_norm");
    m_config.num_hidden_layers = num("num_hidden_layers");
    m_config.num_attention_heads = num("num_attention_heads");
    m_config.num_key_value_heads = num("num_key_value_heads");
    m_config.head_dim = num("head_dim");
    m_config.vocab_size = num("vocab_size");
    m_config.max_positions = num("max_positions");
    m_config.eos_token_id = num("eos_token_id");
    m_config.qmax = static_cast<int>(num("qmax"));
    for (size_t k = 0; k < tensors.size(); ++k) {
        const UniValue& e = tensors[k];
        if (!e.isArray() || e.size() != 5 || !e[0].isStr() || !e[1].isStr() || !e[2].isArray()) {
            error = "bad tensor entry";
            return false;
        }
        Tensor t;
        t.dtype = e[1].get_str();
        uint64_t count = 1;
        for (size_t d = 0; d < e[2].size(); ++d) {
            const int64_t dim = e[2][d].get_int64();
            // The product and the offsets below are checked against overflow:
            // a wrapped count would pass the size comparison and leave a
            // pointer outside the image.
            if (dim < 0 || (dim != 0 && count > UINT64_MAX / static_cast<uint64_t>(dim))) {
                error = "bad tensor " + e[0].get_str();
                return false;
            }
            t.shape.push_back(static_cast<uint64_t>(dim));
            count *= static_cast<uint64_t>(dim);
        }
        const uint64_t off = static_cast<uint64_t>(e[3].get_int64());
        t.nbytes = static_cast<uint64_t>(e[4].get_int64());
        const uint64_t dsize = DtypeSize(t.dtype);
        if (dsize == 0 || count > UINT64_MAX / dsize || count * dsize != t.nbytes || base > m_size ||
            off > m_size - base || t.nbytes > m_size - base - off) {
            error = "bad tensor " + e[0].get_str();
            return false;
        }
        t.data = m_data + base + off;
        m_tensors[e[0].get_str()] = t;
    }
    m_weights_root_hex = Blake3Hex(m_data, m_size);
    std::vector<unsigned char> id_pre{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'M', 'o', 'd', 'e', 'l', '/', 'v', '0'};
    for (size_t k = 0; k + 1 < m_weights_root_hex.size(); k += 2) {
        id_pre.push_back(static_cast<unsigned char>(std::stoi(m_weights_root_hex.substr(k, 2), nullptr, 16)));
    }
    m_model_id_hex = Blake3Hex(id_pre.data(), id_pre.size());
    return true;
}

const Tensor* Model::Get(const std::string& name) const
{
    const auto it = m_tensors.find(name);
    return it == m_tensors.end() ? nullptr : &it->second;
}

unsigned char* Model::MutableData(const Tensor& t)
{
    if (!t.data || t.nbytes == 0) return nullptr;
    if (t.data < m_data || t.data + t.nbytes > m_data + m_size) return nullptr;
    // The mapping is private, so a write is a copy-on-write page: the round's
    // trained weights are writable without the file on disk ever changing.
    return const_cast<unsigned char*>(m_data) + (t.data - m_data);
}

} // namespace apm
