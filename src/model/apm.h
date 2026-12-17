// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_APM_H
#define BITCOIN_MODEL_APM_H

#include <stdint.h>

#include <map>
#include <memory>
#include <span.h>
#include <string>
#include <vector>

/** The .apm model container (doc/protocol-model-v3.md). */
namespace apm {

struct Tensor {
    std::string dtype;           //!< "int8", "int32" or "int64"
    std::vector<uint64_t> shape;
    const unsigned char* data{nullptr};
    uint64_t nbytes{0};

    const int8_t* i8() const { return reinterpret_cast<const int8_t*>(data); }
    int64_t i64(uint64_t k) const;  //!< little-endian int64 element k
};

struct Config {
    std::string profile, arch, pooling, tokenizer;
    uint32_t hidden_size{0}, intermediate_size{0}, num_hidden_layers{0}, num_attention_heads{0},
        num_key_value_heads{0}, head_dim{0}, vocab_size{0}, max_positions{0}, eos_token_id{0};
    /** The mixture of experts: how many, how many a token uses, and their width. */
    uint32_t num_experts{0}, num_experts_per_tok{0}, moe_intermediate_size{0};
    /** The shared expert's width (0 for none), and whether it has a gate. */
    uint32_t shared_expert_intermediate_size{0}, shared_expert_gate{0};
    /**
     * The hybrid schedule: every `linear_attention_period`-th layer is full
     * attention, the rest are linear attention (Gated DeltaNet). 0 or 1
     * means no linear-attention layers, so a model without the field is the
     * plain decoder.
     */
    uint32_t linear_attention_period{0};
    /** The DeltaNet layer's shape: k heads, v heads, and the two head dims. */
    uint32_t linear_attention_k_heads{0}, linear_attention_v_heads{0};
    uint32_t linear_attention_key_dim{0}, linear_attention_value_dim{0};
    /** The causal conv's kernel width over [q, k, v]. */
    uint32_t linear_attention_conv_kernel{0};
    /**
     * Whether a full-attention layer gates its attention output with
     * `sigmoid(attn_gate h)` before the output projection - the Qwen-style
     * attention gate the Felixitas GGUF carries.
     */
    uint32_t attention_output_gate{0};
    /**
     * Whether a full-attention layer normalizes q and k per head before the
     * rotary embedding (the Qwen-style `q_norm`/`k_norm`). It is on when the
     * field is absent, because every model written before it had the tensors;
     * a model without them (Nanbeige, Llama-shaped) writes 0.
     */
    uint32_t qk_norm{1};
    /**
     * The loop: the stack runs num_loops times over the same weights, with
     * the final norm between passes unless skip_loop_final_norm defers it to
     * the end (doc/loops.md).
     */
    uint32_t num_loops{1};
    uint32_t skip_loop_final_norm{0};
    int qmax{0};

    /** Whether layer `l` is linear attention (doc/protocol-model-v3.md). */
    bool IsLinearLayer(uint32_t l) const
    {
        return linear_attention_period > 1 && (l + 1) % linear_attention_period != 0;
    }
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /** Parse an .apm image; returns false with an error message on failure. */
    bool Load(std::vector<unsigned char> bytes, std::string& error);
    /**
     * Map an .apm file instead of reading it into memory.
     *
     * A model can be far larger than a validator's RAM - the epoch's student
     * is the chain's, and a node only touches each weight when a block's
     * forward pass reaches it - so the file is mapped privately and the
     * operating system pages it in from disk as it is used, with the file
     * cache as the arena. A private mapping also makes the round's writes to
     * trained weights copy-on-write, so the file on disk is never modified.
     */
    bool LoadFile(const std::string& path, std::string& error);

    const Config& GetConfig() const { return m_config; }
    const Tensor* Get(const std::string& name) const;

    /**
     * The tensor's bytes, for a caller that writes a trained weight back.
     *
     * A round trains the model's weights and puts them back, so the bytes
     * have to be writable. The tensor's own pointer is const, so the write
     * goes through here: the offset is the tensor's own, and nothing else
     * in the image is touched.
     *
     * Writing a weight back invalidates the model's hashes, which are of
     * the image as it was loaded; a round's result is hashed over the
     * trained matrices themselves, not over the image.
     */
    unsigned char* MutableData(const Tensor& t);

    /** The image's bytes, so a caller can load the model again. */
    Span<const unsigned char> Bytes() const { return Span<const unsigned char>(m_data, m_size); }

    /**
     * The kernel hint for a mapping, decided by whether the model fits in the
     * memory that is free.
     *
     * If it fits, the pages will be reused by every later pass, so the hint is
     * WILLNEED: read it in early and keep it. If it does not, no eviction
     * policy can give reuse across a cyclic scan, so the hint is SEQUENTIAL:
     * the kernel may read ahead harder and drop pages behind, which is what a
     * one-pass scan wants.
     */
    enum class Hint { WILLNEED, SEQUENTIAL };
    static Hint MappingHint(uint64_t model_size, uint64_t available);

    /** BLAKE3 of the file, in the byte order of the hex string (RPC display). */
    const std::string& WeightsRootHex() const { return m_weights_root_hex; }
    const std::string& ModelIdHex() const { return m_model_id_hex; }

private:
    struct Mapping;
    bool Parse(std::string& error);

    /** The image's bytes: owned when loaded from memory, mapped when from a file. */
    std::vector<unsigned char> m_owned;
    std::unique_ptr<Mapping> m_map;
    const unsigned char* m_data{nullptr};
    size_t m_size{0};
    Config m_config;
    std::map<std::string, Tensor> m_tensors;
    std::string m_weights_root_hex, m_model_id_hex;
};

std::string Blake3Hex(const unsigned char* data, size_t len);

} // namespace apm

#endif // BITCOIN_MODEL_APM_H
