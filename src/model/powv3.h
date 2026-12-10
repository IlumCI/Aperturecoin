// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_POWV3_H
#define BITCOIN_MODEL_POWV3_H

#include <stdint.h>

#include <string>
#include <vector>

#include <model/intmodel.h>
#include <model/round.h>
#include <model/stage.h>

/**
 * ApertureMatMul v3: the proof of work's spec, batch and panel
 * (doc/pouw-v3.md).
 *
 * The v2 proof of work checks a ticket against the miner's *word* for the
 * activation panel: the panel is in the header and the verifier multiplies it
 * by the weights. Nothing checks that the panel is an activation of
 * anything, so the work a miner does need not be the model's work at all.
 * That is the Pearl failure: the proof of work was a claim about the
 * weights, not about the work (arXiv:2606.04819).
 *
 * v3 closes it by making the panel a *function* of the spec rather than a
 * claim. The spec pins the corpus, the weights, the knobs and the seed; the
 * block carries the batch of corpus sequences the miner computed over, with
 * the membership proofs that tie the batch to the pinned corpus; and the
 * panel is recomputed from the model's forward pass over that batch. A
 * Pearl-style miner cannot produce a valid ticket for a spec, because the
 * panel it would need is an activation panel of this model on this corpus,
 * and the node recomputes it rather than believing it.
 *
 * The three types here are what a v3 block refers to:
 *
 * - the **spec**, which pins the corpus, the weights, the knobs and the
 *   seed, and whose commitment is what the header carries;
 * - the **batch**, which is the corpus data the miner computed over, with
 *   the membership proofs that tie it to the spec's corpus;
 * - the **panel**, which is recomputed rather than believed.
 */
namespace intmodel {

/**
 * The proof of work's spec: what the epoch's training is pinned to.
 *
 * The spec is a consensus parameter: it is fixed before any computation
 * happens, so the batch is bound to it and a miner cannot choose the data it
 * computes over - only the nonce.
 *
 * The fields:
 *
 * - `corpus_root`: the corpus's Merkle root, 32 bytes. The batch's
 *   sequences are proved to be in this corpus, so the training data is the
 *   chain's data.
 * - `corpus_len`: how many sequences the corpus has. The batch's indices
 *   are inside it, and the batch's window is derived from the height.
 * - `weights_root`: the pinned model's commitment, 32 bytes. The forward
 *   pass runs on these weights, so a node checks the spec against the
 *   model it holds.
 * - `seed`: the round's seed, 32 bytes.
 * - `batch_size`: how many corpus sequences a block's batch has. Every
 *   block of the epoch computes over the same amount of data.
 * - `knobs`: the optimizer's constants. They do not affect the forward
 *   pass, but they are part of what the round is, and a spec that did not
 *   pin them would not pin the training.
 *
 * The commitment is BLAKE3 of the canonical encoding, and the encoding has
 * exactly one reading: every field is fixed width.
 */
struct PoWSpec {
    std::vector<unsigned char> corpus_root;  //!< 32 bytes
    std::vector<unsigned char> weights_root; //!< 32 bytes
    std::vector<unsigned char> seed;         //!< 32 bytes
    uint64_t corpus_len{0};                   //!< the corpus's sequence count
    uint32_t batch_size{0};                   //!< sequences per block
    /**
     * The epoch's pipeline: how many stages the model is split into, and the
     * order the heights walk them in.
     *
     * The spec is a consensus parameter, so the split is fixed before any
     * computation happens: the count says how many contiguous layer ranges
     * the model has (the stage plan is the balanced split of the model's
     * layers, `SplitStages`), and the order says which stage each block
     * demands. A block cannot choose the stage it publishes, exactly as it
     * cannot choose its batch.
     *
     * `stage_order` is a permutation of [0, stage_order.size()): every stage
     * is published once per round of the walk, and no stage is skipped or
     * repeated at another's expense. An empty order is not a spec.
     */
    std::vector<uint32_t> stage_order;
    RoundKnobs knobs;

    /** The canonical encoding: the bytes the commitment is a hash of. */
    std::vector<unsigned char> Encode() const;

    /** The commitment: BLAKE3 of the canonical encoding. */
    std::vector<unsigned char> Commitment() const;

    /** Whether the spec is well formed. */
    bool Valid() const;
};

/** The stage plan the epoch's spec gives a model with `layers` layers.
 *
 * Every stage of the plan is non-empty: a stage with no layers has no weight
 * matmul, so no ticket could ever be searched for it and a height that
 * demanded it would stall the chain. A plan with an empty stage is therefore
 * not a plan, and an empty result is the spec's stage count exceeding the
 * model's layers. */
std::vector<Stage> PlanStages(const PoWSpec& spec, uint32_t layers);

/**
 * The stage a height's block publishes.
 *
 * The walk is cyclic over the height itself, with no epoch base: a height
 * whose offset is k publishes `stage_order[k % stage_order.size()]`. Deriving
 * it from the height rather than letting the miner name it is the point: the
 * miner does not choose the work, exactly as it does not choose the batch.
 */
uint32_t StageIndexForHeight(int height, const PoWSpec& spec);

/**
 * The stage a block publishes: which stage of the epoch's pipeline the height
 * demands, and the commitment at its two boundaries.
 *
 * The stage index is checked against the height, not believed: the miner does
 * not choose the work. The roots are the commitments the stage-holder's
 * verification is about (src/model/stage.h): `input_root` is the activation
 * block entering the stage's first layer and `output_root` the block leaving
 * its last one, both over the batch's sequences concatenated in the batch's
 * order.
 */
struct PoWStage {
    uint32_t index{0};
    std::vector<unsigned char> input_root;  //!< 32 bytes
    std::vector<unsigned char> output_root; //!< 32 bytes

    std::vector<unsigned char> Encode() const;
    static bool Decode(const std::vector<unsigned char>& encoding, PoWStage& out);
    bool Valid() const { return input_root.size() == 32 && output_root.size() == 32; }
    bool operator==(const PoWStage& o) const
    {
        return index == o.index && input_root == o.input_root && output_root == o.output_root;
    }
};

/**
 * One corpus sequence in a block's batch, with its membership proof.
 *
 * The proof is the Merkle path of the sequence in the corpus's tree, so a
 * node checks that the sequence is in the corpus without downloading the
 * corpus.
 */
struct PoWBatchEntry {
    uint64_t index{0};                             //!< the sequence's index in the corpus
    std::vector<uint32_t> ids;                     //!< the sequence's token ids
    std::vector<std::vector<unsigned char>> proof; //!< the Merkle path, 32 bytes per level
};

/**
 * A block's batch: the corpus sequences the miner computed over.
 *
 * The batch's data is what the block carries, so the block cannot say one
 * thing and compute over another. The membership proofs are what tie the
 * data to the spec's corpus.
 */
struct PoWBatch {
    std::vector<PoWBatchEntry> entries;

    /** The canonical encoding: the batch's data and its proofs. */
    std::vector<unsigned char> Encode() const;

    /** Read a canonical encoding. Returns false if it is not one of ours. */
    static bool Decode(const std::vector<unsigned char>& encoding, PoWBatch& out);

    /**
     * The commitment: BLAKE3 of the canonical encoding.
     *
     * The whole encoding, proofs included: the proofs are part of what the
     * block carries, and a block that carried different proofs for the same
     * data would be a different block.
     */
    std::vector<unsigned char>Commitment() const;

    /** Whether every sequence is in the corpus the spec names. */
    bool VerifyMembership(const std::vector<unsigned char>& corpus_root) const;

    /** Whether the batch is well formed: the ids are in range, the indices are distinct. */
    bool Valid(uint32_t vocab_size, uint64_t corpus_len) const;

    /**
     * Whether the batch is the window the height gives.
     *
     * The miner does not choose the data: the window is derived from the
     * height, so a miner that computed over other sequences has computed
     * over something the chain does not accept. The window wraps, so the
     * indices are not necessarily increasing.
     */
    bool MatchesWindow(uint64_t base, uint32_t count, uint64_t corpus_len) const;
};

/**
 * The corpus window a block's batch is.
 *
 * The window is `count` sequences of the corpus, starting at `base` and
 * wrapping at the corpus's end. It is derived from the height, so it is the
 * same for every node and the same for every miner.
 */
std::vector<uint64_t> PoWBatchWindow(uint64_t base, uint32_t count, uint64_t corpus_len);

/**
 * The batch's forward pass: every weight matmul's quantized input.
 *
 * This is the *training's* forward pass - the one the backward pass
 * differentiates - over each sequence of the batch, so the activations are
 * the ones the training used. The forward pass of a sequence covers the
 * positions that have a target, so the last token of a sequence is a target
 * and not an input.
 *
 * The trace has one entry per weight matmul of the model, and an entry's
 * rows are the batch's sequences concatenated, in the batch's order - the
 * same concatenation the proof of work's kernel makes over the block's
 * requests.
 */
using BatchTrace = std::vector<OpTrace>;

/**
 * The batch's forward pass over the pinned model.
 *
 * The model is the one the spec names: the panel is a function of the
 * pinned weights and the batch, so a node that holds a different model
 * computes a different panel and rejects the block.
 */
bool PoWBatchTrace(const IntModel& model, const PoWBatch& batch, BatchTrace& trace, std::string& error);

/**
 * The batch's forward pass, plus the commitment at every boundary of a stage
 * plan.
 *
 * `roots` receives one root per boundary, so a plan of n stages gives n + 1:
 * the batch's embedding, the hand-off after each stage, and the state the last
 * stage produced. The roots are over the batch's sequences concatenated in the
 * batch's order, the same concatenation the trace uses - so the boundary a
 * block publishes is the boundary its trace was cut from.
 *
 * The trace and the roots come from one forward pass: a validator that checks
 * both must not compute the model twice.
 */
bool PoWBatchForward(const IntModel& model, const PoWBatch& batch, BatchTrace& trace,
                     const std::vector<Stage>& plan, std::vector<IntModel::StateHash>& roots,
                     std::string& error);

/**
 * The panel the batch's forward pass gives the ticket's op.
 *
 * The panel is the r-by-r block of the activation the ticket's weight
 * matmul consumed, at the ticket's row tile and K-block. It is taken from
 * the trace rather than from the block, because a node that trusts the
 * block's panel is not checking anything: the panel is the miner's word for
 * what the activation was, and a miner that never ran the forward pass can
 * claim any panel it likes.
 *
 * The tile has to be inside the activation: a ticket over rows the
 * activation does not have is a ticket over a panel of zeroes, which a
 * miner can produce without running the forward pass at all.
 */
bool PoWPanel(const BatchTrace& trace, uint16_t op, uint32_t tile_i, uint32_t span_s,
              unsigned int r, std::vector<int8_t>& panel);

/**
 * Whether the panel a block claims is the one the training gives.
 *
 * This is the anti-Pearl check: the block's panel is compared with the
 * recomputed one, and a block whose panel is not the model's activation
 * panel is rejected.
 */
bool PoWPanelMatches(const IntModel& model, const PoWBatch& batch, uint16_t op,
                     uint32_t tile_i, uint32_t span_s, unsigned int r,
                     const std::vector<int8_t>& claimed, std::string& why);

} // namespace intmodel

#endif // BITCOIN_MODEL_POWV3_H
