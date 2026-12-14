// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#ifndef BITCOIN_MODEL_ROUND_H
#define BITCOIN_MODEL_ROUND_H

#include <stdint.h>

#include <string>
#include <vector>

#include <model/intmodel.h>

/**
 * A research round's inputs (doc/research-market.md, "The round's own
 * determinism").
 *
 * The committee does not trust the submitter's numbers: it re-executes the
 * round and reproduces the candidate's weights. For that to be a byte
 * comparison rather than a judgement call, everything the round's result
 * depends on has to be pinned and committed - the corpus, the incumbent, the
 * optimizer's knobs, the seed, the number of repetitions and the significance
 * margin. That set is the round's inputs, and its commitment is what goes on
 * chain.
 *
 * The gradients are deliberately *not* part of this. A verifier re-executes
 * the round, so it recomputes the gradients; committing them would put on
 * chain data that nobody needs and everybody would have to download.
 */
namespace intmodel {

/** The optimizer's constants. The round's hyperparameters, not the profile's. */
struct RoundKnobs {
    int64_t lr_q16{0};    //!< the learning rate
    int64_t beta1_q16{0}; //!< the first moment's decay
    int64_t beta2_q16{0}; //!< the second moment's decay
    int64_t eps_q16{0};   //!< the relative epsilon
};

/** Everything a round's result depends on. */
struct RoundInputs {
    std::vector<unsigned char> corpus_root;    //!< 32 bytes: the corpus's commitment
    std::vector<unsigned char> seed;           //!< 32 bytes: the round's seed
    std::vector<unsigned char> incumbent_root; //!< 32 bytes: the model the round starts from
    /**
     * The incumbent's provenance: the result commitment of the round that
     * produced the incumbent, 32 bytes, or all zeroes for the chain's
     * first model, which no round produced.
     *
     * The root says which weights the round starts from; this says where
     * those weights came from. A model that was merely published has no
     * such commitment, and a round that starts from one says so - which is
     * the provenance half of the difference between Pearl and this: the
     * chain's model is a public good that a committee re-executed, not a
     * file somebody uploaded.
     */
    std::vector<unsigned char> incumbent_result;
    RoundKnobs knobs;
    uint32_t repetitions{0};   //!< how many times the round's steps are repeated
    int64_t margin_q16{0};      //!< the significance margin, fixed point

    /** The canonical encoding: the bytes the commitment is a hash of. */
    std::vector<unsigned char> Encode() const;

    /**
     * Read a canonical encoding.
     *
     * The inputs are off chain - the chain holds only their commitment - so a
     * verifier is given them as bytes, and the encoding has exactly one
     * reading: every field is fixed width, and trailing bytes are refused.
     */
    static bool Decode(const std::vector<unsigned char>& encoding, RoundInputs& out);

    /** The commitment: BLAKE3("ApertureRound/v1" || the canonical encoding). */
    std::vector<unsigned char> Commitment() const;

    /** Whether the inputs are well formed. */
    bool Valid() const;
};

/**
 * A round's corpus: the sequences the round trains on.
 *
 * The corpus is off chain - it is content addressed by its commitment, and a
 * verifier fetches it by that root and checks the hash - so the corpus's
 * canonical encoding is what makes its commitment mean something. It is a
 * list of token sequences, and every field is fixed width, so the encoding
 * has exactly one reading:
 *
 *   "ApertureCorpus/v1" || the count (u32 LE) || for each sequence:
 *   the length (u32 LE) || the token ids (u32 LE each)
 *
 * The commitment is the corpus's **Merkle root** over the sequences, not
 * the hash of the flat encoding, because the proof of work's block has to
 * carry the batch it trains on and a node has to check that the batch is in
 * the corpus without downloading the corpus. A flat hash would make every
 * node download the whole corpus to check one sequence.
 *
 * The leaves are the sequences in order, each hashed on its own, and the
 * tree is padded to a power of two with the zero hash, so the shape of the
 * tree - and so which side of each pair a leaf sits on - follows from the
 * leaf's index and the length of the proof.
 */
struct Corpus {
    std::vector<std::vector<uint32_t>> sequences;

    /** The canonical encoding: the flat list of sequences. */
    std::vector<unsigned char> Encode() const;

    /** The commitment: the Merkle root over the sequences. */
    std::vector<unsigned char> Commitment() const;

    /**
     * The membership proof of one sequence: the sibling hash at each level,
     * from the leaf's own level upwards.
     */
    std::vector<std::vector<unsigned char>> Proof(size_t index) const;

    /**
     * Whether a sequence is in the corpus, given the root and the proof.
     *
     * The index and the proof's length decide the shape of the tree, so a
     * proof of the wrong length simply does not reproduce the root.
     */
    static bool Verify(const std::vector<unsigned char>& root, size_t index,
                       const std::vector<uint32_t>& sequence,
                       const std::vector<std::vector<unsigned char>>& proof);

    /** Read a canonical encoding. Returns false if it is not one of ours. */
    static bool Decode(const std::vector<unsigned char>& encoding, Corpus& out);

    /** Whether the corpus is well formed: no empty sequences, no id too large. */
    bool Valid(uint32_t vocab_size) const;
};

/**
 * The tiny corpus: a deterministic fixture for regtest and the test vectors.
 *
 * The real corpus is off chain and content addressed (doc/pouw-v3.md), so
 * the epoch's root is a consensus parameter and the corpus itself is
 * fetched by that root. A test network needs one to exist, so the node
 * carries a small built-in one: eight sequences of nine tokens, the token
 * ids running from one to seventy-two.
 *
 * The Python counterpart is `tiny_corpus` in
 * contrib/aperture-model/aperture_model/round.py, and the two have to agree
 * on the root, since the root is what the spec commits to.
 */
Corpus BuildTinyCorpus();

/**
 * The hash of a round's result: the weights the round produced.
 *
 * BLAKE3("ApertureWeights/v1" || the profile || the rows || the columns ||
 * the per-row scale exponents || the int8 weights).
 */
std::vector<unsigned char> HashWeights(const std::string& profile,
                                       const std::vector<int8_t>& q,
                                       const std::vector<int64_t>& exps,
                                       uint32_t rows, uint32_t cols);

/**
 * One of a round's trained matrices: its name, its shape, its per-row scale
 * exponents and its int8 values.
 */
struct RoundMatrix {
    std::string name;
    uint32_t rows{0};
    uint32_t cols{0};
    std::vector<int64_t> exps;
    std::vector<int8_t> q;
};

/**
 * The hash of a round's whole result: every matrix the round trained.
 *
 * A round's result is a model, not one matrix, so the hash covers the whole
 * set: the profile, then each matrix's name, shape, scale exponents and
 * values, in the order the matrices are given. The order is the caller's,
 * and it has to be the same on both sides - the names are in the hash, so a
 * reordering changes the hash rather than going unnoticed.
 *
 * BLAKE3("ApertureRoundWeights/v1" || the profile || the matrices).
 */
std::vector<unsigned char> HashRoundWeights(const std::string& profile,
                                            const std::vector<RoundMatrix>& matrices);

/**
 * A round's commit: what the submitter puts on chain.
 *
 * The commit transaction carries `OP_RETURN "APSC" <round_id> <commitment>`,
 * where the commitment is the round's inputs' commitment. A submitter that
 * changes any of the inputs after the commit has a commitment that no longer
 * matches, and the round is dropped at the reveal.
 *
 * The round id is the round's number in its family, not a hash: the family
 * is a chain parameter and the round is the family's n-th round, so a
 * reader can tell which round a commit is for without looking anything up.
 */
struct RoundCommit {
    uint64_t round_id{0};
    std::vector<unsigned char> inputs_commitment; //!< 32 bytes
    /**
     * The research family the round is for. It is committed with the plan,
     * before the result is known, so a submitter cannot settle a round under
     * whichever family's record turns out to be the weakest.
     */
    uint32_t family{0};

    /**
     * The marker, as the script of the commit's output.
     *
     * OP_RETURN || a direct push of the four-byte tag || a push of the round
     * id || a push of the family || a push of the commitment. Everything after the OP_RETURN is a
     * push, so the output is provably unspendable - an output that is not
     * provably unspendable can be spent to get the commitment back into the
     * chain's data, which would make the commit meaningless.
     */
    std::vector<unsigned char> MarkerScript() const;

    /**
     * Read a marker script. Returns false if it is not one of ours.
     */
    static bool DecodeScript(const std::vector<unsigned char>& script, RoundCommit& out);

    /** Whether the commit is well formed. */
    bool Valid() const;
};

/**
 * The round's commits in one transaction.
 *
 * A transaction may carry more than one commit - a submitter with several
 * rounds open, or someone padding - so they are collected in the order the
 * outputs appear, which is the order the chain saw them.
 */
std::vector<RoundCommit> FindCommits(const std::vector<std::vector<unsigned char>>& output_scripts);

/**
 * A round's result: the weights, bound to the inputs they came from.
 *
 * The result root is the weights' hash; the commitment the market settles
 * on is a hash of that root together with the round's inputs' commitment,
 * so a result cannot be carried over from another round - the weights
 * would have to be reproduced from those other inputs, and the binding
 * says which ones.
 *
 * BLAKE3("ApertureResult/v1" || the inputs' commitment || the result root).
 */
std::vector<unsigned char> ResultCommitment(const std::vector<unsigned char>& inputs_commitment,
                                            const std::vector<unsigned char>& result_root);

/**
 * A round's re-execution: the matrices the round trained.
 *
 * The committee does not trust the submitter's numbers, so it re-executes
 * the round and compares the weights it gets with the ones the submitter
 * claims. For that comparison to be a byte comparison, the round's steps
 * have to be pinned, and they are:
 *
 * - a step is the corpus's sequences in the corpus's order, one optimizer
 *   step per sequence: the sequence's forward and backward pass give the
 *   gradient, and the gradient gives one optimizer step;
 * - a round runs `repetitions` passes over the corpus;
 * - the optimizer's state is the round's, from the first step.
 *
 * The corpus's order is pinned by the corpus's commitment, so the seed is
 * not needed for the round's own arithmetic: it is the committee's.
 *
 * The model is trained in place: the trained weights are put back into it,
 * so the next step sees them. The model's hashes are of the image as it was
 * loaded and are stale afterwards; the round's result is hashed over the
 * trained matrices themselves.
 */
bool RunRound(IntModel& model, const Corpus& corpus, const RoundKnobs& knobs, uint32_t repetitions,
              std::vector<RoundMatrix>& out, std::string& error);

/**
 * The proof of work's panel, recomputed from the round's forward pass.
 *
 * The panel is the r-by-r block of the activation that the ticket's
 * weight matmul consumed. A node that checks a block's ticket against the
 * *claimed* panel is checking nothing: the panel is the miner's word for
 * what the activation was, and a miner that never ran the forward pass can
 * claim any panel it likes. So the panel has to be recomputed from the
 * spec - the model, the batch, the knobs and the seed - and compared.
 *
 * This is what makes the miner's work the training rather than a claim
 * about it: a Pearl-style miner cannot produce a valid panel for a spec,
 * because the panel it would need is an activation panel of that model on
 * that corpus (doc/pouw-v3.md, "Mining").
 *
 * The panel is the block of the activation at the ticket's tile row and
 * span, r by r, exactly as the miner fills it.
 */
bool RoundPanel(const IntModel& model, const std::vector<uint32_t>& ids, uint16_t op,
                uint32_t tile_i, uint32_t span_s, unsigned int r, std::vector<int8_t>& panel);

} // namespace intmodel

#endif // BITCOIN_MODEL_ROUND_H
