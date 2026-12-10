# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The proof of work's spec and batch (doc/pouw-v3.md).

The spec is the complete description of one training round: the corpus, the
weights the round starts from, the optimizer's constants and the seed. It is
fixed before any computation happens, so a miner cannot choose the data it
computes over - only the nonce.

The batch is the corpus data a block's miner computed over. It carries the
sequences *and* their membership proofs, so a node can check that the data is
in the pinned corpus without downloading the corpus, and can then recompute
the forward pass over it.

These are the on-chain formats, so the node and the SDK have to agree on them
byte for byte: each is one canonical encoding, and each has exactly one
reading.

Run: python3 test/test_powv3.py
"""

import struct

#: The tag the spec's canonical encoding starts with.
SPEC_TAG = b"AperturePoWSpec/v1"

#: The tag the batch's canonical encoding starts with.
BATCH_TAG = b"AperturePoWBatch/v1"

#: The tag the stage record's canonical encoding starts with.
STAGE_RECORD_TAG = b"AperturePoWStage/v1"

#: The length of a hash in the encoding.
HASH_LEN = 32


class PoWSpec:
    """What the epoch's training is pinned to.

    corpus_root: the corpus's Merkle root, 32 bytes. The batch's sequences
        are proved to be in this corpus, so the training data is the chain's
        data.
    weights_root: the pinned model's commitment, 32 bytes. The forward pass
        runs on these weights, so a node checks the spec against the model it
        holds.
    seed: the round's seed, 32 bytes.
    corpus_len: how many sequences the corpus has. The batch's indices are
        inside it, and the batch's window is derived from the height.
    batch_size: how many corpus sequences a block's batch has.
    lr_q16, beta1_q16, beta2_q16, eps_q16: the optimizer's constants, fixed
        point. They do not affect the forward pass, but they are part of what
        the round is.
    stage_order: the epoch's pipeline, as a permutation of the stage indices.
        The model is split into contiguous layer ranges, and a height's block
        publishes the stage at that offset in the order. The spec fixes the
        split and the walk, so a miner does not choose the work. The default
        is one stage, the whole model.
    """

    def __init__(self, corpus_root, weights_root, seed, corpus_len, batch_size,
                 lr_q16, beta1_q16, beta2_q16, eps_q16, stage_order=(0,)):
        self.corpus_root = bytes(corpus_root)
        self.weights_root = bytes(weights_root)
        self.seed = bytes(seed)
        self.corpus_len = int(corpus_len)
        self.batch_size = int(batch_size)
        self.lr_q16 = int(lr_q16)
        self.beta1_q16 = int(beta1_q16)
        self.beta2_q16 = int(beta2_q16)
        self.eps_q16 = int(eps_q16)
        self.stage_order = tuple(int(s) for s in stage_order)

    def encode(self):
        """The canonical encoding: the bytes the commitment is a hash of."""
        out = bytearray(SPEC_TAG)
        out += self.corpus_root
        out += self.weights_root
        out += self.seed
        out += struct.pack("<Q", self.corpus_len)
        out += struct.pack("<I", self.batch_size)
        out += struct.pack("<Q", self.lr_q16 & 0xFFFFFFFFFFFFFFFF)
        out += struct.pack("<Q", self.beta1_q16 & 0xFFFFFFFFFFFFFFFF)
        out += struct.pack("<Q", self.beta2_q16 & 0xFFFFFFFFFFFFFFFF)
        out += struct.pack("<Q", self.eps_q16 & 0xFFFFFFFFFFFFFFFF)
        # The epoch's pipeline, at the end: how many stages and the order the
        # heights walk them in. Fixed width per element, like every other
        # field, so the encoding has one reading.
        out += struct.pack("<I", len(self.stage_order))
        for s in self.stage_order:
            out += struct.pack("<I", s)
        return bytes(out)

    def commitment(self):
        """BLAKE3 of the canonical encoding."""
        from blake3 import blake3
        return blake3(self.encode()).digest()

    def valid(self):
        """Whether the spec is well formed.

        The stage order has to be a permutation of its own indices: every
        stage is published once per walk, no stage is skipped and none is
        published twice at another's expense. An empty order is not a spec.
        """
        if not (len(self.corpus_root) == HASH_LEN and len(self.weights_root) == HASH_LEN
                and len(self.seed) == HASH_LEN and self.corpus_len > 0 and self.batch_size > 0
                and self.lr_q16 > 0 and self.beta1_q16 > 0 and self.beta2_q16 > 0
                and self.eps_q16 >= 0):
            return False
        n = len(self.stage_order)
        return n > 0 and sorted(self.stage_order) == list(range(n))

    def __eq__(self, other):
        return isinstance(other, PoWSpec) and self.encode() == other.encode()

    def __repr__(self):
        return ("PoWSpec(corpus_root=%s, weights_root=%s, seed=%s, corpus_len=%d, "
                "batch_size=%d)" % (self.corpus_root.hex(), self.weights_root.hex(),
                                    self.seed.hex(), self.corpus_len, self.batch_size))


class PoWStage:
    """One block's stage contribution (doc/pouw-v3.md, "Stages").

    index: which stage of the epoch's plan the block publishes.
    input_root, output_root: the commitments at the stage's two boundaries,
        32 bytes each. `input_root` is the activation block entering the
        stage's first layer and `output_root` the block leaving its last one.
    """

    def __init__(self, index, input_root, output_root):
        self.index = int(index)
        self.input_root = bytes(input_root)
        self.output_root = bytes(output_root)

    def encode(self):
        """The canonical encoding: one reading, fixed width."""
        return (STAGE_RECORD_TAG + struct.pack("<I", self.index) + self.input_root
                + self.output_root)

    @classmethod
    def decode(cls, encoding):
        """Read the record, or None if the bytes are not exactly one."""
        tag = len(STAGE_RECORD_TAG)
        if len(encoding) != tag + 4 + 2 * HASH_LEN or bytes(encoding[:tag]) != STAGE_RECORD_TAG:
            return None
        index = struct.unpack("<I", bytes(encoding[tag:tag + 4]))[0]
        return cls(index, encoding[tag + 4:tag + 4 + HASH_LEN],
                   encoding[tag + 4 + HASH_LEN:])

    def valid(self):
        return len(self.input_root) == HASH_LEN and len(self.output_root) == HASH_LEN

    def __eq__(self, other):
        return isinstance(other, PoWStage) and self.encode() == other.encode()

    def __repr__(self):
        return ("PoWStage(index=%d, input_root=%s, output_root=%s)"
                % (self.index, self.input_root.hex(), self.output_root.hex()))


def plan_stages(layers, stage_order):
    """The epoch's plan: `layers` layers in contiguous, balanced, non-empty ranges.

    The plan has no gap and no overlap, starts at layer 0 and ends at
    `layers`. Every stage is non-empty: a stage with no layers has no weight
    matmul, so no ticket could be searched for it and a height that demanded
    it would stall the chain. A plan with an empty stage is therefore not a
    plan, and an empty result means the stage count exceeds the model's
    layers. This is the node's `PlanStages`.
    """
    order = list(stage_order)
    if not order or layers == 0:
        return []
    plan = [(i * layers // len(order), (i + 1) * layers // len(order)) for i in range(len(order))]
    if any(first == last for first, last in plan):
        return []
    return plan


def stage_index_for_height(height, stage_order):
    """The stage a height's block publishes.

    The walk is cyclic and the height is the only input, so two nodes agree
    without agreeing on an epoch base. The height is taken modulo the order's
    length, which is a true modulo for negative heights too.
    """
    order = list(stage_order)
    if not order:
        return 0
    return order[height % len(order)]


class PoWBatchEntry:
    """One corpus sequence in a block's batch, with its membership proof.

    index: the sequence's index in the corpus.
    ids: the sequence's token ids.
    proof: the Merkle path of the sequence in the corpus's tree, 32 bytes per
        level.
    """

    def __init__(self, index, ids, proof):
        self.index = int(index)
        self.ids = [int(i) for i in ids]
        self.proof = [bytes(p) for p in proof]

    def __repr__(self):
        return "PoWBatchEntry(index=%d, ids=%d, proof=%d)" % (self.index, len(self.ids),
                                                               len(self.proof))


class PoWBatch:
    """The corpus sequences a block's miner computed over.

    The batch's data is what the block carries, so the block cannot say one
    thing and compute over another. The membership proofs are what tie the
    data to the spec's corpus.
    """

    def __init__(self, entries):
        self.entries = list(entries)

    def encode(self):
        """The canonical encoding: the batch's data and its proofs."""
        out = bytearray(BATCH_TAG)
        out += struct.pack("<I", len(self.entries))
        for e in self.entries:
            out += struct.pack("<Q", e.index)
            out += struct.pack("<I", len(e.ids))
            for i in e.ids:
                out += struct.pack("<I", i)
            out += struct.pack("<I", len(e.proof))
            for level in e.proof:
                out += level
        return bytes(out)

    def commitment(self):
        """BLAKE3 of the canonical encoding."""
        from blake3 import blake3
        return blake3(self.encode()).digest()

    def verify_membership(self, corpus_root):
        """Whether every sequence is in the corpus the spec names."""
        from .round import Corpus
        for e in self.entries:
            if not Corpus.verify(corpus_root, e.index, e.ids, e.proof):
                return False
        return True

    def valid(self, vocab_size, corpus_len):
        """Whether the batch is well formed.

        The ids are in the vocabulary, the indices are inside the corpus and
        distinct, and the proof's levels are hashes.
        """
        if not self.entries:
            return False
        seen = set()
        for e in self.entries:
            if len(e.ids) < 2 or e.index >= corpus_len:
                return False
            for i in e.ids:
                if i >= vocab_size:
                    return False
            for level in e.proof:
                if len(level) != HASH_LEN:
                    return False
            if e.index in seen:
                return False
            seen.add(e.index)
        return True

    def matches_window(self, base, count, corpus_len):
        """Whether the batch is the window the height gives.

        The miner does not choose the data: the window is derived from the
        height, so a miner that computed over other sequences has computed
        over something the chain does not accept.
        """
        if len(self.entries) != count:
            return False
        window = batch_window(base, count, corpus_len)
        return all(e.index == w for e, w in zip(self.entries, window))

    def __eq__(self, other):
        return isinstance(other, PoWBatch) and self.encode() == other.encode()

    def __repr__(self):
        return "PoWBatch(entries=%d)" % len(self.entries)


def batch_window(base, count, corpus_len):
    """The corpus window a block's batch is.

    The window is `count` sequences of the corpus, starting at `base` and
    wrapping at the corpus's end. It is derived from the height, so it is the
    same for every node and the same for every miner.
    """
    if count == 0 or corpus_len == 0:
        return []
    return [(base + i) % corpus_len for i in range(count)]
