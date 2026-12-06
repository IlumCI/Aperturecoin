# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A research round's inputs (doc/research-market.md).

The committee does not trust the submitter's numbers: it re-executes the
round and reproduces the candidate's weights. For that to be a byte comparison
rather than a judgement call, everything the round's result depends on has to
be pinned and committed - the corpus, the incumbent, the optimizer's knobs, the
seed, the number of repetitions and the significance margin.

That set is the round's inputs, and its commitment is what goes on chain: one
hash of one canonical encoding, so a round's inputs are a single value rather
than a pile of fields that can be interpreted two ways.

The gradients are deliberately *not* part of this. A verifier re-executes the
round, so it recomputes the gradients; committing them would put on chain data
that nobody needs and everybody would have to download.

The optimizer's constants - the learning rate, the two betas and the epsilon
- are the *round's* hyperparameters, not the profile's. The profile fixes the
update rule; the round fixes the constants it runs with, and commits them here
so that the re-execution is a function of the committed inputs and nothing
else.
"""

import struct

#: The tag the canonical encoding starts with.
TAG = b"ApertureRound/v1"

#: The length of a hash in the encoding.
HASH_LEN = 32


class RoundInputs:
    """Everything a round's result depends on.

    corpus_root: the corpus's commitment, 32 bytes.
    seed: the round's seed, 32 bytes.
    incumbent_root: the model the round starts from, 32 bytes. Its profile is
        the round's profile, so the verifier runs the right arithmetic.
    lr_q16, beta1_q16, beta2_q16, eps_q16: the optimizer's constants, fixed
        point.
    repetitions: how many times the round's steps are repeated.
    margin_q16: the significance margin, fixed point.
    """

    def __init__(self, corpus_root, seed, incumbent_root,
                 lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions, margin_q16):
        self.corpus_root = bytes(corpus_root)
        self.seed = bytes(seed)
        self.incumbent_root = bytes(incumbent_root)
        self.lr_q16 = int(lr_q16)
        self.beta1_q16 = int(beta1_q16)
        self.beta2_q16 = int(beta2_q16)
        self.eps_q16 = int(eps_q16)
        self.repetitions = int(repetitions)
        self.margin_q16 = int(margin_q16)

    def encode(self):
        """The canonical encoding: the bytes the commitment is a hash of.

        Every field is fixed width, so the encoding has exactly one reading.
        """
        for name in ("corpus_root", "seed", "incumbent_root"):
            value = getattr(self, name)
            if len(value) != HASH_LEN:
                raise ValueError("%s must be %d bytes" % (name, HASH_LEN))
        if self.repetitions <= 0:
            raise ValueError("a round has to repeat its steps at least once")
        return (TAG
                + self.corpus_root
                + self.seed
                + self.incumbent_root
                + struct.pack("<qqqq", self.lr_q16, self.beta1_q16, self.beta2_q16, self.eps_q16)
                + struct.pack("<I", self.repetitions)
                + struct.pack("<q", self.margin_q16))

    def commitment(self):
        """The commitment: BLAKE3 of the canonical encoding.

        The blake3 module is imported here rather than at the top, so that
        importing this module - which the functional tests do, on a Python
        that has no blake3 - does not need it. Only computing a commitment
        does.
        """
        from blake3 import blake3
        return blake3(self.encode()).digest()

    def __eq__(self, other):
        return isinstance(other, RoundInputs) and self.encode() == other.encode()

    def __repr__(self):
        return ("RoundInputs(corpus_root=%s..., seed=%s..., incumbent_root=%s..., "
                "lr_q16=%d, beta1_q16=%d, beta2_q16=%d, eps_q16=%d, repetitions=%d, margin_q16=%d)" % (
                    self.corpus_root[:8].hex(), self.seed[:8].hex(), self.incumbent_root[:8].hex(),
                    self.lr_q16, self.beta1_q16, self.beta2_q16, self.eps_q16,
                    self.repetitions, self.margin_q16))
