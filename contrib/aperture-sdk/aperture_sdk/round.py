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

#: The tag of the commit's marker.
COMMIT_TAG = b"APSC"

#: The tag of the corpus's canonical encoding.
CORPUS_TAG = b"ApertureCorpus/v1"

#: The tag of the result's commitment.
RESULT_TAG = b"ApertureResult/v1"

#: The length of a hash in the encoding.
HASH_LEN = 32

#: The opcode of OP_RETURN.
OP_RETURN = 0x6A


class RoundInputs:
    """Everything a round's result depends on.

    corpus_root: the corpus's commitment, 32 bytes.
    seed: the round's seed, 32 bytes.
    incumbent_root: the model the round starts from, 32 bytes. Its profile is
        the round's profile, so the verifier runs the right arithmetic.
    incumbent_result: the incumbent's provenance, 32 bytes: the result
        commitment of the round that produced the incumbent, or all zeroes
        for the chain's first model, which no round produced. The root says
        which weights the round starts from; this says where they came from.
    lr_q16, beta1_q16, beta2_q16, eps_q16: the optimizer's constants, fixed
        point.
    repetitions: how many times the round's steps are repeated.
    margin_q16: the significance margin, fixed point.
    """

    def __init__(self, corpus_root, seed, incumbent_root, incumbent_result,
                 lr_q16, beta1_q16, beta2_q16, eps_q16, repetitions, margin_q16):
        self.corpus_root = bytes(corpus_root)
        self.seed = bytes(seed)
        self.incumbent_root = bytes(incumbent_root)
        self.incumbent_result = bytes(incumbent_result)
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
        for name in ("corpus_root", "seed", "incumbent_root", "incumbent_result"):
            value = getattr(self, name)
            if len(value) != HASH_LEN:
                raise ValueError("%s must be %d bytes" % (name, HASH_LEN))
        if self.repetitions <= 0:
            raise ValueError("a round has to repeat its steps at least once")
        return (TAG
                + self.corpus_root
                + self.seed
                + self.incumbent_root
                + self.incumbent_result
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
                "incumbent_result=%s..., lr_q16=%d, beta1_q16=%d, beta2_q16=%d, eps_q16=%d, "
                "repetitions=%d, margin_q16=%d)" % (
                    self.corpus_root[:8].hex(), self.seed[:8].hex(), self.incumbent_root[:8].hex(),
                    self.incumbent_result[:8].hex(),
                    self.lr_q16, self.beta1_q16, self.beta2_q16, self.eps_q16,
                    self.repetitions, self.margin_q16))


CORPUS_LEAF_TAG = b"ApertureCorpusLeaf/v1"
CORPUS_NODE_TAG = b"ApertureCorpusNode/v1"


def _corpus_leaf(sequence):
    """The leaf hash of one sequence: the tag, the length and the token ids."""
    from blake3 import blake3
    h = blake3()
    h.update(CORPUS_LEAF_TAG)
    h.update(struct.pack("<I", len(sequence)))
    for tid in sequence:
        h.update(struct.pack("<I", int(tid)))
    return h.digest()


def _corpus_node(left, right):
    """The hash of a pair of nodes."""
    from blake3 import blake3
    h = blake3()
    h.update(CORPUS_NODE_TAG)
    h.update(left)
    h.update(right)
    return h.digest()


def _corpus_root(leaves):
    """The Merkle root over the leaves."""
    from blake3 import blake3
    if not leaves:
        return bytes(32)
    level = list(leaves)
    while len(level) > 1:
        level = [_corpus_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
    return level[0]


class Corpus:
    """A round's corpus: the sequences the round trains on.

    The corpus is off chain - it is content addressed by its commitment, and
    a verifier fetches it by that root and checks the hash - so the corpus's
    canonical encoding is what makes its commitment mean something. It is a
    list of token sequences, and every field is fixed width, so the encoding
    has exactly one reading.

    The encoding is "ApertureCorpus/v1" || the count (u32 LE) || for each
    sequence: the length (u32 LE) || the token ids (u32 LE each).
    """

    def __init__(self, sequences):
        self.sequences = [[int(t) for t in s] for s in sequences]

    def encode(self):
        out = bytearray(CORPUS_TAG)
        out += struct.pack("<I", len(self.sequences))
        for s in self.sequences:
            out += struct.pack("<I", len(s))
            for t in s:
                out += struct.pack("<I", t)
        return bytes(out)

    def commitment(self):
        """The commitment: the Merkle root over the sequences.

        The tree is padded to a power of two with the zero hash, so the
        shape of the tree - and so which side of each pair a leaf sits on -
        follows from the leaf's index and the length of the proof.
        """
        return _corpus_root(self._leaves())

    def _leaves(self):
        """The leaves of the corpus's tree: one per sequence, padded."""
        leaves = [_corpus_leaf(s) for s in self.sequences]
        size = 1
        while size < len(leaves):
            size <<= 1
        leaves.extend([bytes(32)] * (size - len(leaves)))
        return leaves

    def proof(self, index):
        """The membership proof of one sequence: the sibling hash at each
        level, from the leaf's own level upwards."""
        if index >= len(self.sequences):
            return []
        level = self._leaves()
        pos = index
        proof = []
        while len(level) > 1:
            parent = pos // 2
            sibling = parent * 2 + 1 if pos % 2 == 0 else parent * 2
            proof.append(level[sibling])
            level = [_corpus_node(level[i], level[i + 1]) for i in range(0, len(level), 2)]
            pos = parent
        return proof

    @staticmethod
    def verify(root, index, sequence, proof):
        """Whether a sequence is in the corpus, given the root and the proof."""
        if len(root) != 32:
            return False
        if any(len(p) != 32 for p in proof):
            return False
        node = _corpus_leaf(sequence)
        for level, sibling in enumerate(proof):
            left = (index >> level) & 1 == 0
            node = _corpus_node(node, sibling) if left else _corpus_node(sibling, node)
        return node == root

    def __eq__(self, other):
        return isinstance(other, Corpus) and self.encode() == other.encode()

    def __repr__(self):
        return "Corpus(%d sequences)" % len(self.sequences)


#: The tag of a committee attestation's canonical encoding.
ATTESTATION_TAG = b"ApertureAttestation/v3"


class Attestation:
    """What every committee member signs to settle a round.

    The committee does not settle by trusting the submitter's summary: each
    sampled evaluator attests to the same small statement - the round, the
    result it accepted, the score it measured and the held-out set the score
    was on - and the settlement is valid when enough distinct members have
    signed it (`doc/autoresearch.md`, `doc/research-market.md`).

    The score is signed, Q16, because a metric can be negative and because a
    fixed-point value has to survive the encoding exactly. The encoding is
    fixed width, so it has exactly one reading.

    The C++ is `src/research/attestation.{h,cpp}`, and the two implementations
    are checked against the same golden bytes.
    """
    def __init__(self, round_id, result_root, score_q16, heldout_hash, seed=bytes(32),
                 submitter_hash=bytes(32), committee_hash=bytes(32)):
        self.round_id = int(round_id)
        self.result_root = bytes(result_root)
        self.score_q16 = int(score_q16)
        self.heldout_hash = bytes(heldout_hash)
        self.seed = bytes(seed)
        #: The payout commitments: BLAKE3 of the submitter's and the committee's scripts.
        self.submitter_hash = bytes(submitter_hash)
        self.committee_hash = bytes(committee_hash)
        for v in (self.result_root, self.heldout_hash, self.seed, self.submitter_hash, self.committee_hash):
            if len(v) != HASH_LEN:
                raise ValueError("the roots and the seed must be %d bytes" % HASH_LEN)

    def encode(self):
        """The canonical encoding: the tag, then every field, fixed width."""
        return (ATTESTATION_TAG
                + struct.pack("<Q", self.round_id)
                + self.result_root
                + struct.pack("<q", self.score_q16)
                + self.heldout_hash
                + self.seed
                + self.submitter_hash
                + self.committee_hash)

    def commitment(self):
        """The commitment the members sign: BLAKE3 of the encoding."""
        from blake3 import blake3
        return blake3(self.encode()).digest()

    def __repr__(self):
        return "Attestation(round_id=%d, result_root=%s..., score_q16=%d, heldout_hash=%s..., seed=%s...)" % (
            self.round_id, self.result_root[:8].hex(), self.score_q16, self.heldout_hash[:8].hex(),
            self.seed[:8].hex())


class RoundCommit:
    """A round's commit: what the submitter puts on chain.

    The commit transaction carries `OP_RETURN "APSC" <round_id> <commitment>`,
    where the commitment is the round's inputs' commitment. A submitter that
    changes any of the inputs after the commit has a commitment that no
    longer matches, and the round is dropped at the reveal.

    The round id is the round's number in its family, not a hash: the family
    is a chain parameter and the round is the family's n-th round, so a
    reader can tell which round a commit is for without looking anything up.
    """

    def __init__(self, round_id, inputs_commitment, family=0):
        self.round_id = int(round_id)
        self.inputs_commitment = bytes(inputs_commitment)
        self.family = int(family)
        if len(self.inputs_commitment) != HASH_LEN:
            raise ValueError("the inputs' commitment must be %d bytes" % HASH_LEN)
        if self.round_id < 0 or self.round_id >= 1 << 64:
            raise ValueError("the round id does not fit in 64 bits")

    def marker_script(self):
        """The marker, as the script of the commit's output.

        Everything after the OP_RETURN is a push, so the output is provably
        unspendable - an output that is not provably unspendable can be
        spent to get the commitment back into the chain's data, which would
        make the commit meaningless.
        """
        return (bytes([OP_RETURN, len(COMMIT_TAG)]) + COMMIT_TAG
                + bytes([8]) + struct.pack("<Q", self.round_id)
                + bytes([4]) + struct.pack("<I", self.family)
                + bytes([HASH_LEN]) + self.inputs_commitment)

    def __repr__(self):
        return "RoundCommit(round_id=%d, inputs_commitment=%s...)" % (
            self.round_id, self.inputs_commitment[:8].hex())


#: The tag of the settlement's marker.
SETTLEMENT_TAG = b"APSS"


def _push(data):
    """A script push: the length for a short one, PUSHDATA1 for 76..255."""
    if len(data) < 0x4c:
        return bytes([len(data)]) + data
    assert len(data) <= 0xff
    return bytes([0x4c, len(data)]) + data


def settlement_script(family, attestation, sigs=(), submitter=b"", committee=b""):
    """The settlement's marker: `OP_RETURN "APSS" <family u32 LE> <attestation> <count> <sig>...`.

    Everything after the OP_RETURN is a push, so the output is provably
    unspendable and the statement cannot be spent back into the chain's data.
    The signatures are the committee's, over the attestation's commitment; the
    signers are not named, because the committee is drawn from the registry.
    The C++ is `research::MakeSettlementScript` (src/research/settlement.cpp).
    """
    out = (bytes([OP_RETURN]) + _push(SETTLEMENT_TAG)
           + _push(struct.pack("<I", int(family)))
           + _push(attestation.encode())
           + _push(bytes([len(sigs)])))
    for sig in sigs:
        out += _push(bytes(sig))
    out += _push(bytes(submitter))
    out += _push(bytes(committee))
    return out


def parse_settlement(script):
    """Read a settlement marker. Returns (family, Attestation, signatures), or None.

    Exactly one reading: the tag, the family, the attestation, the signatures,
    and nothing else. A trailing byte is a second reading, so it is refused.
    """
    script = bytes(script)
    if not script or script[0] != OP_RETURN:
        return None
    off = 1

    def read_push():
        nonlocal off
        if off >= len(script):
            raise ValueError("truncated")
        n = script[off]
        off += 1
        if n == 0x4c:
            n = script[off]
            off += 1
        elif n > 0x4c:
            raise ValueError("bad push")
        data = script[off:off + n]
        if len(data) != n:
            raise ValueError("truncated")
        off += n
        return data

    try:
        if read_push() != SETTLEMENT_TAG:
            return None
        family = struct.unpack("<I", read_push())[0]
        raw = read_push()
        count = read_push()[0]
        sigs = [read_push() for _ in range(count)]
        submitter = read_push()
        committee = read_push()
    except (ValueError, IndexError, struct.error):
        return None
    if off != len(script) or len(raw) != len(ATTESTATION_TAG) + 8 + HASH_LEN + 8 + HASH_LEN + HASH_LEN + 2 * HASH_LEN:
        return None
    if raw[:len(ATTESTATION_TAG)] != ATTESTATION_TAG:
        return None
    p = len(ATTESTATION_TAG)
    round_id = struct.unpack_from("<Q", raw, p)[0]; p += 8
    result_root = raw[p:p + HASH_LEN]; p += HASH_LEN
    score = struct.unpack_from("<q", raw, p)[0]; p += 8
    heldout = raw[p:p + HASH_LEN]; p += HASH_LEN
    seed = raw[p:p + HASH_LEN]; p += HASH_LEN
    submitter_hash = raw[p:p + HASH_LEN]; p += HASH_LEN
    committee_hash = raw[p:p + HASH_LEN]
    att = Attestation(round_id, result_root, score, heldout, seed, submitter_hash, committee_hash)
    if att.encode() != raw:
        return None
    if any(len(sig) != 64 for sig in sigs):
        return None
    return family, att, sigs, submitter, committee


#: The tag of an evaluator's registration marker.
EVALUATOR_TAG = b"APEV"


def evaluator_registration_script(key, classes, bond_vout, owner):
    """An evaluator's registration: `OP_RETURN "APEV" <key> <classes> <bond vout> <owner>`.

    Provably unspendable. The bond is the registration transaction's output at
    `bond_vout` (a P2WSH over OP_TRUE, so the chain's rule is the authority
    over it), and `owner` is the script the bond returns to. The C++ is
    `research::MakeRegistrationScript` (src/research/evaluator.cpp).
    """
    return (bytes([OP_RETURN]) + _push(EVALUATOR_TAG)
            + _push(bytes(key))
            + _push(struct.pack("<H", int(classes)))
            + _push(struct.pack("<H", int(bond_vout)))
            + _push(bytes(owner)))


def parse_evaluator_registration(script):
    """Read a registration marker. Returns (key, classes, bond_vout), or None."""
    script = bytes(script)
    if not script or script[0] != OP_RETURN:
        return None
    off = 1

    def read_push():
        nonlocal off
        if off >= len(script):
            raise ValueError("truncated")
        n = script[off]
        off += 1
        if n == 0x4c:
            n = script[off]
            off += 1
        elif n > 0x4c:
            raise ValueError("bad push")
        data = script[off:off + n]
        if len(data) != n:
            raise ValueError("truncated")
        off += n
        return data

    try:
        if read_push() != EVALUATOR_TAG:
            return None
        key = read_push()
        classes = struct.unpack("<H", read_push())[0]
        bond_vout = struct.unpack("<H", read_push())[0]
        owner = read_push()
    except (ValueError, struct.error):
        return None
    if off != len(script) or len(key) != 32 or not owner:
        return None
    return key, classes, bond_vout, owner


#: The tag of a slash's evidence marker.
SLASH_TAG = b"APSL"


def slash_script(att_a, sig_a, att_b, sig_b):
    """The evidence of equivocation: two conflicting attestations, both signed.

    `OP_RETURN "APSL" <att a> <sig a> <att b> <sig b>`. The chain checks that
    the two attestations are for one round, differ, and carry the bond
    holder's signatures; the marker itself is unspendable, and its value (if
    any) is burned.
    """
    return (bytes([OP_RETURN]) + _push(SLASH_TAG)
            + _push(att_a.encode()) + _push(bytes(sig_a))
            + _push(att_b.encode()) + _push(bytes(sig_b)))


#: The tag of the committee's draw.
COMMITTEE_TAG = b"ApertureCommittee/v1"


def _draw(seed, counter):
    """One 64-bit draw of the committee's stream: BLAKE3(tag || seed || counter)."""
    from blake3 import blake3
    return int.from_bytes(blake3(COMMITTEE_TAG + bytes(seed) + struct.pack("<I", counter)).digest()[:8], "little")


def sample_committee(seed, bonds, k):
    """Draw `k` distinct indices, weighted by bond (src/research/attestation.cpp).

    The slot method: an index's bond in whole units is its slot count, a slot
    is drawn uniformly from the seed's stream, and a repeated owner is
    redrawn. The result is sorted, so the committee is one set rather than one
    sequence, and the two implementations (this one and the node's) have to
    agree on it or two nodes would disagree about who the committee is.
    """
    chosen = []
    eligible = []
    total = 0
    for i, bond in enumerate(bonds):
        if bond == 0:
            continue
        eligible.append(i)
        total += bond
    if k >= len(eligible):
        return eligible
    taken = [False] * len(bonds)
    counter = 0
    max_draws = 64 * k + 64
    draws = 0
    while len(chosen) < k and draws < max_draws:
        slot = _draw(seed, counter) % total
        counter += 1
        draws += 1
        upto = 0
        for i in eligible:
            upto += bonds[i]
            if slot < upto:
                if not taken[i]:
                    taken[i] = True
                    chosen.append(i)
                break
    for i in eligible:
        if len(chosen) >= k:
            break
        if not taken[i]:
            taken[i] = True
            chosen.append(i)
    chosen.sort()
    return chosen


#: The tags of a dispute's marker and a resolution's.
DISPUTE_TAG = b"APSD"
RESOLUTION_TAG = b"APSR"


def make_dispute_script(round_id, bond_vout):
    """A dispute: `OP_RETURN "APSD" <round id u64> <bond vout u16>`."""
    return (bytes([OP_RETURN]) + _push(DISPUTE_TAG)
            + _push(struct.pack("<Q", int(round_id)))
            + _push(struct.pack("<H", int(bond_vout))))


def make_resolution_script(round_id, attestation, sigs=()):
    """A resolution: `OP_RETURN "APSR" <round id u64> <attestation> <count> <sig>...`."""
    out = (bytes([OP_RETURN]) + _push(RESOLUTION_TAG)
           + _push(struct.pack("<Q", int(round_id)))
           + _push(attestation.encode())
           + _push(bytes([len(sigs)])))
    for sig in sigs:
        out += _push(bytes(sig))
    return out


def find_commits(output_scripts):
    """The round's commits in one transaction.

    A transaction may carry more than one commit - a submitter with several
    rounds open, or someone padding - so they are collected in the order the
    outputs appear, which is the order the chain saw them.
    """
    out = []
    for script in output_scripts:
        script = bytes(script)
        if (len(script) == 1 + 1 + 4 + 1 + 8 + 1 + 4 + 1 + 32 and script[0] == 0x6A and script[1] == 4
                and script[2:6] == COMMIT_TAG and script[6] == 8 and script[15] == 4 and script[20] == 32):
            out.append(RoundCommit(int.from_bytes(script[7:15], "little"), script[21:],
                                   int.from_bytes(script[16:20], "little")))
    return out


def commit_transaction(commit, outpoint, spent_output, owner_privkey, tweak, destination, fee):
    """The commit transaction: the marker, and the change.

    The marker is a zero-value output - it carries the commitment, and
    nothing else - and the rest of the value goes back to the submitter.
    The anti-spam fee is what is left over.

    `commit` is the RoundCommit whose marker the transaction carries, and
    `outpoint` and `spent_output` are the output being spent - a taproot
    output of `owner_privkey`, which signs the transaction. `tweak` is the
    taproot tweak of that output, and `destination` is the script the
    change goes to.

    The signature is made with the *tweaked* key: a taproot key path is
    verified against the output key, not against the internal one.
    """
    from test_framework.key import sign_schnorr, tweak_add_privkey
    from test_framework.messages import COutPoint, CTransaction, CTxIn, CTxInWitness, CTxOut
    from test_framework.script import CScript, TaprootSignatureHash

    tx = CTransaction()
    tx.nVersion = 2
    tx.vin = [CTxIn(COutPoint(int(outpoint[0], 16), int(outpoint[1])))]
    tx.vout = [
        CTxOut(0, CScript(commit.marker_script())),
        CTxOut(spent_output.nValue - fee, CScript(destination)),
    ]
    sighash = TaprootSignatureHash(tx, [spent_output], 0, 0)
    tx.wit.vtxinwit = [CTxInWitness()]
    tweaked = tweak_add_privkey(owner_privkey, tweak)
    tx.wit.vtxinwit[0].scriptWitness.stack = [sign_schnorr(tweaked, sighash)]
    tx.rehash()
    return tx


def result_commitment(inputs_commitment, result_root):
    """A round's result commitment: the weights, bound to the inputs.

    The result root is the weights' hash; the commitment the market settles
    on is a hash of that root together with the round's inputs' commitment,
    so a result cannot be carried over from another round - the weights
    would have to be reproduced from those other inputs, and the binding
    says which ones.

    BLAKE3("ApertureResult/v1" || the inputs' commitment || the result root).
    """
    from blake3 import blake3
    h = blake3()
    h.update(RESULT_TAG)
    h.update(bytes(inputs_commitment))
    h.update(bytes(result_root))
    return h.digest()


def hash_weights(profile, q, exps, rows, cols):
    """The hash of a round's result: the weights the round produced.

    BLAKE3("ApertureWeights/v1" || the profile || the rows || the columns ||
    the per-row scale exponents || the int8 weights).
    """
    from blake3 import blake3
    h = blake3()
    h.update(b"ApertureWeights/v1")
    h.update(struct.pack("<I", len(profile)))
    h.update(profile.encode())
    h.update(struct.pack("<II", rows, cols))
    for e in exps:
        h.update(struct.pack("<q", int(e)))
    for v in q:
        h.update(struct.pack("<b", int(v)))
    return h.digest()


def hash_round_weights(profile, matrices):
    """The hash of a round's whole result: every matrix the round trained.

    A round's result is a model, not one matrix, so the hash covers the
    whole set: the profile, then each matrix's name, shape, scale exponents
    and values, in the order the matrices are given. The order is the
    caller's, and it has to be the same on both sides - the names are in the
    hash, so a reordering changes the hash rather than going unnoticed.

    `matrices` is a list of (name, rows, cols, exps, q).
    """
    from blake3 import blake3
    h = blake3()
    h.update(b"ApertureRoundWeights/v1")
    h.update(struct.pack("<I", len(profile)))
    h.update(profile.encode())
    h.update(struct.pack("<I", len(matrices)))
    for name, rows, cols, exps, q in matrices:
        name = name.encode()
        h.update(struct.pack("<I", len(name)))
        h.update(name)
        h.update(struct.pack("<II", rows, cols))
        for e in exps:
            h.update(struct.pack("<q", int(e)))
        for v in q:
            h.update(struct.pack("<b", int(v)))
    return h.digest()
