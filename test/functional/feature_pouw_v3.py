#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""ApertureMatMul v3: proof of useful work by model training.

doc/pouw-v3.md. With -powv3height, regtest runs the built-in tiny decoder
model over the built-in tiny corpus:

- from the activation height every header carries the epoch's spec and a
  ticket over the model's activation panel, and every block carries the
  batch of corpus sequences the miner computed over;
- the panel is recomputed by the node from the training's forward pass over
  the batch, so a miner that fabricates a panel produces a block the node
  refuses - which is the anti-Pearl check;
- the batch is the window the height gives, so the miner does not choose the
  data it computes over;
- an independent Python miner computes the same ticket hash over the real
  panel, and a block it mines over a fabricated panel is refused.
"""

import struct

from test_framework import aperture_matmulpow_v3 as v3
from test_framework.blocktools import add_witness_commitment, create_block, create_coinbase
from test_framework.messages import CBlockHeader, CTxOut, FromHex
from test_framework.script import CScript, OP_RETURN
from test_framework.test_framework import BitcoinTestFramework
from test_framework.util import assert_equal

ACTIVATION = 105
RANK = 8

# The epoch's spec, as the chain's parameters have it (src/chainparams.cpp).
CORPUS_ROOT = bytes.fromhex("a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c")
WEIGHTS_ROOT = bytes.fromhex("7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6")
SEED = bytes.fromhex("57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee")
CORPUS_LEN = 8
BATCH_SIZE = 2
LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1

# The built-in corpus: eight sequences of nine tokens (src/model/round.cpp).
SEQUENCES = [list(range(1 + 9 * s, 10 + 9 * s)) for s in range(8)]

# The epoch's pipeline: the built-in tiny decoder has two layers, so two
# stages are one layer each, and the heights alternate between them. The
# walk is in the spec, so the block's stage is not the miner's choice.
STAGE_ORDER = (0, 1)
LAYERS = 2
OPS_PER_LAYER = 7

SPEC_ROOT = v3.spec_commitment(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                               LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, STAGE_ORDER)


def stage_plan():
    """The epoch's plan: the balanced split of the model's layers."""
    return v3.plan_stages(LAYERS, len(STAGE_ORDER))


def first_op_of_stage(index):
    """The first weight matmul of a stage, so the block can publish its panel."""
    return stage_plan()[index][0] * OPS_PER_LAYER


def batch_script(entries):
    """The batch's output script: OP_RETURN "APBW" <the batch's encoding>.

    The encoding's tag is the script's own push, so the body is the
    encoding without it.
    """
    body = v3.batch_encode(entries)
    body = body[len(v3.BATCH_TAG):]
    pushes = [b"APBW"] + [body[k:k + 520] for k in range(0, len(body), 520)]
    return CScript([OP_RETURN] + pushes)


def stage_script(index, input_root, output_root):
    """The stage's output script: OP_RETURN "APST" <the record's encoding>.

    The record's tag is the script's own push, so the body is the encoding
    without it.
    """
    body = v3.stage_record_encode(index, input_root, output_root)[len(v3.STAGE_RECORD_TAG):]
    pushes = [b"APST"] + [body[k:k + 520] for k in range(0, len(body), 520)]
    return CScript([OP_RETURN] + pushes)


def window_batch(height):
    """The batch the height's step gives, with its membership proofs."""
    step = (height - ACTIVATION) // len(STAGE_ORDER)
    base = (step * BATCH_SIZE) % CORPUS_LEN
    entries = []
    for index in v3.batch_window(base, BATCH_SIZE, CORPUS_LEN):
        entries.append((index, SEQUENCES[index], v3.corpus_proof(SEQUENCES, index)))
    return entries


def script_body(script, tag):
    """The pushes after the script's tag, concatenated.

    The body is split into pushes only to keep each under the push limit, so
    the encoding is the concatenation.
    """
    assert script[0] == 0x6a and script[2:6] == tag, script.hex()
    body = b""
    pc = 6
    while pc < len(script):
        op = script[pc]
        pc += 1
        if op < 0x4c:
            n = op
        elif op == 0x4c:
            n = script[pc]
            pc += 1
        elif op == 0x4d:
            n = int.from_bytes(script[pc:pc + 2], "little")
            pc += 2
        else:
            n = int.from_bytes(script[pc:pc + 4], "little")
            pc += 4
        body += script[pc:pc + n]
        pc += n
    return body


def block_batch(node, height):
    """The batch a block carries, as its canonical encoding."""
    blk = node.getblock(node.getblockhash(height), 2)
    out = [o for o in blk["tx"][0]["vout"]
           if bytes.fromhex(o["scriptPubKey"]["hex"])[:6] == b"\x6a\x04APBW"]
    return v3.BATCH_TAG + script_body(bytes.fromhex(out[0]["scriptPubKey"]["hex"]), b"APBW")


def block_stage(node, height):
    """(index, input_root, output_root) a block carries."""
    blk = node.getblock(node.getblockhash(height), 2)
    out = [o for o in blk["tx"][0]["vout"]
           if bytes.fromhex(o["scriptPubKey"]["hex"])[:6] == b"\x6a\x04APST"]
    record = v3.STAGE_RECORD_TAG + script_body(bytes.fromhex(out[0]["scriptPubKey"]["hex"]), b"APST")
    index = struct.unpack("<I", record[len(v3.STAGE_RECORD_TAG):][:4])[0]
    return index, record[len(v3.STAGE_RECORD_TAG) + 4:][:32], record[len(v3.STAGE_RECORD_TAG) + 36:]


class PoUWv3Test(BitcoinTestFramework):
    def set_test_params(self):
        self.num_nodes = 2
        self.setup_clean_chain = True
        self.extra_args = [[f"-powv3height={ACTIVATION}"]] * 2

    def skip_test_if_missing_module(self):
        self.skip_if_no_wallet()

    def python_block(self, node, panel, batch=None, op=0, i=0, s=0, stage=None, with_stage=True):
        """A v3 block mined in Python, over the given panel.

        The panel is the model's activation panel when the caller passes the
        real one, and a panel of zeroes otherwise - which is what a
        Pearl-style miner would publish. The stage record's roots are the
        caller's: a block that is meant to fail before the stage check can
        carry anything, and a block that is meant to fail on the roots is
        given the real ones with one byte changed.
        """
        tip = node.getbestblockhash()
        height = node.getblockcount() + 1
        coinbase = create_coinbase(height)
        if batch is None:
            batch = window_batch(height)
        coinbase.vout.append(CTxOut(0, batch_script(batch)))
        if stage is None:
            stage = (v3.stage_index_for_height(height, STAGE_ORDER), b"\x00" * 32, b"\x00" * 32)
        if with_stage:
            coinbase.vout.append(CTxOut(0, stage_script(*stage)))
        coinbase.rehash()
        block = create_block(int(tip, 16), coinbase, node.getblock(tip)["mediantime"] + 1, version=0x20000000)
        # The v3 flag, so the node expects the v3 header extension.
        block.nVersion |= CBlockHeader.VERSION_POWV3
        add_witness_commitment(block)
        block.hashMerkleRoot = block.calc_merkle_root()

        op_desc = v3.tiny_decoder_op(op)
        target = v3.target_from_bits(block.nBits)
        while True:
            header80 = struct.pack("<i", block.nVersion) + block.hashPrevBlock.to_bytes(32, "little") + \
                block.hashMerkleRoot.to_bytes(32, "little") + struct.pack("<III", block.nTime, block.nBits, block.nNonce)
            sigma = v3.seed(header80, SPEC_ROOT)
            for j in range(op_desc[1] // RANK):
                if v3.ticket_pow(sigma, RANK, op, op_desc, i, j, s, panel) <= target:
                    block.powv3 = v3.ser_extension(SPEC_ROOT, op, i, j, s, panel)
                    block.rehash()
                    return block
            block.nNonce += 1

    def run_test(self):
        n0, n1 = self.nodes
        addr = n0.getnewaddress()

        self.log.info("Before activation: v1 headers")
        n0.generatetoaddress(ACTIVATION - 1, addr)
        self.sync_blocks()
        hdr = n0.getblockheader(n0.getbestblockhash())
        assert "powv3" not in hdr and not hdr["version"] & 0x100

        self.log.info("From the activation height every header carries the epoch's spec and a ticket")
        n0.generatetoaddress(2, addr)
        self.sync_blocks()
        hdr = n1.getblockheader(n1.getbestblockhash())
        assert hdr["version"] & 0x100
        # The spec's root is a uint256, so the RPC prints it in the reversed
        # byte order the node uses.
        assert_equal(bytes.fromhex(hdr["powv3"]["spec_root"])[::-1], SPEC_ROOT)
        assert_equal(hdr["powv3"]["panel_bytes"], RANK * RANK)
        assert_equal(hdr["height"], ACTIVATION + 1)

        self.log.info("The block carries the batch the height's window gives")
        block = n0.getblock(n0.getbestblockhash(), 2)
        outputs = [o for o in block["tx"][0]["vout"] if bytes.fromhex(o["scriptPubKey"]["hex"])[:6] == b"\x6a\x04APBW"]
        assert_equal(len(outputs), 1)
        # The script is OP_RETURN "APBW" <the batch's encoding, in pushes>,
        # and the encoding's own tag is the script's tag, so the script's
        # body is the encoding without it.
        script = bytes.fromhex(outputs[0]["scriptPubKey"]["hex"])
        assert_equal(script[:6], b"\x6a\x04APBW")
        body = script[6:]
        # The body is a push: the length prefix, then the bytes.
        assert_equal(body[0], 0x4d)  # OP_PUSHDATA2
        assert_equal(int.from_bytes(body[1:3], "little"), len(body) - 3)
        assert_equal(v3.BATCH_TAG + body[3:], v3.batch_encode(window_batch(ACTIVATION + 1)))

        self.log.info("The block carries the stage the height demands")
        block = n0.getblock(n0.getbestblockhash(), 2)
        outputs = [o for o in block["tx"][0]["vout"]
                   if bytes.fromhex(o["scriptPubKey"]["hex"])[:6] == b"\x6a\x04APST"]
        assert_equal(len(outputs), 1)
        # The script is OP_RETURN "APST" <the record's encoding, in pushes>,
        # and the record's own tag is the script's tag.
        script = bytes.fromhex(outputs[0]["scriptPubKey"]["hex"])
        assert_equal(script[:6], b"\x6a\x04APST")
        body = script[6:]
        assert_equal(body[0], 0x44)  # a 68-byte push: the index and two roots
        assert_equal(len(body), 1 + 4 + 32 + 32)
        record = v3.STAGE_RECORD_TAG + body[1:]
        stage_index = struct.unpack("<I", record[len(v3.STAGE_RECORD_TAG):][:4])[0]
        stage_in = record[len(v3.STAGE_RECORD_TAG) + 4:][:32]
        stage_out = record[len(v3.STAGE_RECORD_TAG) + 36:]
        assert_equal(record, v3.stage_record_encode(stage_index, stage_in, stage_out))
        assert_equal(stage_index, v3.stage_index_for_height(block["height"], STAGE_ORDER))
        assert stage_in != stage_out, "a stage's input and output differ"

        self.log.info("A step's stages share the batch and chain their boundaries")
        # The unit of work is a step: the two blocks at ACTIVATION and
        # ACTIVATION + 1 are the two stages of step 0. They are slices of one
        # forward pass, so they train on the same batch, and the hand-off is a
        # commitment: stage 0's output root is stage 1's input root.
        assert_equal(block_batch(n0, ACTIVATION), block_batch(n0, ACTIVATION + 1))
        by_index = {block_stage(n0, h)[0]: block_stage(n0, h) for h in (ACTIVATION, ACTIVATION + 1)}
        assert_equal(sorted(by_index), [0, 1])
        assert_equal(by_index[0][2], by_index[1][1])

        self.log.info("The block template names the next block's stage")
        # An external miner gets the stage record from getblocktemplate and
        # has to carry it in the coinbase; the block it mines must then be
        # the template's.
        next_height = n0.getblockcount() + 1
        tmpl = n0.getblocktemplate({"rules": ["segwit"]})
        assert_equal(bytes.fromhex(tmpl["powv3"]["spec_root"]), SPEC_ROOT)
        assert_equal(tmpl["powv3"]["batch"], [ids for _, ids, _ in window_batch(next_height)])
        tmpl_stage = tmpl["powv3"]["stage"]
        assert_equal(tmpl_stage["index"], v3.stage_index_for_height(next_height, STAGE_ORDER))
        n0.generatetoaddress(1, addr)
        self.sync_blocks()
        mined = block_stage(n0, next_height)
        assert_equal(mined[0], tmpl_stage["index"])
        assert_equal(mined[1].hex(), tmpl_stage["input_root"])
        assert_equal(mined[2].hex(), tmpl_stage["output_root"])

        self.log.info("A block that publishes the wrong stage is refused")
        # The stage is not the miner's choice, exactly as the batch is not:
        # the height walks the epoch's order, and the block publishes the
        # stage at that offset.
        next_height = n0.getblockcount() + 1
        wanted = v3.stage_index_for_height(next_height, STAGE_ORDER)
        wrong = (wanted + 1) % len(STAGE_ORDER)
        block = self.python_block(n0, [0] * (RANK * RANK),
                                  stage=(wrong, b"\x00" * 32, b"\x00" * 32))
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-stage-index")

        self.log.info("A block with no stage is refused")
        block = self.python_block(n0, [0] * (RANK * RANK), with_stage=False)
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-stage-count")

        self.log.info("A stage claim with a fabricated output root is refused")
        # A real panel and a real batch, so the only wrong thing is the root
        # the block commits to: the node re-runs the forward pass and finds
        # the stage's hand-off is not what the block claims.
        height = n0.getblockcount()
        tip_hash = n0.getbestblockhash()
        header = FromHex(CBlockHeader(), n0.getblockheader(tip_hash, False))
        op, i, j, s = struct.unpack("<4H", header.powv3[32:40])
        panel = [b - 256 if b > 127 else b for b in header.powv3[41:]]
        # The tip's own stage record: the block is re-mined at the same
        # height, so the height's stage is the same, and the roots are the
        # real ones with one byte changed.
        stage_index, stage_in, stage_out = block_stage(n0, height)
        n0.invalidateblock(tip_hash)
        bad_out = bytes([stage_out[0] ^ 1]) + stage_out[1:]
        block = self.python_block(n0, panel, op=op, i=i, s=s, stage=(stage_index, stage_in, bad_out))
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-stage-roots")
        n0.reconsiderblock(tip_hash)
        self.sync_blocks()
        assert_equal(n0.getblockcount(), height)

        self.log.info("Python and C++ compute the same ticket hash over the real panel")
        for h in (ACTIVATION, ACTIVATION + 1):
            bh = n0.getblockhash(h)
            header = FromHex(CBlockHeader(), n0.getblockheader(bh, False))
            root, (op, i, j, s) = header.powv3[:32], struct.unpack("<4H", header.powv3[32:40])
            panel = [b - 256 if b > 127 else b for b in header.powv3[41:]]  # 40 fixed bytes + 1-byte compact size
            assert_equal(root, SPEC_ROOT)
            assert any(panel), "a real forward pass has non-zero activations"
            header80 = header.serialize()[:80]
            pow_py = v3.ticket_pow(v3.seed(header80, root), RANK, op, v3.tiny_decoder_op(op), i, j, s, panel)
            assert_equal("%064x" % pow_py, n0.getblockheader(bh)["powv3"]["pow_hash"])

        self.log.info("A block with a fabricated panel is refused: the panel is recomputed")
        # The ticket is over a panel of zeroes, so the ticket hash is a valid
        # one and the block's proof of work passes - and the node recomputes
        # the panel from the training's forward pass and finds it is not the
        # model's. This is the anti-Pearl check: a miner that never ran the
        # forward pass cannot produce a valid block. The op has to be one of
        # the block's own stage's, or the block is refused for that instead.
        next_height = n0.getblockcount() + 1
        wanted = v3.stage_index_for_height(next_height, STAGE_ORDER)
        block = self.python_block(n0, [0] * (RANK * RANK), op=first_op_of_stage(wanted))
        assert_equal(n0.submitblock(block.serialize().hex()),
                     "bad-powv3-panel (the panel is not the model's activation panel for this batch)")

        self.log.info("A ticket over another stage's op is refused")
        # The worker holds its stage's weights, so a panel from outside its
        # range is work it did not do - even before the panel is checked.
        other = (wanted + 1) % len(STAGE_ORDER)
        block = self.python_block(n0, [0] * (RANK * RANK), op=first_op_of_stage(other))
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-stage-op")

        self.log.info("A block whose batch is not the height's window is refused")
        block = self.python_block(n0, [0] * (RANK * RANK), batch=window_batch(ACTIVATION + 4))
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-window")

        self.log.info("A v1 header after activation is refused")
        block = create_block(int(n0.getbestblockhash(), 16), create_coinbase(n0.getblockcount() + 1),
                             n0.getblock(n0.getbestblockhash())["mediantime"] + 1, version=0x20000000)
        block.solve()
        assert_equal(n0.submitblock(block.serialize().hex()), "bad-powv3-version")


if __name__ == '__main__':
    PoUWv3Test().main()
