#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software License, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The proof of work's spec and batch (doc/pouw-v3.md).

The spec and the batch are on-chain formats, so the node and the SDK have to
agree on them byte for byte: each is one canonical encoding, and each has
exactly one reading. The golden values come from the node's implementation
(src/test/modelprofile_tests.cpp), and the inputs are written out rather
than generated, so the two implementations cannot disagree about them.

Run: python3 test/test_powv3.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_sdk.powv3 import (PoWSpec, PoWBatch, PoWBatchEntry,  # noqa: E402
                                PoWStage, batch_window, plan_stages,
                                stage_index_for_height)
from aperture_sdk.round import Corpus  # noqa: E402
from aperture_model import apm  # noqa: E402
from aperture_model.powv3 import (batch_boundaries, batch_trace, panel,  # noqa: E402
                                  panel_matches)
from aperture_model.qwen3 import IntModel, tiny_decoder_model, tiny_hybrid_model  # noqa: E402
from aperture_model.stage import split_stages  # noqa: E402

# The golden values, from the node's implementation
# (src/test/modelprofile_tests.cpp).
CORPUS_ROOT = bytes(range(32))
WEIGHTS_ROOT = bytes(range(32, 64))
SEED = bytes(range(64, 96))
CORPUS_LEN = 8
BATCH_SIZE = 2
LR_Q16 = 4096
BETA1_Q16 = 58982
BETA2_Q16 = 58982
EPS_Q16 = 1
GOLDEN_SPEC_COMMITMENT = "dcc40b7dcca2e19fb4909110fba05ca3a8c87127ac71944b48381fe502c3a8e3"

# The corpus the batch's sequences are in: four sequences of five tokens.
SEQUENCES = [
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
]
GOLDEN_CORPUS_ROOT = "427068c0391f0f9b3683262669c9a031d162d819ae6654a32c65fd082cfb7a17"
GOLDEN_BATCH_COMMITMENT = "949ac878455b38dc2185702246f8e9934510cc77efac88265dc5e18e791402e3"

# The panel of a fixed tile of the tiny decoder model's forward pass over the
# batch's two sequences, from the node's implementation
# (src/test/modelprofile_tests.cpp). The two implementations have to reach
# the same bytes, or a node and a miner disagree about what the panel is.
GOLDEN_PANEL = "754d9f0083809e8bf0f7e4ef0d5ebbe34805903a7782a457b4d86da6ef786f42"


def spec():
    return PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                   LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)


def corpus():
    return Corpus(SEQUENCES)


def batch(base=0):
    """The batch of the window at `base`: the corpus's sequences and their proofs."""
    c = corpus()
    entries = []
    for index in batch_window(base, BATCH_SIZE, len(SEQUENCES)):
        entries.append(PoWBatchEntry(index, SEQUENCES[index], c.proof(index)))
    return PoWBatch(entries)


class PoWSpecTest(unittest.TestCase):
    def test_commitment(self):
        s = spec()
        self.assertTrue(s.valid())
        self.assertEqual(s.commitment().hex(), GOLDEN_SPEC_COMMITMENT)

    def test_encoding_is_one_reading(self):
        # Every field is fixed width, so the encoding's length follows from
        # the fields and nothing else can be read into it.
        s = spec()
        self.assertEqual(len(s.encode()), len(b"AperturePoWSpec/v1") + 32 * 3 + 8 + 4 + 8 * 4
                         + 4 + 4 * len(s.stage_order))

    def test_stage_order_is_part_of_the_spec(self):
        # The epoch's pipeline is fixed before any work: the count and the
        # walk. A different walk is a different spec, and an order that is
        # not a permutation of its own indices is not a spec.
        s = spec()
        self.assertTrue(s.valid())
        self.assertEqual(s.stage_order, (0,))
        two = PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                      LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16, stage_order=(1, 0))
        self.assertTrue(two.valid())
        self.assertNotEqual(s.commitment(), two.commitment())
        for bad in [(), (0, 0), (0, 2), (1,)]:
            self.assertFalse(PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                                     LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16,
                                     stage_order=bad).valid())

    def test_plan_stages_covers_the_model(self):
        # The plan is contiguous, balanced, non-empty, starts at 0 and ends at
        # layers: the same rule the node's PlanStages implements.
        for layers in (1, 2, 7):
            for n in (1, 2, 3, 7, 9):
                order = tuple(range(n))
                plan = plan_stages(layers, order)
                if n > layers:
                    # An empty stage has no ticket, so it is not a plan.
                    self.assertEqual(plan, [])
                    continue
                self.assertEqual(len(plan), n)
                self.assertEqual(plan[0][0], 0)
                self.assertEqual(plan[-1][1], layers)
                sizes = []
                for i, (first, last) in enumerate(plan):
                    self.assertLess(first, last)
                    sizes.append(last - first)
                    if i + 1 < n:
                        self.assertEqual(last, plan[i + 1][0])
                self.assertLessEqual(max(sizes) - min(sizes), 1)
        self.assertEqual(plan_stages(4, ()), [])

    def test_stage_index_follows_the_height(self):
        # The heights walk the order cyclically, and the height is the only
        # input, so two nodes agree without an epoch base.
        self.assertEqual(stage_index_for_height(0, [2, 0, 1]), 2)
        self.assertEqual(stage_index_for_height(4, [2, 0, 1]), 0)
        self.assertEqual(stage_index_for_height(-1, [2, 0, 1]), 1)
        self.assertEqual(stage_index_for_height(7, [0]), 0)

    def test_stage_record_has_one_reading(self):
        # The stage a block carries is one fixed-width record, so a body with
        # a trailing byte is not a second reading of the same stage.
        s = PoWStage(3, bytes(range(32)), bytes(range(32, 64)))
        self.assertTrue(s.valid())
        self.assertEqual(PoWStage.decode(s.encode()), s)
        self.assertIsNone(PoWStage.decode(s.encode() + b"\x00"))
        self.assertIsNone(PoWStage.decode(s.encode()[:-1]))
        self.assertIsNone(PoWStage.decode(b"AperturePoWStage/v2" + s.encode()[20:]))

    def test_valid(self):
        self.assertFalse(PoWSpec(b"", WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                                 LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16).valid())
        bad = PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, 0, BATCH_SIZE,
                      LR_Q16, BETA1_Q16, BETA2_Q16, EPS_Q16)
        self.assertFalse(bad.valid())
        bad = PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN, BATCH_SIZE,
                      0, BETA1_Q16, BETA2_Q16, EPS_Q16)
        self.assertFalse(bad.valid())

    def test_commitment_covers_every_field(self):
        s = spec()
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN + 1,
                                                     BATCH_SIZE, LR_Q16, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN,
                                                     BATCH_SIZE + 1, LR_Q16, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())
        self.assertNotEqual(s.commitment(), PoWSpec(CORPUS_ROOT, WEIGHTS_ROOT, SEED, CORPUS_LEN,
                                                     BATCH_SIZE, LR_Q16 + 1, BETA1_Q16, BETA2_Q16,
                                                     EPS_Q16).commitment())


class PoWBatchTest(unittest.TestCase):
    def test_commitment(self):
        b = batch()
        self.assertEqual(b.commitment().hex(), GOLDEN_BATCH_COMMITMENT)

    def test_membership(self):
        c = corpus()
        self.assertEqual(c.commitment().hex(), GOLDEN_CORPUS_ROOT)
        b = batch()
        self.assertTrue(b.verify_membership(c.commitment()))
        # A sequence that is not in the corpus does not verify, even with the
        # proof of a sequence that is.
        forged = PoWBatchEntry(0, [1, 2, 3, 4, 99], b.entries[0].proof)
        self.assertFalse(PoWBatch([forged]).verify_membership(c.commitment()))

    def test_valid(self):
        b = batch()
        self.assertTrue(b.valid(257, len(SEQUENCES)))
        # An id past the vocabulary is refused.
        bad = PoWBatch([PoWBatchEntry(0, [1, 2, 3, 4, 999], b.entries[0].proof)])
        self.assertFalse(bad.valid(257, len(SEQUENCES)))
        # An index past the corpus is refused.
        bad = PoWBatch([PoWBatchEntry(99, [1, 2, 3, 4, 5], b.entries[0].proof)])
        self.assertFalse(bad.valid(257, len(SEQUENCES)))
        # The same sequence twice is refused.
        twice = PoWBatch([b.entries[0], b.entries[0]])
        self.assertFalse(twice.valid(257, len(SEQUENCES)))
        # A sequence too short to train on is refused.
        short = PoWBatch([PoWBatchEntry(0, [1], b.entries[0].proof)])
        self.assertFalse(short.valid(257, len(SEQUENCES)))

    def test_window(self):
        # The window is derived from the height, so the miner does not choose
        # the data. It wraps at the corpus's end.
        self.assertEqual(batch_window(0, 2, 4), [0, 1])
        self.assertEqual(batch_window(3, 2, 4), [3, 0])
        b = batch(0)
        self.assertTrue(b.matches_window(0, 2, len(SEQUENCES)))
        # A different window does not match.
        self.assertFalse(b.matches_window(1, 2, len(SEQUENCES)))
        # Nor does a different count.
        self.assertFalse(b.matches_window(0, 3, len(SEQUENCES)))


class PoWPanelTest(unittest.TestCase):
    """The panel, recomputed from the model's forward pass over the batch.

    The golden values come from the node's implementation
    (src/test/modelprofile_tests.cpp), over the tiny decoder model and the
    same two corpus sequences. The two implementations have to agree byte for
    byte, or a node and a miner disagree about what the panel is.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_decoder.apm")
        tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)
        # The batch: the two corpus sequences, as the node's test has them.
        cls.entries = [[5, 6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19, 20]]

    def test_panel_golden(self):
        trace = batch_trace(self.model, self.entries)
        # The op, the row tile and the K-block of the node's test.
        p = panel(trace, 0, 0, 0, 8)
        self.assertIsNotNone(p)
        self.assertEqual(apm.blake3_hex(p.tobytes()), GOLDEN_PANEL)
        # A different op is a different panel: the o projection consumes the
        # attention output, not the layer's input.
        other = panel(trace, 3, 0, 0, 8)
        self.assertIsNotNone(other)
        self.assertNotEqual(apm.blake3_hex(other.tobytes()), GOLDEN_PANEL)

    def test_panel_is_the_activation(self):
        # The panel is the model's activation: it is the trace's own bytes,
        # cut out of the op's activation.
        trace = batch_trace(self.model, self.entries)
        op, rows, d_in, q = trace[0]
        p = panel(trace, 0, 0, 0, 8)
        for x in range(8):
            self.assertTrue(np.array_equal(p[x, :], q[x, 0:8]))

    def test_panel_matches(self):
        trace = batch_trace(self.model, self.entries)
        p = panel(trace, 0, 0, 0, 8)
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, p.reshape(-1).tolist())
        self.assertTrue(ok, why)
        # A panel that is not the model's is refused, and the reason says so.
        fabricated = p.copy()
        # The bytes are wrapped, so the value stays an int8.
        raw = fabricated.view(np.uint8).reshape(-1)
        raw[0] = (int(raw[0]) + 1) % 256
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, fabricated.reshape(-1).tolist())
        self.assertFalse(ok)
        self.assertTrue(why)
        # And a panel of the wrong size is refused.
        ok, why = panel_matches(self.model, self.entries, 0, 0, 0, 8, p.reshape(-1).tolist()[:-1])
        self.assertFalse(ok)

    def test_tile_outside_the_activation(self):
        # The kernel pads the rows up to a multiple of the rank, so its last
        # tile reaches into the padding. A panel of zeroes is a panel a miner
        # can produce without running the forward pass at all, so such a tile
        # is refused rather than recomputed.
        trace = batch_trace(self.model, self.entries)
        rows = trace[0][1]
        self.assertIsNone(panel(trace, 0, rows // 8, 0, 8))


class PoWBoundaryTest(unittest.TestCase):
    """The boundary commitments of the batch's forward pass, one per stage.

    The C++ twin is PoWBatchForward (src/model/powv3.cpp); the golden values
    are the same pinned ones as the node's test, over the tiny decoder model
    and the same two sequences, so the two implementations have to agree byte
    for byte.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_decoder.apm")
        tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)
        cls.entries = [list(range(1, 10)), list(range(10, 19))]

    def test_boundaries_golden(self):
        layers = self.model.c["num_hidden_layers"]
        trace1, roots1 = batch_boundaries(self.model, self.entries, split_stages(layers, 1))
        self.assertEqual([r.hex() for r in roots1],
                         ["2234989c000d5ffdb21fe61b79b46fb19b79e9c5f3c2a90857672e36aa8cb0cf",
                          "efb08c6003c5113ef919d9bc4189759b42e512cfdf245a780310b38f69c993ba"])
        trace2, roots2 = batch_boundaries(self.model, self.entries, split_stages(layers, 2))
        self.assertEqual([r.hex() for r in roots2],
                         ["2234989c000d5ffdb21fe61b79b46fb19b79e9c5f3c2a90857672e36aa8cb0cf",
                          "133af0492ff59b68c4f66a6be9a4bae778b935e7470779edbecfa0e2e487a3bb",
                          "efb08c6003c5113ef919d9bc4189759b42e512cfdf245a780310b38f69c993ba"])
        # The ends do not depend on the plan: the embedding and the final
        # state. The middle one is the hand-off, which is the whole point.
        self.assertEqual(roots1[0], roots2[0])
        self.assertEqual(roots1[-1], roots2[-1])
        # The boundary trace is the panel trace, so the panel cut from it is
        # the panel cut from batch_trace's.
        plain = batch_trace(self.model, self.entries)
        self.assertEqual(apm.blake3_hex(panel(trace2, 0, 0, 0, 8).tobytes()),
                         apm.blake3_hex(panel(plain, 0, 0, 0, 8).tobytes()))

    def test_plan_must_cover_the_model(self):
        with self.assertRaises(AssertionError):
            batch_boundaries(self.model, self.entries, [(0, 1)])
        with self.assertRaises(AssertionError):
            batch_boundaries(self.model, self.entries, [(0, 1), (1, 1)])


class NoQkNormTest(unittest.TestCase):
    """Llama-shaped attention (the Nanbeige student has none): no per-head
    q/k normalization, and no q_norm/k_norm tensors at all.

    The C++ twin is BuildTinyDecoderModel(1, 0) and the node's test pins the
    same image root and logits hash.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_noqk.apm")
        tiny_decoder_model(cls.path, qk_norm=False)
        cls.model = IntModel(cls.path)

    def test_the_image(self):
        with open(self.path, "rb") as f:
            self.assertEqual(apm.blake3_hex(f.read()),
                             "7127e880275d19d59044c98aa8b8afc47c7b242b17963572eb9f2e9af3a982a5")

    def test_the_forward_and_backward(self):
        self.assertEqual(self.model.c.get("qk_norm"), 0)
        ids = [ord(ch) for ch in "ApertureCoin"] + [self.model.c["eos_token_id"]]
        logits = self.model.logits(ids)
        self.assertEqual(apm.blake3_hex(np.asarray(logits, dtype=np.int64).tobytes()),
                         "6bf96d9325cc949612268991d60c745e9ccffddfb0d89e9f4b8ad020522b7acf")
        # The round path runs without the tensors: 2 layers x 7 + embed + head.
        self.assertEqual(len(self.model.backward(ids, ids[1:] + [0])), 16)


class HybridLayerTest(unittest.TestCase):
    """The hybrid fixture: layer 0 linear attention, layer 1 attention.

    The C++ twin is BuildTinyHybridModel and the node's Layer forward
    (src/model/intmodel.cpp); both tests pin the image's weights root and the
    logits' hash, so the two forwards are compared byte for byte.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny_hybrid.apm")
        tiny_hybrid_model(cls.path)
        cls.model = IntModel(cls.path)

    def test_the_schedule(self):
        self.assertEqual(self.model.c["linear_attention_period"], 2)
        self.assertTrue(self.model.is_linear_layer(0))
        self.assertFalse(self.model.is_linear_layer(1))

    def test_the_image_is_the_nodes(self):
        # The whole file, so a divergence anywhere in the fixture - tensor
        # order, values, header - is a failure, not just a difference the
        # forward happens not to read.
        with open(self.path, "rb") as f:
            self.assertEqual(apm.blake3_hex(f.read()),
                             "a21d0e3411ccac9784717eac4491ab878abc86dfcd65f8597527b4dad97fcadc")

    def test_logits_golden(self):
        ids = [ord(ch) for ch in "ApertureCoin"] + [self.model.c["eos_token_id"]]
        logits = self.model.logits(ids)
        self.assertEqual(apm.blake3_hex(np.asarray(logits, dtype=np.int64).tobytes()),
                         "a84e1a950a50e05d666219af79947ed41ad322ae66d83b12f46f3dd0a1f1dcb6")

    def test_the_round_replays(self):
        # A whole round on the hybrid: the forward, the backward, the gradient
        # quantization and the optimizer. The node's test pins the same root
        # (modelprofile_tests), so the two round implementations are compared
        # end to end. A fresh model: the round trains in place.
        from aperture_model.round import run_round, tiny_corpus
        from aperture_sdk.round import hash_round_weights
        model = IntModel(self.path)
        mats = run_round(model, tiny_corpus(), 4096, 58982, 58982, 1, 1)
        self.assertEqual(hash_round_weights(model.c["profile"], mats).hex(),
                         "6ddcb76f3460faedebd766e8be5c1f7d2021163614995bda9b2c266081dc174c")

    def test_the_backward_is_pinned(self):
        # The hybrid backward, quantized the way the node quantizes it, and
        # hashed with the node's scheme (name, rows, cols, exponents, int8
        # values). The C++ twin pins the same hashes.
        ids = [ord(ch) for ch in "ApertureCoin"] + [self.model.c["eos_token_id"]]
        grads = self.model.backward(ids, ids[1:] + [0])

        def gh(name):
            q, e = grads[name]
            q = np.asarray(q, dtype=np.int8)
            rows, cols = q.shape
            buf = (name.encode() + np.array([rows, cols], dtype="<i8").tobytes()
                   + np.asarray(e, dtype="<i8").tobytes() + q.tobytes())
            return apm.blake3_hex(buf)

        self.assertEqual(gh("layers.0.q_proj"),
                         "847af732162856f6ef20147ff1e3ffb40002821519f5a7d457a5d814901a5346")
        self.assertEqual(gh("layers.0.o_proj"),
                         "2a16493be765ad4c0ef43b4738e800ec828b7f4e2295b9ebecab3c51dcb59190")
        self.assertEqual(gh("layers.0.b_proj"),
                         "cae8aa43fb8962865806035fb10b509c070e3c9253f4c25897cf3ec4604486dc")
        self.assertEqual(gh("layers.0.down_proj"),
                         "ea00a805ca9c5f6b266d67650802d59a9df378a646788e89836a34b7cd580c8a")
        self.assertEqual(gh("layers.1.q_proj"),
                         "1641394915384e878dcf7398fc8760a1977c49c3068cb34d7fcf4f729b003cfd")
        self.assertEqual(gh("lm_head"),
                         "f95a1f214c5b3b441955c3159e4cad3b8c12cbb91647acf7bde065d2d125a37b")

    def test_the_training_forward(self):
        # The training forward covers every op of the model, linear-attention
        # layers included: the layer's seven projections and the feed-forward
        # block, in op order. The panels are pinned, shared with the node's test.
        ids = [ord(ch) for ch in "ApertureCoin"] + [self.model.c["eos_token_id"]]
        trace = self.model.training_trace(ids)
        self.assertEqual(len(trace), len(self.model.op_d_ins()))
        self.assertEqual([t[0] for t in trace], list(range(len(trace))))
        for op, golden in ((0, "6de0626278eac7d554498428f68b9c65f19b5f82dd1b13151a47f96a93e7ad4a"),
                           (10, "ef2bc5cbc73babec6be8582723bee8e1fc58b2231fa39ad9dde8fffcaf861907")):
            pn = panel(trace, op, 0, 0, 8)
            self.assertIsNotNone(pn)
            self.assertEqual(apm.blake3_hex(pn.tobytes()), golden)


if __name__ == "__main__":
    unittest.main()
