#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Golden vectors for the integer decoder profile (tiny model, byte tokenizer).

Any implementation of the profile (C++ node, GPU miners) must reproduce these.
Run: python3 test/test_intprofile.py
"""

import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from aperture_model import apm, intops as I  # noqa: E402
from aperture_model.qwen3 import (  # noqa: E402
    IntModel,
    hash_gradient,
    tiny_decoder_model,
    tiny_moe_model,
)

TEXTS = ["", "ApertureCoin", "The quick brown fox jumps over the lazy dog."]

# The v1 decoder profile (doc/protocol-model-v3.md): the decoder head's logits
# and the greedy decode, over the tiny decoder model.
DECODER_GOLDEN = {
    "weights_root": "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6",
    "model_id": "162ccb3943b0234c1714f16879837c90bf291ef961c5470a5039f0567d6ce445",
    "logits": {
        "": "0c9e3322ae3e616b31cee8b6ee6ab6f89b342c899ef5f2a66da867dbf89aa98c",
        "ApertureCoin": "d209a3420fb99f18a57bdb9bbd4f235c6d7f7057fcbea0f3cf77518a96f19613",
        "The quick brown fox jumps over the lazy dog.": "91ca1b6711d21f760a175a93ee632d2de3a96ffe92851fac39be0678285667dc",
    },
    "decoded": {
        "": 177,
        "ApertureCoin": 177,
        "The quick brown fox jumps over the lazy dog.": 110,
    },
}

# The mixture of experts (four experts, two per token), from tiny_moe_model(1):
# the same values the C++ fixture pins (src/test/modelprofile_tests.cpp).
MOE_GOLDEN = {
    "weights_root": "e33634265145769a4bfada4643b1cae726d174e89d7242a78de66b817fc8f2e8",
    "model_id": "7836efaf7ad82620fb9618e09c546380a25c08826dffa74367f4ccceab35f4a7",
    "logits": {
        "": "642fb2045f97205f2d4f117a5dec7533e3c50a4c29c60e42144d67a0524e301a",
        "ApertureCoin": "389b706eedde09ae4a6ec0c41e4b87bdb6a033b27d271177a734a3d2ec911c27",
        "The quick brown fox": "4b0745e1a2a9d8328796a4e3dc7a8cd3927dd9ad45edbc1449d1224ab1122fe0",
    },
}

# The mixture-of-experts backward pass (tiny_moe_model(1), "ApertureCoin"):
# the same values the C++ fixture pins (src/test/modelprofile_tests.cpp).
MOE_BACKWARD = {
    "embed": "cd0d4236fd69cbd3b155a96786840b7ebda011173641ab84eeba3932310afa63",
    "layers.0.experts.0.down_proj": "8985d7a6c097f32fc34704c4ecfcce9ab44ace03a2658ee59677513f7a927a71",
    "layers.0.experts.0.gate_proj": "b4201d063221d86c680c4547109d000ba7286a7282df5bf1b4f8c30470020bfb",
    "layers.0.experts.0.up_proj": "3284dc30fff173a2c27ae79ca4c581057625e13b5a7c69552059ddea2c434fde",
    "layers.0.experts.1.down_proj": "70cba75f16405e335b87804e4f6ead71be5cb17f2371edb947dd7003242eadbd",
    "layers.0.experts.1.gate_proj": "b4683a73fb8f388388b41152803d437e5c8329049430c796a58a374c8beee55b",
    "layers.0.experts.1.up_proj": "0a4a4720363a49c93a27d6eb8df6d365106c47d645d8c992c16f386f4267a9ab",
    "layers.0.experts.2.down_proj": "0495ed325bc800a7cbc411a9238de6ec222d147842f65f77320e43e7cd7e3d30",
    "layers.0.experts.2.gate_proj": "76031bf04847a548063904c50d7df30be77f96625f50653f5afca7082cdb03ba",
    "layers.0.experts.2.up_proj": "7880c2532189732d81516ab6a8c04af871cc7ceb9421803631427d801907146d",
    "layers.0.experts.3.down_proj": "c23290b2a3ba67c8293a834002f7cda835d1ea43f482456485b8873c68f96b4a",
    "layers.0.experts.3.gate_proj": "37bdfb5b0239ee809315490a862b53d870af4ea5c2e3461c97793e1fb1615056",
    "layers.0.experts.3.up_proj": "db38f4b8af6576c111d22ef58daf1dc0188542d26f3f264448c8f68a982fdc1e",
    "layers.0.k_proj": "19e630d798db8d9879a2b41d3542841b2d2eb9f53e192fe964db1636b1c865fb",
    "layers.0.o_proj": "53e5468f422fb57b60301c02b8d2de1920012b5a8ebe299243677d469ec522e0",
    "layers.0.q_proj": "df73884a9865a12c58e160f39749e8321ace8b90b5e63fb4dfde09fc11bd9bc7",
    "layers.0.router": "63aa58bc5cd0fd7cd643a9ec8861cc7b4f7d957b889a3b38ab0da5a3f473be3a",
    "layers.0.shared_expert.down_proj": "2a0d5b65cbf51c49cab96611db1e8002e750479c5317502f05377ef7667fcfd0",
    "layers.0.shared_expert.gate_proj": "13f7987092fa86851de50d5b09be78235608ed3570fa4649b69f4fd0d89f95cb",
    "layers.0.shared_expert.up_proj": "fe9ba9a0af5d54879dd974081750f523457a74e6148b1f31920e26a69b8472e2",
    "layers.0.shared_gate": "039561640b7d110f2393362886612b0d9f0d7087de8e43964e560ebe68cf4580",
    "layers.0.v_proj": "8081e641b833dd4fc9dd01921a682829a95ba757ac2ecc6b509e3bf17671c05d",
    "layers.1.experts.0.down_proj": "508c38f842fa1e4baaf9512259e064ccf47fa4f87c56436f9e9ac6a0f6ee3c19",
    "layers.1.experts.0.gate_proj": "be87c425f46ee2e10d8c6bfb1db4817c76380c2d87f9a8ccb7becfab0bdc0d18",
    "layers.1.experts.0.up_proj": "a70613929e6aca3531e4fcf5dcbc3ce6ef280854c9a90b125d25560f626b35e2",
    "layers.1.experts.1.down_proj": "c9c418c4de18933e9cc144474e21fc3be472357bcc9590500a51021c68c4086e",
    "layers.1.experts.1.gate_proj": "d8dda8dc2165d1f37b36932343c0ea62c4bf4979595f1f9f789f1cbc40c7e27c",
    "layers.1.experts.1.up_proj": "35d5d2172ba13956187d4cd972b90ea782d6bb7364d71a7ba562d17a2f3525f4",
    "layers.1.experts.2.down_proj": "9589262b7eb02df7d60feeb453983ada78380ff764ee29a842725fcf693b719f",
    "layers.1.experts.2.gate_proj": "6f07fc8a2c9da914c7975498a127209d48dfa6a14d8b0224212a8e58d86722f2",
    "layers.1.experts.2.up_proj": "c970a23649e484e17d9f2c8cc0d3be44c12759becd3126f649f068ccb0d88f3c",
    "layers.1.experts.3.down_proj": "1f28ec27bfbbb4e2ea65bd3e7afef43560882495afc5cc239cc043dc8de4d17b",
    "layers.1.experts.3.gate_proj": "81ed07c8790ca636413d1003c395db8de0501c19ebd9be348190e0d4670b3c87",
    "layers.1.experts.3.up_proj": "0f547b98753b3b2f36c4bf095e2c68cf91dfa1e25105d9d12d79d13453f4a15f",
    "layers.1.k_proj": "b7ea7bf64ca1fbe0f4ffe9a3ad8fdad84dd9dcf10dd41989b3021344f3b23ae8",
    "layers.1.o_proj": "30852059a644f3f401938e5baf75cc6f1f82d5cf1b6bfdc07ada6d74935c8b3e",
    "layers.1.q_proj": "7740d3f3813e74af712d651eac6cde92a0e70668204821ec9ba20fd09c671e83",
    "layers.1.router": "7b82af8e292ee357094c99ebc4f91f3d5e1149808c21382e89abe15d9bd319f2",
    "layers.1.shared_expert.down_proj": "d0b7a2a1b038e729b499b812f51a6f74c8f619951745c8ec713cc67d37b51409",
    "layers.1.shared_expert.gate_proj": "fda0a629ef0c3c9b46031f81f722f5cfb35f88cecedb47bdbf77cc7d65d361ce",
    "layers.1.shared_expert.up_proj": "04fd383c5ed60047c691ef3b5353d42ebcbef296c393ccf1f5bdb451948f94c8",
    "layers.1.shared_gate": "85ce5592d855aad3200ed5d8b4c98977a441461db2b43297e6ca797df8ae6dff",
    "layers.1.v_proj": "a30a00f159adfee8e8def37b8768e9d39f89cf2fbeb8d69dace82bee5105d98c",
    "lm_head": "64ac1a6b6d75e4a48e99216d732439ee73d0c392bd6ba9b27eda451055eb12ed",
}

# The backward pass (doc/protocol-model-v3.md): the gradients of the
# next-token cross-entropy, over the tiny decoder model. These are what make
# a round reproducible: two nodes that re-execute a round have to reach the
# same weights, and the gradients are where they could differ.
BACKWARD_GOLDEN = {
    "embed": "aa481a9bd7c4d3136635fa161511268d543df635c4183240f6a9487c6f52299b",
    "layers.0.down_proj": "90dc3a22b318b0e2548bceee68c70544e79ac26cc1ccc6cb4fc037e13f41224a",
    "layers.0.gate_proj": "74972ab89b5646246610749cbcf2a8a9e08ec62832534c83410bdea4012ccaee",
    "layers.0.k_proj": "7261328d561255f5799adc7da2e015be082fc3140ac4f4ab7d2ffd2f73443a49",
    "layers.0.o_proj": "f6e565bf91545c5b37fe5595e6c5f9beefb16c622dff28e5bedb0056b781d9d9",
    "layers.0.q_proj": "805c0e6309477e755d60011411de5626e2099615e2a19a24ab57d15ce27a0eba",
    "layers.0.up_proj": "5551ff3c5b273cb2543fd9729b37c906a99d08ccb539f8f5d2e4ad9662f84bc8",
    "layers.0.v_proj": "277f61bf526ed7418c9fcf762f91737bf9ca947c2f9f5289eea4f4874d515e5f",
    "layers.1.down_proj": "fe8316b498575dd298ef0d541eb573bc329bac2b3c19585074928ccdfabb7c96",
    "layers.1.gate_proj": "8729186391475bc4c297b9140279c52d3910650bbdf8706fb020eca190686c31",
    "layers.1.k_proj": "6e217bcd4d7f133ab31c44883eecb07bffed3622c7d67c0cac317bb3d55eb171",
    "layers.1.o_proj": "3dd7c504157e2069b425308f000e2fd3abd07081f6c90d36529783b39752844c",
    "layers.1.q_proj": "91aca4a18f884e0a2c65afc1e0e81a2185d68cc64c8c83d70fdc840b20db6ba6",
    "layers.1.up_proj": "90642fddffcd67c5ba6793f85743a9f66a88c231f663919734ad7cd20aacb407",
    "layers.1.v_proj": "860f1725f5c7eb9631a7cce0807ad0995662cb0c7d3fd78b935acca24babf8bb",
    "lm_head": "ce9f56839232dcf14962b0c9dfdb3c3b61c25aa367bb26c1d41c4266fbcfc9bf",
}


# The looped backward (tiny_decoder_model(1, num_loops=2), "ApertureCoin"):
# the shared weights' gradients are the sum of the two passes.
LOOP_BACKWARD_GOLDEN = {
    "embed": "4fd1064af8da104558854a7d1cdb51744938f2819aebedaa3005982980b5c904",
    "layers.0.down_proj": "ce575b0ba317bb54a6fa632651d5acb64080894f5673af6fed61b93081830be1",
    "layers.0.gate_proj": "7a09adad634a11b9070022649b6b24a3a7bcaa754c7c06da20df128307c60932",
    "layers.0.k_proj": "7cc774b162267d7b48c64eb05d80e7a4b7141c67067f49480d687632299db13e",
    "layers.0.o_proj": "f38dbe72404089557ac0afedcc9d1dc886e6c7e2e23ec91875f3225d6f74463e",
    "layers.0.q_proj": "ec92aad721078d0e14b56a4a35a74bff200af5d0327366eb0d870bd241ec5763",
    "layers.0.up_proj": "ea994872b2baec3a6d4b5a471cca15826b769d6e497c4c12b0f78c4219363b23",
    "layers.0.v_proj": "d8a739b9992ffd84ba5e2da6d3bf0339babd0a89066719bd24d8582fa7deb419",
    "layers.1.down_proj": "5c1653e3bf78a0f7b22f15dcc677da38f03887c91e04735a419e52f15e238cea",
    "layers.1.gate_proj": "8b74e4cab302204e74a5a8f2ccfbc49ad2b8bdc9c03a0587e7335323892868e7",
    "layers.1.k_proj": "08f026f785dfb2bc9d2b31ece77f16f6a91d4b21926b90171529f61484934650",
    "layers.1.o_proj": "37e38be10b4ea065f500d70f49bac21e867d79c93224056120b1b9aecd286b45",
    "layers.1.q_proj": "bacc205555017b263b3e2f0f5386c96199d6ab1c94112a5a9e75a760725628f3",
    "layers.1.up_proj": "fed4b7eee723543b5b06aad446784a7e78f64e885dc83d521838b5ee10c27102",
    "layers.1.v_proj": "a7ea6727fb6259b81647dc846ccb6321d58c4d095e542967c04a736537faf0fd",
    "lm_head": "e837d941d8a17c31b95e7f54a5fdef00ba288cc7273a12ca7013277886199102",
}


def ids_of(text):
    return list(text.encode()) + [256]


def trace_hash(trace):
    """A hash of a training trace: each op's index, shape, and quantized input."""
    data = b"".join(("%04x%08x%08x" % (op, rows, d_in)).encode() + np.asarray(q, dtype=np.int8).tobytes()
                    for op, rows, d_in, q in trace)
    return apm.blake3_hex(data)


def head_logits(model, x):
    """The decoder head's logits for the last token of the hidden state x."""
    last = I.rmsnorm(x[-1:], model.t["norm"])
    q, m = I.quantize_groups(last)
    wq, ws = model.head_weights()
    return I.weight_matmul(q, m, wq, ws)[0]


class LoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def test_the_loop_composes_the_stack(self):
        # Two loops: the stack, the norm, the stack, and the head's norm.
        tiny_decoder_model(self.path("looped.apm"), seed=1, num_loops=2)
        model = IntModel(self.path("looped.apm"))
        ids = ids_of("ApertureCoin")
        T = len(ids)
        mask = np.tril(np.ones((T, T), dtype=bool))
        x = model._stack(model.tokens(ids), mask, T)
        x = I.rmsnorm(x, model.t["norm"])
        x = model._stack(x, mask, T)
        self.assertTrue(np.array_equal(model.logits(ids), head_logits(model, x)))

    def test_the_looped_trace_is_one_entry_per_op(self):
        # The trace keeps the last pass's activation per op, so it is exactly
        # one entry per op, in the model's op order.
        tiny_decoder_model(self.path("looped-trace.apm"), seed=1, num_loops=2)
        model = IntModel(self.path("looped-trace.apm"))
        trace = model.training_trace(ids_of("ApertureCoin"))
        self.assertEqual([op for op, _, _, _ in trace], list(range(len(model.op_d_ins()))))
        # The values too: the last pass's activations, not the first's. The C++
        # test pins the same hash (modelprofile_tests.cpp, LOOPED_TRACE).
        self.assertEqual(trace_hash(trace), "f093fe8f7c0f9bf8cd1d4f22222335a8d8fc9efd067c26d2fe27a4e2e013eaf0")

    def test_a_boundary_inside_the_loop_is_refused(self):
        tiny_decoder_model(self.path("looped-boundary.apm"), seed=1, num_loops=2)
        model = IntModel(self.path("looped-boundary.apm"))
        with self.assertRaises(AssertionError):
            model.training_trace(ids_of("ApertureCoin"), boundaries=[1])
        # The whole stack's ends are unambiguous.
        trace, blocks = model.training_trace(ids_of("ApertureCoin"), boundaries=[0, 2])
        self.assertEqual(len(blocks), 2)

    def test_the_looped_backward_golden(self):
        tiny_decoder_model(self.path("looped-bwd.apm"), seed=1, num_loops=2)
        model = IntModel(self.path("looped-bwd.apm"))
        ids = ids_of("ApertureCoin")
        # The target of each position is the token that follows it.
        grads = model.backward(ids, ids[1:] + [0])
        self.assertEqual(sorted(grads), sorted(LOOP_BACKWARD_GOLDEN))
        for name, want in LOOP_BACKWARD_GOLDEN.items():
            q, exps = grads[name]
            self.assertEqual(hash_gradient(name, q.shape[0], q.shape[1], q, exps), want, name)

    def test_the_loop_without_its_final_norm_is_the_unrolled_stack(self):
        # skip_loop_final_norm: two passes over L layers are 2L layers with the
        # weights repeated, one pass - the same computation, and a check that
        # the loop repeats exactly the stack and nothing else.
        tiny_decoder_model(self.path("skip.apm"), seed=1, num_loops=2, skip_loop_final_norm=True)
        config, tensors = apm.read(self.path("skip.apm"))
        L = config["num_hidden_layers"]
        unrolled = dict(config)
        unrolled["num_hidden_layers"] = 2 * L
        del unrolled["num_loops"]
        del unrolled["skip_loop_final_norm"]
        repeated = []
        for name, value in tensors.items():
            repeated.append((name, value))
            parts = name.split(".")
            if parts[0] == "layers":
                repeated.append(("layers.%d.%s" % (L + int(parts[1]), ".".join(parts[2:])), value))
        apm.write(self.path("unrolled.apm"), unrolled, repeated)
        ids = ids_of("ApertureCoin")
        self.assertTrue(np.array_equal(IntModel(self.path("skip.apm")).logits(ids),
                                       IntModel(self.path("unrolled.apm")).logits(ids)))


class IntProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.dir.name, "tiny.apm")
        cls.root, cls.mid = tiny_decoder_model(cls.path)
        cls.model = IntModel(cls.path)

    def test_ops(self):
        self.assertEqual(I.rdiv(5, 2).item(), 3)
        self.assertEqual(I.rdiv(-5, 2).item(), -2)
        self.assertEqual(I.rdiv(-7, 2).item(), -3)
        n = np.array([0, 1, 2, 3, 4, 15, 16, (1 << 62) - 1], dtype=np.int64)
        r = I.isqrt(n)
        self.assertTrue(np.all(r * r <= n) and np.all((r + 1) * (r + 1) > n))
        z = np.arange(-20 * I.ONE, 1, 997, dtype=np.int64)
        err = np.abs(I.iexp_neg(z) / I.ONE - np.exp(z / I.ONE))
        self.assertLess(err.max(), 0.01)

    def test_decoder_golden(self):
        """The v1 decoder profile: the head's logits and the greedy decode."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_decoder.apm")
            root, mid = tiny_decoder_model(path)
            self.assertEqual(root, DECODER_GOLDEN["weights_root"])
            self.assertEqual(mid, DECODER_GOLDEN["model_id"])
            model = IntModel(path)
            for t in TEXTS:
                ids = ids_of(t)
                lg = model.logits(ids)
                self.assertEqual(apm.blake3_hex(lg.astype(np.int64).tobytes()), DECODER_GOLDEN["logits"][t], t)
                self.assertEqual(model.decode(ids), DECODER_GOLDEN["decoded"][t], t)

    def test_moe_golden(self):
        """The mixture of experts: the router's choice, the grouped experts, the weights."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_moe.apm")
            root, mid = tiny_moe_model(path)
            self.assertEqual(root, MOE_GOLDEN["weights_root"])
            self.assertEqual(mid, MOE_GOLDEN["model_id"])
            model = IntModel(path)
            self.assertEqual(model.c["num_experts"], 4)
            for text, golden in MOE_GOLDEN["logits"].items():
                lg = model.logits(ids_of(text))
                self.assertEqual(apm.blake3_hex(lg.astype(np.int64).tobytes()), golden, text)

    def test_moe_backward_golden(self):
        """The mixture-of-experts backward pass: the router and the experts' gradients."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_moe.apm")
            tiny_moe_model(path)
            model = IntModel(path)
            ids = ids_of("ApertureCoin")
            targets = ids[1:] + [0]
            grads = model.backward(ids, targets)
            for name, want in MOE_BACKWARD.items():
                q, exps = grads[name]
                self.assertEqual(hash_gradient(name, q.shape[0], q.shape[1], q, exps), want, name)

    def test_deterministic(self):
        a = self.model.logits(ids_of("repeat"))
        b = IntModel(self.path).logits(ids_of("repeat"))
        self.assertTrue(np.array_equal(a, b))

    def test_backward_golden(self):
        """The v1 decoder profile's backward pass: the gradients."""
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiny_decoder.apm")
            tiny_decoder_model(path)
            model = IntModel(path)
            ids = ids_of("ApertureCoin")
            # The target of each position is the token that follows it; the
            # last position has no target.
            targets = ids[1:] + [0]
            grads = model.backward(ids, targets)
            self.assertEqual(sorted(grads), sorted(BACKWARD_GOLDEN))
            for name, want in BACKWARD_GOLDEN.items():
                q, exps = grads[name]
                got = hash_gradient(name, q.shape[0], q.shape[1], q, exps)
                self.assertEqual(got, want, name)


if __name__ == "__main__":
    if "--print-golden" in sys.argv:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "d.apm")
            root, mid = tiny_decoder_model(path)
            m = IntModel(path)
            print(repr({"weights_root": root, "model_id": mid,
                        "logits": {t: apm.blake3_hex(m.logits(ids_of(t)).astype(np.int64).tobytes()) for t in TEXTS},
                        "decoded": {t: m.decode(ids_of(t)) for t in TEXTS}}))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "d.apm")
            tiny_decoder_model(path)
            m = IntModel(path)
            ids = ids_of("ApertureCoin")
            g = m.backward(ids, ids[1:] + [0])
            print(repr({name: hash_gradient(name, q.shape[0], q.shape[1], q, exps)
                       for name, (q, exps) in sorted(g.items())}))
        sys.exit(0)
    unittest.main()
