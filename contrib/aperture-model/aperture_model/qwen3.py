# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The decoder profile: the integer model and the reference implementation.

The integer pass is the normative model computation (profile
"aperture-int-v1", doc/protocol-model-v3.md).
"""

import struct

import numpy as np

from . import apm
from . import deltanet
from . import intops as I

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# The weight scale's exponent range under the v1 profile. The multiplier is
# 2^(exp + 30); the accumulator of a weight matmul is at most
# GROUP * QMAX^2, and their product has to stay inside int64:
#
#     GROUP * QMAX^2 * 2^(exp + 30) < 2^62   =>   exp <= 9
#
# The lower bound is -30 because the multiplier has 30 fractional bits.
EXP_MIN = -30
EXP_MAX = 9


def hash_gradient(name, rows, cols, q, exps):
    """The hash of one gradient tensor.

    The same construction as the node's (src/model/intmodel.cpp,
    IntModel::HashGradient): BLAKE3("ApertureGrad/v1" || rows u32 LE ||
    cols u32 LE || name || the exponents as int64 LE || the values as
    int8). The two implementations have to agree on it, or the gradients
    differ and the rounds are not reproducible.
    """
    h = apm._blake3()
    h.update(b"ApertureGrad/v1")
    h.update(int(rows).to_bytes(4, "little"))
    h.update(int(cols).to_bytes(4, "little"))
    h.update(name.encode())
    for e in exps:
        h.update(int(e).to_bytes(8, "little", signed=True))
    h.update(np.asarray(q, dtype=np.int8).tobytes())
    return h.hexdigest()
MAX_POS = 512


def _proj_key(i, p):
    part = "mlp" if p in ("gate_proj", "up_proj", "down_proj") else "self_attn"
    return f"layers.{i}.{part}.{p}.weight"


def rope_tables(head_dim, theta, max_pos):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.arange(max_pos, dtype=np.float64)[:, None] * inv[None, :]
    return np.cos(ang), np.sin(ang)


# ---------------------------------------------------------------- float32 --

class _Xof:
    def __init__(self, seed):
        self.h = apm._blake3(seed)
        self.pos = 0

    def read(self, n):
        out = self.h.digest(length=n, seek=self.pos)
        self.pos += n
        return out


def tiny_moe_model(out_path, seed=1):
    """Deterministic random-weight mixture-of-experts model, for regtest and test vectors.

    The same shape as the C++ `BuildTinyMoEModel` (src/model/intmodel.cpp), from
    the same XOF seed, read in the same order: four experts of width 128, two
    chosen per token, under the v1 profile.
    """
    H, L, NH, KV, D, V, MAXPOS, E, K, EF = 256, 2, 2, 1, 128, 257, 64, 4, 2, 256
    xof = _Xof(b"ApertureTinyMoE/v1" + struct.pack("<I", seed))
    tensors = []

    def weight(name, dout, din, qmax, exponent_scale=True):
        q = np.frombuffer(xof.read(dout * din), dtype=np.uint8).astype(np.int64)
        q = (q % (2 * qmax + 1) - qmax).astype(np.int8).reshape(dout, din)
        u = np.frombuffer(xof.read(4 * dout), dtype="<u4").astype(np.int64)
        exps = (u % 3) - 14 if exponent_scale else (1 << 20) + u % (3 << 20)
        tensors.append((name + ".q", q))
        tensors.append((name + ".s", exps.astype(np.int64)))

    def norm(name, d):
        u = np.frombuffer(xof.read(4 * d), dtype="<u4").astype(np.int64)
        tensors.append((name, (I.ONE // 2 + u % (3 * I.ONE // 2)).astype(np.int64)))

    weight("embed", V, H, 127, exponent_scale=False)
    for i in range(L):
        p = f"layers.{i}."
        norm(p + "input_norm", H)
        norm(p + "post_norm", H)
        norm(p + "q_norm", D)
        norm(p + "k_norm", D)
        weight(p + "q_proj", NH * D, H, I.QMAX)
        weight(p + "k_proj", KV * D, H, I.QMAX)
        weight(p + "v_proj", KV * D, H, I.QMAX)
        weight(p + "o_proj", H, NH * D, I.QMAX)
        weight(p + "router", E, H, I.QMAX)
        for e in range(E):
            q = f"{p}experts.{e}."
            weight(q + "gate_proj", EF, H, I.QMAX)
            weight(q + "up_proj", EF, H, I.QMAX)
            weight(q + "down_proj", H, EF, I.QMAX)
        weight(p + "shared_gate", 1, H, I.QMAX)
        weight(p + "shared_expert.gate_proj", EF, H, I.QMAX)
        weight(p + "shared_expert.up_proj", EF, H, I.QMAX)
        weight(p + "shared_expert.down_proj", H, EF, I.QMAX)
    norm("norm", H)
    q = np.frombuffer(xof.read(V * H), dtype=np.uint8).astype(np.int64)
    q = (q % (2 * I.QMAX + 1) - I.QMAX).astype(np.int8).reshape(V, H)
    u = np.frombuffer(xof.read(4 * V), dtype="<u4").astype(np.int64)
    tensors.append(("lm_head.weight", q))
    tensors.append(("lm_head.scale", (u % 3 - 14).astype(np.int64)))
    cos = np.zeros((MAXPOS, D // 2), dtype=np.int64)
    sin = np.zeros((MAXPOS, D // 2), dtype=np.int64)
    for pos in range(MAXPOS):
        for f in range(D // 2):
            inv = 1.0 / (1e6 ** (2.0 * f / D))
            cos[pos, f] = int(round(np.cos(pos * inv) * I.ONE))
            sin[pos, f] = int(round(np.sin(pos * inv) * I.ONE))
    tensors.append(("rope.cos", cos))
    tensors.append(("rope.sin", sin))

    cfg = {
        "arch": "qwen3-decoder", "eos_token_id": 256, "head_dim": D, "hidden_size": H,
        "intermediate_size": 0, "max_positions": MAXPOS, "moe_intermediate_size": EF,
        "num_attention_heads": NH, "num_experts": E, "num_experts_per_tok": K,
        "num_hidden_layers": L, "num_key_value_heads": KV, "pooling": "decoder",
        "shared_expert_gate": 1, "shared_expert_intermediate_size": EF,
        "profile": "aperture-int-v1", "qmax": I.QMAX, "source": f"tiny_moe_model(seed={seed})",
        "tokenizer": "bytes", "tokenizer_blake3": apm.blake3_hex(b"bytes"), "vocab_size": V,
    }
    return apm.write(out_path, cfg, tensors)


def tiny_decoder_model(out_path, seed=1, qk_norm=True, num_loops=1, skip_loop_final_norm=False):
    """Deterministic random-weight decoder model, for regtest and test vectors.

    Same shape as tiny_model, under the v1 profile (doc/protocol-model-v3.md):
    the decoder head is present, and the weight scales are powers of two stored
    as their exponents. All values come from
    BLAKE3-XOF("ApertureTinyDecoder/v1" || seed as u32 LE), read sequentially.
    """
    xof = _Xof(b"ApertureTinyDecoder/v1" + int(seed).to_bytes(4, "little"))
    H, L, NH, KV, D, FF, V = 256, 2, 2, 1, 128, 768, 257
    config = {
        "profile": "aperture-int-v1", "arch": "qwen3-decoder",
        "hidden_size": H, "intermediate_size": FF, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": KV, "head_dim": D,
        "vocab_size": V, "max_positions": 64, "eos_token_id": 256,
        "pooling": "decoder", "qmax": I.QMAX, "tokenizer": "bytes",
        "tokenizer_blake3": apm.blake3_hex(b"bytes"), "source": f"tiny_decoder_model(seed={seed})",
    }
    if not qk_norm:
        config["qk_norm"] = 0
    # Only written when not the default, so the existing fixtures' configs -
    # and so their model ids - do not change.
    if num_loops != 1:
        config["num_loops"] = num_loops
    if skip_loop_final_norm:
        config["skip_loop_final_norm"] = 1
    tensors = []

    def weight(name, dout, din, qmax, exponent_scale=True):
        b = np.frombuffer(xof.read(dout * din), dtype=np.uint8).astype(np.int64)
        tensors.append((name + ".q", ((b % (2 * qmax + 1)) - qmax).astype(np.int8).reshape(dout, din)))
        u = np.frombuffer(xof.read(4 * dout), dtype="<u4").astype(np.int64)
        if exponent_scale:
            # The scale is 2^exponent, and the exponent is what is stored.
            # The range is chosen so that the fixture's activations land in
            # the same place a real model's do: the hidden states at about
            # 2^17 and the logits at about 2^16, which is one Q16 unit. A
            # wider range puts the activations far outside the fixed point's
            # range, and a narrower one makes the attention's softmax so sharp
            # that its probabilities round to one-hot - and a one-hot softmax
            # has a zero Jacobian, so the attention would have no gradient at
            # all and the backward pass would not be exercised.
            tensors.append((name + ".s", u % 3 - 14))
        else:
            tensors.append((name + ".s", (1 << 20) + u % (3 << 20)))

    def norm(name, d):
        u = np.frombuffer(xof.read(4 * d), dtype="<u4").astype(np.int64)
        tensors.append((name, I.ONE // 2 + u % (3 * I.ONE // 2)))

    # The embedding table's scale is an activation scale and stays Q16; only
    # the weight matmuls' scales become exponents.
    weight("embed", V, H, 127, exponent_scale=False)
    shapes = {"q_proj": (NH * D, H), "k_proj": (KV * D, H), "v_proj": (KV * D, H), "o_proj": (H, NH * D),
              "gate_proj": (FF, H), "up_proj": (FF, H), "down_proj": (H, FF)}
    for i in range(L):
        p = f"layers.{i}."
        norm(p + "input_norm", H)
        norm(p + "post_norm", H)
        if qk_norm:
            norm(p + "q_norm", D)
            norm(p + "k_norm", D)
        for pr in PROJ:
            weight(p + pr, *shapes[pr], I.QMAX)
    norm("norm", H)
    # The decoder head: [vocab_size, hidden_size].
    b = np.frombuffer(xof.read(V * H), dtype=np.uint8).astype(np.int64)
    tensors.append(("lm_head.weight", ((b % (2 * I.QMAX + 1)) - I.QMAX).astype(np.int8).reshape(V, H)))
    u = np.frombuffer(xof.read(4 * V), dtype="<u4").astype(np.int64)
    tensors.append(("lm_head.scale", u % 3 - 14))
    cos, sin = rope_tables(D, 1e6, 64)
    tensors.append(("rope.cos", np.rint(cos * I.ONE).astype(np.int64)))
    tensors.append(("rope.sin", np.rint(sin * I.ONE).astype(np.int64)))
    return apm.write(out_path, config, tensors)


def tiny_hybrid_model(out_path, seed=1):
    """The tiny hybrid fixture: layer 0 linear attention, layer 1 attention.

    The C++ counterpart is BuildTinyHybridModel (src/model/intmodel.cpp), and
    the two consume the same XOF stream in the same order, so the tensors are
    identical - which the shared golden vectors require.
    """
    xof = _Xof(b"ApertureTinyHybrid/v1" + int(seed).to_bytes(4, "little"))
    H, L, NH, KV, D, FF, V = 256, 2, 2, 1, 128, 768, 257
    NK, NV, DK, DV, CK = 2, 4, 32, 64, 4
    KD, VD = NK * DK, NV * DV
    CH = 2 * KD + VD
    config = {
        "profile": "aperture-int-v1", "arch": "qwen3-decoder",
        "hidden_size": H, "intermediate_size": FF, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": KV, "head_dim": D,
        "vocab_size": V, "max_positions": 64, "eos_token_id": 256,
        "linear_attention_period": 2, "linear_attention_k_heads": NK,
        "linear_attention_v_heads": NV, "linear_attention_key_dim": DK,
        "linear_attention_value_dim": DV, "linear_attention_conv_kernel": CK,
        "pooling": "decoder", "qmax": I.QMAX, "tokenizer": "bytes",
        "tokenizer_blake3": apm.blake3_hex(b"bytes"), "source": f"tiny_hybrid_model(seed={seed})",
    }
    tensors = []

    def weight(name, dout, din, qmax, exponent_scale=True):
        b = np.frombuffer(xof.read(dout * din), dtype=np.uint8).astype(np.int64)
        tensors.append((name + ".q", ((b % (2 * qmax + 1)) - qmax).astype(np.int8).reshape(dout, din)))
        u = np.frombuffer(xof.read(4 * dout), dtype="<u4").astype(np.int64)
        if exponent_scale:
            tensors.append((name + ".s", u % 3 - 14))
        else:
            tensors.append((name + ".s", (1 << 20) + u % (3 << 20)))

    def norm(name, d):
        u = np.frombuffer(xof.read(4 * d), dtype="<u4").astype(np.int64)
        tensors.append((name, I.ONE // 2 + u % (3 * I.ONE // 2)))

    weight("embed", V, H, 127, exponent_scale=False)
    for i in range(L):
        p = f"layers.{i}."
        norm(p + "input_norm", H)
        norm(p + "post_norm", H)
        if i == 0:
            # The linear-attention layer: seven matmuls, the conv, the
            # gates and the output norm, in the node's tensor order.
            for name, dout in (("q_proj", KD), ("k_proj", KD), ("v_proj", VD), ("z_proj", VD),
                               ("b_proj", NV), ("a_proj", NV)):
                weight(p + name, dout, H, I.QMAX)
            weight(p + "o_proj", H, VD, I.QMAX)
            b = np.frombuffer(xof.read(CK * CH), dtype=np.uint8).astype(np.int64)
            tensors.append((p + "conv.q", ((b % (2 * I.QMAX + 1)) - I.QMAX).astype(np.int8).reshape(CK, CH)))
            u = np.frombuffer(xof.read(4 * CH), dtype="<u4").astype(np.int64)
            tensors.append((p + "conv.s", u % 3 - 14))
            u = np.frombuffer(xof.read(4 * NV), dtype="<u4").astype(np.int64)
            tensors.append((p + "dt_bias", u % (2 * I.ONE) - I.ONE))
            tensors.append((p + "a_scale", -(I.ONE // 4 + u % (I.ONE // 2))))
            norm(p + "norm", DV)
        else:
            norm(p + "q_norm", D)
            norm(p + "k_norm", D)
            for name, dout in (("q_proj", NH * D), ("k_proj", KV * D), ("v_proj", KV * D)):
                weight(p + name, dout, H, I.QMAX)
            weight(p + "o_proj", H, NH * D, I.QMAX)
        weight(p + "gate_proj", FF, H, I.QMAX)
        weight(p + "up_proj", FF, H, I.QMAX)
        weight(p + "down_proj", H, FF, I.QMAX)
    norm("norm", H)
    b = np.frombuffer(xof.read(V * H), dtype=np.uint8).astype(np.int64)
    tensors.append(("lm_head.weight", ((b % (2 * I.QMAX + 1)) - I.QMAX).astype(np.int8).reshape(V, H)))
    u = np.frombuffer(xof.read(4 * V), dtype="<u4").astype(np.int64)
    tensors.append(("lm_head.scale", u % 3 - 14))
    cos, sin = rope_tables(D, 1e6, 64)
    tensors.append(("rope.cos", np.rint(cos * I.ONE).astype(np.int64)))
    tensors.append(("rope.sin", np.rint(sin * I.ONE).astype(np.int64)))
    return apm.write(out_path, config, tensors)


# ---------------------------------------------------------------- integer --

class IntModel:
    """Normative integer forward pass over an .apm model."""

    def __init__(self, apm_path):
        self.c, self.t = apm.read(apm_path)
        self.isq = I.attention_scale(self.c["head_dim"])
        self._wcache = {}

    def W(self, name):
        if name not in self._wcache:
            ws = np.asarray(self.t[name + ".s"], dtype=np.int64)
            # The stored value is the exponent of the Q30 multiplier, so
            # the multiplier is 2^(exp + 30). The shift is by (exp + 30)
            # and never by a negative number: numpy's shift by a negative
            # count is undefined, and it used to turn a negative exponent
            # into a zero multiplier, which silently zeroed out every
            # channel that had one.
            if np.any(ws < EXP_MIN) or np.any(ws > EXP_MAX):
                raise ValueError(f"weight scale exponent out of range in {name}")
            ws = np.left_shift(np.int64(1), ws + I.WS_SHIFT)
            self._wcache[name] = (self.t[name + ".q"].astype(np.float64), ws)
        return self._wcache[name]

    def linear(self, x, name, trace=None):
        q, m = I.quantize_groups(x)
        wq, ws = self.W(name)
        if trace is not None:
            trace.append((name, q, m))
        return I.weight_matmul(q, m, wq, ws)

    def head_weights(self):
        """The decoder head's (int8 weights, weight scales)."""
        wq = self.t["lm_head.weight"].astype(np.float64)
        ws = np.asarray(self.t["lm_head.scale"], dtype=np.int64)
        if np.any(ws < EXP_MIN) or np.any(ws > EXP_MAX):
            raise ValueError("weight scale exponent out of range in lm_head")
        ws = np.left_shift(np.int64(1), ws + I.WS_SHIFT)
        return wq, ws

    def rope(self, x, T):
        h = x.shape[-1] // 2
        c = self.t["rope.cos"][:T, None, :].astype(np.int64)
        s = self.t["rope.sin"][:T, None, :].astype(np.int64)
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([I.rdiv(x1 * c - x2 * s, I.ONE), I.rdiv(x2 * c + x1 * s, I.ONE)], axis=-1)

    def mlp(self, h, p):
        """The feed-forward block: a dense MLP, or the mixture of experts.

        The experts run grouped: every token routed to an expert is one matrix
        multiply, so an expert's matmul has the real rows. The router's top-k
        is tie-broken by the smaller index, and the weights are the softmax
        over the chosen scores - the same arithmetic, in the same order, as
        the node's (src/model/intmodel.cpp).
        """
        c = self.c
        E = c.get("num_experts", 0)
        if E <= 1:
            g = self.linear(h, p + "gate_proj")
            u = self.linear(h, p + "up_proj")
            return self.linear(I.rdiv(I.silu(g) * u, I.ONE), p + "down_proj")
        K = c["num_experts_per_tok"]
        EF = c["moe_intermediate_size"]
        T = h.shape[0]
        router = self.linear(h, p + "router")
        chosen, weights = [], []
        for t in range(T):
            order = sorted(range(E), key=lambda e: (-int(router[t, e]), e))[:K]
            mx = max(int(router[t, e]) for e in order)
            exps = [int(I.iexp_neg(int(router[t, e]) - mx)) for e in order]
            tot = sum(exps)
            chosen.append(order)
            weights.append([I.rdiv(w * I.ONE, tot) for w in exps])
        out = np.zeros_like(h)
        for e in range(E):
            tokens = [t for t in range(T) for j in range(K) if chosen[t][j] == e]
            if not tokens:
                continue
            gin = h[tokens]
            g = self.linear(gin, p + f"experts.{e}.gate_proj")
            u = self.linear(gin, p + f"experts.{e}.up_proj")
            dn = self.linear(I.rdiv(I.silu(g) * u, I.ONE), p + f"experts.{e}.down_proj")
            for i, t in enumerate(tokens):
                w = next(weights[t][j] for j in range(K) if chosen[t][j] == e)
                out[t] += I.rdiv(dn[i] * w, I.ONE)
        if c.get("shared_expert_intermediate_size", 0) > 0:
            gw = np.ones(T, dtype=np.int64)
            if c.get("shared_expert_gate", 0):
                gs = self.linear(h, p + "shared_gate")[:, 0]
                gw = np.array([I.sigmoid(int(v)) for v in gs], dtype=np.int64)
            sg = self.linear(h, p + "shared_expert.gate_proj")
            su = self.linear(h, p + "shared_expert.up_proj")
            sgu = I.rdiv(I.silu(sg) * su, I.ONE)
            sd = self.linear(sgu, p + "shared_expert.down_proj")
            out += I.rdiv(sd * gw[:, None], I.ONE)
        return out

    def tokens(self, ids):
        """The embedding of a token sequence: (T, H), Q16 (the C++ Tokens)."""
        ids = np.asarray(ids)
        eq = self.t["embed.q"][ids].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids], dtype=np.int64)
        return I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))

    def is_linear_layer(self, l):
        """Whether layer l is linear attention (the hybrid schedule)."""
        period = self.c.get("linear_attention_period", 0)
        return period > 1 and (l + 1) % period != 0

    def linear_attn(self, h, p, T):
        """The linear-attention half of a hybrid layer's block (Gated DeltaNet).

        The C++ twin is IntModel::LinearAttention (src/model/intmodel.cpp);
        the two do the same arithmetic in the same order.
        """
        qp = self.linear(h, p + "q_proj")
        kp = self.linear(h, p + "k_proj")
        vp = self.linear(h, p + "v_proj")
        zp = self.linear(h, p + "z_proj")
        bp = self.linear(h, p + "b_proj")
        ap = self.linear(h, p + "a_proj")
        y = self._delta_net_core(p, T, qp, kp, vp, zp, bp, ap)
        return self.linear(y, p + "o_proj")

    def _linear_attn_train(self, x, i):
        """The linear-attention half of a layer's training forward.

        Mirrors the inference forward and the node's DeltaNetCore; the
        projections go through `_lin` so the trace keeps their quantized
        inputs, which is what the proof of work's panel is cut from.
        Returns (x after the block, cache).
        """
        c = self.c
        T = x.shape[0]
        p = f"layers.{i}."
        VD = c["linear_attention_v_heads"] * c["linear_attention_value_dim"]
        h, h_rms = I.rmsnorm_fwd(x, self.t[p + "input_norm"])
        qp, qq, qm = self._lin(h, p + "q_proj")
        kp, kq, km = self._lin(h, p + "k_proj")
        vp, vq, vm = self._lin(h, p + "v_proj")
        zp, zq, zm = self._lin(h, p + "z_proj")
        bp, bq, bm = self._lin(h, p + "b_proj")
        ap, aq, am = self._lin(h, p + "a_proj")
        cache = {}
        y = self._delta_net_core(p, T, qp, kp, vp, zp, bp, ap, cache)
        o, oq, om = self._lin(y, p + "o_proj")
        cache.update({"input_norm": (x, h_rms), "proj_q": [qq, kq, vq, zq, bq, aq, oq],
                      "proj_m": [qm, km, vm, zm, bm, am, om],
                      "proj_in": [h, h, h, h, h, h, y],
                      "o_proj": (y, oq, om)})
        return x + o, cache

    def _delta_net_core(self, p, T, qp, kp, vp, zp, bp, ap, cache=None):
        """The block after the projections: conv, norms, gates, delta rule, gated norm.

        Shared by the inference forward and the training forward, so the two
        cannot disagree - the C++ twin is DeltaNetCore. With `cache`, the
        intermediates the backward needs are kept.
        """
        c = self.c
        NK, NV = c["linear_attention_k_heads"], c["linear_attention_v_heads"]
        DK, DV = c["linear_attention_key_dim"], c["linear_attention_value_dim"]
        CK = c["linear_attention_conv_kernel"]
        KD, VD = NK * DK, NV * DV
        CH = 2 * KD + VD
        mixed = np.concatenate([qp[:, :KD], kp, vp], axis=1)
        cw = self.t[p + "conv.q"].astype(np.int64)
        ce = np.asarray(self.t[p + "conv.s"], dtype=np.int64)
        conv = np.zeros((T, CH), dtype=np.int64)
        for j in range(CK):
            conv[j:] += cw[j] * mixed[:T - j]
        for ch in range(CH):
            e = int(ce[ch])
            conv[:, ch] = (conv[:, ch] << e) if e >= 0 else I.rdiv(conv[:, ch], np.int64(1) << -e)
        if cache is not None:
            cache["conv"] = np.array(conv, copy=True)
        conv = np.asarray(I.silu(conv), dtype=np.int64)
        q = np.zeros((T, NK, DK), dtype=np.int64)
        k = np.zeros((T, NK, DK), dtype=np.int64)
        v = np.zeros((T, NV, DV), dtype=np.int64)
        for t in range(T):
            for kh in range(NK):
                q[t, kh], qden = deltanet.l2norm_with_den(conv[t, kh * DK:(kh + 1) * DK])
                k[t, kh], kden = deltanet.l2norm_with_den(conv[t, KD + kh * DK:KD + (kh + 1) * DK])
                if cache is not None:
                    cache.setdefault("q_den", np.zeros(T * NK, dtype=np.int64))[t * NK + kh] = qden.reshape(-1)[0]
                    cache.setdefault("k_den", np.zeros(T * NK, dtype=np.int64))[t * NK + kh] = kden.reshape(-1)[0]
            v[t] = conv[t, 2 * KD:].reshape(NV, DV)
        dt = np.asarray(self.t[p + "dt_bias"], dtype=np.int64)
        asc = np.asarray(self.t[p + "a_scale"], dtype=np.int64)
        beta = I.sigmoid(bp)
        alpha = np.zeros((T, NV), dtype=np.int64)
        for t in range(T):
            for hh in range(NV):
                sp = deltanet.softplus(ap[t, hh] + dt[hh])
                alpha[t, hh] = I.iexp_neg(I.rdiv(asc[hh] * sp, I.ONE))
        o, _state = deltanet.delta_rule(q, k, v, alpha, beta)
        if cache is not None:
            cache["q"] = q
            cache["k"] = k
            cache["v"] = v
            cache["z"] = zp
            cache["beta"] = beta
            cache["alpha"] = alpha
            cache["a_arg"] = ap + dt[None, :]
            cache["o"] = o
            cache["on_rms"] = np.zeros(T * NV, dtype=np.int64)
        gain = np.asarray(self.t[p + "norm"], dtype=np.int64)
        y = np.zeros((T, VD), dtype=np.int64)
        for t in range(T):
            for hh in range(NV):
                row, rms = I.rmsnorm_fwd(o[t, hh], gain)
                if cache is not None:
                    cache["on_rms"][t * NV + hh] = np.asarray(rms).reshape(-1)[0]
                y[t, hh * DV:(hh + 1) * DV] = I.rdiv(row * I.silu(zp[t, hh * DV:(hh + 1) * DV]), I.ONE)
        return y

    def _stack(self, x, mask, T):
        """Every layer once: one pass of the loop (num_loops repeats it)."""
        c = self.c
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            h = I.rmsnorm(x, self.t[p + "input_norm"])
            if self.is_linear_layer(i):
                x = x + self.linear_attn(h, p, T)
            else:
                q = self.linear(h, p + "q_proj").reshape(T, H, D)
                k = self.linear(h, p + "k_proj").reshape(T, KV, D)
                v = self.linear(h, p + "v_proj").reshape(T, KV, D)
                if c.get("qk_norm", 1):
                    q = self.rope(I.rmsnorm(q, self.t[p + "q_norm"]), T)
                    k = self.rope(I.rmsnorm(k, self.t[p + "k_norm"]), T)
                else:
                    q = self.rope(q, T)
                    k = self.rope(k, T)
                out = np.empty((T, H, D), dtype=np.int64)
                for hh in range(H):
                    kv = hh // (H // KV)
                    sc = I.rdiv(I.rdiv(q[:, hh] @ k[:, kv].T, I.ONE) * self.isq, I.ONE)
                    pr = I.softmax_rows(sc, mask)
                    out[:, hh] = I.rdiv(pr @ v[:, kv], I.ONE)
                x = x + self.linear(out.reshape(T, H * D), p + "o_proj")
            h = I.rmsnorm(x, self.t[p + "post_norm"])
            x = x + self.mlp(h, p)
        return x

    def logits(self, ids):
        """The decoder head's logits for the last token, one per vocabulary entry."""
        c = self.c
        T = len(ids)
        assert 0 < T <= c["max_positions"]
        x = self.tokens(ids)
        mask = np.tril(np.ones((T, T), dtype=bool))
        n_loops = c.get("num_loops", 1)
        for loop in range(n_loops):
            x = self._stack(x, mask, T)
            # The final norm sits at the end of every pass, except when the
            # model defers it: the head then supplies the last one.
            if loop + 1 < n_loops and not c.get("skip_loop_final_norm", 0):
                x = I.rmsnorm(x, self.t["norm"])
        # The last token's hidden state, normalized, then the decoder head. There
        # is no pooling and no max-abs scaling under the decoder profile.
        last = I.rmsnorm(x[-1:], self.t["norm"])
        q, m = I.quantize_groups(last)
        wq, ws = self.head_weights()
        return I.weight_matmul(q, m, wq, ws)[0]

    def decode(self, ids):
        """Greedy decode: the largest logit, ties broken by the smaller index."""
        lg = self.logits(ids)
        return int(np.argmax(lg))

    # ------------------------------------------------------------ backward --

    def _lin(self, x, name):
        """(y, q, m) for one weight matmul, keeping what the backward needs."""
        q, m = I.quantize_groups(x)
        wq, ws = self.W(name)
        return I.weight_matmul(q, m, wq, ws), q, m

    def op_d_ins(self):
        """The width of the activation each weight matmul consumes.

        In the model's op order: every layer's q, k, v, o, gate, up and down
        projection. The o projection consumes the attention output, so its
        width is the head count times the head dimension.
        """
        c = self.c
        H = c["hidden_size"]
        QD = c["num_attention_heads"] * c["head_dim"]
        FF = c["intermediate_size"]
        VD = c.get("linear_attention_v_heads", 0) * c.get("linear_attention_value_dim", 0)
        out = []
        for l in range(c["num_hidden_layers"]):
            # A linear-attention layer's seven matmuls: q, k, v, z, b, a and
            # the output. The output consumes the gated norm of v.
            out.extend([H, H, H, H, H, H, VD] if self.is_linear_layer(l) else [H, H, H, QD])
            out.extend([H, H, FF])
        return out

    def layer_op_base(self, l):
        """The first op of layer l: the prefix sum of the per-layer op counts."""
        c = self.c
        E = c.get("num_experts", 0)
        ffn = 3 if E <= 1 else 1 + 3 * E + (
            3 + (1 if c.get("shared_expert_gate", 0) else 0) if c.get("shared_expert_intermediate_size", 0) > 0 else 0)
        n = 0
        for i in range(l):
            n += (7 if self.is_linear_layer(i) else 4) + ffn
        return n

    def training_trace(self, ids, boundaries=None):
        """The training forward pass: every weight matmul's quantized input.

        This is the forward pass the backward pass differentiates, so the
        activations are the ones the training used. The forward runs over the
        positions that have a target, so the last token of the sequence is a
        target and not an input.

        Returns a list of (op, rows, d_in, q): the op is the matmul's index
        in the model, which is the index the proof of work's ticket names;
        the rows are the positions; the d_in is the width of the activation
        the matmul consumed; the q is the int8 activation, row after row.

        boundaries: optional layer indices, ascending, each in
        [0, num_hidden_layers]. When given, the return is (trace, blocks):
        one (P, hidden) block per boundary, the state entering that layer
        (0 is the embedding, L is after the last layer). This is what a
        pipeline stage commits to; the C++ twin is IntModel::TrainingTrace's
        boundary overload.

        The decoder head is not among them: it is not ticket-eligible.
        """
        c = self.c
        T = len(ids)
        assert 1 < T <= c["max_positions"]
        if boundaries is not None:
            assert all(0 <= b <= c["num_hidden_layers"] for b in boundaries), "a boundary is outside the model"
            assert all(a < b for a, b in zip(boundaries, boundaries[1:])), "boundaries are not ascending"
            # A looped model visits a boundary inside the stack once per pass.
            assert c.get("num_loops", 1) == 1 or list(boundaries) in ([], [0, c["num_hidden_layers"]]), \
                "a looped model has no boundary inside the stack"
        d_ins = self.op_d_ins()
        P = T - 1
        ids_f = np.asarray(ids)[:P]
        eq = self.t["embed.q"][ids_f].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids_f], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))
        blocks = {}
        if boundaries is not None and 0 in boundaries:
            blocks[0] = np.array(x, copy=True)
        n_loops = c.get("num_loops", 1)
        trace = []
        for loop in range(n_loops):
            # The trace keeps the last pass's activation per op (doc/loops.md).
            if loop:
                trace.clear()
            for i in range(c["num_hidden_layers"]):
                base = self.layer_op_base(i)
                if self.is_linear_layer(i):
                    x, cache = self._linear_attn_train(x, i)
                    for j, one in enumerate(cache["proj_q"]):
                        trace.append((base + j, P, d_ins[base + j],
                                      one.reshape(P, d_ins[base + j])))
                    x, cache = self._ffn_fwd(x, i, cache)
                    ffn_base = base + 7
                else:
                    x, cache = self._layer_fwd(x, i)
                    _, q_q, _, k_q, _, v_q, _ = cache["qkv"]
                    _, o_q, _ = cache["o_proj"]
                    for j, one in enumerate((q_q, k_q, v_q, o_q)):
                        trace.append((base + j, P, d_ins[base + j],
                                      one.reshape(P, d_ins[base + j])))
                    ffn_base = base + 4
                if boundaries is not None and (i + 1) in boundaries:
                    blocks[i + 1] = np.array(x, copy=True)
                _, _, g_q, _, _, u_q, _ = cache["ffn"]
                _, dn_q, _ = cache["down_proj"]
                for j, one in enumerate((g_q, u_q, dn_q)):
                    # The quantization is (T, groups, GROUP); the activation is
                    # (T, d_in), row after row.
                    trace.append((ffn_base + j, P, d_ins[ffn_base + j],
                                  one.reshape(P, d_ins[ffn_base + j])))
            if loop + 1 < n_loops and not c.get("skip_loop_final_norm", 0):
                x = I.rmsnorm(x, self.t["norm"])
        if boundaries is not None:
            return trace, [blocks[b] for b in boundaries]
        return trace

    def _layer_fwd(self, x, i):
        """One layer, forward, with everything the backward needs."""
        c = self.c
        T = x.shape[0]
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        p = f"layers.{i}."
        cache = {}

        h, h_rms = I.rmsnorm_fwd(x, self.t[p + "input_norm"])
        cache["input_norm"] = (x, h_rms)
        q, q_q, q_m = self._lin(h, p + "q_proj")
        k, k_q, k_m = self._lin(h, p + "k_proj")
        v, v_q, v_m = self._lin(h, p + "v_proj")
        v = v.reshape(T, KV, D)
        cache["qkv"] = (h, q_q, q_m, k_q, k_m, v_q, v_m)

        if c.get("qk_norm", 1):
            qn, qn_rms = I.rmsnorm_fwd(q.reshape(T, H, D), self.t[p + "q_norm"])
            kn, kn_rms = I.rmsnorm_fwd(k.reshape(T, KV, D), self.t[p + "k_norm"])
        else:
            qn, kn = q.reshape(T, H, D), k.reshape(T, KV, D)
            qn_rms = np.zeros(T * H, dtype=np.int64)
            kn_rms = np.zeros(T * KV, dtype=np.int64)
        qr = self.rope(qn, T)
        kr = self.rope(kn, T)
        cache["qrope"] = (qn, qn_rms, qr)
        cache["krope"] = (kn, kn_rms, kr)

        mask = np.tril(np.ones((T, T), dtype=bool))
        att = np.empty((T, H, D), dtype=np.int64)
        prs = []
        for hh in range(H):
            kv = hh // (H // KV)
            sc = I.rdiv(I.rdiv(qr[:, hh] @ kr[:, kv].T, I.ONE) * self.isq, I.ONE)
            pr = I.softmax_rows(sc, mask)
            prs.append(pr)
            att[:, hh] = I.rdiv(pr @ v[:, kv], I.ONE)
        cache["att"] = (att.reshape(T, H * D), prs, qr, kr, v)

        o, o_q, o_m = self._lin(att.reshape(T, H * D), p + "o_proj")
        cache["o_proj"] = (att.reshape(T, H * D), o_q, o_m)
        x1 = x + o

        return self._ffn_fwd(x1, i, cache)

    def _ffn_fwd(self, x1, i, cache):
        """The feed-forward block of a layer, from the post-norm input.

        Shared by the attention and the linear-attention layers, so the two
        cannot disagree about it.
        """
        c = self.c
        T = x1.shape[0]
        p = f"layers.{i}."
        h2, h2_rms = I.rmsnorm_fwd(x1, self.t[p + "post_norm"])
        cache["post_norm"] = (x1, h2_rms)
        E = c.get("num_experts", 0)
        if E > 1:
            K, EF = c["num_experts_per_tok"], c["moe_intermediate_size"]
            router, r_q, r_m = self._lin(h2, p + "router")
            chosen, weights = [], []
            for t in range(T):
                order = sorted(range(E), key=lambda e: (-int(router[t, e]), e))[:K]
                mx = max(int(router[t, e]) for e in order)
                exps = [int(I.iexp_neg(int(router[t, e]) - mx)) for e in order]
                tot = sum(exps)
                chosen.append(order)
                weights.append([I.rdiv(w * I.ONE, tot) for w in exps])
            experts = []
            mixed = np.zeros_like(h2)
            for e in range(E):
                tokens = [t for t in range(T) for j in range(K) if chosen[t][j] == e]
                if not tokens:
                    experts.append(None)
                    continue
                gin = h2[tokens]
                g, g_q, g_m = self._lin(gin, p + f"experts.{e}.gate_proj")
                u, u_q, u_m = self._lin(gin, p + f"experts.{e}.up_proj")
                gu = I.rdiv(I.silu(g) * u, I.ONE)
                dn, dn_q, dn_m = self._lin(gu, p + f"experts.{e}.down_proj")
                experts.append((tokens, gin, g, g_q, g_m, u, u_q, u_m, gu, dn_q, dn_m, dn))
                for i, t in enumerate(tokens):
                    w = next(weights[t][j] for j in range(K) if chosen[t][j] == e)
                    mixed[t] += I.rdiv(dn[i] * w, I.ONE)
            shared = None
            if c.get("shared_expert_intermediate_size", 0) > 0:
                gw = np.ones(T, dtype=np.int64)
                gs = np.zeros(T, dtype=np.int64)
                if c.get("shared_expert_gate", 0):
                    gs, gs_q, gs_m = self._lin(h2, p + "shared_gate")
                    gs = gs[:, 0]
                    gw = np.array([I.sigmoid(int(v)) for v in gs], dtype=np.int64)
                sg, sg_q, sg_m = self._lin(h2, p + "shared_expert.gate_proj")
                su, su_q, su_m = self._lin(h2, p + "shared_expert.up_proj")
                sgu = I.rdiv(I.silu(sg) * su, I.ONE)
                sd, sd_q, sd_m = self._lin(sgu, p + "shared_expert.down_proj")
                shared = (gs, gs_q, gs_m, gw, sg, sg_q, sg_m, su, su_q, su_m, sgu, sd_q, sd_m, sd)
                mixed += I.rdiv(sd * gw[:, None], I.ONE)
            cache["moe"] = (h2, router, r_q, r_m, chosen, weights, experts, shared)
            return x1 + mixed, cache
        g, g_q, g_m = self._lin(h2, p + "gate_proj")
        u, u_q, u_m = self._lin(h2, p + "up_proj")
        cache["ffn"] = (h2, g, g_q, g_m, u, u_q, u_m)
        gu = I.rdiv(I.silu(g) * u, I.ONE)
        dn, dn_q, dn_m = self._lin(gu, p + "down_proj")
        cache["down_proj"] = (gu, dn_q, dn_m)
        x2 = x1 + dn
        return x2, cache

    def _linear_attn_bwd(self, dx1, i, cache, grads):
        """The backward of a linear-attention layer's half, from d(x1).

        Mirrors the node's LayerBwd: the output projection, the z-gated norm,
        the delta rule, the gates, the L2 norms, the conv and the projections.
        """
        c = self.c
        p = f"layers.{i}."
        T = dx1.shape[0]
        NK, NV = c["linear_attention_k_heads"], c["linear_attention_v_heads"]
        DK, DV = c["linear_attention_key_dim"], c["linear_attention_value_dim"]
        KD, VD = NK * DK, NV * DV
        CH = 2 * KD + VD

        y, o_q, o_m = cache["o_proj"]
        dy, dwo = I.weight_matmul_bwd(dx1, o_q, o_m, y, *self.W(p + "o_proj"))
        grads[p + "o_proj"] = dwo

        # The z-gated norm: y = rdiv(rmsnorm(o) * silu(z), ONE).
        o, z = cache["o"], cache["z"]
        gain = np.asarray(self.t[p + "norm"], dtype=np.int64)
        do = np.zeros_like(o)
        dz = np.zeros_like(z)
        for t in range(T):
            for hh in range(NV):
                orow = o[t, hh]
                n, _ = I.rmsnorm_fwd(orow, gain)
                zrow = z[t, hh * DV:(hh + 1) * DV]
                drow = dy[t, hh * DV:(hh + 1) * DV]
                dn = I.rdiv(drow * I.silu(zrow), I.ONE)
                ds = I.rdiv(drow * n, I.ONE)
                dz[t, hh * DV:(hh + 1) * DV] = I.silu_bwd(ds, zrow)
                do[t, hh] = I.rmsnorm_bwd(dn, orow, gain, cache["on_rms"][t * NV + hh])

        # The recurrence.
        dq, dk, dv, dalpha, dbeta, _unused = deltanet.delta_rule_bwd(
            cache["q"], cache["k"], cache["v"], cache["alpha"], cache["beta"], do,
            np.zeros((NV, DV, DK), dtype=np.int64))

        # The gates: alpha = exp(gate), gate = a_scale * softplus(a + dt).
        alpha, beta = cache["alpha"], cache["beta"]
        a_scale = np.asarray(self.t[p + "a_scale"], dtype=np.int64)
        arg = cache["a_arg"]
        da = np.zeros((T, NV), dtype=np.int64)
        db = np.zeros((T, NV), dtype=np.int64)
        for t in range(T):
            for hh in range(NV):
                dgate = I.rdiv(dalpha[t, hh] * alpha[t, hh], I.ONE)
                dsp = I.rdiv(dgate * a_scale[hh], I.ONE)
                da[t, hh] = I.rdiv(dsp * I.sigmoid(arg[t, hh]), I.ONE)
                db[t, hh] = I.sigmoid_bwd(dbeta[t, hh], beta[t, hh])

        # The L2 norms, then the silu and the conv.
        conv = cache["conv"]
        dconv = np.zeros((T, CH), dtype=np.int64)
        for t in range(T):
            for kh in range(NK):
                xrow = I.silu(conv[t, kh * DK:(kh + 1) * DK])
                dconv[t, kh * DK:(kh + 1) * DK] = deltanet.l2norm_bwd(
                    xrow, cache["q_den"][t * NK + kh], dq[t, kh])
                xrow = I.silu(conv[t, KD + kh * DK:KD + (kh + 1) * DK])
                dconv[t, KD + kh * DK:KD + (kh + 1) * DK] = deltanet.l2norm_bwd(
                    xrow, cache["k_den"][t * NK + kh], dk[t, kh])
            dconv[t, 2 * KD:] = dv[t].reshape(-1)
        dscaled = np.zeros((T, CH), dtype=np.int64)
        for t in range(T):
            for ch in range(CH):
                dscaled[t, ch] = I.silu_bwd(dconv[t, ch], conv[t, ch])
        dmixed = deltanet.conv1d_causal_bwd(
            np.zeros((T, CH), dtype=np.int64), np.asarray(self.t[p + "conv.q"], dtype=np.int64),
            dscaled, np.asarray(self.t[p + "conv.s"], dtype=np.int64))

        # The seven projections; the output one is done above.
        h = cache["proj_in"][0]
        dh = np.zeros_like(h)
        pieces = [("q_proj", dmixed[:, :KD]), ("k_proj", dmixed[:, KD:2 * KD]),
                  ("v_proj", dmixed[:, 2 * KD:]), ("z_proj", dz),
                  ("b_proj", db), ("a_proj", da)]
        for j, (name, g) in enumerate(pieces):
            dhin, dw = I.weight_matmul_bwd(g, cache["proj_q"][j], cache["proj_m"][j], h,
                                           *self.W(p + name))
            dh += dhin
            grads[p + name] = dw

        x_in, h_rms = cache["input_norm"]
        return dx1 + I.rmsnorm_bwd(dh, x_in, self.t[p + "input_norm"], h_rms), grads

    def _layer_bwd(self, dx, i, cache):
        """One layer, backward. Returns (dx, {name: dw_raw})."""
        c = self.c
        T = dx.shape[0]
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        p = f"layers.{i}."
        grads = {}

        # --- the feed-forward part
        x1, h2_rms = cache["post_norm"]
        if "moe" in cache:
            h2, router, r_q, r_m, chosen, weights, experts, shared = cache["moe"]
            E, K = c["num_experts"], c["num_experts_per_tok"]
            dlogits = np.zeros_like(router)
            dshared = np.zeros_like(x1)
            for e, ec in enumerate(experts):
                if ec is None:
                    continue
                tokens, gin, g, g_q, g_m, u, u_q, u_m, gu, dn_q, dn_m, dn = ec
                n = len(tokens)
                ddn = np.zeros((n, x1.shape[1]), dtype=np.int64)
                for i, t in enumerate(tokens):
                    w = next(weights[t][j] for j in range(K) if chosen[t][j] == e)
                    ddn[i] = I.rdiv(dx[t] * w, I.ONE)
                    dlogits[t, e] = I.rdiv(int(np.dot(dx[t], dn[i])), I.ONE)
                dgu, ddown = I.weight_matmul_bwd(ddn, dn_q, dn_m, gu, *self.W(p + f"experts.{e}.down_proj"))
                grads[p + f"experts.{e}.down_proj"] = ddown
                dg = I.silu_bwd(I.rdiv(dgu * u, I.ONE), g)
                du = I.rdiv(dgu * I.silu(g), I.ONE)
                dha, dgate = I.weight_matmul_bwd(dg, g_q, g_m, gin, *self.W(p + f"experts.{e}.gate_proj"))
                dhb, dup = I.weight_matmul_bwd(du, u_q, u_m, gin, *self.W(p + f"experts.{e}.up_proj"))
                grads[p + f"experts.{e}.gate_proj"] = dgate
                grads[p + f"experts.{e}.up_proj"] = dup
                for i, t in enumerate(tokens):
                    dshared[t] += dha[i] + dhb[i]
            if shared is not None:
                gs, gs_q, gs_m, gw, sg, sg_q, sg_m, su, su_q, su_m, sgu, sd_q, sd_m, sd = shared
                dsd = I.rdiv(dx * gw[:, None], I.ONE)
                d_gate = I.rdiv(np.sum(dx * sd, axis=1), I.ONE)
                dgu, ddown = I.weight_matmul_bwd(dsd, sd_q, sd_m, sgu, *self.W(p + "shared_expert.down_proj"))
                grads[p + "shared_expert.down_proj"] = ddown
                dg = I.silu_bwd(I.rdiv(dgu * su, I.ONE), sg)
                du = I.rdiv(dgu * I.silu(sg), I.ONE)
                dha, dgate = I.weight_matmul_bwd(dg, sg_q, sg_m, h2, *self.W(p + "shared_expert.gate_proj"))
                dhb, dup = I.weight_matmul_bwd(du, su_q, su_m, h2, *self.W(p + "shared_expert.up_proj"))
                grads[p + "shared_expert.gate_proj"] = dgate
                grads[p + "shared_expert.up_proj"] = dup
                dshared += dha + dhb
                if c.get("shared_expert_gate", 0):
                    d_score = I.rdiv(d_gate * I.rdiv(gw * (I.ONE - gw), I.ONE), I.ONE)
                    dh_gate, d_gate_w = I.weight_matmul_bwd(d_score[:, None], gs_q, gs_m, h2, *self.W(p + "shared_gate"))
                    grads[p + "shared_gate"] = d_gate_w
                    dshared += dh_gate
            # The softmax's Jacobian over the chosen scores; the top-k choice is
            # treated as constant (a straight-through estimator).
            for t in range(T):
                mean = np.int64(0)
                for j in range(K):
                    e = chosen[t][j]
                    mean += I.rdiv(weights[t][j] * dlogits[t, e], I.ONE)
                for j in range(K):
                    e = chosen[t][j]
                    dlogits[t, e] = I.rdiv(weights[t][j] * (dlogits[t, e] - mean), I.ONE)
            dh_router, d_router_w = I.weight_matmul_bwd(dlogits, r_q, r_m, h2, *self.W(p + "router"))
            grads[p + "router"] = d_router_w
            dh2 = dshared + dh_router
            dx1 = dx + I.rmsnorm_bwd(dh2, x1, self.t[p + "post_norm"], h2_rms)
        else:
            h2, g, g_q, g_m, u, u_q, u_m = cache["ffn"]
            gu, dn_q, dn_m = cache["down_proj"]
            dx1 = dx.copy()
            dgu, ddown = I.weight_matmul_bwd(dx, dn_q, dn_m, gu, *self.W(p + "down_proj"))
            grads[p + "down_proj"] = ddown
            # gu = silu(g) * u
            dsilu = I.rdiv(dgu * u, I.ONE)
            dg = I.silu_bwd(dsilu, g)
            du = I.rdiv(dgu * I.silu(g), I.ONE)
            dh2a, dgate = I.weight_matmul_bwd(dg, g_q, g_m, h2, *self.W(p + "gate_proj"))
            dh2b, dup = I.weight_matmul_bwd(du, u_q, u_m, h2, *self.W(p + "up_proj"))
            dh2 = dh2a + dh2b
            grads[p + "gate_proj"] = dgate
            grads[p + "up_proj"] = dup
            # h2 = rmsnorm(x1)
            dx1 = dx1 + I.rmsnorm_bwd(dh2, x1, self.t[p + "post_norm"], h2_rms)

        if self.is_linear_layer(i):
            return self._linear_attn_bwd(dx1, i, cache, grads)

        # --- the attention part
        att, o_q, o_m = cache["o_proj"]
        datt, do = I.weight_matmul_bwd(dx1, o_q, o_m, att, *self.W(p + "o_proj"))
        grads[p + "o_proj"] = do
        dx = dx1 + datt

        att_in, prs, qr, kr, v = cache["att"]
        dqr = np.zeros_like(qr)
        dkr = np.zeros_like(kr)
        dvr = np.zeros(v.shape, dtype=np.int64)
        for hh in range(H):
            kv = hh // (H // KV)
            pr = prs[hh]
            datt_h = datt.reshape(T, H, D)[:, hh]
            v_kv = v[:, kv]
            # dpr[b] = sum_d datt[a][d] * v[b][d]
            dpr = I.rdiv(datt_h.astype(np.float64) @ v_kv.astype(np.float64).T, I.ONE).astype(np.int64)
            # dv[b][d] = sum_a pr[a][b] * datt[a][d]
            dv_kv = I.rdiv(pr.astype(np.float64).T @ datt_h.astype(np.float64), I.ONE).astype(np.int64)
            # the softmax's Jacobian
            dsc = I.softmax_bwd(dpr, pr)
            # sc = dot * isq
            ddot = I.rdiv(dsc * self.isq, I.ONE)
            dqr[:, hh] = I.rdiv(ddot.astype(np.float64) @ kr[:, kv].astype(np.float64), I.ONE).astype(np.int64)
            dkr[:, kv] += I.rdiv(ddot.astype(np.float64).T @ qr[:, hh].astype(np.float64), I.ONE).astype(np.int64)
            dvr[:, kv] += dv_kv

        # the rotary embedding, then the norm in front of it
        qn, qn_rms, _ = cache["qrope"]
        kn, kn_rms, _ = cache["krope"]
        c_rope = self.t["rope.cos"][:T, None, :].astype(np.int64)
        s_rope = self.t["rope.sin"][:T, None, :].astype(np.int64)
        dqr = I.rope_bwd(dqr, c_rope, s_rope)
        dkr = I.rope_bwd(dkr, c_rope, s_rope)
        if c.get("qk_norm", 1):
            dq = I.rmsnorm_bwd(dqr, qn, self.t[p + "q_norm"], qn_rms).reshape(T, H * D)
            dk = I.rmsnorm_bwd(dkr, kn, self.t[p + "k_norm"], kn_rms).reshape(T, KV * D)
        else:
            dq = dqr.reshape(T, H * D)
            dk = dkr.reshape(T, KV * D)

        # the three projections
        h, q_q, q_m, k_q, k_m, v_q, v_m = cache["qkv"]
        dh = np.zeros_like(h)
        dha, dq_w = I.weight_matmul_bwd(dq, q_q, q_m, h, *self.W(p + "q_proj"))
        dhb, dk_w = I.weight_matmul_bwd(dk, k_q, k_m, h, *self.W(p + "k_proj"))
        dhc, dv_w = I.weight_matmul_bwd(dvr.reshape(T, KV * D), v_q, v_m, h, *self.W(p + "v_proj"))
        dh = dha + dhb + dhc
        grads[p + "q_proj"] = dq_w
        grads[p + "k_proj"] = dk_w
        grads[p + "v_proj"] = dv_w

        # h = rmsnorm(x)
        x_in, h_rms = cache["input_norm"]
        dx = dx + I.rmsnorm_bwd(dh, x_in, self.t[p + "input_norm"], h_rms)
        return dx, grads

    def backward(self, ids, targets):
        """The gradients of the next-token cross-entropy.

        ids is the token sequence; targets[t] is the token that follows
        ids[t]. The last position has no target and is not used, so the loss
        is the sum of the cross-entropies of the T - 1 positions that do.

        Returns {name: (int8 values, per-row scale)} for every weight tensor
        the loss depends on. Under the v1 profile the scale is a power of two
        and its exponent is what is stored.
        """
        c = self.c
        T = len(ids)
        assert 1 < T <= c["max_positions"]
        H = c["num_attention_heads"]
        ids = np.asarray(ids)
        targets = np.asarray(targets)
        P = T - 1

        # --- the embedding
        # The last token is only a target: the forward runs on the first P
        # positions, each of which predicts the token that follows it.
        ids_f = ids[:P]
        eq = self.t["embed.q"][ids_f].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids_f], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))

        # --- the layers: one cache per layer per pass, and the state and rms
        # of each inter-pass norm for its backward
        n_loops = c.get("num_loops", 1)
        caches = []
        mid = []
        for loop in range(n_loops):
            for i in range(c["num_hidden_layers"]):
                if self.is_linear_layer(i):
                    x, cache = self._linear_attn_train(x, i)
                    x, cache = self._ffn_fwd(x, i, cache)
                else:
                    x, cache = self._layer_fwd(x, i)
                caches.append(cache)
            if loop + 1 < n_loops and not c.get("skip_loop_final_norm", 0):
                before = np.array(x, copy=True)
                x, rms = I.rmsnorm_fwd(x, self.t["norm"])
                mid.append((before, rms))

        # --- the head
        hn, hn_rms = I.rmsnorm_fwd(x, self.t["norm"])
        q, m = I.quantize_groups(hn)
        wq, ws = self.head_weights()
        logits = I.weight_matmul(q, m, wq, ws)
        pr = I.softmax_rows(logits)
        # the gradient of the logits of the cross-entropy is p - onehot
        dlogits = pr.copy()
        dlogits[np.arange(P), targets[:P]] -= I.ONE

        dhn, dhead = I.weight_matmul_bwd(dlogits, q, m, hn, wq, ws)
        dx = I.rmsnorm_bwd(dhn, x, self.t["norm"], hn_rms)

        # --- the layers, backward: the passes in reverse, the norm between
        # them too, and the shared weights' gradients summed
        raw = {"lm_head": dhead}
        L = c["num_hidden_layers"]
        for loop in reversed(range(n_loops)):
            for i in reversed(range(L)):
                dx, gr = self._layer_bwd(dx, i, caches[loop * L + i])
                for name, value in gr.items():
                    raw[name] = raw[name] + value if name in raw else value
            if loop > 0 and not c.get("skip_loop_final_norm", 0):
                before, rms = mid[loop - 1]
                dx = I.rmsnorm_bwd(dx, before, self.t["norm"], rms)

        # --- the embedding's gradient
        # x = rdiv(eq * es, 2^14), so the gradient of eq is dx * es / 2^30.
        deq = I.rdiv(dx * es[:, None], np.int64(1) << I.WS_SHIFT)
        demb = np.zeros((c["vocab_size"], c["hidden_size"]), dtype=np.int64)
        np.add.at(demb, ids_f, deq)
        raw["embed"] = demb

        # --- the quantization
        out = {}
        for name, r in raw.items():
            out[name] = I.quantize_grad_rows(r)
        return out
