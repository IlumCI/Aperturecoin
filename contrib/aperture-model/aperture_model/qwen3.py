# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Qwen3-Embedding forward passes: float32 reference and the integer profile.

The float pass follows the Hugging Face Qwen3 implementation and is used only
to measure conversion quality. The integer pass is the normative protocol
model computation (profile "aperture-int-v0", doc/protocol-model.md).
"""

import numpy as np

from . import apm
from . import intops as I
from .hf import SafeTensors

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

class FloatModel:
    def __init__(self, st_path, cfg):
        self.st = SafeTensors(st_path)
        self.c = cfg
        self.embed = self.st.get("embed_tokens.weight")
        cos, sin = rope_tables(cfg["head_dim"], cfg["rope_theta"], MAX_POS)
        self.cos, self.sin = cos.astype(np.float32), sin.astype(np.float32)

    def w(self, k):
        return self.st.get(k)

    @staticmethod
    def rms(x, g, eps):
        v = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
        return (x / np.sqrt(v + eps)) * g

    def rope(self, x, T):
        h = x.shape[-1] // 2
        c, s = self.cos[:T, None, :], self.sin[:T, None, :]
        x1, x2 = x[..., :h], x[..., h:]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)

    def embed_ids(self, ids):
        c = self.c
        T, H, KV, D = len(ids), c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        eps = c["rms_norm_eps"]
        x = self.embed[ids].astype(np.float32)
        mask = np.tril(np.ones((T, T), dtype=bool))
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            h = self.rms(x, self.w(p + "input_layernorm.weight"), eps)
            q = (h @ self.w(_proj_key(i, "q_proj")).T).reshape(T, H, D)
            k = (h @ self.w(_proj_key(i, "k_proj")).T).reshape(T, KV, D)
            v = (h @ self.w(_proj_key(i, "v_proj")).T).reshape(T, KV, D)
            q = self.rope(self.rms(q, self.w(p + "self_attn.q_norm.weight"), eps), T)
            k = self.rope(self.rms(k, self.w(p + "self_attn.k_norm.weight"), eps), T)
            out = np.empty((T, H, D), dtype=np.float32)
            for hh in range(H):
                kv = hh // (H // KV)
                s = (q[:, hh] @ k[:, kv].T) / np.sqrt(D)
                s = np.where(mask, s, -np.inf)
                s = np.exp(s - s.max(axis=-1, keepdims=True))
                out[:, hh] = (s / s.sum(axis=-1, keepdims=True)) @ v[:, kv]
            x = x + out.reshape(T, H * D) @ self.w(_proj_key(i, "o_proj")).T
            h = self.rms(x, self.w(p + "post_attention_layernorm.weight"), eps)
            g = h @ self.w(_proj_key(i, "gate_proj")).T
            u = h @ self.w(_proj_key(i, "up_proj")).T
            x = x + ((g / (1 + np.exp(-np.clip(g, -80, 80)))) * u) @ self.w(_proj_key(i, "down_proj")).T
        x = self.rms(x, self.w("norm.weight"), eps)
        e = x[-1]
        return e / np.linalg.norm(e)


# ---------------------------------------------------------------- convert --

def convert(st_path, hf_cfg, tokenizer_path, out_path):
    """Quantize a Hugging Face Qwen3-Embedding checkpoint to an .apm file."""
    st = SafeTensors(st_path)
    D = hf_cfg["head_dim"]
    config = {
        "profile": "aperture-int-v0",
        "arch": "qwen3-embedding",
        "hidden_size": hf_cfg["hidden_size"],
        "intermediate_size": hf_cfg["intermediate_size"],
        "num_hidden_layers": hf_cfg["num_hidden_layers"],
        "num_attention_heads": hf_cfg["num_attention_heads"],
        "num_key_value_heads": hf_cfg["num_key_value_heads"],
        "head_dim": D,
        "vocab_size": hf_cfg["vocab_size"],
        "max_positions": MAX_POS,
        "eos_token_id": hf_cfg["eos_token_id"],
        "pooling": "last_token",
        "qmax": I.QMAX,
        "tokenizer_blake3": apm.blake3_file(tokenizer_path),
        "source": "Qwen/Qwen3-Embedding-0.6B (Apache-2.0)",
    }
    tensors = []

    def q16(name, key):
        tensors.append((name, np.rint(st.get(key).astype(np.float64) * I.ONE).astype(np.int64)))

    def weight(name, w, qmax):
        w = w.astype(np.float64)
        s = np.max(np.abs(w), axis=1) / qmax
        s = np.where(s == 0, 1.0, s)
        tensors.append((name + ".q", np.clip(np.rint(w / s[:, None]), -qmax, qmax).astype(np.int8)))
        tensors.append((name + ".s", np.rint(s * (1 << I.WS_SHIFT)).astype(np.int64)))

    weight("embed", st.get("embed_tokens.weight"), 127)
    for i in range(hf_cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        q16(p + "input_norm", p + "input_layernorm.weight")
        q16(p + "post_norm", p + "post_attention_layernorm.weight")
        q16(p + "q_norm", p + "self_attn.q_norm.weight")
        q16(p + "k_norm", p + "self_attn.k_norm.weight")
        for pr in PROJ:
            weight(p + pr, st.get(_proj_key(i, pr)), I.QMAX)
    q16("norm", "norm.weight")
    cos, sin = rope_tables(D, hf_cfg["rope_theta"], MAX_POS)
    tensors.append(("rope.cos", np.rint(cos * I.ONE).astype(np.int64)))
    tensors.append(("rope.sin", np.rint(sin * I.ONE).astype(np.int64)))
    return apm.write(out_path, config, tensors)


class _Xof:
    def __init__(self, seed):
        self.h = apm._blake3(seed)
        self.pos = 0

    def read(self, n):
        out = self.h.digest(length=n, seek=self.pos)
        self.pos += n
        return out


def tiny_model(out_path, seed=1):
    """Deterministic random-weight model in the same architecture, for regtest
    and test vectors. Tokenizer: raw UTF-8 bytes (ids 0..255), EOS = 256.

    All values come from BLAKE3-XOF("ApertureTinyModel/v0" || seed as u32 LE),
    read sequentially, so other implementations can regenerate the model
    without this code: int8 weight = (byte mod (2*qmax+1)) - qmax; scale =
    2^20 + (u32 LE mod 3*2^20); norm = ONE/2 + (u32 LE mod 3*ONE/2).
    """
    xof = _Xof(b"ApertureTinyModel/v0" + int(seed).to_bytes(4, "little"))
    H, L, NH, KV, D, FF, V = 256, 2, 2, 1, 128, 768, 257
    config = {
        "profile": "aperture-int-v0", "arch": "qwen3-embedding",
        "hidden_size": H, "intermediate_size": FF, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": KV, "head_dim": D,
        "vocab_size": V, "max_positions": 64, "eos_token_id": 256,
        "pooling": "last_token", "qmax": I.QMAX, "tokenizer": "bytes",
        "tokenizer_blake3": apm.blake3_hex(b"bytes"), "source": f"tiny_model(seed={seed})",
    }
    tensors = []

    def weight(name, dout, din, qmax):
        b = np.frombuffer(xof.read(dout * din), dtype=np.uint8).astype(np.int64)
        tensors.append((name + ".q", ((b % (2 * qmax + 1)) - qmax).astype(np.int8).reshape(dout, din)))
        u = np.frombuffer(xof.read(4 * dout), dtype="<u4").astype(np.int64)
        tensors.append((name + ".s", (1 << 20) + u % (3 << 20)))

    def norm(name, d):
        u = np.frombuffer(xof.read(4 * d), dtype="<u4").astype(np.int64)
        tensors.append((name, I.ONE // 2 + u % (3 * I.ONE // 2)))

    weight("embed", V, H, 127)
    shapes = {"q_proj": (NH * D, H), "k_proj": (KV * D, H), "v_proj": (KV * D, H), "o_proj": (H, NH * D),
              "gate_proj": (FF, H), "up_proj": (FF, H), "down_proj": (H, FF)}
    for i in range(L):
        p = f"layers.{i}."
        norm(p + "input_norm", H)
        norm(p + "post_norm", H)
        norm(p + "q_norm", D)
        norm(p + "k_norm", D)
        for pr in PROJ:
            weight(p + pr, *shapes[pr], I.QMAX)
    norm("norm", H)
    cos, sin = rope_tables(D, 1e6, 64)
    tensors.append(("rope.cos", np.rint(cos * I.ONE).astype(np.int64)))
    tensors.append(("rope.sin", np.rint(sin * I.ONE).astype(np.int64)))
    return apm.write(out_path, config, tensors)


def tiny_decoder_model(out_path, seed=1):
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


# ---------------------------------------------------------------- integer --

class IntModel:
    """Normative integer forward pass over an .apm model."""

    def __init__(self, apm_path):
        self.c, self.t = apm.read(apm_path)
        self.isq = I.attention_scale(self.c["head_dim"])
        self._wcache = {}
        # Under the v1 profile the stored weight scale is an exponent and the
        # scale is 2^exponent (doc/protocol-model-v3.md).
        self.exponent_scales = self.c["profile"] == "aperture-int-v1"

    def W(self, name):
        if name not in self._wcache:
            ws = np.asarray(self.t[name + ".s"], dtype=np.int64)
            if self.exponent_scales:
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
        q, m = I.quantize_groups(x, per_tensor=self.exponent_scales)
        wq, ws = self.W(name)
        if trace is not None:
            trace.append((name, q, m))
        return I.weight_matmul(q, m, wq, ws)

    def head_weights(self):
        """The decoder head's (int8 weights, weight scales)."""
        wq = self.t["lm_head.weight"].astype(np.float64)
        ws = np.asarray(self.t["lm_head.scale"], dtype=np.int64)
        if self.exponent_scales:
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

    def embed_ids(self, ids, trace=None):
        """ids: token ids ending with EOS. Returns the int8 embedding [hidden]."""
        c = self.c
        T = len(ids)
        assert 0 < T <= c["max_positions"]
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        ids = np.asarray(ids)
        eq = self.t["embed.q"][ids].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))
        mask = np.tril(np.ones((T, T), dtype=bool))
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            h = I.rmsnorm(x, self.t[p + "input_norm"])
            q = self.linear(h, p + "q_proj", trace).reshape(T, H, D)
            k = self.linear(h, p + "k_proj", trace).reshape(T, KV, D)
            v = self.linear(h, p + "v_proj", trace).reshape(T, KV, D)
            q = self.rope(I.rmsnorm(q, self.t[p + "q_norm"]), T)
            k = self.rope(I.rmsnorm(k, self.t[p + "k_norm"]), T)
            out = np.empty((T, H, D), dtype=np.int64)
            for hh in range(H):
                kv = hh // (H // KV)
                s = I.rdiv(I.rdiv(q[:, hh] @ k[:, kv].T, I.ONE) * self.isq, I.ONE)
                pr = I.softmax_rows(s, mask)
                out[:, hh] = I.rdiv(pr @ v[:, kv], I.ONE)
            x = x + self.linear(out.reshape(T, H * D), p + "o_proj", trace)
            h = I.rmsnorm(x, self.t[p + "post_norm"])
            g = self.linear(h, p + "gate_proj", trace)
            u = self.linear(h, p + "up_proj", trace)
            x = x + self.linear(I.rdiv(I.silu(g) * u, I.ONE), p + "down_proj", trace)
        x = I.rmsnorm(x, self.t["norm"])
        return I.to_int8_direction(x[-1])

    def logits(self, ids):
        """The decoder head's logits for the last token, one per vocabulary entry."""
        c = self.c
        T = len(ids)
        assert 0 < T <= c["max_positions"]
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        ids = np.asarray(ids)
        eq = self.t["embed.q"][ids].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))
        mask = np.tril(np.ones((T, T), dtype=bool))
        for i in range(c["num_hidden_layers"]):
            p = f"layers.{i}."
            h = I.rmsnorm(x, self.t[p + "input_norm"])
            q = self.linear(h, p + "q_proj").reshape(T, H, D)
            k = self.linear(h, p + "k_proj").reshape(T, KV, D)
            v = self.linear(h, p + "v_proj").reshape(T, KV, D)
            q = self.rope(I.rmsnorm(q, self.t[p + "q_norm"]), T)
            k = self.rope(I.rmsnorm(k, self.t[p + "k_norm"]), T)
            out = np.empty((T, H, D), dtype=np.int64)
            for hh in range(H):
                kv = hh // (H // KV)
                sc = I.rdiv(I.rdiv(q[:, hh] @ k[:, kv].T, I.ONE) * self.isq, I.ONE)
                pr = I.softmax_rows(sc, mask)
                out[:, hh] = I.rdiv(pr @ v[:, kv], I.ONE)
            x = x + self.linear(out.reshape(T, H * D), p + "o_proj")
            h = I.rmsnorm(x, self.t[p + "post_norm"])
            g = self.linear(h, p + "gate_proj")
            u = self.linear(h, p + "up_proj")
            x = x + self.linear(I.rdiv(I.silu(g) * u, I.ONE), p + "down_proj")
        # The last token's hidden state, normalized, then the decoder head. There
        # is no pooling and no max-abs scaling under the decoder profile.
        last = I.rmsnorm(x[-1:], self.t["norm"])
        q, m = I.quantize_groups(last, per_tensor=self.exponent_scales)
        wq, ws = self.head_weights()
        return I.weight_matmul(q, m, wq, ws)[0]

    def decode(self, ids):
        """Greedy decode: the largest logit, ties broken by the smaller index."""
        lg = self.logits(ids)
        return int(np.argmax(lg))

    # ------------------------------------------------------------ backward --

    def _lin(self, x, name):
        """(y, q, m) for one weight matmul, keeping what the backward needs."""
        q, m = I.quantize_groups(x, per_tensor=self.exponent_scales)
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
        out = []
        for _ in range(c["num_hidden_layers"]):
            out.extend([H, H, H, QD, H, H, FF])
        return out

    def training_trace(self, ids):
        """The training forward pass: every weight matmul's quantized input.

        This is the forward pass the backward pass differentiates, so the
        activations are the ones the training used. The forward runs over the
        positions that have a target, so the last token of the sequence is a
        target and not an input.

        Returns a list of (op, rows, d_in, q): the op is the matmul's index
        in the model, which is the index the proof of work's ticket names;
        the rows are the positions; the d_in is the width of the activation
        the matmul consumed; the q is the int8 activation, row after row.

        The decoder head is not among them: it is not ticket-eligible.
        """
        c = self.c
        T = len(ids)
        assert 1 < T <= c["max_positions"]
        assert self.exponent_scales, "the training forward pass needs the v1 decoder profile"
        d_ins = self.op_d_ins()
        P = T - 1
        ids_f = np.asarray(ids)[:P]
        eq = self.t["embed.q"][ids_f].astype(np.int64)
        es = np.asarray(self.t["embed.s"][ids_f], dtype=np.int64)
        x = I.rdiv(eq * es[:, None], 1 << (I.WS_SHIFT - I.FRAC))
        trace = []
        for i in range(c["num_hidden_layers"]):
            x, cache = self._layer_fwd(x, i)
            _, q_q, _, k_q, _, v_q, _ = cache["qkv"]
            _, o_q, _ = cache["o_proj"]
            _, _, g_q, _, _, u_q, _ = cache["ffn"]
            _, dn_q, _ = cache["down_proj"]
            base = i * 7
            for j, one in enumerate((q_q, k_q, v_q, o_q, g_q, u_q, dn_q)):
                # The quantization is (T, groups, GROUP); the activation is
                # (T, d_in), row after row.
                trace.append((base + j, P, d_ins[base + j],
                              one.reshape(P, d_ins[base + j])))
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

        qn, qn_rms = I.rmsnorm_fwd(q.reshape(T, H, D), self.t[p + "q_norm"])
        kn, kn_rms = I.rmsnorm_fwd(k.reshape(T, KV, D), self.t[p + "k_norm"])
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

        h2, h2_rms = I.rmsnorm_fwd(x1, self.t[p + "post_norm"])
        cache["post_norm"] = (x1, h2_rms)
        g, g_q, g_m = self._lin(h2, p + "gate_proj")
        u, u_q, u_m = self._lin(h2, p + "up_proj")
        cache["ffn"] = (h2, g, g_q, g_m, u, u_q, u_m)
        gu = I.rdiv(I.silu(g) * u, I.ONE)
        dn, dn_q, dn_m = self._lin(gu, p + "down_proj")
        cache["down_proj"] = (gu, dn_q, dn_m)
        x2 = x1 + dn
        return x2, cache

    def _layer_bwd(self, dx, i, cache):
        """One layer, backward. Returns (dx, {name: dw_raw})."""
        c = self.c
        T = dx.shape[0]
        H, KV, D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        p = f"layers.{i}."
        grads = {}

        # --- the feed-forward part
        x1, h2_rms = cache["post_norm"]
        h2, g, g_q, g_m, u, u_q, u_m = cache["ffn"]
        gu, dn_q, dn_m = cache["down_proj"]
        dx1 = dx.copy()
        dgu, ddown = I.weight_matmul_bwd(dx, dn_q, dn_m, gu, *self.W(p + "down_proj"))
        grads[p + "down_proj"] = ddown
        # gu = silu(g) * u
        dsilu = I.rdiv(dgu * u, I.ONE)
        dg = I.silu_bwd(dsilu, g)
        du = I.rdiv(dgu * I.silu(g), I.ONE)
        dh2 = np.zeros_like(h2)
        dh2a, dgate = I.weight_matmul_bwd(dg, g_q, g_m, h2, *self.W(p + "gate_proj"))
        dh2b, dup = I.weight_matmul_bwd(du, u_q, u_m, h2, *self.W(p + "up_proj"))
        dh2 = dh2a + dh2b
        grads[p + "gate_proj"] = dgate
        grads[p + "up_proj"] = dup
        # h2 = rmsnorm(x1)
        dx1 = dx1 + I.rmsnorm_bwd(dh2, x1, self.t[p + "post_norm"], h2_rms)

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
        dq = I.rmsnorm_bwd(dqr, qn, self.t[p + "q_norm"], qn_rms).reshape(T, H * D)
        dk = I.rmsnorm_bwd(dkr, kn, self.t[p + "k_norm"], kn_rms).reshape(T, KV * D)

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

        # --- the layers
        caches = []
        for i in range(c["num_hidden_layers"]):
            x, cache = self._layer_fwd(x, i)
            caches.append(cache)

        # --- the head
        hn, hn_rms = I.rmsnorm_fwd(x, self.t["norm"])
        q, m = I.quantize_groups(hn, per_tensor=self.exponent_scales)
        wq, ws = self.head_weights()
        logits = I.weight_matmul(q, m, wq, ws)
        pr = I.softmax_rows(logits)
        # the gradient of the logits of the cross-entropy is p - onehot
        dlogits = pr.copy()
        dlogits[np.arange(P), targets[:P]] -= I.ONE

        dhn, dhead = I.weight_matmul_bwd(dlogits, q, m, hn, wq, ws)
        dx = I.rmsnorm_bwd(dhn, x, self.t["norm"], hn_rms)

        # --- the layers, backward
        raw = {"lm_head": dhead}
        for i in reversed(range(c["num_hidden_layers"])):
            dx, gr = self._layer_bwd(dx, i, caches[i])
            raw.update(gr)

        # --- the embedding's gradient
        # x = rdiv(eq * es, 2^14), so the gradient of eq is dx * es / 2^30.
        deq = I.rdiv(dx * es[:, None], np.int64(1) << I.WS_SHIFT)
        demb = np.zeros((c["vocab_size"], c["hidden_size"]), dtype=np.int64)
        np.add.at(demb, ids_f, deq)
        raw["embed"] = demb

        # --- the quantization
        out = {}
        for name, r in raw.items():
            out[name] = I.quantize_grad_rows(r, exponent=self.exponent_scales)
        return out
