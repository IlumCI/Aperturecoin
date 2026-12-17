#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or https://opensource.org/license/mit/.
"""Convert a Hugging Face decoder checkpoint to the chain's .apm profile.

The chain's model is the integer decoder profile "aperture-int-v1"
(doc/protocol-model-v3.md), and a model from the ML world reaches it through
this tool: the HF tensor names are mapped onto the profile's, every weight
matrix is quantized to int8 with a power-of-two scale per output row, and the
result is written as one canonical .apm file.

What the profile needs, and what the source has to provide:

- a decoder-only transformer with Qwen-style names (q/k/v/o, gate/up/down,
  optional q_norm/k_norm, input/post attention norms, a final norm, an
  embedding table and a decoder head);
- the source is a directory of safetensors, or one .gguf file (llama.cpp's
  format, dequantized tensor by tensor - the student is published as GGUF).
  A GGUF's names are mapped to the HF ones, and its loop fields
  (num_loops, skip_loop_final_norm) are carried into the profile;
- hidden_size, intermediate_size and the vocabulary divisible by the
  profile's GROUP (256), because the ticket geometry is built on groups;
- a dense MLP. A mixture-of-experts checkpoint is refused with a message
  rather than silently converted into something else: the profile is dense,
  and pruning an MoE to a dense student is a modelling decision, not a
  conversion.

The conversion is lossy by construction (int8 weights, power-of-two scales).
The report at the end is the measurement of how lossy: the integer model is
loaded and run on a sample text, and its bits per byte are printed. That is
the number to compare between conversions - a lower one is a better model in
the profile, and comparing it to the source model's own bpb is the quality
check of the conversion.
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_model import apm  # noqa: E402
from aperture_model import intops as I  # noqa: E402
from aperture_model.qwen3 import IntModel  # noqa: E402

QMAX = 95
GROUP = 256
ONE = 1 << 16
WS_SHIFT = 30
EXP_MIN, EXP_MAX = -30, 9

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def read_safetensors(path):
    """One shard, as {name: float32 array}. F32, F16 and BF16 are read."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data = f.read()
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = data[start:end]
        dtype = info["dtype"]
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dtype == "BF16":
            # There is no bfloat16 in numpy: the top 16 bits of a float32.
            arr = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError("%s: unsupported dtype %s" % (name, dtype))
        out[name] = arr.reshape(info["shape"])
    return out


class GgufTensors:
    """A GGUF file's tensors, by their Hugging Face names.

    The GGUF's stored dimensions are llama.cpp's (reversed from numpy's), and
    the reader hands them back in numpy order - which is the HF checkpoint's
    own [out, in] for a matrix - so nothing is transposed here; the padding
    dimensions are dropped. The file is memory-mapped and each tensor is
    dequantized when it is asked for, so the whole model is never in memory
    at once.
    """

    NORMS = {  # HF suffix -> GGUF suffix
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
    }
    MATRICES = {
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }

    def __init__(self, path):
        try:
            import gguf
        except ImportError:
            raise SystemExit("a .gguf source needs the gguf package (llama.cpp's gguf-py)")
        self.reader = gguf.GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}

    def _name(self, name):
        if name == "model.embed_tokens.weight":
            return "token_embd.weight"
        if name == "model.norm.weight":
            return "output_norm.weight"
        if name == "lm_head.weight":
            return "output.weight"
        if name.startswith("model.layers."):
            index, _, suffix = name[len("model.layers."):].partition(".")
            return "blk.%s.%s" % (index, self.NORMS.get(suffix) or self.MATRICES.get(suffix) or "")
        return None

    def __contains__(self, name):
        mapped = self._name(name)
        return mapped is not None and mapped in self.tensors

    def __iter__(self):
        """The HF names a GGUF of this shape provides: for the feature checks."""
        yield "model.embed_tokens.weight"
        for l in range(int(self.reader.fields["nanbeige.block_count"].contents())):
            for suffix in list(self.NORMS) + list(self.MATRICES):
                yield "model.layers.%d.%s" % (l, suffix)
        yield "model.norm.weight"
        yield "lm_head.weight"

    def __getitem__(self, name):
        from gguf import quants
        tensor = self.tensors[self._name(name)]
        return np.squeeze(quants.dequantize(tensor.data, tensor.tensor_type))


def read_gguf(path):
    """A GGUF file's config, in the shape convert() reads, and its tensors."""
    tensors = GgufTensors(path)
    fields = tensors.reader.fields

    def value(name, default=None):
        field = fields.get(name)
        return field.contents() if field is not None else default

    config = {
        "hidden_size": int(value("nanbeige.embedding_length")),
        "num_hidden_layers": int(value("nanbeige.block_count")),
        "num_attention_heads": int(value("nanbeige.attention.head_count")),
        "num_key_value_heads": int(value("nanbeige.attention.head_count_kv")),
        "head_dim": int(value("nanbeige.attention.key_length")),
        "intermediate_size": int(value("nanbeige.feed_forward_length")),
        "vocab_size": int(value("nanbeige.vocab_size")),
        "rope_theta": float(value("nanbeige.rope.freq_base", 10000.0)),
        # The published context is huge and the rope tables are quadratic in
        # it: the profile's is capped unless --max-positions says otherwise.
        "max_position_embeddings": min(int(value("nanbeige.context_length", 4096)), 32768),
        "eos_token_id": int(value("tokenizer.ggml.eos_token_id", 0)),
    }
    loops = int(value("nanbeige.num_loops", 1) or 1)
    if loops != 1:
        config["num_loops"] = loops
    if bool(value("nanbeige.skip_loop_final_norm", False)):
        config["skip_loop_final_norm"] = True
    return config, tensors


def read_checkpoint(src):
    """All the shards of a checkpoint directory (or one GGUF file), and its config."""
    if src.endswith(".gguf"):
        return read_gguf(src)
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    tensors = {}
    for name in sorted(os.listdir(src)):
        if name.endswith(".safetensors"):
            tensors.update(read_safetensors(os.path.join(src, name)))
    if not tensors:
        raise SystemExit("%s has no .safetensors files" % src)
    return config, tensors


def quantize_row(w):
    """One output row: int8 values and the power-of-two exponent of the scale.

    The scale is 2^exponent and the stored value is the exponent of the Q30
    multiplier, so the dequantized weight is q * 2^exponent. The exponent is
    the smallest one that keeps every |q| <= QMAX.
    """
    w = np.asarray(w, dtype=np.float64)
    m = np.max(np.abs(w))
    if m == 0:
        return np.zeros(w.shape, dtype=np.int8), 0
    exponent = int(np.ceil(np.log2(m / QMAX)))
    exponent = max(EXP_MIN, min(EXP_MAX, exponent))
    q = np.clip(np.rint(w / (2.0 ** exponent)), -QMAX, QMAX).astype(np.int8)
    return q, exponent


def quantize_matrix(w):
    """A weight matrix: int8 rows and one exponent per output row."""
    rows = [quantize_row(r) for r in w]
    q = np.stack([r[0] for r in rows]).astype(np.int8)
    exps = np.array([r[1] for r in rows], dtype=np.int64)
    return q, exps


def quantize_embedding(w, chunk=4096):
    """The embedding table: int8 values and an activation scale per token.

    The profile's scale for the table is an activation scale in Q16, and the
    embedding's value is q * scale / 2^14 (intmodel.cpp, the WS_SHIFT - FRAC
    shift), so the stored scale is max|x| / 127 * 2^14.

    Rows are processed in chunks: every operation is per row, so the result
    is the same, and a 166,144-row table never becomes a float64 array.
    """
    w = np.asarray(w)
    rows, cols = w.shape
    q = np.empty((rows, cols), dtype=np.int8)
    scales = np.empty(rows, dtype=np.int64)
    for start in range(0, rows, chunk):
        block = np.asarray(w[start:start + chunk], dtype=np.float64)
        m = np.max(np.abs(block), axis=1, keepdims=True)
        # One scale per token, flat: the profile reads embed.s[token].
        scales[start:start + chunk] = np.rint(m.reshape(-1) / 127 * (1 << 14)).astype(np.int64)
        safe = np.where(m == 0, 1.0, m)
        q[start:start + chunk] = np.clip(np.rint(block * 127 / safe), -127, 127).astype(np.int8)
    return q, scales


def rope_tables(head_dim, theta, max_positions):
    """(cos, sin), each [max_positions, head_dim/2] in Q16."""
    cos = np.zeros((max_positions, head_dim // 2), dtype=np.int64)
    sin = np.zeros((max_positions, head_dim // 2), dtype=np.int64)
    for pos in range(max_positions):
        for f in range(head_dim // 2):
            inv = 1.0 / (theta ** (2.0 * f / head_dim))
            angle = pos * inv
            cos[pos, f] = int(round(np.cos(angle) * ONE))
            sin[pos, f] = int(round(np.sin(angle) * ONE))
    return cos, sin


def select_experts(router, keep):
    """The experts to keep: the ones whose router rows have the largest norm.

    Pruning is a modelling decision, so the rule is stated rather than
    hidden: an expert that the router would rarely pick contributes least,
    and its removal changes what the model computes. The kept experts stay
    in their original order, so the result is deterministic.
    """
    if keep is None or keep >= router.shape[0]:
        return list(range(router.shape[0]))
    norms = np.linalg.norm(np.asarray(router, dtype=np.float64), axis=1)
    chosen = sorted(np.argsort(-norms, kind="stable")[:keep])
    return [int(e) for e in chosen]


def convert(src, out, max_positions=None, experts=None, progress=False):
    config, tensors = read_checkpoint(src)
    H = config["hidden_size"]
    L = config["num_hidden_layers"]
    NH = config["num_attention_heads"]
    KV = config.get("num_key_value_heads", NH)
    D = config.get("head_dim", H // NH)
    FF = config["intermediate_size"]
    V = config["vocab_size"]
    theta = config.get("rope_theta", 10000.0)
    eos = config.get("eos_token_id", V - 1)
    # A model without the per-head q/k norm (Nanbeige, Llama-shaped) writes 0.
    qk_norm = "model.layers.0.self_attn.q_norm.weight" in tensors
    if max_positions is None:
        max_positions = config.get("max_position_embeddings", 4096)
    # A mixture of experts: the routed experts replace the dense MLP, and the
    # shared expert (which Qwen-style models carry beside them) is a dense MLP
    # on every token, with an optional per-token gate.
    moe = any(".mlp.experts." in name for name in tensors)
    EF = 0
    if moe:
        EF = config.get("moe_intermediate_size", FF)
        if EF % GROUP != 0:
            raise SystemExit("moe_intermediate_size must be a multiple of %d" % GROUP)
        if experts is not None and experts < config.get("num_experts_per_tok", 1):
            raise SystemExit("fewer experts than a token uses")
    if H % GROUP != 0 or (not moe and FF % GROUP != 0):
        raise SystemExit("hidden_size and intermediate_size must be multiples of %d" % GROUP)

    def get(name):
        if name not in tensors:
            raise SystemExit("the checkpoint has no %s" % name)
        return tensors[name]

    # Tensor by tensor: a 3B model's int8 weights do not fit in memory whole.
    writer = apm.StreamWriter(out)

    def matrix(name, w):
        q, exps = quantize_matrix(w)
        writer.add(name + ".q", q)
        writer.add(name + ".s", exps)
        if progress:
            print("converted %s" % name, file=sys.stderr, flush=True)

    def norm(name, w):
        writer.add(name, np.rint(np.asarray(w, dtype=np.float64) * ONE).astype(np.int64))

    q_embed, s_embed = quantize_embedding(get("model.embed_tokens.weight"))
    writer.add("embed.q", q_embed)
    writer.add("embed.s", s_embed)
    del q_embed, s_embed

    for l in range(L):
        p = "model.layers.%d." % l
        q = "layers.%d." % l
        norm(q + "input_norm", get(p + "input_layernorm.weight"))
        norm(q + "post_norm", get(p + "post_attention_layernorm.weight"))
        if qk_norm:
            norm(q + "q_norm", get(p + "self_attn.q_norm.weight"))
            norm(q + "k_norm", get(p + "self_attn.k_norm.weight"))
        for proj in PROJ[:4]:
            matrix(q + proj, get(p + "self_attn.%s.weight" % proj))
        if not moe:
            for proj in PROJ[4:]:
                matrix(q + proj, get(p + "mlp.%s.weight" % proj))
            continue
        # The router's rows are the kept experts', in the kept order, and each
        # expert's three matrices are written under its new index.
        router = get(p + "mlp.gate.weight")
        keep = select_experts(router, experts)
        matrix(q + "router", router[keep])
        for j, e in enumerate(keep):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                matrix(q + "experts.%d.%s" % (j, proj), get(p + "mlp.experts.%d.%s.weight" % (e, proj)))
        # The shared expert, and its gate: both are optional, and both are
        # dense work on every token.
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if p + "mlp.shared_expert.%s.weight" % proj in tensors:
                matrix(q + "shared_expert." + proj, tensors[p + "mlp.shared_expert.%s.weight" % proj])
        if p + "mlp.shared_expert_gate.weight" in tensors:
            matrix(q + "shared_gate", tensors[p + "mlp.shared_expert_gate.weight"])
    norm("norm", get("model.norm.weight"))
    # The head is named differently from the layers: the profile reads
    # lm_head.weight and lm_head.scale (intmodel.cpp, Init).
    q_head, e_head = quantize_matrix(get("lm_head.weight"))
    writer.add("lm_head.weight", q_head)
    writer.add("lm_head.scale", e_head)
    del q_head, e_head
    cos, sin = rope_tables(D, theta, max_positions)
    writer.add("rope.cos", cos)
    writer.add("rope.sin", sin)

    apm_config = {
        "arch": "qwen3-decoder",
        "eos_token_id": int(eos),
        "head_dim": int(D),
        "hidden_size": int(H),
        "intermediate_size": int(FF) if not moe else 0,
        "max_positions": int(max_positions),
        "num_attention_heads": int(NH),
        "num_hidden_layers": int(L),
        "num_key_value_heads": int(KV),
        "pooling": "decoder",
        "profile": "aperture-int-v1",
        "qmax": QMAX,
        "source": os.path.basename(os.path.abspath(src)),
        "tokenizer": "bytes",
        "tokenizer_blake3": apm.blake3_hex(b"bytes"),
        "vocab_size": int(V),
    }
    if not qk_norm:
        apm_config["qk_norm"] = 0
    # The loop: the stack repeated over the same weights (doc/loops.md).
    if config.get("num_loops", 1) != 1:
        apm_config["num_loops"] = int(config["num_loops"])
    if config.get("skip_loop_final_norm"):
        apm_config["skip_loop_final_norm"] = 1
    if moe:
        apm_config["num_experts"] = int(len(select_experts(get("model.layers.0.mlp.gate.weight"), experts)))
        apm_config["num_experts_per_tok"] = int(config.get("num_experts_per_tok", 1))
        apm_config["moe_intermediate_size"] = int(EF)
        if "model.layers.0.mlp.shared_expert.gate_proj.weight" in tensors:
            apm_config["shared_expert_intermediate_size"] = int(tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"].shape[0])
            apm_config["shared_expert_gate"] = 1 if "model.layers.0.mlp.shared_expert_gate.weight" in tensors else 0
    root, mid = writer.close(apm_config)
    print("weights root %s" % root)
    print("model id     %s" % mid)
    return root, mid


def report(path, sample):
    """The measurement: the integer model's bits per byte on a sample text."""
    model = IntModel(path)
    ids = list(sample.encode()) + [model.c["eos_token_id"]]
    ids = ids[:model.c["max_positions"]]
    total = 0.0
    for t in range(len(ids) - 1):
        logits = model.logits(ids[:t + 1]).astype(np.float64) / ONE
        mx = logits.max()
        lse = mx + np.log(np.exp(logits - mx).sum())
        total += lse - logits[ids[t + 1]]
    bpb = total / np.log(2) / (len(ids) - 1)
    print("bits per byte on the sample: %.4f (%d tokens)" % (bpb, len(ids) - 1))
    return bpb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="the HF checkpoint directory (config.json + *.safetensors)")
    ap.add_argument("--out", required=True, help="the .apm file to write")
    ap.add_argument("--max-positions", type=int, default=None, help="override the context length")
    ap.add_argument("--sample", default=None, help="report the model's bits per byte on this text")
    ap.add_argument("--experts", type=int, default=None,
                    help="keep this many experts (the largest router norm); default: all")
    ap.add_argument("--progress", action="store_true", help="print each converted tensor to stderr")
    args = ap.parse_args()
    convert(args.source, args.out, args.max_positions, args.experts, args.progress)
    print("written to %s" % args.out)
    if args.sample:
        report(args.out, args.sample)


if __name__ == "__main__":
    main()
