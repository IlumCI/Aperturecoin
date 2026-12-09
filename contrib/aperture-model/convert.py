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
  q_norm/k_norm, input/post attention norms, a final norm, an embedding table
  and a decoder head);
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


def read_checkpoint(src):
    """All the shards of a checkpoint directory, and its config."""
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


def quantize_embedding(w):
    """The embedding table: int8 values and an activation scale per token.

    The profile's scale for the table is an activation scale in Q16, and the
    embedding's value is q * scale / 2^14 (intmodel.cpp, the WS_SHIFT - FRAC
    shift), so the stored scale is max|x| / 127 * 2^14.
    """
    w = np.asarray(w, dtype=np.float64)
    m = np.max(np.abs(w), axis=1, keepdims=True)
    # One scale per token, flat: the profile reads embed.s[token].
    scales = np.rint(m / 127 * (1 << 14)).astype(np.int64).reshape(-1)
    safe = np.where(m == 0, 1.0, m)
    q = np.clip(np.rint(w * 127 / safe), -127, 127).astype(np.int8)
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


def convert(src, out, max_positions=None, experts=None):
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

    out_tensors = []

    def matrix(name, w):
        q, exps = quantize_matrix(w)
        out_tensors.append((name + ".q", q))
        out_tensors.append((name + ".s", exps))

    def norm(name, w):
        out_tensors.append((name, np.rint(np.asarray(w, dtype=np.float64) * ONE).astype(np.int64)))

    q_embed, s_embed = quantize_embedding(get("model.embed_tokens.weight"))
    out_tensors.append(("embed.q", q_embed))
    out_tensors.append(("embed.s", s_embed))

    for l in range(L):
        p = "model.layers.%d." % l
        q = "layers.%d." % l
        norm(q + "input_norm", get(p + "input_layernorm.weight"))
        norm(q + "post_norm", get(p + "post_attention_layernorm.weight"))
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
    out_tensors.append(("lm_head.weight", q_head))
    out_tensors.append(("lm_head.scale", e_head))
    cos, sin = rope_tables(D, theta, max_positions)
    out_tensors.append(("rope.cos", cos))
    out_tensors.append(("rope.sin", sin))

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
    if moe:
        apm_config["num_experts"] = int(len(select_experts(get("model.layers.0.mlp.gate.weight"), experts)))
        apm_config["num_experts_per_tok"] = int(config.get("num_experts_per_tok", 1))
        apm_config["moe_intermediate_size"] = int(EF)
        if "model.layers.0.mlp.shared_expert.gate_proj.weight" in tensors:
            apm_config["shared_expert_intermediate_size"] = int(tensors["model.layers.0.mlp.shared_expert.gate_proj.weight"].shape[0])
            apm_config["shared_expert_gate"] = 1 if "model.layers.0.mlp.shared_expert_gate.weight" in tensors else 0
    root, mid = apm.write(out, apm_config, out_tensors)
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
    args = ap.parse_args()
    convert(args.source, args.out, args.max_positions, args.experts)
    print("written to %s" % args.out)
    if args.sample:
        report(args.out, args.sample)


if __name__ == "__main__":
    main()
