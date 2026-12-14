Converting Felixitas to the chain's profile
===========================================

Status: **a survey of the real GGUF, 2026-12-14.** It records what the file
contains and what the profile would have to grow before the flagship can be
the chain's model byte for byte. The conversion tool is not written yet
because three of its inputs do not exist.

The source
----------

`felixitas-r7d-iq3.gguf` (8.33 GB, 733 tensors) is a `qwen35moe`:

- 40 layers, hidden 2048, 16 attention heads, 2 KV heads, key/value length
  256, rope dimension count 64 of 256, rope theta 1e7, context 262144.
- 128 experts, 8 used, expert width 512, shared expert width 512 with a
  gate, vocabulary 248320.
- A hybrid: every fourth layer is full attention, the rest are Gated
  DeltaNet, with conv kernel 4, state size 128, 16 k heads, 32 v heads,
  inner size 4096.
- Tensor names: `token_embd`, `output`, `output_norm`, and per layer
  `attn_norm`, `post_attention_norm`, the attention or linear-attention
  tensors, and the MoE block (`ffn_gate_inp`, `ffn_{gate,up,down}_exps`,
  `ffn_gate_inp_shexp`, `ffn_*_shexp`).
- Quantized tensors (Q4_K, Q6_K, IQ3_S, IQ3_XXS, F32), dequantizable with
  llama.cpp's `gguf-py` (`gguf.quants.dequantize`), which is on this machine
  in the llama.cpp checkout.

A linear-attention layer (blk.0): `attn_qkv` [8192, 2048] is q, k and v
together (2048 + 2048 + 4096); `attn_gate` [4096, 2048] is the z gate;
`ssm_alpha` and `ssm_beta` [32, 2048] the a and b projections;
`ssm_conv1d` [4, 8192]; `ssm_dt.bias` and `ssm_a` [32]; `ssm_norm` [128];
`ssm_out` [4096, 2048].

A full-attention layer (blk.3): `attn_q` [8192, 2048] - **query and gate
together**, 4096 each; `attn_k`, `attn_v` [512, 2048]; `attn_output`
[4096, 2048]; `attn_q_norm`, `attn_k_norm` [256].

What the profile already expresses
---------------------------------

- The Gated DeltaNet layer, forward and backward, with the exact dims
  (k/v heads, 128 x 128 state, conv 4): the profile's linear-attention layer.
- The mixture of experts: router, grouped experts, shared expert with a
  gate.
- Partial rotary: the profile's rope is a cos/sin table, so the pairs past
  the rotary dimension are `(1, 0)` and the first 32 pairs use theta 1e7
  over 64 dimensions. No profile change.
- The .apm container: the hybrid fixture already writes this exact tensor
  layout.

What the profile does not express yet
------------------------------------

1. **The full-attention layer's output gate.** Felixitas's attention splits
   its Q projection into query and gate, and multiplies the attention
   output by `sigmoid(gate)`. The chain's decoder has no such gate. This is
   a real architecture change: config, one more op, the forward and the
   backward, both implementations, goldens.
2. **The tokenizer.** The chain's is bytes; Felixitas has a 248320-entry BPE.
   The node can run the model with byte ids (they are valid ids), but the
   model was not trained on them, so the quality is not the flagship's. The
   profile would need a BPE tokenizer (vocabulary and merges pinned in the
   image) for the model to be usable for text.
3. **A GGUF reader in the conversion tool**: `gguf-py` from the llama.cpp
   checkout, or a small reader of our own (the metadata and the tensor table
   are simple; the dequantizers are the work).

The decision this forces
------------------------

The chain's model can be:

- **Felixitas itself**, which needs 1 and 2 first, or
- **a Felixitas-lineage student** trained into the profile as it is (byte
  tokenizer, ungated attention, Gated DeltaNet, MoE), distilled from
  Felixitas. That is what the current profile can hold today, and what the
  distillation plan already describes.

The second is launchable sooner and keeps the profile coherent; the first is
the owner's "only Felixitas" read literally. The weights root the chain pins
differs either way, and it is the artifact this work is for.

The conversion itself, once the inputs exist
--------------------------------------------

1. Read the GGUF, map each tensor to the profile's name (the fixture's
   layout), transposing ggml's `[in, out]` to the profile's `[out, in]`.
2. Quantize each weight matrix per output row to int8 with the smallest
   power-of-two scale (the profile's rule, `contrib/aperture-model/convert.py:
   quantize_row`), the embedding with its activation scale, the norms to Q16.
3. Write the config (hybrid period 4, the DeltaNet dims, the MoE fields) and
   the rope tables (partial rotary).
4. Check the result: load it in the node, and the weights root is the epoch's
   `powV3WeightsRoot`.
