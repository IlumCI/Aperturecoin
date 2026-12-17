The student: Nanbeige4.3-3B against the profile
==============================================

Status: **survey, 2026-12-14; the q/k norm gap is closed** (`a5f398e99`: the
`qk_norm` flag, pinned in both implementations by a no-qk-norm fixture).
**2026-12-16: the student is published.** `ApertureInstitute/RexZar` on
Hugging Face is a Nanbeige-architecture GGUF, and the file's own metadata
(checked with gguf-py) is the survey below exactly: see "The published
artifact". The loop is the remaining architecture gap. The owner chose
Nanbeige4.3-3B as the base of the student that Felixitas distills into. This
records what it is and what the profile still needs.

The model
---------

`Nanbeige/Nanbeige4.3-3B` (Apache-2.0), `NanbeigeForCausalLM`, from its
`config.json` and `modeling_nanbeige.py`:

- hidden 3072, 48 attention heads, 8 KV heads, head dim 128 (so the query is
  6144 wide, wider than the residual), 22 layers, SwiGLU MLP of 10752,
  RMSNorm (eps 1e-5), pre-norm, biasless projections, rope theta 1.2e8 over
  the full head dim, vocab 166144, untied head, max positions 524288.
- **`num_loops: 2`**: the stack runs twice over the same weights (the
  `NanbeigeLoopDecoderLayer` exposes each pass; `skip_loop_final_norm` says
  how the final norm sits between passes).
- No `q_norm`/`k_norm`, no attention output gate, no MoE, no DeltaNet.

The published artifact
----------------------

`ApertureInstitute/RexZar` (v2 fetched 2026-12-16, the final fetched
2026-12-17 to `/home/lummy/models/RexZar/rexzar-final-q4km.gguf`), from its
GGUF metadata:

- the release is `rexzar-final-q4km.gguf`, 2,574,810,944 bytes (Q4_K_M),
  4.17B parameters including the embedding and the untied head; earlier
  files are `rexzar-q4km.gguf`, `rexzar-v2-q4km.gguf` and `rexzar-v3-q4km.gguf`.
  The final differs from v2 only in its tokenizer (below) and in writing the
  tensor shapes padded to 4-D;
- architecture `nanbeige`, 22 blocks, hidden 3072, FFN 10752, 48 attention
  heads, 8 KV heads, head dim 128 (key and value), rope theta 1.2e8, RMSNorm
  eps 1e-5, context 524,288;
- `num_loops = 2`, `skip_loop_final_norm = false`;
- vocabulary 166,144 in the embedding; the final's tokenizer has all 166,144
  entries (v2 had 166,107), SentencePiece (`tokenizer.ggml.model = llama`),
  bos/eos `<|im_start|>` / `<|im_end|>`;
- no `q_norm`/`k_norm` tensors, no attention output gate, no MoE, no DeltaNet -
  all 22 layers are plain GQA + SwiGLU.

What the profile already expresses
---------------------------------

- The pre-norm decoder with RMSNorm, GQA attention, rope (the cos/sin tables
  are generic, so theta 1.2e8 and head dim 128 are just the tables), and the
  SwiGLU MLP.
- A query width different from the residual width: the profile tracks the
  query dimension separately (`NH * D` against `H`).
- An untied decoder head.

What it does not
----------------

1. **No per-head q/k norm - done.** The `qk_norm` flag switches them off, and
   a model without the tensors is pinned in both implementations.
2. **The loop - done** (`doc/loops.md`, 2026-12-17). The profile has
   `num_loops` and `skip_loop_final_norm`; the forward, the op trace and the
   backward run the stack repeatedly in both implementations, a looped model
   runs as one stage, and the gradient of a shared weight is the sum of the
   passes'. The unrolled alternative was rejected: it doubles the file and
   is not bit-exact with the norm between passes.
3. **The tokenizer.** 166144 entries of BPE; the chain's is bytes. The same
   gap the Felixitas conversion has, and the same decision: a byte tokenizer
   is free but the model was not trained on it.
4. **A converter for Nanbeige's tensor names - done** (2026-12-17):
   `convert.py` reads a `.gguf` source directly (dequantized tensor by
   tensor, memory-mapped), maps llama.cpp's names to the HF ones, carries
   `num_loops`/`skip_loop_final_norm`, and handles a model without the q/k
   norm. `test_convert.py` proves the GGUF source converts to exactly the
   same `.apm` as a safetensors checkpoint of the same weights.
   **The release is converted** (2026-12-17): 4,213,310,464 bytes, weights
   root `43eab56ca71b4309ae6d89c8bafa3296df88daad8dfb590d7cbb4b5f21e4ebbe`,
   model id `4a5fe0ce90fd8aa49d1ab5029142095002aa84a8662847511dd8d1afbc11e638`,
   at `/home/lummy/models/RexZar/rexzar-final-q4km.apm`, and the chain's
   `powV3WeightsRoot` is set to it.

What is needed to make the student the chain's model
----------------------------------------------------

1. The loop feature (a real change: config, forward, backward, both
   implementations, goldens - and the trace, since the same ops run twice).
2. The tokenizer decision.
3. The converter.

Until 1 and 2 are in, the node cannot compute this model's function, so a
converted `.apm` would be a different model than the one the owner chose -
which is why the conversion waits.
