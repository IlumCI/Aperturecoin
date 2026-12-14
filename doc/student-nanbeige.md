The student: Nanbeige4.3-3B against the profile
==============================================

Status: **survey, 2026-12-14; the q/k norm gap is closed** (`a5f398e99`: the
`qk_norm` flag, pinned in both implementations by a no-qk-norm fixture). The
owner chose Nanbeige4.3-3B as the base of the student that Felixitas distills
into. This records what it is and what the profile still needs.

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
2. **The loop.** Either the profile grows a `num_loops` field (the whole
   stack repeated, with the norm rule the model specifies), or the `.apm`
   unrolls it into 44 layers with the weights written twice - which doubles
   the file to ~6 GB and is only bit-exact if the loop is a plain repeat
   with no norm between passes. The first is the honest one.
3. **The tokenizer.** 166144 entries of BPE; the chain's is bytes. The same
   gap the Felixitas conversion has, and the same decision: a byte tokenizer
   is free but the model was not trained on it.
4. **A converter for Nanbeige's tensor names** (`model.layers.N.self_attn.*`,
   `model.embed_tokens`, `model.norm`, `lm_head`) - `convert.py` is
   Qwen-shaped and would need the mapping, and it already handles this kind
   of dense stack otherwise.

What is needed to make the student the chain's model
----------------------------------------------------

1. The loop feature (a real change: config, forward, backward, both
   implementations, goldens - and the trace, since the same ops run twice).
2. The tokenizer decision.
3. The converter.

Until 1 and 2 are in, the node cannot compute this model's function, so a
converted `.apm` would be a different model than the one the owner chose -
which is why the conversion waits.
