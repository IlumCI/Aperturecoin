The v3 protocol model: the decoder-only profile
================================================

Status: **the forward pass is implemented; the backward pass and the optimizer
are specified but not implemented.** The v0 profile's forward pass
(`doc/protocol-model.md`) and the two implementations agree bit for bit on the
golden vectors. Nothing in this document changes the chain's rules yet;
`doc/pouw-v3.md` says when the switch happens.

The normative implementation is the C++ in `src/model/intmodel.cpp`, and the
Python in `contrib/aperture-model/` is an independent second implementation
that has to agree with it on the golden vectors. The node runs neither Python:
the model, the token rules and the proof-of-work are all C++ (CUDA for the
device kernel), so the profile's normative form is the one every node
executes. See `doc/protocol-model.md` for why the reference implementation is
not the definition.

Why a new profile
-----------------

The v0 profile is forward-only: it embeds a token sequence and returns a
direction vector. That is enough to make the proof-of-work *useful* — the
work is a real forward pass over real activations — but it is not enough to
make the chain *improve*, because improving a model needs a backward pass and
a weight update, and the chain's rounds are supposed to produce those.

So v3 changes the profile in three ways, and each change is forced by
something outside the profile's own convenience:

1. **The model is a decoder, not an embedder.** The research market's
   graders judge text (`doc/research-market.md`), and the rounds train a
   language model. A direction vector cannot be graded and cannot be trained.
   The v0 model is *already* a decoder-only transformer — Qwen3-Embedding is a
   causal decoder with last-token pooling — so the architecture is not
   changing; only the head is. The `.apm` gains a `pooling` field that
   distinguishes `"last_token"` (v0) from `"decoder"` (v3), and the arch
   string distinguishes the model families.

2. **Weight scales are powers of two.** Requantizing every weight scale to
   its nearest power of two makes CUTLASS and Triton agree **bitwise** at
   196/196 and 252/252 linear layers, versus 8/196 and 10/252 under the
   checkpoints' own scales, and yields byte-identical token sequences at 1.7B,
   8B and 14B, at a perplexity cost whose 90% interval covers zero at 1.7B and
   8B (arXiv:2609.00363). The same work shows that under real scales the int8
   differences stay within **one bf16 spacing**, so a one-spacing tolerance is
   blind to the entire fault class. The profile therefore constrains weight
   scales to powers of two.

3. **Activation scales are per tensor, not per group.** The v0 profile
   quantizes activations per group of 256 input channels
   (`src/model/intmodel.cpp`, `GROUP = 256`). That is the wrong convention for
   reproducibility: the published int8 W8A8 training recipe uses per-channel
   weight scales with per-tensor activation scales (arXiv:2609.17380), and
   per-group activation scales would break the dispatch-invariance property.
   **The profile changes.** The per-256-channel grouping was chosen so that a
   ticket's K-block always lies inside one scale group, which is a real
   constraint on the ticket geometry, and the v3 profile keeps that property
   while making the *scale* per tensor.

Everything else is carried over unchanged from
`doc/protocol-model.md`: the Q16 fixed-point activations, the `rdiv` rounding
rule, the int8 weights with `|w| <= 95`, the integer `exp`, and the exactness
requirement that every implementation agree bit for bit.

The .apm changes
----------------

The file format is unchanged (`doc/protocol-model.md`, "The .apm format"):
`"APMODEL1" | u32 header_len | canonical JSON header | pad64 | tensors`.

The **header** gains two fields.

| Field | v0 | v3 |
|---|---|---|
| `arch` | `"qwen3-embedding"` | `"qwen3-decoder"` |
| `pooling` | `"last_token"` | `"decoder"` |
| `profile` | `"aperture-int-v0"` | `"aperture-int-v1"` |

The **tensor table** is unchanged in shape, but under the v3 profile two
conventions apply to the tensors it names:

- **Weight scales are powers of two.** The v0 profile stores a per-tensor
  `*.s` scale as a Q30 multiplier (the scale times `2^30`). Under v3, the
  multiplier is a power of two and the stored value is its **exponent**:
  `*.s` holds `log2(multiplier) - 30`, so the multiplier is
  `2^exponent << 30` exactly. The multiplication stays exact and the value is
  a single bit pattern on every hardware.

  The embedding table's `embed.s` is an **activation** scale, not a weight
  scale, and it stays Q16 in both profiles.
- **Activation scales are per tensor.** The v0 profile derives an activation
  scale per group of 256 input channels. Under v3, one scale covers the whole
  input row of a weight matmul.

The decoder head is a tensor set like any other: `lm_head.weight` (int8) and
`lm_head.scale` (int64 exponent). Its shape is `[vocab_size, hidden_size]`.

The v3 profile is a *new* profile, not a variant: a node that only
understands `aperture-int-v0` refuses a v3 file, and a node that only
understands v3 refuses a v0 file. The switch is a chain parameter, announced
at a height (`doc/pouw-v3.md`, "Implementation status").

Forward pass
------------

The forward pass is the v0 pass with two changes.

**Pooling.** Under v0 the last token's hidden state is normalized and
max-abs scaled to int8. Under v3 there is no pooling: the last token's hidden
state is the input to the decoder head.

**The decoder head.** One weight matmul, `[vocab_size, hidden_size]`, with
the same quantization rule as every other weight matmul: group the input row
into groups of 256 channels, quantize each group to int8 with `|q| <= 95`
against its max `|x|`, take the exact integer product per group, then
dequantize per group, `rdiv(rdiv(acc*ws, 2^30)*m, 95)`, and sum in group
order. The result is a logit per vocabulary entry, in Q16.

**Sampling.** Greedy: the next token is the vocabulary entry with the largest
logit, ties broken by the smaller index. Seeded sampling is a later step
(`doc/pouw-v2.md` leaves the sampling rules open) and is not in this profile.

The decoder head's weight matmul is **not** ticket-eligible in v3's first
cut: the ticket geometry of v2 was fixed against the embedding model's
matmuls, and the head's `[vocab_size, hidden_size]` shape puts it outside
that geometry. Adding it is a ticket-geometry change and belongs with the
consensus wiring, not with the profile.

Backward pass
-------------

The backward pass is the same integer arithmetic run in reverse. It is
specified here because it is part of the profile: two implementations must
agree bit for bit on the *gradients*, or the rounds would not produce the same
weights.

**The chain rule.** For a matmul `y = W x` with `W` the int8 weights and `x`
the Q16 activations:

```
dx = rdiv(rdiv(dy * ws, 2^30) * m, 95)      summed over the output channels
dW = quantize(dy * x)                        per weight, to int8 with |dW| <= 95
```

where `ws` is the weight scale and `m` the per-tensor activation scale, both
as in the forward pass. The sums are exact int64 accumulations over the
output channels, in increasing channel order, so the result does not depend on
the dispatch order.

**Attention.** The backward pass of attention is exact, like the forward pass:
`dQ`, `dK`, `dV` are the same integer products, transposed. Attention
products carry no tickets in the forward pass and carry none in the backward
pass either.

**The softmax.** The backward pass of softmax needs the softmax's own
derivative, which is `p_i (dy_i - sum_j p_j dy_j)`. The sum is an exact int64
accumulation over the vocabulary, in index order.

**The nonlinearity.** The backward pass of `exp` is `exp(z) * dz`, and the
backward pass of the int8 `exp` uses the *same* `IExpNeg` polynomial as the
forward pass, so the two agree bit for bit.

**Accumulation width.** Every gradient accumulator is int64 and every partial
sum stays below 2^53, so the sums are exact in float64 too and do not depend
on the summation order. Nodes accumulate in int32 where they can, exactly as
the forward pass does, and the result is the same.

**Rounding.** `rdiv(a, b) = floor((2a + b) / 2b)` everywhere, as in the
forward pass. Shifts are arithmetic.

Fixed-point optimizer
---------------------

The optimizer's state and its update rule are part of the profile, so a
re-execution from the same spec reaches the same weights. Two rules, and no
others:

**The update.** Adafactor's update, without momentum:

```
m_t = b1 * m_{t-1} + (1 - b1) * g_t^2          second moment, per row
v_t = b2 * v_{t-1} + (1 - b2) * (g_t / sqrt(m_t))^2
w_{t+1} = w_t - lr * v_t^(1/3) / (m_t^(1/6) + eps)
```

Every quantity is fixed point. The moments `m` and `v` are Q16 int64, with
the per-row exponent tracking of arXiv:2610.16298, so that a row whose
gradient is many orders of magnitude away from its neighbours does not lose
its low bits to the shared scale.

**No stochastic rounding.** Stochastic rounding would remove the need for
external randomness, but it is incompatible with bitwise reproducibility
unless it is driven by a counter-based generator inside the optimizer. The
simpler route is used: **do not round stochastically, and recompute the
quantizer's step size deterministically each step**. The step size is a
function of the current step's gradients and the weights, not of any
accumulated state, so it is reproducible.

**The quantizer's step size.** The weight quantization's clipping threshold
is recomputed each step from the update's own magnitude, so it does not
depend on the order the updates were applied in.

What this document does not settle
---------------------------------

- The student's size and its distillation recipe. The profile constrains the
  *arithmetic*; the recipe that produces the weights is a separate document.
- The licence of the distilled student, and the redistribution terms. The
  launch model's Apache-2.0 licence is what makes the weights redistributable;
  a student distilled from it inherits that, but a student distilled from
  other material does not, and the chain's ability to ship the weights to
  every node depends on it.
- Which corpus the rounds train on, and how the ticket derivation covers it
  (`doc/pouw-v3.md`).
- Whether the decoder head is ticket-eligible (above).

Verification
------------

The v0 profile's verification harness is the golden-vector test: a tiny
model generated from BLAKE3-XOF, so any implementation can regenerate it
without numpy, with golden hashes in
`contrib/aperture-model/test/test_intprofile.py` and the C++ port's copy in
`src/test/protocolmodel_tests.cpp`.

The v3 profile extends it, and the extension is the point:

- **Forward golden vectors.** The same tiny model, decoded: a pinned token
  sequence, the golden hidden states and the golden logits.
- **Backward golden vectors.** The same tiny model's gradients, as golden
  hashes. This is what makes the rounds reproducible: two nodes that
  re-execute a round must reach the same weights, and the gradients are
  where they could differ.
- **Optimizer golden vectors.** A few hundred steps of the fixed-point
  optimizer on the tiny model, with the golden weights at the end. This is
  what makes a *re-execution* reach the same weights: the update rule is
  where they could differ, not the gradients.
- **The cross-hardware equality test.** The same vectors, run on the CPU
  (AVX-512 VNNI) and on the GPU (int8 tensor cores), must agree bit for
  bit. This is a deliverable, not a follow-up: the whole point of the
  power-of-two weight scales is that it holds, and the test is what shows it.

Implementation status
--------------------

| Piece | State |
|---|---|
| v0 profile, forward only | implemented, Python and C++, bit-exact |
| v0 GPU kernel (v1) | implemented, bit-exact against the node's CPU reference |
| v3 `.apm` arch and header fields | specified here |
| v3 decoder forward pass | specified here |
| v3 backward pass | specified here |
| v3 fixed-point optimizer | specified here |
| v3 golden vectors | not written |
| Cross-hardware equality test | not written |
| Consensus wiring | `doc/pouw-v3.md` |
