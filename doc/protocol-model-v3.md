The v3 protocol model: the decoder-only profile
================================================

Status: **the forward pass and the backward pass are implemented; the
optimizer is specified but not implemented.** The two implementations - the
C++ in `src/model/intmodel.cpp` and the Python in `contrib/aperture-model/` -
agree bit for bit on the golden vectors, forwards and backwards. Nothing in
this document changes the chain's rules yet; `doc/pouw-v3.md` says when the
switch happens.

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

   Concretely: **the accumulator is still per group** - the ticket geometry
   requires it - but **the scale that quantizes the input and the scale that
   dequantizes the accumulator are the row's one scale**, the maximum `|x|`
   over the whole input row. So the result does not depend on how the matmul
   was dispatched, which is the property the change is for.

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

  **The exponent's range is `-30` to `9`, and a model outside it is
  invalid.** The multiplier is `2^(exponent + 30)`, the accumulator of a
  weight matmul is at most `GROUP * QMAX^2` (each product is at most `95*95`
  and there are `GROUP` of them), and their product has to stay inside int64:

  ```
  GROUP * QMAX^2 * 2^(exponent + 30) < 2^62   =>   exponent <= 9
  ```

  The lower bound is -30 because the multiplier is stored with 30 fractional
  bits: a scale below `2^-30` is not representable in that form. A node
  refuses to load a model whose exponent is outside the range rather than
  compute a different answer from the one the profile describes.

  The shift is by `exponent + 30` and never by a negative number. `1 << -20`
  is undefined behaviour in C++ and shifts the other way on the hardware, and
  that is how a negative exponent turns into a zero multiplier and silently
  zeroes out every channel that has one.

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
the same quantization rule as every other weight matmul: the input row's
maximum `|x|` is the row's one scale `m`, the row is quantized to int8 with
`|q| <= 95` against it, the exact integer product is taken per group of 256
channels, and the groups are dequantized with that same `m`,
`rdiv(rdiv(acc*ws, 2^30)*m, 95)`, and summed in group order. The result is a
logit per vocabulary entry, in Q16.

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

**The conventions.** These are what the two implementations agree on, and
they are what the golden vectors pin.

- Every gradient is carried in Q16, in the units of the real value it
  differentiates. The gradient with respect to a Q16 activation is a Q16
  quantity; the gradient with respect to an int8 quantized value is a Q16
  quantity too, because the quantized value stands for the activation one for
  one.

- The **rounding** of the quantizer is the only part that is approximated.
  The straight-through estimator replaces its derivative - zero almost
  everywhere - with one. The scale factors around it are differentiated
  exactly.

- Every sum is an exact int64 accumulation in increasing index order, so the
  result does not depend on the order the sum was done in. The products in
  these sums stay below 2^53, so they are exact in float64 too, which is
  what lets the Python reference use BLAS.

**The chain rule.** For a matmul `y = W x` with `W` the int8 weights and `x`
the Q16 activations:

```
dacc_g = rdiv(rdiv(dy * ws, 2^30) * m, 95)     the gradient of the accumulator
dq_k   = sum_o dacc_o * w_ok                  the gradient of the quantized input
dx_k   = rdiv(dq_k * 95, m)                   the gradient of the activation
dW     = quantize(sum_t dy_t * x_t)           the gradient of the weights
```

`ws` is the weight scale and `m` the row's activation scale, both as in the
forward pass.

The last step is the quantizer's own scale: `q = round(x * 95 / m)`, so
`dq/dx` is `95/m`. Substituting the three steps, the `m` cancels:

```
dx_k = sum_o dy_o * s_o * w_ok
```

so **the backward's gain per layer is the forward's gain**, `s * sum_o w_ok`.
Leaving the `m` out of the last step, or multiplying by it instead, would
make the backward's gain `(m / 95)` times the forward's, and the gradient
would grow by a factor of about 690 per layer rather than tracking the
forward. That is not a rounding difference; it overflows int64 within two
layers.

**The gradient's own quantization.** A gradient is a weight-shaped tensor, and
it is quantized the same way a weight is: int8 with `|dW| <= 95`, one scale
per output channel, and under the v1 profile the scale is a power of two and
its exponent is what is stored. The scale is the smallest power of two that
is at least the row's largest absolute value, so the quantized row never
exceeds 95. The exponent is the row's own, which is the per-row exponent
tracking the optimizer needs (below).

**RMSNorm.** `y_i = x_i g_i / rms`, so

```
dL/dx_j = dy_j g_j / rms - (x_j g_j / (d rms^3)) sum_i (dy_i x_i g_i)
```

The forward's shift (the one that keeps the sum of squares inside 2^48) is
treated as a constant: it is a function of the row's maximum, and the true
derivative of the shifted function is not defined at the points where the
shift changes. Everything else is the exact derivative of the real-valued
function the forward approximates.

**The rotary embedding.** The forward is `r1 = (x1 c - x2 s)`,
`r2 = (x2 c + x1 s)`, so `dr1/dx1 = c`, `dr1/dx2 = -s`, `dr2/dx1 = s`,
`dr2/dx2 = c`.

**Attention.** The backward pass of attention is exact, like the forward pass:
`dQ`, `dK`, `dV` are the same integer products, transposed. Attention
products carry no tickets in the forward pass and carry none in the backward
pass either.

**The softmax.** The backward pass of softmax needs the softmax's own
derivative, which is `p_i (dy_i - sum_j p_j dy_j)`. The sum is an exact int64
accumulation over the vocabulary, in index order. This is the exact Jacobian
of the softmax, so it does not depend on the max-subtraction the forward uses
to keep the exponentials in range - and the backward never needs the
exponential's derivative at all, which is why the int8 `exp` does not need a
backward of its own.

**The nonlinearity.** The backward pass of `exp` is `exp(z) * dz`, and the
backward pass of the int8 `exp` uses the *same* `IExpNeg` polynomial as the
forward pass, so the two agree bit for bit. The sigmoid's derivative is taken
from the same `s` the forward computed, so the two agree on the value of the
exponential by construction.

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
m_t = b1 * m_{t-1} + (1 - b1) * mean(g_t^2)     second moment, per row
v_t = b2 * v_{t-1} + (1 - b2) * (g_t^2 / m_t)     per row
w   = w_t - lr * g_t * v_t^(1/3) / (m_t^(1/6) + eps)
```

**The gradient is in the update.** The factor `v^(1/3) / (m^(1/6) + eps)` is
a *preconditioner*: it is the same for every element of a row, and it scales
the element's own gradient. Leaving the gradient out would make the row's
whole gradient one number, and the update would be the preconditioner alone -
which is not a step towards the minimum, and does not even have the right
sign in general.

The moments are per row - one row of the weight matrix, one output channel -
and the preconditioner is the same for every element of a row, which is what
makes Adafactor's memory saving possible.

**The representation.** Every quantity is an integer. A moment is a pair
`(mantissa, exponent)` and its value is `mantissa * 2^exponent`, with the
mantissa a plain int64 and the exponent carrying the magnitude. The
exponent is the per-row exponent tracking of arXiv:2610.16298: a row whose
gradient is many orders of magnitude away from its neighbours gets its own
scale, and does not lose its low bits to a shared one.

The moments' exponents are *not* the gradient's exponent. They are stable:
the moment keeps the exponent it has, and the gradient's contribution is
shifted into it. A row whose gradient suddenly becomes a thousand times
smaller therefore keeps its history, and a row whose gradient suddenly
becomes a thousand times larger keeps its history too (its low bits are
truncated, which is the right way round: the new gradient dominates).

**The gradient's contribution.** The gradient arrives as the backward pass
returns it: int8 values `q` with a per-row exponent `e`, so the gradient's
value is `q * 2^e`. The factor of 95 that the backward's quantization
introduces is the same for every row and is absorbed into the learning rate.

The row's mean of `q^2` is computed in fixed point as
`rdiv(sum(q^2) * 2^16, n)`, which is Q16 with a truncation of less than one
part in 2^16 of the mean.

**The moment's update**, with `E` the moment's exponent and `s` the
gradient's contribution shifted into `E`:

```
m_mant_t = rdiv(b1 * m_mant + (1 - b1) * s, 2^16)      then renormalized
v_mant_t = rdiv(b2 * v_mant + (1 - b2) * rdiv(s * 2^16, m_mant_t), 2^16)
```

The renormalization keeps the mantissa inside `[2^28, 2^30)`: a mantissa
that leaves the range is shifted and the exponent adjusted, which is exact.
The exponent is otherwise left alone, which is what keeps the row's history.

**The fractional powers.** `v^(1/3)` and `m^(1/6)` are integer roots of
scaled integers, because a float is not available and a fractional exponent
is not an integer shift:

- `v^(1/3)` is `icbrt(v_mant << 3p)` shifted right by `p`, times the
  constant `2^(v_exp mod 3 / 3)`.
- `m^(1/6)` is `icbrt(isqrt(m_mant << 6q))` shifted right by `q`, times the
  constant `2^(m_exp mod 6 / 6)`.

The six constants are fixed points in the profile, so the two
implementations use the same ones. The shift `p` (or `q`) is chosen so that
the integer root has enough precision: the relative error of an integer root
of an `N` is about `1/N`, and the shift buys `p` bits of it.

**The update to the weights.** The weights are int8 with a per-row power-of-two
scale, as the profile stores them. The update is computed in the row's
weight scale:

```
delta_row = lr * v13 / (m16 + eps)        the row's preconditioner
w_new[r][k] = w_old[r][k] - delta_row * g[r][k]
```

The row's preconditioner is computed once per row and the element's own
gradient multiplies it. In the weight's int8 units, the element's update is
`delta_row * q[k] * 2^(e - w_exp)`, where `q` and `e` are the gradient's
values and exponent.

and the row is requantized: the new scale is the smallest power of two with
`max |w_new| <= 95 * scale`, and the new int8 values are
`rdiv(w_new * 95, scale)`. The scale is recomputed from the update's own
magnitude - through the new weights - so it does not depend on the order the
updates were applied in.

**No stochastic rounding.** Stochastic rounding would remove the need for
external randomness, but it is incompatible with bitwise reproducibility
unless it is driven by a counter-based generator inside the optimizer. The
simpler route is used: **do not round stochastically**, and recompute the
quantizer's step size deterministically each step.

**The constants are the round's, not the profile's.** The learning rate, the
two betas and the epsilon are hyperparameters of the round, not of the
profile: the profile fixes the *rule*, and each round commits the constants
it runs with, alongside its corpus and its seed. So a round can choose a
learning rate and a diverging round is visible as a diverging round, rather
than being silently prevented. What the profile does fix is that every
round runs the same arithmetic, so a round's result is a function of its
committed inputs and nothing else.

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
| v3 `.apm` arch and header fields | implemented |
| v3 decoder forward pass | implemented, Python and C++, bit-exact |
| v3 backward pass | implemented, Python and C++, bit-exact |
| v3 fixed-point optimizer | specified here, not implemented |
| v3 golden vectors | written: the forward's, and the backward's |
| Cross-hardware equality test | not written |
| Consensus wiring | `doc/pouw-v3.md` |

The backward pass's golden vectors are the gradients of the next-token
cross-entropy over the tiny decoder model, as a hash per tensor
(`BLAKE3("ApertureGrad/v1" || rows || cols || name || the exponents || the
values)`). They are what makes a round reproducible: two nodes that
re-execute a round have to reach the same weights, and the gradients are
where they could differ.
