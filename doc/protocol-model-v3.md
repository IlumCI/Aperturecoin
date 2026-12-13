The v3 protocol model: the decoder-only profile
================================================

Status: **the forward pass, the backward pass and the fixed-point
optimizer are implemented.** The two implementations - the C++ in
`src/model/intmodel.cpp` and the Python in `contrib/aperture-model/` -
agree bit for bit on the golden vectors, forwards, backwards and
optimizer. Nothing in this document changes the chain's rules yet;
`doc/pouw-v3.md` says when the switch happens.

The normative implementation is the C++ in `src/model/intmodel.cpp`, and the
Python in `contrib/aperture-model/` is an independent second implementation
that has to agree with it on the golden vectors. The node runs neither Python:
the model, the token rules and the proof-of-work are all C++ (CUDA for the
device kernel), so the profile's normative form is the one every node
executes. The reference implementation is not the definition: it exists so
that the two disagree if either is wrong.

Why this profile
----------------

The profile has per-tensor activation scales and power-of-two weight scales.
Each choice is forced by something outside the profile's own convenience:

1. **The model is a decoder.** The research market's graders judge text
   (`doc/research-market.md`), and the rounds train a language model, so the
   model has a decoder head and a backward pass. The `.apm`'s `pooling` field
   says `"decoder"`.

2. **Weight scales are powers of two.** Requantizing every weight scale to
   its nearest power of two makes CUTLASS and Triton agree **bitwise** at
   196/196 and 252/252 linear layers, versus 8/196 and 10/252 under the
   checkpoints' own scales, and yields byte-identical token sequences at 1.7B,
   8B and 14B, at a perplexity cost whose 90% interval covers zero at 1.7B and
   8B (arXiv:2609.00363). The same work shows that under real scales the int8
   differences stay within **one bf16 spacing**, so a one-spacing tolerance is
   blind to the entire fault class. The profile therefore constrains weight
   scales to powers of two.

3. **Activation scales are per tensor, not per group.** Quantizing
   activations per group of 256 input channels
   (`src/model/intmodel.cpp`, `GROUP = 256`) is the wrong convention for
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

The rest of the profile is: Q16 fixed-point activations, the `rdiv` rounding
rule, int8 weights with `|w| <= 95`, the integer `exp`, and the exactness
requirement that every implementation agree bit for bit.

The .apm format
---------------

One canonical file per model (`contrib/aperture-model/aperture_model/apm.py`):

```
"APMODEL1" | u32 header_len | canonical JSON header | pad64 | tensors (each pad64)
```

The header holds the architecture config, `tokenizer_blake3`, and a tensor
table of `[name, dtype, shape, offset, nbytes]`. The dtypes are int8, int32
and int64, all little-endian.

- `weights_root` = BLAKE3 of the file.
- `model_id` = `BLAKE3("ApertureModel/v0" || weights_root)`.

A node checks its model file against `weights_root` once at startup.

Under this profile two conventions apply to the tensors the header names:

- **Weight scales are powers of two.** The scale is stored as a Q30
  multiplier (the scale times `2^30`), but the multiplier is a power of two
  and the stored value is its **exponent**:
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
- **Activation scales are per tensor.** The activation scale is not derived
  per group of 256 input channels. Under v3, one scale covers the whole
  input row of a weight matmul.

The decoder head is a tensor set like any other: `lm_head.weight` (int8) and
`lm_head.scale` (int64 exponent). Its shape is `[vocab_size, hidden_size]`.

The mixture of experts
----------------------

A layer's feed-forward block may be a mixture of experts: the header then
carries `num_experts`, `num_experts_per_tok` and `moe_intermediate_size`, and
the layer's tensors are a router (`layers.N.router`) and three per expert
(`layers.N.experts.E.{gate,up,down}_proj`) instead of the dense
`gate/up/down_proj`.

- **The router** is a weight matmul like any other: `[num_experts, hidden]`,
  quantized by the same rule, with its own op and its own activation scale.
- **The choice** is the top-k of the router's scores, ties to the smaller
  expert index, and the mixing weights are the softmax over the chosen scores.
  It is a function of the input, so every node picks the same experts.
- **The experts run grouped**: every token routed to an expert is one matrix
  multiply for that expert, so an expert's op has the real rows rather than
  one row at a time. That matters for the proof of work, whose tickets are
  r-row tiles.
- **The op layout** is four attention matmuls, the router, then three per
  expert, in expert order, then the shared expert's gate and its three
  projections (`IntModel::LayerOpBase` and `OpsPerLayer`), and it is the same
  on the node and in the miner.
- **The shared expert** is a dense MLP that runs on every token beside the
  routed ones, with an optional per-token gate (`shared_expert_gate`) that
  weighs it: `x += sigmoid(gate·h) * shared(h)`. Qwen-style mixtures carry one,
  so the profile has one.

The backward pass treats the top-k choice as constant - a straight-through
estimator: the router's gradient is the softmax's Jacobian over the chosen
scores, and each selected expert gets its share of the output's gradient. It
is the documented approximation of this profile, and the C++ and the Python
reference agree on every gradient tensor of the tiny fixture.

A node that does not understand this profile refuses the file rather than
compute a different answer from the one the profile describes.

The Gated DeltaNet layer
------------------------

A decoder layer may be a **linear-attention** layer instead of a softmax one.
The model is hybrid: the header carries `linear_attention_period`, and layer
`N` is linear attention unless `(N + 1) % linear_attention_period == 0`, which
is full attention. A period of 0 means every layer is linear attention; 1
means every layer is full attention. This is the pattern the Felixitas GGUF
declares (`attention.recurrent_layers` is `[1,1,1,0]` repeated, so the period
is 4).

The linear-attention layer is a **gated delta net** (Yang, Kautz and
Hatamizadeh, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)), the
recurrence

```
S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
o_t = scale * S_t^T q_t
```

with `alpha_t` the decay gate, `beta_t` the write strength, `S` the
`d_v x d_k` state, and `scale = 1/sqrt(d_k)`. The header's fields are
`linear_attention_k_heads`, `linear_attention_v_heads`,
`linear_attention_key_dim`, `linear_attention_value_dim` and
`linear_attention_conv_kernel`; `v_heads` is a multiple of `k_heads`, and v
head `h` reads k head `h / (v_heads / k_heads)`.

**The tensors of a linear-attention layer.** The projections are weight
matmuls like every other, with the same int8 quantization:

| Tensor | Shape | Meaning |
|---|---|---|
| `layers.N.q_proj` | `[k_heads * d_k, hidden]` | query |
| `layers.N.k_proj` | `[k_heads * d_k, hidden]` | key |
| `layers.N.v_proj` | `[v_heads * d_v, hidden]` | value |
| `layers.N.z_proj` | `[v_heads * d_v, hidden]` | the output gate |
| `layers.N.b_proj` | `[v_heads, hidden]` | the beta logits |
| `layers.N.a_proj` | `[v_heads, hidden]` | the alpha logits |
| `layers.N.conv.q` | `[conv_kernel, 2 * k_heads * d_k + v_heads * d_v]` | the causal depthwise conv over q, k, v (int8) |
| `layers.N.conv.s` | `[2 * k_heads * d_k + v_heads * d_v]` | its per-channel exponents |
| `layers.N.dt_bias` | `[v_heads]` | the alpha bias |
| `layers.N.a_scale` | `[v_heads]` | `-A` in Q16 (non-positive), the alpha scale |
| `layers.N.norm` | `[d_v]` | the z-gated norm's gain |
| `layers.N.o_proj` | `[hidden, v_heads * d_v]` | the output |

**The forward, step by step.** Every value below is Q16 int64 and every
scale change is `rdiv`, exactly as elsewhere in this profile.

1. `q = q_proj(x)`, `k = k_proj(x)`, `v = v_proj(x)`, `z = z_proj(x)`,
   `b = b_proj(x)`, `a = a_proj(x)`.
2. The causal depthwise conv runs over the concatenation `[q, k, v]`:
   `c_t = sum_{j=0}^{conv-1} w_j x_{t-j}` with `x_{<0} = 0` at the start of a
   sequence, the weight value being its int8 count times `2^exponent`, and
   then `q = silu(c_q)`, `k = silu(c_k)`, `v = silu(c_v)`.
3. `q` and `k` are L2-normalized per k head, in Q16 (below).
4. `beta = sigmoid(b)`.
5. `gate = a_scale * softplus(a + dt_bias)` (`a_scale <= 0`), and
   `alpha = iexp_neg(gate)`
   (`gate <= 0`, so `alpha` is in `(0, 1]`).
6. The recurrence, per v head and per sequence, with the state starting at
   zero for every sequence of a training batch.

**The L2 norm.** Per k head over `d_k` values:

```
mx  = max_i |x_i|
s   = max(bitlen(mx) - 24, 0)
ss  = sum_i (x_i >> s)^2            exact int64
n   = isqrt(ss)                     floor
y_i = n == 0 ? 0 : rdiv(x_i * ONE, n << s)
```

The shift keeps `ss` inside 2^48, as the RMSNorm's does, and `n << s` is the
norm in Q16.

**The recurrence**, one token at a time, for each v head:

```
kv_j    = rdiv(sum_i S[i][j] * k_i, ONE)
delta_j = rdiv((v_j - kv_j) * beta, ONE)
S[i][j] = rdiv(S[i][j] * alpha, ONE) + rdiv(k_i * delta_j, ONE)
o_j     = rdiv(rdiv(scale * sum_i S[i][j] * q_i, ONE), ONE)
```

The sums are exact int64 in increasing `i`, the state is updated in place
before `o` is read (the paper's `S_t`, not `S_{t-1}`), and `scale` is the
integer `attention_scale(d_k)`.

**The output.** `o` is RMS-normalized per v head over `d_v`, multiplied by
`silu(z)` elementwise, and projected by `o_proj`. The normalization is the
forward's `RmsNormRow` with `layers.N.norm` as the gain.

**The new ops.** Two integer functions are not in the profile yet:

- `ilog(y)` for `y` in `[ONE, 2 * ONE]`, Q16: natural log. With
  `z = rdiv((y - ONE) * ONE, y + ONE)` (so `0 <= z <= ONE/3`),
  `ilog(y) = 2 * (z + z^3/3 + z^5/5 + ... )`, each term `rdiv`ed in Q16. The
  number of terms is part of the profile.
- `softplus(x) = ln(1 + exp(x))`, Q16: `x >= 0` gives
  `x + ilog(ONE + iexp_neg(-x))`, and `x < 0` gives
  `ilog(ONE + iexp_neg(x))`, with the argument clamped to `2 * ONE` because
  the profile's `exp` overshoots 1 slightly at 0.

Their backward passes are `dilog/ dy = rdiv(dlog, y)` and
`dsoftplus/dx = sigmoid(x)`, so no new backward primitive is needed.

**The backward pass.** The recurrence's gradient is the reverse-time
recursion. With `A = S_{t-1}`, `S = S_t`, `G = dL/dS` (after the output's own
contribution), and `D = (v - alpha A k) * beta` the delta the step applied:

```
dS += scale * q dO^T                     the output reads S
dq  = scale * S dO
```

Stated per element, with the update written out,
`S[i][j] = alpha A[i][j] - alpha beta (A k)[i] k[j] + beta v[i] k[j]`:

```
dA[i][q] = alpha (G[i][q] - beta k[q] (G[i] . k))
dv[i]    = beta (G k)[i]
dbeta    = (v - alpha A k) . (G k)
dalpha   = <G, A> - beta (A k) . (G k)
dk[q]    = beta sum_i v[i] G[i][q]
           - alpha beta sum_i A[i][q] (G k)[i]
           - alpha beta sum_i (A k)[i] G[i][q]
```

Then `dalpha` becomes `dgate = alpha dalpha` (because `alpha = exp(gate)`),
and `gate = -exp(a_log) softplus(a + dt_bias)` gives
`d(a + dt_bias) = dgate * (-exp(a_log)) * sigmoid(a + dt_bias)` and
`d(a_log) = dgate * (-exp(a_log)) * softplus(a + dt_bias)`. The rest is the
profile's ordinary backward pass: the L2 norm, the conv, the SiLU, the
projections and the z-gated norm.

The integer form's rounding points are pinned by the two implementations:
the Python reference in `contrib/aperture-model/aperture_model/deltanet.py`
and the C++ in `src/model/intmodel.cpp` have to agree bit for bit, and the
golden vectors decide it.

Status: **implemented in both languages, forward and backward** on the CPU
(`IntModel::LinearAttention` and `IntModel::LinearAttention`'s reverse pass in
`LayerBwd`, `IntModel.linear_attn` and `_linear_attn_bwd`; `DeltaNetCore` and
`_delta_net_core` are the shared core, and the training forward also emits the
proof-of-work trace). The hybrid fixture is pinned by the image's weights
root, the logits' hash, two panel hashes and six gradient hashes in both
tests. The device kernels of the block are implemented and bit-identical to
the node's reference (contrib/gpu-miner/src/deltanet_gpu.cu: the recurrence
forward and backward, the conv, the L2 norm, the gates and the z-gated output
norm; checked on an RTX 3050 against the pinned forward golden and random
shapes for every piece). The whole linear-attention half is assembled from
them - the device weight-matmul path for the projections included - and
compared byte for byte with the node's `IntModel::LinearAttentionForward`.
The device has the whole backward as well - the DeltaNet-specific kernels,
the weight-matmul backward, and the assembly of the layer's reverse pass,
which is compared raw against the node's `IntModel::LayerBackward` - so a
layer's forward and backward both run on the GPU bit for bit.
The full-attention layers of the hybrid are the existing profile, unchanged.

Forward pass
------------

The forward pass has two changes against the plain transformer.

**Pooling.** The last token's hidden state is normalized and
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
and is not in this profile.

The decoder head's weight matmul is **not** ticket-eligible: the ticket
geometry is fixed against the model's other matmuls, and the head's
`[vocab_size, hidden_size]` shape puts it outside that geometry. Adding it is a ticket-geometry change and belongs with the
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
re-execution from the same spec reaches the same weights. One rule, and no
others.

**The update is relative.** A step moves a row's weights by a fraction of
the row's own magnitude, not by an absolute amount:

```
  d_k = lr * rms(w_row) * g_k / (sqrt(m) * sqrt(max(v, 1)) * (1 + eps))
  w_new = w_old - d
```

where, for each row r of the weight matrix - one output channel:

- `m` is the row's second moment: an exponential moving average of the row's
  mean squared gradient value.
- `v` is the row's ratio moment: an exponential moving average of the
  current energy over the moment, so it is about 1 in the steady state.
- `rms(w_row)` is the row's root mean square of the weights.
- `g_k` is the element's gradient value.

**Why the step is relative.** The learning rate is the fraction of the row's
own scale that one step moves, so `lr` means the same thing for a row whose
weights are large and for a row whose weights are tiny. An absolute step
cannot do that: the rows of a weight matrix differ by orders of magnitude
in scale, and a step that is right for one row is either invisible or
destructive for the next. The step is also *representation-independent*,
which is a separate property, and the next paragraph is about how that is
achieved.

The damping `1 / sqrt(max(v, 1))` bounds what a gradient spike can do: a
row whose gradient is hotter than its own history is damped, so the step
cannot move the row by more than its own size. When the gradient is cooler
than the history, nothing is damped - the moment catches up instead.

**The representation.** Every quantity is an integer. The row's weights are
int8 counts with a per-row power-of-two exponent, and the weight's value is
`count * 2^exponent` - the weights are absolute, and there is no factor of
95 in them; the factor of 95 belongs to the *activation* convention, and to
the gradient's.

The row is *canonicalised* before the update: the counts are shifted left
until the row's largest count is in (47.5, 95], which is the finest grid on
which the row's values are exactly representable in int8. The shift is a
left shift, so it is exact - the values do not change, only the grid they
sit on.

That is what makes the update representation-independent. The same row of
values, stored as `(10, exp 0)` and as `(5, exp 1)`, canonicalises to the
same counts on the same exponent, so it takes the same step and comes out
the same. Without the canonicalisation the step's magnitude would depend on
how the values happened to be stored, which is not a property any weight
vector has.

The moments are per row, and the second moment is tracked as a pair
`(mantissa, exponent)` whose value is `mantissa * 2^(exponent - 16)`, with
the mantissa a plain int64 and the exponent carrying the magnitude. The
exponent is the per-row exponent tracking of arXiv:2610.16298: a row whose
gradient is many orders of magnitude away from its neighbours gets its own
scale, and does not lose its low bits to a shared one.

The moment's exponent is *not* the gradient's exponent. It is stable: the
moment keeps the exponent it has, and the gradient's contribution is
shifted into it. A row whose gradient suddenly becomes a thousand times
smaller therefore keeps its history, and a row whose gradient suddenly
becomes a thousand times larger keeps its history too (its low bits are
truncated, which is the right way round: the new gradient dominates).

The exponent is kept 4 (mod 6) and the mantissa is kept in
`[2^14, 2^20)`, moving the exponent by 6 when the mantissa leaves the
range. The step of 6 keeps the exponent even, which is what the square
root below needs.

**The gradient's contribution.** The gradient arrives as the backward's
quantization left it: int8 values `q` with a per-row power-of-two exponent
`e`, so the gradient's value is `q * 2^e / 95`. The row's mean square of
the counts is taken in Q16 and shifted into the moment's exponent, so the
moment's value is the mean squared gradient *value*, in the row's own
scale.

On the first step there is no running average to blend with: the moment's
exponent is set from the gradient's exponent, the moment is the
contribution itself, and the ratio moment is 1.

**The normaliser.** The second moment's root is the row's gradient RMS, and
it is an exact shift: the exponent is even, so the root is the root of the
mantissa times a power of two. The root of the mantissa is taken with ten
extra bits, so its relative error is about 2^-10.

**The epsilon is relative.** It damps the step by `1 / (1 + eps)`, so it
means the same thing however large the row's gradient is.

**The requantization.** After the update the row's values go back on the
finest power-of-two grid on which they fit in int8: the smallest exponent
whose counts are all within +-95. The counts are `rdiv(value, scale)` -
the weight's value is the count times the scale, and there is no factor of
95 in it. The scale is recomputed from the update's own magnitude - through
the new weights - so it does not depend on the order the updates were
applied in.

**The learning rate has a window.** The weights are int8, so a step smaller
than half a count is rounded away: the update is quantised to the row's
grid at every step. A learning rate below that floor makes no progress at
all, and one above it overshoots. The floor is about 1/95 of the row's
largest weight, so a round's learning rate has to be chosen with the
grid in mind. This is a property of the weight format, not of the
optimizer: any optimizer that updates int8 weights directly has it.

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

The profile's verification harness is the golden-vector test: a tiny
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
| the decoder profile, forward and backward | implemented, Python and C++, bit-exact |
| the GPU kernel | implemented, bit-exact against the node's CPU reference |
| v3 `.apm` arch and header fields | implemented |
| v3 decoder forward pass | implemented, Python and C++, bit-exact |
| v3 backward pass | implemented, Python and C++, bit-exact |
| v3 fixed-point optimizer | implemented, Python and C++, bit-exact |
| v3 golden vectors | written: the forward's, the backward's and the optimizer's |
| Cross-hardware equality test | written, and run on the GPU: the forward pass |
| Consensus wiring | `doc/pouw-v3.md` |

The backward pass's golden vectors are the gradients of the next-token
cross-entropy over the tiny decoder model, as a hash per tensor
(`BLAKE3("ApertureGrad/v1" || rows || cols || name || the exponents || the
values)`). They are what makes a round reproducible: two nodes that
re-execute a round have to reach the same weights, and the gradients are
where they could differ.
