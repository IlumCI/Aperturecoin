The ApertureMatMul ticket machinery
===================================

Status: implemented (`src/crypto/matmulpow_ticket.{h,cpp}`,
`src/crypto/matmulpow_ticket_kernel.h`), and the reference implementation is in
Python (`contrib/aperture-model/aperture_model/powv3.py`) with the two
agreeing bit for bit.

This document is the **machinery**: how a proof-of-work ticket is built from
a model's weight matmuls, how the noise is derived, and what a verifier
does. What the chain *does* with the tickets - the epoch's spec, the batch,
the panel and the recomputation - is `doc/pouw-v3.md`. The two are separate
documents because the machinery is model-agnostic: it takes a model's weight
matmuls and produces tickets, and the chain's proof of work is one use of it.

The construction
----------------

### Parameters

| Symbol | Meaning | Value |
|---|---|---|
| `r` | noise rank = tile size (KW: the block size equals the rank) | 32 on mainnet, 8 on regtest |
| `T` | token rows per batch (padded to a multiple of r) | the epoch's batch size |

### Ring (Variant Z preferred, Variant Q fallback)

Both variants concern **the hardware mining computation**, not the market.

- **Z, exact integers.** The noise factors are ternary, {−1, 0, 1}, so
  |E|, |F| ≤ r and A' = A + E and W' = W + F stay in int8, and the
  computation's results are exact.
  - The security relies on **Assumption A1**, the integer analogue of KW's
    Assumption 6.4. It is unproven, and the K0 bounty is on it.
- **Q, arithmetic in F_251.** This is exactly KW.
  - It computes the model only modulo 251, which is useless for a model
    whose weights are the chain's asset.
  - It remains as a proof-of-work-only fallback if A1 is broken: mining stays
    secure, but it stops being useful until A1 is repaired.

### The header's extension

The ApertureMatMul header sets nVersion bit 8 (`VERSION_POWV3`). After the
80 v1 bytes it adds 40 bytes of fields plus the ticket's activation panel.
The block hash covers all of it, so nothing is malleable:

```
version | prev | merkle_root | time | bits | nonce       (80 bytes, as v1)
spec_root (32)   BLAKE3 commitment to the epoch's spec (doc/pouw-v3.md)
op         (u16)  index of the weight matmul in the model graph (layer, projection)
tile_i     (u16)  token-row tile          0 <= i < T/r
tile_j     (u16)  output-feature tile     0 <= j < d_out(op)/r
span_s     (u16)  K-block (width r)       0 <= s < d_in(op)/r
panel      (compact size + r*r int8)    activation panel of the ticket, |a| <= 95
```

- The header's model is implied by the epoch: the spec names the weights,
  and every node holds that copy.
- The seed is `σ = BLAKE3("ApertureMatMul/v3/seed" || header[0:112])`. It
  commits to the epoch's spec before any computation, and excludes only the
  ticket fields.

### Noise, per op

```
X_op,f = BLAKE3-XOF("ApertureMatMul/v3/noise" || σ || op (u16 LE) || f)   f = 0 E_L, 1 E_R, 2 F_L, 3 F_R
entry  = (byte mod 3) - 1                                  one byte per entry, row-major, seekable
E_L (rows×r), E_R (r×d_in), F_L (d_in×r), F_R (r×d_out)
A'     = A_op + E_L·E_R          (activations entering op)
W'     = W_opᵀ + F_L·F_R         (the model's weights of op)
```

Each factor has its own XOF stream. A verifier therefore seeks directly to
the slices of one ticket, without knowing the batch size.

### Tickets

```
P[op][i][j][s] = A'[rows i][K-block s] · W'[K-block s][cols j]   r×r int32, r³ MACs
digest         = Fold(P)                                          16 bytes
pow            = BLAKE3(σ || op || i || j || s || digest)
valid          iff pow <= target(nBits)
```

`Fold` is a non-linear, per-entry mixing function that stops linear
sketches from standing in for computing P:

```
y      = (x ^ (x >> 15)) * 0x2c1b3c6d                                  (mod 2^32)
m(x)   = y ^ (y >> 12)
lane_c = Σ_{k ≡ c mod 4} rotl32(m(P_k ^ k), k mod 32)     for c = 0..3   (mod 2^32)
digest = lane_0 || lane_1 || lane_2 || lane_3
```

`Fold` and its constants are provisional and fall under the K0
cryptanalysis bounty.

A forward pass over T token rows yields
Σ_op (T/r)·(d_out/r)·(d_in/r) tickets.

**Why a ticket's K-width equals the rank r.** This is KW's Algorithm 6.1,
where the block size equals the rank. An earlier draft used a K-span of
g·r = 256, which is insecure when the miner reuses the same batch across
nonces, as it normally does:

- The miner can precompute the clean tile products A·Wᵀ once.
- Per nonce it then only needs the corrections E_L,i·(E_R,s·Wᵀ_{s,j}) and
  (A'_{i,s}·F_L,s)·F_R,j. Each costs one r×r×r product per ticket after
  work that is amortized over i and j.
- That is about 2r³, against the honest g·r³: a (g/2)-fold shortcut.

With K-width r the corrections cost at least 2r³ against the honest r³, so
the shortcut is slower than honest mining.

### Per-layer decode (honest miner)

After each weight matmul, the miner recovers the true product and continues
the forward pass:

```
A_op·W_op = C' − (A_op·F_L)·F_R − E_L·(E_R·W')
```

The overhead is 4r/d_in + 4r/T per op: about 6-8% with r = 32 and
d >= 2048. The integer nonlinearity and requantization then produce the
next op's A.

### Verification of a header

The header carries a proof bundle:

- the activation panel `A[rows i][K-block s]` (r² bytes, 1 KiB at r = 32);
- nothing for the weights, because every node already holds them.

The verifier:

1. reads the weight panel `W_op[K-block s][cols j]` from its local copy of
   the weights, which is checked against `weights_root` once at startup;
2. derives the noise slices for op, i, j and s from σ;
3. computes P, folds it, hashes it, and compares the result with the target.

The cost is about 3·r³ ≈ 0.1 M MACs. The reference implementation takes
83 µs on one core. The bundle is about 1 KiB per header, about 0.27 GB per
year.

**The activation panel is not authenticated by the header itself.** It does
not have to be for the proof of work's security, because KW hardness holds
for any A. Its authenticity is a separate question, and the chain answers it
by *recomputing* the panel from the model's forward pass over the block's
data (`doc/pouw-v3.md`).

The mining protocol
-------------------

Stratum V2 (`doc/stratum-v2.md`) is extended as follows:

- The Template Provider sends the epoch's spec and the batch with each
  template, in the `powv3` object of `getblocktemplate`.
- The miner runs the training's forward pass locally over that batch, with
  the weights. The weights are distributed once and verified against
  `weights_root`.
- The solution carries the ticket fields and the activation panel.

Parameter selection (the gates)
--------------------------------

1. On an NVIDIA int8 tensor-core GPU, an AMD MFMA GPU, and an
   AVX-512-VNNI/AMX CPU:
   - the noisy forward-pass throughput is at least 90% of plain int8
     inference of the same model;
   - the per-op decode overhead is at most 8%.
2. Header verification takes at most 2 ms on one core.
3. The K0 bounty on A1 and Fold has been open for at least 4 weeks.
