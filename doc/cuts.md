Cut list: what the rework removes, and why
=========================================

Status: **specification draft.** This document records what the rework retires
from the tree, so that the repository stops asserting things the design has
abandoned. It is a list of intent, not a changelog; the removal itself is a
separate change with its own tests.

The governing principle
------------------------

**Useful first.** A component earns its place by making the chain useful
today or useful long-standing. A component that neither does, but is
comfortable to have in the tree, is cut.

A second principle applies to the *published* surface, and it is why this
document is separate from the code changes. **Transparency ranks
second-to-last, just before exitance.** So the cut list distinguishes two
different things that are easy to confuse:

- **Internal rigour stays.** The receipts, the sign tests, the held-out
  hygiene, the ledger, the "never fake success" rule - these are how we know
  our own numbers are true. They cost nothing to keep and they are the
  difference between a measurement and an opinion.
- **Public disclosure obligations go.** Published ratios, bounty windows,
  receipt publication, vesting ceremony, published weekly dashboards. We keep
  every number; we simply do not owe any of them to anyone.

The one thing that does *not* get cut is the published **Value Destruction
Ratio** (`doc/revenue.md`). It is not a transparency gesture. It is the one
auditable number that distinguishes this chain from Pearl, and Pearl's
collapse was precisely a gap between a marketed number and a measured one.

What is cut
-----------

### The inference marketplace

This is the largest cut, and it is the one the rework exists to make.

| Path | What it is | Why it goes |
|---|---|---|
| `src/model/embed.{h,cpp}` | Embedding requests, results, and the one-step fraud claims | Its whole purpose is to serve inference for paid requests. That workload is replaced by training rounds. |
| `contrib/aperture-model/convert_qwen3.py`, `qwen3.py`, `hf.py` | Conversion of Qwen3-Embedding-0.6B into the integer profile | The embedding model is not the chain's model. The v3 profile is a decoder-only model in a new profile version, with new conversion code. |
| `contrib/aperture-model/fetch_protocol_model.py`, `quality_report.py` | Fetch and quality-report the pinned launch model | Replaced by the v3 model's equivalents. |
| `contrib/aperture-embed-gateway/` | An OpenAI-compatible embeddings gateway | It served the inference marketplace. |
| The `OP_RETURN "APER"` / `"APEM"` / `"APFP"` script forms | Request, result and fraud-claim encodings | Replaced by the v3 round's own encodings. |
| The `embed`, `createembeddingrequest`, `getblockembeddings`, `searchembeddings` RPCs | The inference marketplace's interface | Replaced by the round's RPCs. |
| `nMaxEmbedRequests`, `nMaxEmbedTokens`, `nMinRequestFeePerToken` | The inference market's demand caps | These are the caps that made useful share asymptote to zero: at 1,024 request tokens per block the useful share decayed as `1/(1 + 4.7N)`. The training workload is produced by the chain, not demanded by it, so it has no such ceiling. |

**The lesson worth keeping from what is cut.** The inference marketplace was
not fake. It had real job binding: the weights were pinned in consensus and
the requests were committed in `batch_root`. It failed for a different reason,
and the reason is written into `doc/pouw-v2.md` honestly: *the useful share
is bounded by demand per block, and demand per block is bounded.* Pearl
produced zero useful computation; the embedding marketplace produced
approaching zero as hash rate grew. Same ending, slower.

### Agent mandates

`doc/agent-mandates.md` and the mandate primitives in
`contrib/aperture-sdk/aperture_sdk/mandate.py`.

Mandates delegate a bounded spending budget to an agent's key. That is a
governance primitive for a multi-agent economy on top of the chain. It is not
needed for the chain to be useful, and the research market's participants
spend from their own keys. It comes back if and when agent-to-agent commerce
is the thing being built.

### The 402 / x402 flows

`contrib/aperture-pay/`, `contrib/aperture-sdk/aperture_sdk/x402.py`.

The HTTP 402 payment flow is a good idea for agent-native web commerce. It is
also a different market from the compute market, which settles through the
chain's own escrow and batch auction (`doc/revenue.md`). Keeping two payment
rails would mean two settlement paths and two sets of numbers to reconcile.

**Kept, and this is the important part of the cut list: the primitives these
are built from.** The refundable escrow, the atomic pay-for-result, the
tapscript covenants, the native token layer and the batch auction all stay.
The compute market needs every one of them, and they are already built and
tested. We are cutting a *use* of them, not the mechanism.

What is kept
------------

| Component | Why |
|---|---|
| `src/crypto/matmulpow.cpp` (v1) and `matmulpow.h` | The v1 proof of work. Honest tier (c): no useful-work claim attached to it at all. It is the fallback and the comparison point for v3. |
| `src/crypto/matmulpow_v2*` | The KW ticket machinery, the noise derivation, the fold, the CPU kernels and their VNNI dispatch. v3 reuses all of it. |
| `src/model/apm.{h,cpp}` | The `.apm` container format. v3 uses a new arch string and a new profile version, not a new format. |
| `src/model/intmodel.{h,cpp}` | The integer inference profile. v3 extends it with a backward pass and a fixed-point optimizer, and changes the activation scale granularity (`doc/pouw-v3.md`). |
| `contrib/aperture-model/` | The Python reference implementation and its golden-vector tests. The pattern of a Python reference plus C++ parity is what v3's backward pass needs. |
| `contrib/gpu-miner/` | The CUDA and HIP kernels, and the `gpu_selftest` harness. **Never yet run on a GPU.** |
| `contrib/sri-pool/` | The pooled mining with share validation. Its panel-equality rule is a pool policy that v3 does not need for the PoW, but the pool is how the market's providers get paid. |
| `contrib/aperture-sdk/` | The covenants, escrow, payment and auction primitives. Needed by the compute market. |
| `src/consensus/params.h` chain parameters | Every parameter gets a successor. |
| Native tokens, covenants, batch auctions | The compute market's settlement machinery. |
| Stratum V2, the reference miner, the SV2 template provider | The mining stack. |
| Dev fund, ASERT difficulty, the rebrand | The chain's existing economics and identity. |

What changes rather than being cut
-----------------------------------

- **The protocol model.** Not cut: replaced. The embedding model gives way to
  a decoder-only student at most about 0.5B parameters, in a new profile
  version with per-tensor activation scales and power-of-two weight scales.
- **Model activation.** Not cut: changed from human-gated to automatic on the
  measured criterion, with a human rollback path.
- **The research pool's funding.** Not cut: changed from subsidy-funded to
  revenue-first with the subsidy as a floor.
- **The committee and the dispute game.** Not cut: unchanged, and now doing
  more work, since the committee's re-execution is what establishes that a
  round's training was real.

Sequencing
----------

The cut happens after the new design is written, not before, and it is a
separate change from the new code. Two reasons:

1. The `APER`/`APEM`/`APFP` script forms and the `embed` RPCs are referenced
   by functional tests, by the `contrib/aperture-embed-gateway`, and by the
   in-node miner. Removing them while the v3 path is not yet implemented
   leaves the tree in a state where neither the old nor the new works.
2. The v3 profile's new arch string and new scale granularity change
   `src/model/intmodel.*` and `src/model/apm.*`, which the inference path also
   uses. Cutting the inference path first is the cheaper order, but it is the
   order that leaves the tree inconsistent for the longest.

Order of work, therefore:

1. Write the specs (`doc/pouw-v3.md`, `doc/revenue.md`,
   `doc/research-market.md`, this file).
2. Build the v3 path alongside v2. The v2 path keeps working until v3
   activates at a height announced in a release.
3. Cut the inference marketplace and the mandates, with their tests, in one
   change, after v3 is regtest-verified.
4. Cut the 402 flows, if and only if the compute market is settled and
   running.

The one thing not to do
------------------------

**Do not leave the embedding marketplace in place "just in case" while the
research market is being built.** It is a working, paid inference market. If
it stays, it is the thing people use, it sets the demand ceiling the PoW
measures itself against, and the chain's centre of gravity stays where it
was. Cutting it is what makes the rewrite real rather than additive.
