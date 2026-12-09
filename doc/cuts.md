What the rework removed
=======================

Status: **done.** This is a tombstone, not a specification. It exists so
that nobody picks the old workload back up, and it deliberately does not
describe how to build it.

The rule that decided it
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

What went
---------

**The inference marketplace, and the model it ran.** The chain served
inference for paid requests, on a pinned model, with every result checked by
every full node. That workload is replaced by training rounds
(`doc/pouw-v3.md`, `doc/research-market.md`).

Removed from the tree:

- the model's integer profile, its conversion tooling and its fetch script;
- the request, result and fraud-claim encodings and their RPCs;
- the OpenAI-compatible gateway;
- the demand caps that priced it;
- the model file itself, and every mention of it in the docs and in the
  mining stack.

**The lesson worth keeping.** The inference marketplace was not fake. It had
real job binding: the weights were pinned in consensus and the requests were
committed in the block's batch. It failed for a different reason, and the
reason is worth writing down: *the useful share is bounded by demand per
block, and demand per block is bounded.* The training workload is produced by
the chain, not demanded by it, so it has no such ceiling.

**The agent mandates.** `doc/agent-mandates.md` and the mandate primitives in
`contrib/aperture-sdk/aperture_sdk/mandate.py`. Mandates delegate a bounded
spending budget to an agent's key. It is not needed for the chain to be
useful. It comes back if and when agent-to-agent commerce is the thing being
built.

**The 402 / x402 flows.** `contrib/aperture-pay/` and
`contrib/aperture-sdk/aperture_sdk/x402.py`. The HTTP 402 payment flow is a
good idea for agent-native web commerce. It is also a different market from
the compute market, which settles through the chain's own escrow and batch
auction (`doc/revenue.md`). Keeping two payment rails would mean two
settlement paths and two sets of numbers to reconcile.

**Kept, and this is the important part: the primitives these are built
from.** The refundable escrow, the atomic pay-for-result, the tapscript
covenants, the native token layer and the batch auction all stay. The market
needs every one of them, and they are already built and tested. What was cut
is a *use* of them, not the mechanism.

What stayed
-----------

| Component | Why |
|---|---|
| `src/crypto/matmulpow.cpp` (v1) and `matmulpow.h` | The v1 proof of work. Honest tier (c): no useful-work claim attached to it at all. It is the fallback and the comparison point. |
| The ticket machinery (`src/crypto/matmulpow_ticket*`, `doc/tickets.md`) | The KW ticket construction, the noise derivation, the fold, the CPU kernels and their VNNI dispatch. The proof of useful work is built on it. |
| `src/model/apm.{h,cpp}` | The `.apm` container format. The profile is a decoder-only model in a new profile version, not a new format. |
| `src/model/intmodel.{h,cpp}` | The integer profile. It has the backward pass and the fixed-point optimizer the rounds need. |
| `src/model/optim.{h,cpp}` | The optimizer. |
| `contrib/aperture-model/` | The Python reference implementation and its golden-vector tests. The pattern of a Python reference plus C++ parity is what the profile's parity needs. |
| `contrib/gpu-miner/` | The CUDA and HIP kernels, and the `gpu_selftest` harness. Run on an NVIDIA RTX 3050 (sm_86): the ticket search is bit-identical to the CPU at r = 8, 16 and 32, and 12.3M tickets/s on the tensor-core path. **The AMD path has not run on a GPU.** |
| `contrib/sri-pool/` | The pooled mining with share validation. The pool's panel-equality rule is a pool policy the proof of work does not need, but the pool is how the market's providers get paid. |
| `contrib/aperture-sdk/` | The covenants, escrow, payment and auction primitives. Needed by the market. |
| `src/consensus/params.h` chain parameters | Every parameter gets a successor. |
| Native tokens, covenants, batch auctions | The market's settlement machinery. |
| Stratum V2, the reference miner, the SV2 template provider | The mining stack. |

The order of work, and why it was that order
--------------------------------------------

The chain's record of accepted rounds could not be built first. Acceptance is
the committee's settlement, and a record that took a submitter's word for the
result would make the next incumbent a *declaration* - the thing the record
exists to prevent. So: settlement, then the record, then the epoch schedule.

The order of the cut was the reverse: the workload was removed first, so
that the tree could not keep two stories at once, and the proof of useful
work is now the only one.
